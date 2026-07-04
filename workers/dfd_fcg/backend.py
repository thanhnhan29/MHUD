from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

from workers.common.contracts import WorkerInferRequest, detector_evidence
from workers.common.paths import dfd_checkpoint, dfd_source


class DFDFCGBackend:
    name = "dfd-fcg"
    version = "3c0b8408"

    def __init__(self) -> None:
        self.ready = False
        self.load_error: str | None = None
        self.model = None
        self.transform = None
        self.device = None
        self.source: Path | None = None
        self.threshold = float(os.getenv("DFD_THRESHOLD", "0.5"))
        self.batch_size = int(os.getenv("DFD_BATCH_SIZE", "30"))

    def load(self) -> None:
        import torch

        source = dfd_source()
        checkpoint = dfd_checkpoint()
        config = Path(os.getenv("DFD_CONFIG", source / "checkpoint/setting.yaml"))
        if not source.is_dir() or not checkpoint.is_file() or not config.is_file():
            raise FileNotFoundError("DFD-FCG source, config, or checkpoint is missing")
        if not torch.cuda.is_available():
            raise RuntimeError("DFD-FCG worker requires CUDA")
        os.chdir(source)
        sys.path.insert(0, str(source))
        from src.utility.builtin import ODLightningCLI, ODTrainer

        cli = ODLightningCLI(
            run=False,
            trainer_class=ODTrainer,
            save_config_callback=None,
            parser_kwargs={"parser_mode": "omegaconf"},
            auto_configure_optimizers=False,
            seed_everything_default=1019,
            args=["-c", str(config), "--trainer.logger=null", "--trainer.devices=1", "--trainer.precision=16"],
        )
        base = cli.model
        try:
            model = base.__class__.load_from_checkpoint(str(checkpoint))
        except Exception:
            model = base.__class__.load_from_checkpoint(str(checkpoint), strict=False)
        self.device = torch.device("cuda")
        self.model = model.eval().to(self.device)
        self.transform = model.transform
        self.source = source

    def _prepare(self, request: WorkerInferRequest) -> Path:
        source_path = Path(request.media_path)
        work_root = source_path.parent / "dfd_workspace"
        videos = work_root / "videos"
        videos.mkdir(parents=True, exist_ok=True)
        linked = videos / f"input{source_path.suffix}"
        if not linked.exists():
            linked.symlink_to(source_path)
        commands = [
            [sys.executable, "-m", "src.preprocess.fetch_landmark_bbox", "--root-dir", str(work_root), "--video-dir", "videos", "--fdata-dir", "frame_data", "--glob-exp", "*"],
            [sys.executable, "-m", "src.preprocess.crop_main_face", "--root-dir", str(work_root), "--video-dir", "videos", "--fdata-dir", "frame_data", "--crop-dir", "cropped", "--glob-exp", "*"],
        ]
        for index, command in enumerate(commands):
            subprocess.run(
                command,
                cwd=self.source,
                input="y\n" if index == 0 else None,
                text=True,
                check=True,
                timeout=300,
            )
        cropped = work_root / "cropped/videos/input.avi"
        if not cropped.is_file():
            raise RuntimeError("DFD-FCG preprocessing did not produce a cropped video")
        return cropped

    def infer(self, request: WorkerInferRequest) -> dict:
        import numpy as np
        import torch
        from torchvision.io import VideoReader

        if request.modality != "video":
            raise ValueError("DFD-FCG only supports video input")
        started = time.perf_counter()
        original = VideoReader(request.media_path, "video", num_threads=1)
        fps = float(original.get_metadata()["video"]["fps"][0])
        del original
        cropped_path = self._prepare(request)
        reader = VideoReader(str(cropped_path), "video", num_threads=1)
        frames = [row["data"] for row in reader]
        del reader
        if not frames:
            raise RuntimeError("DFD-FCG cropped video contains no frames")
        frames_tensor = torch.stack(frames)
        indices = torch.tensor([int(math.floor(i * 0.333 * fps)) for i in range(10)], dtype=torch.long)
        clip_count = len(frames_tensor) - int(indices[-1])
        if clip_count <= 0:
            raise RuntimeError("Video is too short for DFD-FCG clip sampling")
        scores: list[float] = []
        offset = 0
        with torch.inference_mode():
            while offset < clip_count:
                batch = min(clip_count - offset, self.batch_size)
                clips = torch.stack([
                    self.transform(frames_tensor[indices + offset + item])
                    for item in range(batch)
                ]).to(self.device)
                with torch.cuda.amp.autocast(enabled=True):
                    result = self.model.evaluate(clips)
                scores.extend(float(value) for value in result["logits"].softmax(dim=-1)[:, 1].cpu().tolist())
                offset += batch
        mean_score = float(np.asarray(scores, dtype=np.float32).mean())
        return detector_evidence(
            name=self.name,
            version=self.version,
            modality="video",
            label="fake" if mean_score >= self.threshold else "real",
            fake_score=mean_score,
            threshold=self.threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            details={"max_score": max(scores), "min_score": min(scores), "num_clips": len(scores)},
        )
