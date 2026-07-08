from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from workers.common.contracts import WorkerInferRequest, detector_evidence
from workers.common.paths import videofact_checkpoint, videofact_source


class VideoFACTBackend:
    name = "videofact"
    version = "b928ec9e"

    def __init__(self) -> None:
        self.ready = False
        self.load_error: str | None = None
        self.model = None
        self.load_single_video = None
        self.threshold = float(os.getenv("VIDEOFACT_THRESHOLD", "0.33"))
        self.max_samples = int(os.getenv("VIDEOFACT_MAX_SAMPLES", "8"))
        self.sample_every = int(os.getenv("VIDEOFACT_SAMPLE_EVERY", "30"))

    def load(self) -> None:
        source = videofact_source()
        if not source.is_dir():
            raise FileNotFoundError(f"VideoFACT source not found: {source}")
        weights_dir = source / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = videofact_checkpoint()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VideoFACT checkpoint not found: {checkpoint}")
        linked_checkpoint = weights_dir / "videofact_df.ckpt"
        if linked_checkpoint.is_symlink():
            linked_checkpoint.unlink()
        elif linked_checkpoint.exists() and linked_checkpoint.resolve() != checkpoint.resolve():
            raise FileExistsError(f"Unexpected VideoFACT checkpoint file already exists: {linked_checkpoint}")
        if not linked_checkpoint.exists():
            linked_checkpoint.symlink_to(checkpoint)
        os.chdir(source)
        sys.path.insert(0, str(source))
        from inference_single import get_videofact_model, load_single_video

        self.model = get_videofact_model(os.getenv("VIDEOFACT_MODEL_TYPE", "df"))
        self.load_single_video = load_single_video

    def infer(self, request: WorkerInferRequest) -> dict:
        import cv2
        import torch

        if request.modality != "video":
            raise ValueError("VideoFACT only supports video input")
        started = time.perf_counter()
        loader = self.load_single_video(
            request.media_path,
            False,
            self.max_samples,
            self.sample_every,
            1,
            0,
        )
        scores: list[float] = []
        indices: list[int] = []
        with torch.inference_mode():
            for frames, frame_indices in loader:
                class_out, _ = self.model(frames.to(self.model.device))
                probabilities = torch.softmax(class_out.detach().cpu(), dim=1)[:, 1]
                scores.extend(float(value) for value in probabilities.tolist())
                indices.extend(int(value) for value in frame_indices.tolist())
        fake_score = max(scores) if scores else None
        if fake_score is None:
            raise RuntimeError("VideoFACT produced no frame scores")
        capture = cv2.VideoCapture(request.media_path)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        frame_scores = [
            {"frame_index": index, "timestamp": (index / fps if fps > 0 else None), "fake_score": score}
            for index, score in zip(indices, scores)
        ]
        return detector_evidence(
            name=self.name,
            version=self.version,
            modality="video",
            label="fake" if fake_score > self.threshold else "real",
            fake_score=fake_score,
            threshold=self.threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            frame_scores=frame_scores,
            details={"mean_score": sum(scores) / len(scores), "num_frames": len(scores)},
        )
