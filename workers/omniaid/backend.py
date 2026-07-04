from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from workers.common.contracts import WorkerInferRequest, detector_evidence
from workers.common.paths import omniaid_checkpoint, omniaid_config, omniaid_dino_path, omniaid_source


class OmniAIDBackend:
    name = "omniaid"
    version = "60965f48"

    def __init__(self) -> None:
        self.ready = False
        self.load_error: str | None = None
        self.model = None
        self.transform = None
        self.device = os.getenv("OMNIAID_DEVICE", "cuda")
        self.threshold = float(os.getenv("OMNIAID_THRESHOLD", "0.68"))

    def load(self) -> None:
        import torch
        from torchvision import transforms

        source = omniaid_source()
        checkpoint_path = omniaid_checkpoint()
        config_path = omniaid_config(source)
        if not source.is_dir() or not checkpoint_path.is_file() or not config_path.is_file():
            raise FileNotFoundError("OmniAID source, config, or checkpoint is missing")
        sys.path.insert(0, str(source))
        from models.OmniAID_DINO import OmniAID_DINO

        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["is_hybrid"] = True
        config["DINOV3_path"] = omniaid_dino_path()
        model = OmniAID_DINO(config=SimpleNamespace(**config)).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state, strict=True)
        model.eval()
        self.model = model
        self.transform = transforms.Compose([
            transforms.Resize([512, 512]),
            transforms.Resize([448, 448]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def infer(self, request: WorkerInferRequest) -> dict:
        import torch
        from PIL import Image

        if request.modality != "image":
            raise ValueError("OmniAID only supports image input")
        started = time.perf_counter()
        image = self.transform(Image.open(request.media_path).convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            output = self.model(image)
            logits = output["cls"] if isinstance(output, dict) else output
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        fake_score, real_score = float(probs[1]), float(probs[0])
        return detector_evidence(
            name=self.name,
            version=self.version,
            modality="image",
            label="fake" if fake_score >= self.threshold else "real",
            fake_score=fake_score,
            real_score=real_score,
            threshold=self.threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            details={"score_semantics": "uncalibrated_softmax"},
        )
