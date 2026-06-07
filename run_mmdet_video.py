from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
MMDET_ROOT = PROJECT_ROOT / "MM-Det"
DEFAULT_VIDEO = Path("/raid/hvtham/trident/data/OEQ/public_val/media/video/00/s_0039a6d2b55b79f1e371ad0e.mp4")
DEFAULT_CKPT = MMDET_ROOT / "weights/MM-Det/curent_model.pth"
DEFAULT_LMM = MMDET_ROOT / "weights/llava-7b-1.5-rfrd"
DEFAULT_VQVAE = MMDET_ROOT / "weights/vqvae/model.pt"
DEFAULT_ST_CKPT = MMDET_ROOT / "weights/ViT/vit_base_r50_s16_224.orig_in21k/jx_vit_base_resnet50_224_in21k-6f7c7740.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple MM-Det fake/real prediction for one raw video.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--lmm-ckpt", type=Path, default=DEFAULT_LMM)
    parser.add_argument("--vqvae-ckpt", type=Path, default=DEFAULT_VQVAE)
    parser.add_argument("--st-ckpt", type=Path, default=None)
    parser.add_argument("--st-pretrained", action="store_true")
    parser.add_argument("--mode", choices=("vqvae", "proxy"), default="vqvae")
    parser.add_argument("--mm-source", choices=("raw_pil", "tensor"), default="raw_pil")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def setup_imports() -> None:
    os.chdir(MMDET_ROOT)
    sys.path.insert(0, str(MMDET_ROOT))
    sys.path.insert(0, str(MMDET_ROOT / "LLaVA"))


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    st_ckpt = str(args.st_ckpt) if args.st_ckpt else None
    device = choose_device(args.device)
    return {
        "data_root": "",
        "ckpt": str(args.ckpt),
        "lmm_ckpt": str(args.lmm_ckpt),
        "lmm_base": None,
        "lmm_device": device,
        "st_ckpt": st_ckpt,
        "st_pretrained": bool(args.st_pretrained),
        "model_name": "MMDet",
        "expt": "mmdet_simple_infer",
        "window_size": int(args.window_size),
        "conv_mode": "llava_v1",
        "new_tokens": 64,
        "selected_layers": [-1],
        "interval": 200,
        "load_8bit": False,
        "load_4bit": False,
        "seed": 1,
        "gpus": 1,
        "cache_mm": False,
        "mm_root": "",
        "debug": False,
        "mode": "test",
    }


def load_model(args: argparse.Namespace) -> Any:
    from builder import get_model

    device = choose_device(args.device)
    if device.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(device.split(":", 1)[1]))
    config = build_config(args)
    model = get_model(config)
    state_dict = torch.load(args.ckpt, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    state_dict = {
        key.replace("temporal_token", "fc_token"): value
        for key, value in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, device, missing, unexpected


def resolve_vqvae_ckpt(path: Path) -> Path:
    if path.exists():
        return path
    typo_fallback = MMDET_ROOT / "weights/vqvaq/model.pt"
    if path == DEFAULT_VQVAE and typo_fallback.exists():
        return typo_fallback
    raise FileNotFoundError(f"VQ-VAE checkpoint not found: {path}")


def load_vqvae_model(ckpt_path: Path, device: str) -> Any:
    from models import VectorQuantizedVAE

    model = VectorQuantizedVAE(3, 256, 512)
    state_dict = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def choose_device(raw: str) -> str:
    if raw.startswith("cuda"):
        if raw == "cuda" and torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return raw
    if raw == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"Video has no readable frames: {video_path}")
    indices = np.linspace(0, max(total - 1, 0), num=num_frames, dtype=int).tolist()
    frames: list[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))
    cap.release()
    if not frames:
        raise ValueError(f"Failed to read sampled frames from: {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def frames_to_tensor(frames: list[Image.Image]) -> torch.Tensor:
    from dataset.process import get_video_transformation_from_cfg
    from dataset.utils import get_default_transformation_cfg

    cfg = get_default_transformation_cfg(mode="test")
    transform = get_video_transformation_from_cfg(cfg)
    return torch.stack([transform(frame) for frame in frames], dim=0).unsqueeze(0)


def denormalize_image_tensor(img: torch.Tensor) -> torch.Tensor:
    return (img * 0.5 + 0.5).clamp(0.0, 1.0)


def reconstruct_frames(frames: list[Image.Image], vqvae_model: Any, device: str) -> list[Image.Image]:
    from torch.nn import functional as F
    from torchvision import transforms

    to_vqvae_tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    to_pil = transforms.ToPILImage()
    reconstructed: list[Image.Image] = []
    with torch.inference_mode():
        for frame in frames:
            image = to_vqvae_tensor(frame).unsqueeze(0).to(device)
            recons, _, _ = vqvae_model(image)
            if recons.shape != image.shape:
                recons = F.interpolate(recons, image.shape[-2:], mode="nearest")
            reconstructed.append(to_pil(denormalize_image_tensor(recons.squeeze(0).cpu())))
    return reconstructed


def raw_pil_mm_features(model: Any, frame: Image.Image, device: str) -> dict[str, torch.Tensor] | None:
    if not hasattr(model, "mm_encoder"):
        return None
    visual, textual = model.mm_encoder(frame)
    return {
        "visual": visual.float().to(device),
        "textual": textual.float().to(device),
    }


def predict(args: argparse.Namespace) -> dict[str, Any]:
    setup_imports()
    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    if not args.lmm_ckpt.exists():
        raise FileNotFoundError(f"LLaVA checkpoint not found: {args.lmm_ckpt}")

    model, device, missing, unexpected = load_model(args)
    frames = sample_video_frames(args.video, args.window_size)
    original = frames_to_tensor(frames).float().to(device)
    resolved_vqvae_ckpt = None
    if args.mode == "vqvae":
        resolved_vqvae_ckpt = resolve_vqvae_ckpt(args.vqvae_ckpt)
        vqvae_model = load_vqvae_model(resolved_vqvae_ckpt, device)
        recons_frames = reconstruct_frames(frames, vqvae_model, device)
        recons = frames_to_tensor(recons_frames).float().to(device)
    else:
        recons = original.clone()

    cached_features = None
    if getattr(args, "mm_source", "raw_pil") == "raw_pil":
        cached_features = raw_pil_mm_features(model, frames[0], device)

    with torch.inference_mode():
        if cached_features is not None:
            logits = model((original, recons), cached_features=cached_features)
        else:
            logits = model((original, recons))
        probs = torch.softmax(logits.detach().cpu(), dim=-1)[0]
    fake_score = float(probs[1].item())
    prediction = "fake" if fake_score >= args.threshold else "real"
    return {
        "video": str(args.video),
        "ckpt": str(args.ckpt),
        "lmm_ckpt": str(args.lmm_ckpt),
        "vqvae_ckpt": str(resolved_vqvae_ckpt) if resolved_vqvae_ckpt else None,
        "mode": args.mode,
        "mm_source": getattr(args, "mm_source", "raw_pil"),
        "device": device,
        "window_size": args.window_size,
        "threshold": args.threshold,
        "fake_score": fake_score,
        "real_score": float(probs[0].item()),
        "logits": [float(value) for value in logits.detach().cpu()[0].tolist()],
        "prediction": prediction,
        "note": (
            "Uses VQ-VAE reconstructed sampled frames in memory. This is closer to official MM-Det than proxy mode, "
            "but still skips the official cached MM representation preprocessing."
            if args.mode == "vqvae"
            else "Proxy smoke path: reconstructed frames are approximated by original frames."
        ),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }


def main() -> None:
    args = parse_args()
    result = predict(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
