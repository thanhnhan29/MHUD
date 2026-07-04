from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configured_path(env_name: str, candidates: Iterable[Path | str]) -> Path:
    explicit = os.getenv(env_name)
    if explicit:
        return Path(explicit).expanduser().resolve()
    resolved = [Path(value).expanduser().resolve() for value in candidates]
    for path in resolved:
        if path.exists():
            return path
    return resolved[0]


def omniaid_source() -> Path:
    return configured_path(
        "OMNIAID_SOURCE",
        [
            "/opt/third_party/OmniAID",
            PROJECT_ROOT / ".third_party/src/OmniAID",
            PROJECT_ROOT / "OmniAID",
        ],
    )


def omniaid_config(source: Path) -> Path:
    return configured_path(
        "OMNIAID_CONFIG",
        [
            source / "config/config_omniaid_dino.json",
            PROJECT_ROOT / "workers/omniaid/config_omniaid_dino.json",
        ],
    )


def omniaid_checkpoint() -> Path:
    return configured_path(
        "OMNIAID_CHECKPOINT",
        [
            "/models/omniaid/checkpoint_omniaid_dino.pth",
            PROJECT_ROOT / "models/omniaid/checkpoint_omniaid_dino.pth",
            PROJECT_ROOT / "OmniAID/checkpoint_omniaid_dino.pth",
        ],
    )


def omniaid_dino_path() -> str:
    explicit = os.getenv("OMNIAID_DINO_PATH")
    if explicit:
        return str(Path(explicit).expanduser().resolve()) if Path(explicit).expanduser().exists() else explicit
    candidates = [
        Path("/models/omniaid/dinov3"),
        PROJECT_ROOT / "models/omniaid/dinov3",
    ]
    for path in candidates:
        if (path / "config.json").is_file():
            return str(path.resolve())
    snapshots = PROJECT_ROOT / "OmniAID/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots"
    if snapshots.is_dir():
        for path in sorted(snapshots.iterdir()):
            if (path / "config.json").is_file():
                return str(path.resolve())
    return "facebook/dinov3-vitl16-pretrain-lvd1689m"


def dfd_source() -> Path:
    return configured_path(
        "DFD_SOURCE",
        [
            "/opt/third_party/DFD-FCG",
            PROJECT_ROOT / ".third_party/src/DFD-FCG",
            PROJECT_ROOT / "DFD-FCG",
        ],
    )


def dfd_checkpoint() -> Path:
    return configured_path(
        "DFD_CHECKPOINT",
        [
            "/models/dfd-fcg/weights.ckpt",
            PROJECT_ROOT / "models/dfd-fcg/weights.ckpt",
            PROJECT_ROOT / "DFD-FCG/checkpoint/weights.ckpt",
        ],
    )


def videofact_source() -> Path:
    return configured_path(
        "VIDEOFACT_SOURCE",
        [
            "/opt/third_party/videofact-wacv-2024",
            PROJECT_ROOT / ".third_party/src/videofact-wacv-2024",
            PROJECT_ROOT / "videofact-wacv-2024",
        ],
    )


def videofact_checkpoint() -> Path:
    return configured_path(
        "VIDEOFACT_DF_CHECKPOINT",
        [
            "/models/videofact/weights/videofact_df.ckpt",
            PROJECT_ROOT / "models/videofact/weights/videofact_df.ckpt",
            PROJECT_ROOT / "videofact-wacv-2024/weights/videofact_df.ckpt",
        ],
    )
