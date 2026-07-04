from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class FusionThresholds:
    omniaid: float = 0.68
    dfd_real: float = 0.4145
    dfd_fake: float = 0.5084
    videofact_mid: float = 0.5105
    videofact_missing: float = 0.95
    boundary_window: float = 0.03


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None
    request_root: Path = Path("/tmp/mhud/requests")
    image_max_bytes: int = 20 * 1024 * 1024
    video_max_bytes: int = 200 * 1024 * 1024
    video_max_seconds: float = 300.0
    detector_timeout: float = 600.0
    llm_timeout: float = 600.0
    request_timeout: float = 1200.0
    llm_base_url: str = "http://127.0.0.1:22002/v1"
    llm_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    llm_api_key: str = "EMPTY"
    llm_native_video: bool = False
    omniaid_url: str | None = "http://127.0.0.1:8101"
    dfd_url: str | None = "http://127.0.0.1:8102"
    dfd_enabled: bool = True
    videofact_url: str | None = "http://127.0.0.1:8103"
    videofact_enabled: bool = True
    max_depth: int = 3
    max_subtasks: int = 3
    reflection: bool = True
    video_target_frames: int = 16
    enabled_modalities: tuple[str, ...] = ("image", "video")
    thresholds: FusionThresholds = field(default_factory=FusionThresholds)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.getenv("MHUD_API_KEY") or None,
            request_root=Path(os.getenv("MHUD_REQUEST_ROOT", "/tmp/mhud/requests")),
            image_max_bytes=int(os.getenv("MHUD_IMAGE_MAX_BYTES", str(20 * 1024 * 1024))),
            video_max_bytes=int(os.getenv("MHUD_VIDEO_MAX_BYTES", str(200 * 1024 * 1024))),
            video_max_seconds=float(os.getenv("MHUD_VIDEO_MAX_SECONDS", "300")),
            detector_timeout=float(os.getenv("MHUD_DETECTOR_TIMEOUT", "600")),
            llm_timeout=float(os.getenv("MHUD_LLM_TIMEOUT", "600")),
            request_timeout=float(os.getenv("MHUD_REQUEST_TIMEOUT", "1200")),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:22002/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"),
            llm_api_key=os.getenv("LLM_API_KEY", "EMPTY"),
            llm_native_video=_bool_env("MHUD_LLM_NATIVE_VIDEO", False),
            omniaid_url=os.getenv("OMNIAID_WORKER_URL", "http://127.0.0.1:8101") or None,
            dfd_url=os.getenv("DFD_WORKER_URL", "http://127.0.0.1:8102") or None,
            dfd_enabled=_bool_env("MHUD_DFD_ENABLED", True),
            videofact_url=os.getenv("VIDEOFACT_WORKER_URL", "http://127.0.0.1:8103") or None,
            videofact_enabled=_bool_env("MHUD_VIDEOFACT_ENABLED", True),
            max_depth=int(os.getenv("MHUD_MAX_DEPTH", "3")),
            max_subtasks=int(os.getenv("MHUD_MAX_SUBTASKS", "3")),
            reflection=_bool_env("MHUD_REFLECTION", True),
            video_target_frames=int(os.getenv("MHUD_VIDEO_TARGET_FRAMES", "16")),
            enabled_modalities=tuple(
                item.strip().lower()
                for item in os.getenv("MHUD_ENABLED_MODALITIES", "image,video").split(",")
                if item.strip().lower() in {"image", "video"}
            ),
        )
