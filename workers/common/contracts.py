from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkerInferRequest:
    request_id: str
    media_path: str
    modality: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "WorkerInferRequest":
        request_id = str(value.get("request_id") or "").strip()
        media_path = str(value.get("media_path") or "").strip()
        modality = str(value.get("modality") or "").strip().lower()
        if not request_id or not media_path or modality not in {"image", "video"}:
            raise ValueError("request_id, media_path and a valid modality are required")
        return cls(request_id=request_id, media_path=media_path, modality=modality)


def detector_evidence(
    *,
    name: str,
    version: str,
    modality: str,
    label: str,
    fake_score: float,
    threshold: float,
    latency_ms: float,
    real_score: float | None = None,
    frame_scores: list[dict[str, Any]] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "version": version,
        "modality": modality,
        "status": "ok",
        "label": label,
        "fake_score": fake_score,
        "real_score": real_score,
        "threshold": threshold,
        "latency_ms": latency_ms,
        "frame_scores": frame_scores or [],
        "details": details or {},
        "error": None,
    }
