from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from mhud.core.schemas import DetectorEvidence, MediaAsset


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _top_videofact_indices(evidence: list[DetectorEvidence], count: int) -> list[int]:
    for item in evidence:
        if item.name == "videofact" and item.status == "ok":
            ranked = sorted(item.frame_scores, key=lambda row: row.fake_score, reverse=True)
            return [row.frame_index for row in ranked[:count]]
    return []


def _video_frames(path: str, evidence: list[DetectorEvidence], target_frames: int) -> list[bytes]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Video frame extraction requires opencv-python-headless and numpy") from exc

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        capture.release()
        raise ValueError("Video has no readable frames")

    uniform_count = min(8, target_frames)
    indices = set(np.linspace(0, total - 1, num=uniform_count, dtype=int).tolist())
    for index in _top_videofact_indices(evidence, max(0, target_frames - uniform_count)):
        if 0 <= index < total:
            indices.add(index)
    if len(indices) < target_frames:
        for index in np.linspace(0, total - 1, num=target_frames, dtype=int).tolist():
            indices.add(index)
            if len(indices) >= target_frames:
                break

    frames: list[bytes] = []
    for index in sorted(indices)[:target_frames]:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        encoded, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if encoded:
            frames.append(buffer.tobytes())
    capture.release()
    if not frames:
        raise ValueError("No video frames could be extracted")
    return frames


def prepare_media_content(
    media: MediaAsset,
    evidence: list[DetectorEvidence],
    *,
    target_frames: int = 16,
    native_video: bool = False,
) -> list[dict[str, Any]]:
    if media.modality == "image":
        data = Path(media.path).read_bytes()
        return [{"type": "image_url", "image_url": {"url": _data_url(data, media.mime_type)}}]
    if native_video:
        return [{"type": "video_url", "video_url": {"url": f"file://{media.path}"}}]
    frames = _video_frames(media.path, evidence, target_frames)
    return [
        {"type": "image_url", "image_url": {"url": _data_url(frame, "image/jpeg")}}
        for frame in frames
    ]
