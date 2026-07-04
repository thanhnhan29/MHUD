from __future__ import annotations

import shutil
import uuid
from typing import BinaryIO
from pathlib import Path

from mhud.core.config import Settings
from mhud.core.errors import MediaValidationError
from mhud.core.schemas import MediaAsset

IMAGE_MAGIC = {
    "image/jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
    "image/png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
    "image/webp": lambda data: data.startswith(b"RIFF") and data[8:12] == b"WEBP",
}
VIDEO_MAGIC = {
    "video/mp4": lambda data: len(data) >= 12 and data[4:8] == b"ftyp",
    "video/x-msvideo": lambda data: data.startswith(b"RIFF") and data[8:12] == b"AVI ",
    "video/webm": lambda data: data.startswith(b"\x1aE\xdf\xa3"),
}
MIME_SUFFIX = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/x-msvideo": ".avi",
    "video/webm": ".webm",
}


def sniff_media(path: Path) -> tuple[str, str]:
    with path.open("rb") as handle:
        head = handle.read(32)
    for mime, matcher in IMAGE_MAGIC.items():
        if matcher(head):
            return "image", mime
    for mime, matcher in VIDEO_MAGIC.items():
        if matcher(head):
            return "video", mime
    raise MediaValidationError("Unsupported or unrecognized media content")


def video_duration(path: Path) -> float | None:
    try:
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return None
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        return frames / fps if frames > 0 and fps > 0 else None
    except Exception:
        return None


class MediaManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ingest_path(self, source: str | Path, request_id: str | None = None) -> MediaAsset:
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise MediaValidationError(f"Media file not found: {source_path}")
        request_id = request_id or str(uuid.uuid4())
        workspace = (self.settings.request_root / request_id).resolve()
        workspace.mkdir(parents=True, exist_ok=False)
        staging = workspace / "upload.bin"
        shutil.copyfile(source_path, staging)
        return self._finalize(staging, source_path.name, request_id)

    def ingest_fileobj(self, fileobj: BinaryIO, filename: str, request_id: str | None = None) -> MediaAsset:
        request_id = request_id or str(uuid.uuid4())
        workspace = (self.settings.request_root / request_id).resolve()
        workspace.mkdir(parents=True, exist_ok=False)
        staging = workspace / "upload.bin"
        hard_limit = max(self.settings.image_max_bytes, self.settings.video_max_bytes)
        written = 0
        try:
            with staging.open("wb") as handle:
                while True:
                    chunk = fileobj.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > hard_limit:
                        raise MediaValidationError("Upload exceeds configured size limit")
                    handle.write(chunk)
            return self._finalize(staging, filename or "upload", request_id)
        except Exception:
            shutil.rmtree(workspace, ignore_errors=True)
            raise

    def _finalize(self, staging: Path, filename: str, request_id: str) -> MediaAsset:
        workspace = staging.parent
        try:
            modality, mime = sniff_media(staging)
            size = staging.stat().st_size
            limit = self.settings.image_max_bytes if modality == "image" else self.settings.video_max_bytes
            if size > limit:
                raise MediaValidationError(f"{modality} exceeds configured size limit")
            final_path = workspace / f"media{MIME_SUFFIX[mime]}"
            staging.rename(final_path)
            duration = video_duration(final_path) if modality == "video" else None
            if duration is not None and duration > self.settings.video_max_seconds:
                raise MediaValidationError("Video exceeds configured duration limit")
            return MediaAsset(
                request_id=request_id,
                path=str(final_path),
                filename=Path(filename).name,
                modality=modality,
                mime_type=mime,
                size_bytes=size,
                duration_seconds=duration,
            )
        except Exception:
            shutil.rmtree(workspace, ignore_errors=True)
            raise

    def cleanup(self, asset: MediaAsset) -> None:
        workspace = Path(asset.path).resolve().parent
        root = self.settings.request_root.resolve()
        if root in workspace.parents and workspace != root:
            shutil.rmtree(workspace, ignore_errors=True)
