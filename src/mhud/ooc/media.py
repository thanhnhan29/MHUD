from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from mhud.media.manager import sniff_media


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def prepare_ooc_image_content(image_path: str | Path) -> list[dict[str, Any]]:
    path = Path(image_path).expanduser().resolve()
    modality, mime = sniff_media(path)
    if modality != "image":
        raise ValueError("OOC analysis supports image inputs only")
    return [{"type": "image_url", "image_url": {"url": _data_url(path.read_bytes(), mime)}}]
