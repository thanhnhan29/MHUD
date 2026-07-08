from __future__ import annotations

from pathlib import Path

import httpx

from mhud.core.schemas import AnalysisResult
from mhud.ooc.schemas import OOCResult


class MHUDClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 1200.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def analyze(self, path: str | Path) -> AnalysisResult:
        media_path = Path(path).expanduser().resolve()
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with media_path.open("rb") as handle:
            response = httpx.post(
                f"{self.base_url}/v1/analyze",
                headers=headers,
                files={"file": (media_path.name, handle, "application/octet-stream")},
                timeout=self.timeout,
            )
        response.raise_for_status()
        return AnalysisResult.model_validate(response.json())

    def analyze_ooc(self, *, text: str, image_path: str | Path, reference_text: str | None = None) -> OOCResult:
        media_path = Path(image_path).expanduser().resolve()
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = {"text": text}
        if reference_text is not None:
            data["reference_text"] = reference_text
        with media_path.open("rb") as handle:
            response = httpx.post(
                f"{self.base_url}/v1/ooc/analyze",
                headers=headers,
                data=data,
                files={"file": (media_path.name, handle, "application/octet-stream")},
                timeout=self.timeout,
            )
        response.raise_for_status()
        return OOCResult.model_validate(response.json())

    def models(self) -> list[dict]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = httpx.get(f"{self.base_url}/v1/models", headers=headers, timeout=10.0)
        response.raise_for_status()
        return list(response.json())
