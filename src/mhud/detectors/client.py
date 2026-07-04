from __future__ import annotations

import time

import httpx

from mhud.core.schemas import DetectorEvidence, MediaAsset, ModelStatus, WorkerInferRequest


class DetectorWorkerClient:
    def __init__(
        self,
        *,
        name: str,
        version: str,
        modality: str,
        url: str,
        license_name: str,
        timeout: float,
    ) -> None:
        self.name = name
        self.version = version
        self.modality = modality
        self.url = url.rstrip("/")
        self.license_name = license_name
        self.timeout = timeout

    async def infer(self, media: MediaAsset) -> DetectorEvidence:
        started = time.perf_counter()
        request = WorkerInferRequest(
            request_id=media.request_id,
            media_path=media.path,
            modality=media.modality,
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.url}/infer", json=request.model_dump())
                response.raise_for_status()
                result = DetectorEvidence.model_validate(response.json())
                result.latency_ms = result.latency_ms or (time.perf_counter() - started) * 1000.0
                return result
        except Exception as exc:
            return DetectorEvidence(
                name=self.name,
                version=self.version,
                modality=media.modality,
                status="error",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error=f"{exc.__class__.__name__}: {exc}",
            )

    async def status(self) -> ModelStatus:
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout, 5.0)) as client:
                response = await client.get(f"{self.url}/health/ready")
                body = response.json()
                ready = response.is_success and bool(body.get("ready"))
                error = body.get("error")
        except Exception as exc:
            ready = False
            error = f"{exc.__class__.__name__}: {exc}"
        return ModelStatus(
            name=self.name,
            version=self.version,
            modality=self.modality,
            ready=ready,
            license=self.license_name,
            url=self.url,
            error=error,
        )
