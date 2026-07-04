from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException

from workers.common.contracts import WorkerInferRequest


class WorkerBackend(Protocol):
    name: str
    version: str
    ready: bool
    load_error: str | None

    def load(self) -> None: ...
    def infer(self, request: WorkerInferRequest) -> dict: ...


def _safe_media_path(raw: str) -> Path:
    root = Path(os.getenv("MHUD_REQUEST_ROOT", "/data/requests")).resolve()
    path = Path(raw).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("media_path must be an existing file inside MHUD_REQUEST_ROOT")
    return path


def create_worker_app(backend: WorkerBackend) -> FastAPI:
    app = FastAPI(title=f"MHUD {backend.name} worker", version=backend.version)
    semaphore = asyncio.Semaphore(max(1, int(os.getenv("WORKER_CONCURRENCY", "1"))))

    @app.on_event("startup")
    async def startup() -> None:
        try:
            await asyncio.to_thread(backend.load)
            backend.ready = True
            backend.load_error = None
        except Exception as exc:
            backend.ready = False
            backend.load_error = f"{exc.__class__.__name__}: {exc}"

    @app.get("/health/live")
    async def live() -> dict[str, bool]:
        return {"live": True}

    @app.get("/health/ready")
    async def ready() -> dict:
        return {"ready": backend.ready, "name": backend.name, "version": backend.version, "error": backend.load_error}

    @app.post("/infer")
    async def infer(payload: dict):
        if not backend.ready:
            raise HTTPException(status_code=503, detail=backend.load_error or "model is not ready")
        try:
            raw_request = WorkerInferRequest.from_mapping(payload)
            request = WorkerInferRequest(
                request_id=raw_request.request_id,
                media_path=str(_safe_media_path(raw_request.media_path)),
                modality=raw_request.modality,
            )
            async with semaphore:
                result = await asyncio.to_thread(backend.infer, request)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{exc.__class__.__name__}: {exc}") from exc

    return app
