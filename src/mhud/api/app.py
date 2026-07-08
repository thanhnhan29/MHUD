from __future__ import annotations
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

import asyncio
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from mhud.core.config import Settings
from mhud.core.errors import DetectorUnavailableError, LLMResponseError, MediaValidationError
from mhud.service import ForensicAgent


def create_app(settings: Settings | None = None, agent: ForensicAgent | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    agent = agent or ForensicAgent.from_settings(settings)
    app = FastAPI(title="MHUD Deepfake Analysis API", version="0.1.0")
    app.state.settings = settings
    app.state.agent = agent

    async def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        expected = settings.api_key
        if not expected:
            return
        supplied = ""
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied or not secrets.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    @app.exception_handler(MediaValidationError)
    async def media_error(_request, exc: MediaValidationError):
        return JSONResponse(status_code=422, content={"error": "invalid_media", "detail": str(exc)})

    @app.exception_handler(DetectorUnavailableError)
    async def detector_error(_request, exc: DetectorUnavailableError):
        return JSONResponse(status_code=502, content={"error": "detector_unavailable", "detail": str(exc)})

    @app.exception_handler(LLMResponseError)
    async def llm_error(_request, exc: LLMResponseError):
        return JSONResponse(status_code=502, content={"error": "invalid_llm_response", "detail": str(exc)})

    @app.get("/health/live")
    async def live() -> dict[str, bool]:
        return {"live": True}

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    async def models():
        return [status.model_dump(mode="json") for status in await agent.detectors.statuses()]

    @app.get("/health/ready")
    async def ready():
        statuses = await agent.detectors.statuses()
        llm_ready_method = getattr(agent.dfs.llm, "ready", None)
        llm_ready = await llm_ready_method() if llm_ready_method else True
        workers_ready = bool(statuses) and all(status.ready for status in statuses)
        return JSONResponse(
            status_code=200 if llm_ready and workers_ready else 503,
            content={
                "ready": llm_ready and workers_ready,
                "llm_ready": llm_ready,
                "workers": [status.model_dump(mode="json") for status in statuses],
            },
        )

    @app.post("/v1/analyze", dependencies=[Depends(authorize)])
    # async def analyze(file: Annotated[UploadFile, File()]):
    #     asset = agent.media_manager.ingest_fileobj(file.file, file.filename or "upload")
    #     try:
    #         result = await asyncio.wait_for(agent.analyze_asset(asset), timeout=settings.request_timeout)
    #         return result.model_dump(mode="json")
    #     except asyncio.TimeoutError as exc:
    #         raise HTTPException(status_code=504, detail="Analysis request timed out") from exc
    #     finally:
    #         agent.media_manager.cleanup(asset)
    async def analyze(
        file: Annotated[UploadFile, File()],
        use_omniaid: Annotated[bool, Form()] = True,
        use_dfd: Annotated[bool, Form()] = True,
        use_videofact: Annotated[bool, Form()] = True,
    ):
        asset = agent.media_manager.ingest_fileobj(file.file, file.filename or "upload")
        try:
            # Truyền các công tắc này xuống cho Agent xử lý
            result = await asyncio.wait_for(
                agent.analyze_asset(
                    asset, 
                    use_omniaid=use_omniaid, 
                    use_dfd=use_dfd, 
                    use_videofact=use_videofact
                ), 
                timeout=settings.request_timeout
            )
            return result.model_dump(mode="json")
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Analysis request timed out") from exc
        finally:
            agent.media_manager.cleanup(asset)

    return app


app = create_app()
