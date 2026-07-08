from __future__ import annotations

import time
from pathlib import Path

from mhud.agent.dfs import DeepfakeDFSAgent
from mhud.agent.guardrails import apply_hybrid_guardrail
from mhud.core.config import Settings
from mhud.core.schemas import AnalysisResult, LLMInfo, MediaAsset
from mhud.detectors.coordinator import DetectorCoordinator
from mhud.detectors.fusion import fuse_evidence
from mhud.llm.client import OpenAICompatibleLLM
from mhud.llm.media import prepare_media_content
from mhud.media.manager import MediaManager


class ForensicAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        detectors: DetectorCoordinator,
        dfs: DeepfakeDFSAgent,
        media_manager: MediaManager | None = None,
    ) -> None:
        self.settings = settings
        self.detectors = detectors
        self.dfs = dfs
        self.media_manager = media_manager or MediaManager(settings)

    @classmethod
    def from_env(cls) -> "ForensicAgent":
        return cls.from_settings(Settings.from_env())

    @classmethod
    def from_settings(cls, settings: Settings) -> "ForensicAgent":
        llm = OpenAICompatibleLLM(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_api_key,
            settings.llm_timeout,
        )
        return cls(
            settings=settings,
            detectors=DetectorCoordinator.from_settings(settings),
            dfs=DeepfakeDFSAgent(
                llm,
                max_depth=settings.max_depth,
                max_subtasks=settings.max_subtasks,
                reflection=settings.reflection,
            ),
        )

    async def analyze(self, path: str | Path) -> AnalysisResult:
        asset = self.media_manager.ingest_path(path)
        try:
            return await self.analyze_asset(asset)
        finally:
            self.media_manager.cleanup(asset)

    # async def analyze_asset(self, asset: MediaAsset) -> AnalysisResult:
    #     total_start = time.perf_counter()
    #     detector_start = time.perf_counter()
    #     evidence = await self.detectors.detect(asset)
    #     detector_ms = (time.perf_counter() - detector_start) * 1000.0
    async def analyze_asset(
        self, 
        asset: MediaAsset,
        use_omniaid: bool = True,
        use_dfd: bool = True,
        use_videofact: bool = True
    ) -> AnalysisResult:
        total_start = time.perf_counter()
        detector_start = time.perf_counter()
        
        evidence = await self.detectors.detect(
            asset,
            use_omniaid=use_omniaid,
            use_dfd=use_dfd,
            use_videofact=use_videofact
        )
        detector_ms = (time.perf_counter() - detector_start) * 1000.0

        fusion = fuse_evidence(asset.modality, evidence, self.settings.thresholds)
        warnings = [f"{row.name}: {row.error}" for row in evidence if row.status == "error"]
        successful = [row for row in evidence if row.status == "ok"]
        if asset.modality == "video" and len(successful) == 1:
            warnings.append("Video analysis continued with only one successful detector")

        media_content = prepare_media_content(
            asset,
            evidence,
            target_frames=self.settings.video_target_frames,
            native_video=self.settings.llm_native_video,
        )
        llm_start = time.perf_counter()
        draft = await self.dfs.analyze(asset, media_content, evidence, fusion)
        llm_ms = (time.perf_counter() - llm_start) * 1000.0
        verdict, guarded_fusion, guardrail_warnings = apply_hybrid_guardrail(draft, fusion, asset.modality)
        warnings.extend(guardrail_warnings)
        blocked_disagreement = verdict != draft.proposed_verdict
        explanation = draft.explanation
        artifacts = draft.artifacts
        if blocked_disagreement:
            explanation = (
                f"Detector fusion remains {verdict}; the DFS disagreement did not satisfy the override guardrail. "
                f"DFS review: {draft.explanation}"
            )
            artifacts = []

        return AnalysisResult(
            request_id=asset.request_id,
            modality=asset.modality,
            verdict=verdict,
            evidence_strength=fusion.evidence_strength,
            explanation=explanation,
            artifacts=artifacts,
            fusion=guarded_fusion,
            detectors=evidence,
            llm=LLMInfo(model=self.dfs.llm.model, stages=len(self.dfs.stage_summaries)),
            timings={
                "detectors_ms": round(detector_ms, 3),
                "llm_ms": round(llm_ms, 3),
                "total_ms": round((time.perf_counter() - total_start) * 1000.0, 3),
            },
            warnings=warnings,
        )
