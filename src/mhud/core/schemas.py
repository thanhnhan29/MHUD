from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["image", "video"]
Verdict = Literal["real", "fake"]
EvidenceStrength = Literal["low", "medium", "high"]


class FrameScore(BaseModel):
    frame_index: int
    timestamp: float | None = None
    fake_score: float


class DetectorEvidence(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    version: str = "unknown"
    modality: Modality
    status: Literal["ok", "error"] = "ok"
    label: Verdict | None = None
    fake_score: float | None = None
    real_score: float | None = None
    threshold: float | None = None
    latency_ms: float = 0.0
    frame_scores: list[FrameScore] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class FusionResult(BaseModel):
    label: Verdict
    method: str
    evidence_strength: EvidenceStrength
    decision_margin: float | None = None
    overridden_by_agent: bool = False
    override_reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ArtifactFinding(BaseModel):
    name: str
    evidence: str
    location: str | None = None
    timestamps: list[float] = Field(default_factory=list)


class CanonicalArtifactEvidence(BaseModel):
    label: str
    evidence: str
    location: str | None = None
    timestamps: list[float] = Field(default_factory=list)


class ArtifactParseResult(BaseModel):
    artifact_labels: list[str] = Field(default_factory=list)
    artifact_evidence: list[CanonicalArtifactEvidence] = Field(default_factory=list)
    out_of_taxonomy: list[str] = Field(default_factory=list)
    raw_response: str | None = None


class AgentDraft(BaseModel):
    proposed_verdict: Verdict
    explanation: str
    artifacts: list[ArtifactFinding] = Field(default_factory=list)
    detector_alignment: Literal["agree", "disagree", "uncertain"] = "uncertain"
    override_detector: bool = False
    override_reason: str | None = None
    reflection_supports_override: bool = False


class LLMInfo(BaseModel):
    model: str
    strategy: Literal["dfs"] = "dfs"
    stages: int = 0


class AnalysisResult(BaseModel):
    request_id: str
    modality: Modality
    verdict: Verdict
    evidence_strength: EvidenceStrength
    explanation: str
    artifacts: list[ArtifactFinding] = Field(default_factory=list)
    fusion: FusionResult
    detectors: list[DetectorEvidence]
    llm: LLMInfo
    timings: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class MediaAsset(BaseModel):
    request_id: str
    path: str
    filename: str
    modality: Modality
    mime_type: str
    size_bytes: int
    duration_seconds: float | None = None


class WorkerInferRequest(BaseModel):
    request_id: str
    media_path: str
    modality: Modality


class ModelStatus(BaseModel):
    name: str
    version: str
    modality: Modality
    ready: bool
    license: str
    url: str | None = None
    error: str | None = None
