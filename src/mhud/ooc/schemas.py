from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


OOCLabel = Literal["OOC", "Not OOC"]
OOCTaxonomy = Literal[
    "Entity Mismatch",
    "Location Mismatch",
    "Temporal Mismatch",
    "Event/Action Mismatch",
    "Sensational/Misleading Framing",
    "Factual Fabrication",
]


class OOCFinding(BaseModel):
    category: OOCTaxonomy
    evidence: str
    location: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"


class OOCLLMInfo(BaseModel):
    model: str
    strategy: Literal["dfs"] = "dfs"
    stages: int = 0


class OOCResult(BaseModel):
    request_id: str
    label: OOCLabel
    result: Literal[0, 1]
    explanation: str
    taxonomy: list[OOCTaxonomy] = Field(default_factory=list)
    findings: list[OOCFinding] = Field(default_factory=list)
    llm: OOCLLMInfo
    timings: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
