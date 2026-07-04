from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from mhud.agent import prompts
from mhud.core.errors import LLMResponseError
from mhud.core.schemas import AgentDraft, DetectorEvidence, FusionResult, MediaAsset


class LLMProtocol(Protocol):
    model: str

    async def complete(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str: ...


@dataclass(slots=True)
class SubTask:
    role: str
    objective: str
    focus: str
    task_type: str


@dataclass(slots=True)
class ReasoningContext:
    media: MediaAsset
    media_content: list[dict[str, Any]]
    detector_evidence: list[DetectorEvidence]
    fusion_result: FusionResult
    evidence_strength: str
    warnings: list[str]


class DeepfakeDFSAgent:
    """Detector-aware DFS reasoning while preserving the original stage topology."""

    def __init__(self, llm: LLMProtocol, *, max_depth: int = 3, max_subtasks: int = 3, reflection: bool = True) -> None:
        self.llm = llm
        self.max_depth = max_depth
        self.max_subtasks = max_subtasks
        self.reflection = reflection
        self.stage_summaries: list[str] = []

    async def analyze(
        self,
        media: MediaAsset,
        media_content: list[dict[str, Any]],
        detector_evidence: list[DetectorEvidence],
        fusion: FusionResult,
    ) -> AgentDraft:
        self.stage_summaries = []
        ctx = ReasoningContext(
            media=media,
            media_content=media_content,
            detector_evidence=detector_evidence,
            fusion_result=fusion,
            evidence_strength=fusion.evidence_strength,
            warnings=[row.error for row in detector_evidence if row.error],
        )
        evidence_json = json.dumps([row.model_dump(mode="json") for row in ctx.detector_evidence], ensure_ascii=False)
        fusion_json = ctx.fusion_result.model_dump_json()

        thinking = await self.llm.complete(
            system=prompts.THINK_SYSTEM.format(max_subtasks=self.max_subtasks),
            content=[{"type": "text", "text": prompts.THINK_USER.format(
                modality=ctx.media.modality,
                fusion=fusion_json,
                evidence=evidence_json,
            )}],
            max_tokens=512,
        )
        self.stage_summaries.append("think")
        tasks = self._parse_tasks(thinking, ctx.media.modality)
        findings: list[str] = []
        for task in tasks[: self.max_subtasks]:
            task_content = list(ctx.media_content)
            task_content.append({"type": "text", "text": prompts.SUBTASK_USER.format(
                objective=task.objective,
                focus=task.focus,
                detector_context=fusion_json,
                previous="\n".join(findings) or "none",
            )})
            finding = await self.llm.complete(
                system=prompts.SUBTASK_SYSTEM.format(role=task.role),
                content=task_content,
                max_tokens=384,
            )
            findings.append(finding.strip())
            self.stage_summaries.append(f"subtask:{task.task_type}")

        reflection = "Reflection disabled."
        if self.reflection:
            reflection = await self.llm.complete(
                system=prompts.REFLECTION_SYSTEM,
                content=[{"type": "text", "text": prompts.REFLECTION_USER.format(
                    fusion=fusion_json,
                    findings="\n".join(findings),
                )}],
                max_tokens=256,
            )
            self.stage_summaries.append("reflection")
        reflection_support = self._reflection_support(reflection)

        synthesis_content = list(ctx.media_content)
        synthesis_content.append({"type": "text", "text": prompts.SYNTHESIS_USER.format(
            fusion=fusion_json,
            evidence=evidence_json,
            findings="\n".join(findings),
            reflection=reflection,
        )})
        raw = await self.llm.complete(
            system=prompts.SYNTHESIS_SYSTEM,
            content=synthesis_content,
            max_tokens=768,
        )
        self.stage_summaries.append("synthesis")
        try:
            draft = self._parse_draft(raw)
        except (ValueError, ValidationError):
            repaired = await self.llm.complete(
                system=prompts.REPAIR_SYSTEM,
                content=[{"type": "text", "text": prompts.REPAIR_USER.format(raw=raw)}],
                max_tokens=768,
            )
            self.stage_summaries.append("repair")
            try:
                draft = self._parse_draft(repaired)
            except (ValueError, ValidationError) as exc:
                raise LLMResponseError("vLLM returned an invalid structured forensic response") from exc
        draft.reflection_supports_override = reflection_support
        return draft

    def _parse_tasks(self, text: str, modality: str) -> list[SubTask]:
        tasks: list[SubTask] = []
        for match in re.finditer(r"<task>(.*?)</task>", text or "", re.DOTALL | re.IGNORECASE):
            body = match.group(1)
            tasks.append(SubTask(
                role=self._field(body, "role", "forensic analyst"),
                objective=self._field(body, "objective", "Inspect for manipulation artifacts"),
                focus=self._field(body, "focus", "visible forensic evidence"),
                task_type=self._field(body, "type", "visual").lower(),
            ))
        if tasks:
            return tasks
        defaults = [
            SubTask("forensic analyst", "Inspect spatial artifacts and authenticity cues", "texture, blending, anatomy, lighting, text, and background", "visual")
        ]
        if modality == "video":
            defaults.append(SubTask("temporal analyst", "Inspect frame-to-frame consistency", "flicker, warping, jitter, motion, and object stability", "temporal"))
        defaults.append(SubTask("evidence reviewer", "Compare visual evidence with detector fusion", "agreement, contradiction, and uncertainty", "reasoning"))
        return defaults

    @staticmethod
    def _field(text: str, name: str, default: str) -> str:
        match = re.search(rf"{name}\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        return match.group(1).strip() if match else default

    @staticmethod
    def _parse_draft(text: str) -> AgentDraft:
        cleaned = (text or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("No JSON object in LLM response")
            payload = json.loads(cleaned[start : end + 1])
        return AgentDraft.model_validate(payload)

    @staticmethod
    def _reflection_support(text: str) -> bool:
        cleaned = (text or "").strip()
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            return False
        try:
            return bool(json.loads(cleaned[start : end + 1]).get("override_supported", False))
        except (json.JSONDecodeError, AttributeError):
            return False
