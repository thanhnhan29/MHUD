from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from mhud.core.config import Settings
from mhud.core.errors import LLMResponseError, MediaValidationError
from mhud.llm.client import OpenAICompatibleLLM
from mhud.ooc import prompts
from mhud.ooc.media import prepare_ooc_image_content
from mhud.ooc.schemas import OOCLLMInfo, OOCFinding, OOCResult, OOCTaxonomy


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
class OOCSubTask:
    role: str
    objective: str
    focus: str
    task_type: str


ALLOWED_TAXONOMY: tuple[OOCTaxonomy, ...] = (
    "Entity Mismatch",
    "Location Mismatch",
    "Temporal Mismatch",
    "Event/Action Mismatch",
    "Sensational/Misleading Framing",
    "Factual Fabrication",
)


class OOCDFSAgent:
    """DFS-style OOC reasoning for text + image consistency."""

    def __init__(self, llm: LLMProtocol, *, max_subtasks: int = 2, reflection: bool = True) -> None:
        self.llm = llm
        self.max_subtasks = max_subtasks
        self.reflection = reflection
        self.stage_summaries: list[str] = []

    @classmethod
    def from_env(cls, *, max_subtasks: int | None = None, reflection: bool | None = None) -> "OOCDFSAgent":
        settings = Settings.from_env()
        base_url = os.getenv("MHUD_NATIVE_LLM_BASE_URL") or settings.llm_base_url
        llm = OpenAICompatibleLLM(
            base_url,
            settings.llm_model,
            settings.llm_api_key,
            settings.llm_timeout,
        )
        return cls(
            llm,
            max_subtasks=max_subtasks if max_subtasks is not None else int(os.getenv("MHUD_OOC_MAX_SUBTASKS", "2")),
            reflection=reflection if reflection is not None else _bool_env("MHUD_OOC_REFLECTION", True),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "OOCDFSAgent":
        llm = OpenAICompatibleLLM(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_api_key,
            settings.llm_timeout,
        )
        return cls(llm, max_subtasks=int(os.getenv("MHUD_OOC_MAX_SUBTASKS", "2")), reflection=_bool_env("MHUD_OOC_REFLECTION", True))

    async def run(
        self,
        *,
        text: str,
        image_path: str | Path,
        reference_text: str | None = None,
        request_id: str | None = None,
    ) -> OOCResult:
        started = time.perf_counter()
        caption = _clean_caption(text, "text")
        reference = _clean_reference(reference_text)
        image = Path(image_path).expanduser().resolve()
        if not image.is_file():
            raise MediaValidationError(f"Image file not found: {image}")
        request_id = request_id or str(uuid.uuid4())
        self.stage_summaries = []
        media_content = prepare_ooc_image_content(image)
        reference_for_prompt = reference or "None provided"

        thinking = await self.llm.complete(
            system=prompts.THINK_SYSTEM.format(
                max_subtasks=self.max_subtasks,
                taxonomy=prompts.OOC_INCONSISTENCY_TAXONOMY,
            ),
            content=[{"type": "text", "text": prompts.THINK_USER.format(
                text=caption,
                reference_text=reference_for_prompt,
            )}],
            max_tokens=384,
        )
        self.stage_summaries.append("think")
        tasks = self._parse_tasks(thinking, has_reference=bool(reference))

        findings: list[str] = []
        for task in tasks[: self.max_subtasks]:
            task_content = list(media_content)
            task_content.append({"type": "text", "text": prompts.SUBTASK_USER.format(
                text=caption,
                reference_text=reference_for_prompt,
                objective=task.objective,
                focus=task.focus,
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
                    text=caption,
                    reference_text=reference_for_prompt,
                    findings="\n".join(findings),
                )}],
                max_tokens=256,
            )
            self.stage_summaries.append("reflection")

        synthesis_content = list(media_content)
        synthesis_content.append({"type": "text", "text": prompts.SYNTHESIS_USER.format(
            text=caption,
            reference_text=reference_for_prompt,
            findings="\n".join(findings),
            reflection=reflection,
            taxonomy=prompts.OOC_INCONSISTENCY_TAXONOMY,
            output_rules=prompts.OOC_OUTPUT_RULES,
        )})
        raw = await self.llm.complete(
            system=prompts.SYNTHESIS_SYSTEM,
            content=synthesis_content,
            max_tokens=768,
        )
        self.stage_summaries.append("synthesis")
        try:
            parsed = self._parse_response(raw)
        except (ValueError, ValidationError):
            repaired = await self.llm.complete(
                system=prompts.REPAIR_SYSTEM,
                content=[{"type": "text", "text": prompts.REPAIR_USER.format(
                    raw=raw,
                    output_rules=prompts.OOC_OUTPUT_RULES,
                )}],
                max_tokens=768,
            )
            self.stage_summaries.append("repair")
            try:
                parsed = self._parse_response(repaired)
            except (ValueError, ValidationError) as exc:
                raise LLMResponseError("vLLM returned an invalid structured OOC response") from exc

        result = int(parsed["result"])
        label = "OOC" if result == 1 else "Not OOC"
        return OOCResult(
            request_id=request_id,
            label=label,
            result=result,  # type: ignore[arg-type]
            explanation=parsed["reason"],
            taxonomy=parsed["taxonomy"],
            findings=parsed["findings"],
            llm=OOCLLMInfo(model=self.llm.model, stages=len(self.stage_summaries)),
            timings={"total_ms": round((time.perf_counter() - started) * 1000.0, 3)},
            warnings=[],
        )

    def _parse_tasks(self, text: str, *, has_reference: bool) -> list[OOCSubTask]:
        tasks: list[OOCSubTask] = []
        for match in re.finditer(r"<task>(.*?)</task>", text or "", re.DOTALL | re.IGNORECASE):
            body = match.group(1)
            tasks.append(OOCSubTask(
                role=self._field(body, "role", "visual-text consistency analyst"),
                objective=self._field(body, "objective", "Check whether Caption 1 is supported by the image"),
                focus=self._field(body, "focus", "visible content and concrete caption claims"),
                task_type=self._field(body, "type", "visual").lower(),
            ))
        if tasks:
            return tasks
        defaults = [
            OOCSubTask("visual-text consistency analyst", "Compare Caption 1 with observable image content", "entities, scene, actions, and visible context", "visual"),
        ]
        if has_reference:
            defaults.append(OOCSubTask("reference consistency analyst", "Compare Caption 1 with Caption 2 and the image", "caption contradiction and misleading framing", "reference"))
        defaults.append(OOCSubTask("OOC reviewer", "Review whether any mismatch is material enough for OOC", "uncertainty versus contradiction", "reasoning"))
        return defaults

    @staticmethod
    def _field(text: str, name: str, default: str) -> str:
        match = re.search(rf"{name}\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        return match.group(1).strip() if match else default

    @staticmethod
    def _parse_response(text: str) -> dict[str, Any]:
        cleaned = (text or "").strip()
        result_match = re.search(r"RESULT\s*:\s*([01])\b", cleaned, re.IGNORECASE)
        if not result_match:
            raise ValueError("Missing RESULT field")
        reason_match = re.search(
            r"REASON\s*:\s*(.*?)(?=\n\s*RESULT\s*:|\Z)",
            cleaned,
            re.IGNORECASE | re.DOTALL,
        )
        reason = reason_match.group(1).strip() if reason_match else ""
        if not reason:
            raise ValueError("Missing REASON field")
        taxonomy = _parse_taxonomy(cleaned)
        findings = _parse_findings(cleaned)
        if not taxonomy and findings:
            taxonomy = list(dict.fromkeys(item.category for item in findings))
        return {"reason": reason, "result": int(result_match.group(1)), "taxonomy": taxonomy, "findings": findings}


def _parse_taxonomy(text: str) -> list[OOCTaxonomy]:
    match = re.search(r"TAXONOMY\s*:\s*(.*?)(?=\n\s*FINDINGS_JSON\s*:|\Z)", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    raw = match.group(1).strip()
    if not raw or raw.lower() in {"none", "n/a", "null", "[]"}:
        return []
    selected: list[OOCTaxonomy] = []
    for allowed in ALLOWED_TAXONOMY:
        if re.search(rf"\b{re.escape(allowed)}\b", raw, re.IGNORECASE):
            selected.append(allowed)
    return selected


def _parse_findings(text: str) -> list[OOCFinding]:
    match = re.search(r"FINDINGS_JSON\s*:\s*(\[.*\])\s*$", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    findings: list[OOCFinding] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            findings.append(OOCFinding.model_validate(item))
        except ValidationError:
            continue
    return findings


def _clean_caption(text: str, field_name: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise MediaValidationError(f"{field_name} is required")
    return cleaned


def _clean_reference(text: str | None) -> str | None:
    cleaned = (text or "").strip()
    return cleaned or None


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
