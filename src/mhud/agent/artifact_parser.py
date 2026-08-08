from __future__ import annotations

import json
import re
from typing import Any, Iterable

from pydantic import ValidationError

from mhud.agent import prompts
from mhud.artifacts import unique_labels
from mhud.core.errors import LLMResponseError
from mhud.core.schemas import ArtifactParseResult


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("No JSON object in artifact parser response")
        payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Artifact parser response must be a JSON object")
    return payload


def _normalise(payload: dict[str, Any], allowed_labels: Iterable[str], raw_response: str) -> ArtifactParseResult:
    allowed = list(allowed_labels)
    parsed = ArtifactParseResult.model_validate(payload)
    requested = list(parsed.artifact_labels)
    evidence_labels = [item.label for item in parsed.artifact_evidence]
    valid, invalid = unique_labels(requested + evidence_labels, allowed)
    _, out_of_taxonomy = unique_labels(list(parsed.out_of_taxonomy) + invalid, allowed=[])
    valid_set = set(valid)
    evidence = [item for item in parsed.artifact_evidence if item.label in valid_set]
    return parsed.model_copy(update={
        "artifact_labels": valid,
        "artifact_evidence": evidence,
        "out_of_taxonomy": out_of_taxonomy,
        "raw_response": raw_response,
    })


async def parse_artifacts_with_llm(
    llm: Any,
    *,
    raw_analysis: dict[str, Any],
    allowed_labels: list[str],
    final_verdict: str | None = None,
) -> ArtifactParseResult:
    """Map DFS findings to the taxonomy, only when the final verdict is fake.

    ``final_verdict`` is optional for backwards compatibility with public-val
    callers. OOD callers pass the post-guardrail verdict so a raw DFS draft
    cannot leak artifact labels into a final-real result.
    """

    if final_verdict == "real":
        return ArtifactParseResult()

    content = [{"type": "text", "text": prompts.ARTIFACT_PARSE_USER.format(
        allowed_labels=json.dumps(allowed_labels, ensure_ascii=False),
        analysis=json.dumps(raw_analysis, ensure_ascii=False),
    )}]
    raw = await llm.complete(system=prompts.ARTIFACT_PARSE_SYSTEM, content=content, max_tokens=512)
    try:
        return _normalise(_parse_json_object(raw), allowed_labels, raw)
    except (ValueError, ValidationError) as exc:
        repaired = await llm.complete(
            system=prompts.ARTIFACT_PARSE_REPAIR_SYSTEM,
            content=[{"type": "text", "text": prompts.ARTIFACT_PARSE_REPAIR_USER.format(
                allowed_labels=json.dumps(allowed_labels, ensure_ascii=False), raw=raw,
            )}],
            max_tokens=512,
        )
        try:
            return _normalise(_parse_json_object(repaired), allowed_labels, repaired)
        except (ValueError, ValidationError) as repair_exc:
            raise LLMResponseError("vLLM returned an invalid canonical artifact response") from repair_exc
