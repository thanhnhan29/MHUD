from __future__ import annotations

from mhud.core.schemas import AgentDraft, FusionResult


def apply_hybrid_guardrail(
    draft: AgentDraft,
    fusion: FusionResult,
    modality: str,
) -> tuple[str, FusionResult, list[str]]:
    warnings: list[str] = []
    if draft.proposed_verdict == fusion.label:
        return fusion.label, fusion.model_copy(deep=True), warnings

    if fusion.evidence_strength != "low":
        warnings.append("Agent disagreement was blocked because detector evidence was not low-strength")
        return fusion.label, fusion.model_copy(deep=True), warnings

    grounded = any(
        bool(item.location) if modality == "image" else bool(item.timestamps or item.location)
        for item in draft.artifacts
    )
    allowed = (
        draft.override_detector
        and bool((draft.override_reason or "").strip())
        and draft.reflection_supports_override
        and grounded
    )
    if not allowed:
        warnings.append("Agent disagreement did not satisfy the low-confidence override guardrail")
        return fusion.label, fusion.model_copy(deep=True), warnings

    updated = fusion.model_copy(deep=True)
    updated.label = draft.proposed_verdict
    updated.overridden_by_agent = True
    updated.override_reason = draft.override_reason
    warnings.append("Low-strength detector fusion was overridden by grounded DFS evidence")
    return draft.proposed_verdict, updated, warnings
