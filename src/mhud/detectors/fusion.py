from __future__ import annotations

from mhud.core.config import FusionThresholds
from mhud.core.errors import DetectorUnavailableError
from mhud.core.schemas import DetectorEvidence, FusionResult


def _successful(evidence: list[DetectorEvidence], name: str) -> DetectorEvidence | None:
    for item in evidence:
        if item.name == name and item.status == "ok" and item.fake_score is not None:
            return item
    return None


def _image_strength(score: float, threshold: float) -> tuple[str, float]:
    denominator = (1.0 - threshold) if score >= threshold else threshold
    margin = min(1.0, abs(score - threshold) / max(denominator, 1e-9))
    if margin >= 0.5:
        return "high", margin
    if margin >= 0.2:
        return "medium", margin
    return "low", margin


def fuse_image(evidence: list[DetectorEvidence], thresholds: FusionThresholds) -> FusionResult:
    detector = _successful(evidence, "omniaid")
    if detector is None:
        raise DetectorUnavailableError("OmniAID did not return usable image evidence")
    score = float(detector.fake_score)
    label = "fake" if score >= thresholds.omniaid else "real"
    strength, margin = _image_strength(score, thresholds.omniaid)
    return FusionResult(
        label=label,
        method="omniaid_dino_v1",
        evidence_strength=strength,
        decision_margin=margin,
        details={"fake_score": score, "threshold": thresholds.omniaid},
    )


def fuse_video(evidence: list[DetectorEvidence], thresholds: FusionThresholds) -> FusionResult:
    dfd = _successful(evidence, "dfd-fcg")
    vf = _successful(evidence, "videofact")
    if dfd is None and vf is None:
        raise DetectorUnavailableError("No video detector returned usable evidence")

    dfd_score = float(dfd.fake_score) if dfd else None
    vf_score = float(vf.fake_score) if vf else None
    used_threshold: float
    reason: str

    if dfd_score is not None:
        if dfd_score <= thresholds.dfd_real:
            label, used_threshold, reason = "real", thresholds.dfd_real, "dfd_score_low_real"
        elif dfd_score >= thresholds.dfd_fake:
            label, used_threshold, reason = "fake", thresholds.dfd_fake, "dfd_score_high_fake"
        elif vf_score is not None and vf_score >= thresholds.videofact_mid:
            label, used_threshold, reason = "fake", thresholds.videofact_mid, "dfd_mid_videofact_high_fake"
        else:
            label, used_threshold, reason = "real", thresholds.videofact_mid, "dfd_mid_videofact_low_real"
    elif vf_score is not None and vf_score >= thresholds.videofact_missing:
        label, used_threshold, reason = "fake", thresholds.videofact_missing, "dfd_missing_videofact_high_fake"
    else:
        label, used_threshold, reason = "real", thresholds.videofact_missing, "dfd_missing_videofact_low_real"

    if dfd is None or vf is None:
        strength = "low"
    else:
        boundary_values = []
        if dfd_score is not None:
            boundary_values.extend([abs(dfd_score - thresholds.dfd_real), abs(dfd_score - thresholds.dfd_fake)])
        if vf_score is not None:
            boundary_values.append(abs(vf_score - used_threshold))
        near_boundary = min(boundary_values) <= thresholds.boundary_window
        dfd_outside = dfd_score <= thresholds.dfd_real or dfd_score >= thresholds.dfd_fake
        vf_vote = "fake" if vf_score >= thresholds.videofact_mid else "real"
        if near_boundary:
            strength = "low"
        elif dfd_outside and vf_vote == label:
            strength = "high"
        else:
            strength = "medium"

    if dfd is not None and vf is None:
        method = "dfd_only_calibrated_v1"
    elif dfd is None and vf is not None:
        method = "videofact_only_strict_v1"
    else:
        method = "dfd_videofact_calibrated_v1"

    return FusionResult(
        label=label,
        method=method,
        evidence_strength=strength,
        details={
            "decision_reason": reason,
            "dfd_score": dfd_score,
            "videofact_score": vf_score,
            "used_threshold": used_threshold,
        },
    )


def fuse_evidence(modality: str, evidence: list[DetectorEvidence], thresholds: FusionThresholds) -> FusionResult:
    if modality == "image":
        return fuse_image(evidence, thresholds)
    if modality == "video":
        return fuse_video(evidence, thresholds)
    raise ValueError(f"Unsupported modality: {modality}")
