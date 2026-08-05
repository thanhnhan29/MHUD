from __future__ import annotations

from typing import Iterable


# Frozen public TRIDENT video taxonomy. These are the artifact classes that can
# be used as labels for each track; they are not per-sample ground-truth data.
TRACK_ARTIFACT_LABELS: dict[str, tuple[str, ...]] = {
    "track_08": (
        "Blurriness", "Blockiness", "Noise", "Banding", "Color Inconsistency",
        "Blending Artifacts", "Unnatural Texture", "Temporal Artifacts", "Flicker",
        "Shadow Inconsistency", "Spatial & Contact Incoherence", "Anatomical Inconsistency",
        "Unnatural Expressions", "Object Integrity Flaws", "Unrecognizable Text",
        "Unnatural Body or Head Movement",
    ),
    "track_09": (
        "Blurriness", "Blending Artifacts", "Temporal Artifacts",
        "Spatial & Contact Incoherence", "Anatomical Inconsistency", "Unnatural Expressions",
        "Object Integrity Flaws", "Unnatural Gaze or Blinking", "Unnatural Body or Head Movement",
    ),
    "track_10": (
        "Blurriness", "Blockiness", "Noise", "Banding", "Color Inconsistency",
        "Blending Artifacts", "Lighting Inconsistency", "Unnatural Texture", "Temporal Artifacts",
        "Flicker", "Anatomical Inconsistency", "Unnatural Expressions", "Object Integrity Flaws",
        "Unnatural Gaze or Blinking", "Unnatural Body or Head Movement",
    ),
    "track_11": (
        "Blurriness", "Noise", "Lighting Inconsistency", "Unnatural Texture",
        "Temporal Artifacts", "Flicker", "Shadow Inconsistency", "Anatomical Inconsistency",
        "Unnatural Expressions", "Object Integrity Flaws", "Unrecognizable Text",
        "Unnatural Gaze or Blinking",
    ),
    "track_12": (
        "Blurriness", "Noise", "Banding", "Color Inconsistency", "Unnatural Texture",
        "Temporal Artifacts", "Reflection Inconsistency", "Shadow Inconsistency",
        "Spatial & Contact Incoherence", "Anatomical Inconsistency", "Unnatural Expressions",
        "Object Integrity Flaws", "Unrecognizable Text", "Unnatural Gaze or Blinking",
        "Unnatural Body or Head Movement",
    ),
    "track_13": (
        "Blurriness", "Noise", "Banding", "Color Inconsistency", "Lighting Inconsistency",
        "Unnatural Texture", "Temporal Artifacts", "Reflection Inconsistency", "Shadow Inconsistency",
        "Spatial & Contact Incoherence", "Anatomical Inconsistency", "Unnatural Expressions",
        "Object Integrity Flaws", "Unrecognizable Text", "Unnatural Gaze or Blinking",
        "Unnatural Body or Head Movement",
    ),
    "track_14": (
        "Blurriness", "Blending Artifacts", "Lighting Inconsistency", "Unnatural Texture",
        "Temporal Artifacts", "Flicker", "Reflection Inconsistency", "Shadow Inconsistency",
        "Spatial & Contact Incoherence", "Anatomical Inconsistency", "Unnatural Expressions",
        "Object Integrity Flaws", "Unrecognizable Text", "Unnatural Gaze or Blinking",
        "Unnatural Body or Head Movement",
    ),
    "track_15": (
        "Blurriness", "Blockiness", "Noise", "Banding", "Blending Artifacts",
        "Unnatural Texture", "Temporal Artifacts", "Anatomical Inconsistency",
        "Object Integrity Flaws", "Unnatural Gaze or Blinking", "Unnatural Body or Head Movement",
    ),
    "track_16": (
        "Blurriness", "Blockiness", "Noise", "Blending Artifacts", "Unnatural Texture",
        "Temporal Artifacts", "Anatomical Inconsistency", "Unnatural Expressions",
        "Object Integrity Flaws", "Unnatural Gaze or Blinking", "Unnatural Body or Head Movement",
    ),
}

ALL_ARTIFACT_LABELS: tuple[str, ...] = tuple(dict.fromkeys(label for labels in TRACK_ARTIFACT_LABELS.values() for label in labels))


def track_artifact_labels(track_id: str | None) -> list[str]:
    """Return the frozen label vocabulary for a track.

    Unknown tracks receive the union vocabulary so a new track is not silently
    assigned an empty label space.
    """

    return list(TRACK_ARTIFACT_LABELS.get(str(track_id or "").strip(), ALL_ARTIFACT_LABELS))


def unique_labels(labels: Iterable[str], allowed: Iterable[str]) -> tuple[list[str], list[str]]:
    allowed_set = set(allowed)
    valid: list[str] = []
    invalid: list[str] = []
    for raw in labels:
        label = str(raw).strip()
        if not label:
            continue
        target = valid if label in allowed_set else invalid
        if label not in target:
            target.append(label)
    return valid, invalid
