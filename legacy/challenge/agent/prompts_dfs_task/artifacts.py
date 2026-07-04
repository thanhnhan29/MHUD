"""Shared artifact taxonomy guidance for DFS forensic prompts."""

from __future__ import annotations


ARTIFACT_REPORTING_GUIDE = """Artifact reporting guide for OEQ scoring:
- When reporting artifacts, use these canonical names exactly so the OEQ evaluator can map the response reliably.
- Claim an artifact when the media or accumulated evidence provides visible/temporal support.
- Do not be overly conservative: subtle, brief, partial, or low-resolution evidence can still support an artifact.
- Do not list artifact names as "possible", "not observed", or "ruled out" findings; that can confuse text-based artifact mapping.
- For authentic samples or no clear artifact evidence, write: Observed artifacts: None clearly observed.

Canonical video artifact taxonomy:
- Blurriness: loss of sharpness or fine detail.
- Blockiness: visible square/rectangular compression blocks or pixelation.
- Noise: random speckles, grain, or sandy visual texture.
- Banding: abrupt bands in a smooth color/brightness gradient.
- Color Inconsistency: unnatural saturation, hue, or color mismatch.
- Blending Artifacts: visible seams, halos, edge fringing, or compositing boundaries.
- Lighting Inconsistency: illumination does not agree across subjects/scene.
- Unnatural Texture: overly smooth, waxy, plastic, or missing natural surface detail.
- Temporal Artifacts: frame-to-frame instability, warping, ghosting, jitter, or broken motion continuity.
- Flicker: rapid brightness/appearance changes across frames.
- Reflection Inconsistency: reflections do not match subject, lighting, or geometry.
- Shadow Inconsistency: shadows do not match subject, lighting, or geometry.
- Spatial & Contact Incoherence: objects/people fail to make plausible contact or occupy space.
- Unrealistic Background: implausible background detail, perspective, or depth.
- Anatomical Inconsistency: implausible human body/face/limb geometry.
- Unnatural Expressions: facial expression looks unrealistic or mismatched to context.
- Object Integrity Flaws: object is incomplete, broken, or internally inconsistent.
- Unrecognizable Text: text is distorted, broken, or unreadable when it should be legible.
- Unnatural Gaze or Blinking: robotic eye direction, gaze, or blink behavior.
- Unnatural Body or Head Movement: physically implausible body/head motion."""


LOCATION_REPORTING_GUIDE = """Video location vocabulary seen in MCQ/TFQ:
- face/head regions: eyes region, nasal/oral region, midface, ear, upper head, cervical region.
- body regions: trunk/torso, upper limb, lower limb.
- scene/object regions: background, object.
- For location questions, answer only whether the named artifact or any visual artifact is present in the requested region.
- Do not mark a location True/selected just because an artifact appears elsewhere."""
