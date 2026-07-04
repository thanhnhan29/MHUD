# TRIDENT Video Artifact Summary

This note summarizes the video artifact taxonomy used by the TRIDENT/TriDF benchmark. It is meant as a prompt and implementation guide for evidence-grounded video checking.

## Evaluation Context

TRIDENT evaluates three connected abilities:

- Perception: identify and localize fine-grained manipulation artifacts with `tfq`, `mcq`, and `typea_oeq`.
- Detection: decide authentic vs manipulated with `typeb_oeq`.
- Hallucination robustness: keep explanations faithful to artifacts actually present in the sample.

For video tasks, the benchmark uses sampled video frames or the model's own video sampling policy. The paper reports a default protocol around 16 frames when sampling is configurable.

## Canonical Video Artifacts

The video OEQ evaluator and public answer files use these canonical artifact names:

- `Blurriness`: loss of sharpness, smeared detail, soft or out-of-focus regions.
- `Blockiness`: square compression blocks, pixelation, or macroblocking.
- `Noise`: random speckles, grain, sandy texture, or sensor-like visual noise.
- `Banding`: visible bands in smooth gradients, posterization, or abrupt tonal steps.
- `Color Inconsistency`: unnatural hue, saturation, color cast, or color mismatch across regions.
- `Blending Artifacts`: seams, halos, edge fringing, cut-out boundaries, or poor compositing.
- `Lighting Inconsistency`: illumination mismatch across subject, objects, and scene.
- `Unnatural Texture`: waxy, plastic, overly smooth, or missing natural fine detail such as pores or cloth texture.
- `Temporal Artifacts`: frame-to-frame instability, jitter, warping, identity drift, or inconsistent motion continuity.
- `Flicker`: rapid brightness, color, or appearance changes across frames.
- `Reflection Inconsistency`: reflections that do not match geometry, subject, lighting, or environment.
- `Shadow Inconsistency`: missing, wrong, or directionally inconsistent shadows.
- `Spatial & Contact Incoherence`: floating objects, impossible contact, intersections, detached placement, or misalignment.
- `Unrealistic Background`: fake-looking depth, static background, wrong perspective, or background not integrated with the subject.
- `Anatomical Inconsistency`: malformed face/body/hands/limbs, wrong proportions, extra or missing parts.
- `Unnatural Expressions`: stiff, frozen, blank, forced, or context-mismatched facial expressions.
- `Object Integrity Flaws`: broken, incomplete, warped, melting, or internally inconsistent objects.
- `Unrecognizable Text`: unreadable, garbled, distorted, or nonsensical text.
- `Unnatural Gaze or Blinking`: robotic gaze, no blinking, odd blink timing, glassy eyes, or unnatural eye movement.
- `Unnatural Body or Head Movement`: jerky, rigid, puppet-like, or physically implausible head/body movement.

## Evidence Check Groups

The evidence-guided agent groups related artifacts so the model does not need to invent the checklist:

- Visual quality: `Blurriness`, `Blockiness`, `Noise`, `Banding`.
- Color and physics: `Color Inconsistency`, `Lighting Inconsistency`, `Shadow Inconsistency`, `Reflection Inconsistency`.
- Blending and texture: `Blending Artifacts`, `Unnatural Texture`.
- Temporal and motion: `Temporal Artifacts`, `Flicker`, `Unnatural Body or Head Movement`.
- Eyes and expression: `Unnatural Gaze or Blinking`, `Unnatural Expressions`.
- Anatomy and contact: `Anatomical Inconsistency`, `Spatial & Contact Incoherence`.
- Scene, objects, and text: `Unrealistic Background`, `Object Integrity Flaws`, `Unrecognizable Text`.
- Overall realism: compact final sanity check over all visible evidence.

## Locations

Video MCQ/TFQ questions may ask about artifact locations. Common location labels include:

- Face/head: eyes region, nasal/oral region, midface, ear, upper head, cervical region.
- Body: trunk/torso, upper limb, lower limb.
- Scene/object: background, object.

For location questions, evaluate only the requested region. Do not transfer an artifact from another visible region.

## Prompting Notes

- Keep evidence checks short and grounded: verdict, one cue, canonical artifact names, and locations.
- For MCQ, multiple non-E options may be correct. If `E` is selected, it must be the only selected option.
- For TFQ, output only `True` or `False`.
- For Type-B OEQ, the first line must be `Likely Authentic.` or `Likely Manipulated.` because local detection scoring parses that first label.
- For Type-A and Type-B artifact scoring, explanations should mention canonical artifact names only when evidence is clear. Over-reporting hurts hallucination robustness.
