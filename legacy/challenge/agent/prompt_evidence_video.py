"""Evidence-guided prompts for TRIDENT video tasks."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent


CANONICAL_VIDEO_ARTIFACTS = (
    "Blurriness",
    "Blockiness",
    "Noise",
    "Banding",
    "Color Inconsistency",
    "Blending Artifacts",
    "Lighting Inconsistency",
    "Unnatural Texture",
    "Temporal Artifacts",
    "Flicker",
    "Reflection Inconsistency",
    "Shadow Inconsistency",
    "Spatial & Contact Incoherence",
    "Unrealistic Background",
    "Anatomical Inconsistency",
    "Unnatural Expressions",
    "Object Integrity Flaws",
    "Unrecognizable Text",
    "Unnatural Gaze or Blinking",
    "Unnatural Body or Head Movement",
)


LOCATION_GUIDE = (
    "eyes region, nasal/oral region, midface, ear, upper head, cervical region, "
    "trunk/torso, upper limb, lower limb, background, object"
)


@dataclass(frozen=True)
class EvidenceAspect:
    key: str
    title: str
    artifacts: tuple[str, ...]
    question: str
    keywords: tuple[str, ...]


EVIDENCE_ASPECTS = (
    EvidenceAspect(
        key="visual_quality",
        title="Visual quality degradation",
        artifacts=("Blurriness", "Blockiness", "Noise", "Banding"),
        question=(
            "Check for video quality artifacts: blur, pixel/block compression, random noise, "
            "or banding in smooth gradients. Note where and when they appear."
        ),
        keywords=("blur", "blurriness", "block", "blockiness", "noise", "banding", "pixel", "compression"),
    ),
    EvidenceAspect(
        key="color_lighting_shadow_reflection",
        title="Color, lighting, shadow, and reflection consistency",
        artifacts=(
            "Color Inconsistency",
            "Lighting Inconsistency",
            "Shadow Inconsistency",
            "Reflection Inconsistency",
        ),
        question=(
            "Evaluate whether colors, illumination, shadows, and reflections are physically consistent "
            "across the subject, objects, and background."
        ),
        keywords=("color", "colour", "lighting", "illumination", "shadow", "reflection", "hue", "saturation"),
    ),
    EvidenceAspect(
        key="blending_texture",
        title="Blending boundaries and unnatural texture",
        artifacts=("Blending Artifacts", "Unnatural Texture"),
        question=(
            "Inspect boundaries, face/body texture, skin or surface detail, halos, seams, edge fringing, "
            "waxy/smooth texture, or missing fine detail."
        ),
        keywords=("blend", "blending", "texture", "skin", "seam", "halo", "edge", "waxy", "smooth"),
    ),
    EvidenceAspect(
        key="temporal_motion",
        title="Temporal stability, flicker, and motion",
        artifacts=("Temporal Artifacts", "Flicker", "Unnatural Body or Head Movement"),
        question=(
            "Look across frames for jitter, warping, identity drift, flicker, inconsistent head/body motion, "
            "or motion that breaks physical continuity."
        ),
        keywords=("temporal", "flicker", "motion", "movement", "jitter", "warp", "head", "body"),
    ),
    EvidenceAspect(
        key="gaze_blink_expression",
        title="Gaze, blinking, and expression naturalness",
        artifacts=("Unnatural Gaze or Blinking", "Unnatural Expressions"),
        question=(
            "Assess eye gaze, blinking, and facial expression. Check for robotic gaze, missing or odd blinks, "
            "frozen expression, or expression mismatch."
        ),
        keywords=("gaze", "blink", "eye", "eyes", "expression", "facial"),
    ),
    EvidenceAspect(
        key="anatomy_contact",
        title="Anatomy, body geometry, and contact coherence",
        artifacts=("Anatomical Inconsistency", "Spatial & Contact Incoherence"),
        question=(
            "Check body, face, hands, limbs, pose, proportions, and contact with surrounding objects or surfaces "
            "for impossible geometry or floating/misaligned placement."
        ),
        keywords=("anatom", "hand", "finger", "limb", "pose", "contact", "floating", "spatial", "body"),
    ),
    EvidenceAspect(
        key="background_object_text",
        title="Background, object integrity, and text",
        artifacts=("Unrealistic Background", "Object Integrity Flaws", "Unrecognizable Text"),
        question=(
            "Inspect background realism, object consistency, and visible text. Check for unrealistic depth, "
            "broken objects, melted geometry, unreadable or garbled text."
        ),
        keywords=("background", "object", "text", "unrecognizable", "unreadable", "integrity", "garbled"),
    ),
    EvidenceAspect(
        key="overall_realism",
        title="Overall forensic realism",
        artifacts=CANONICAL_VIDEO_ARTIFACTS,
        question=(
            "Provide a compact overall forensic judgment from visible evidence only. Mention the strongest "
            "artifact cues or say none are clearly visible."
        ),
        keywords=("artifact", "manipulated", "authentic", "fake", "real", "overall"),
    ),
)


EVIDENCE_SYSTEM_PROMPT = dedent(
    """
You are a forensic deepfake video evidence checker.
Inspect the supplied video directly. Do not write long reasoning.
Return compact, evidence-grounded observations only.
If evidence is weak or absent, say absent or uncertain. Do not invent artifacts.
"""
).strip()


EVIDENCE_USER_TEMPLATE = dedent(
    """\
Evidence aspect: {title}
Canonical artifacts covered: {artifacts}
Location vocabulary: {locations}

Main question:
{question}

Focused evidence request:
{aspect_question}

Output format, max 4 short lines:
verdict: present | absent | uncertain
evidence: one concise observable cue with location/time if visible
artifacts: comma-separated canonical artifact names, or none
locations: comma-separated regions, or unknown
"""
).strip()


FINAL_SYSTEM_PROMPTS = {
    "typeb_oeq": dedent(
        """
You are a forensic video authenticity judge.
Use only the supplied evidence summary and answer in the required format.
First line must be exactly Likely Authentic. or Likely Manipulated.
Then write one short evidence sentence. Mention only clearly supported canonical artifacts.
"""
    ).strip(),
    "typea_oeq": dedent(
        """
You are a forensic video artifact summarizer.
Use only the supplied evidence summary. Describe observable manipulation artifacts concisely.
Do not output an authenticity label.
"""
    ).strip(),
    "mcq": dedent(
        """
You are a forensic deepfake multiple-choice solver.
Use the supplied evidence summary, question, and options.
Return ONLY uppercase option letters separated by commas, for example A,C.
Multiple non-E options may be correct.
E means none of the listed options are correct. If E is selected, output exactly E.
If any non-E option is clearly supported, do not select E.
Do not explain.
"""
    ).strip(),
    "tfq": dedent(
        """
You are a forensic deepfake True/False solver.
Use the supplied evidence summary and question.
Return exactly True or False. Do not explain.
"""
    ).strip(),
}


FINAL_USER_TEMPLATE = dedent(
    """\
Task type: {task_type}

Question:
{question}

Options:
{options}

Evidence summary:
{evidence}

Answer now. Follow the output format exactly.
"""
).strip()


def evidence_prompt(aspect: EvidenceAspect, question: str) -> str:
    return EVIDENCE_USER_TEMPLATE.format(
        title=aspect.title,
        artifacts=", ".join(aspect.artifacts),
        locations=LOCATION_GUIDE,
        question=question.strip() or "Decide whether the video contains deepfake artifacts.",
        aspect_question=aspect.question,
    )


def final_system_prompt(task_type: str) -> str:
    return FINAL_SYSTEM_PROMPTS.get(task_type, FINAL_SYSTEM_PROMPTS["typeb_oeq"])


def final_user_prompt(task_type: str, question: str, options: str, evidence: str) -> str:
    return FINAL_USER_TEMPLATE.format(
        task_type=task_type,
        question=question.strip() or "(none)",
        options=options.strip() or "(none)",
        evidence=evidence.strip() or "No evidence checks were available.",
    )
