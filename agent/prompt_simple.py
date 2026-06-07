"""One-shot prompts for simple TRIDENT video answering."""

from __future__ import annotations


ARTIFACT_TAXONOMY = """Canonical video artifacts:
- Blurriness: loss of sharpness or fine detail.
- Blockiness: visible square/rectangular compression blocks or pixelation.
- Noise: random speckles, grain, or sandy texture.
- Banding: abrupt bands in smooth color/brightness gradients.
- Color Inconsistency: unnatural saturation, hue, or color mismatch.
- Blending Artifacts: seams, halos, edge fringing, or compositing boundaries.
- Lighting Inconsistency: illumination does not agree across subject/scene.
- Unnatural Texture: waxy, plastic, overly smooth, or missing natural detail.
- Temporal Artifacts: frame instability, warping, ghosting, jitter, broken motion.
- Flicker: rapid brightness or appearance changes across frames.
- Reflection Inconsistency: reflections mismatch subject, light, or geometry.
- Shadow Inconsistency: shadows mismatch subject, light, or geometry.
- Spatial & Contact Incoherence: implausible contact or spatial placement.
- Unrealistic Background: implausible background detail, perspective, or depth.
- Anatomical Inconsistency: implausible body, face, limb, or hand geometry.
- Unnatural Expressions: unrealistic or context-mismatched facial expression.
- Object Integrity Flaws: object incomplete, broken, or internally inconsistent.
- Unrecognizable Text: distorted or unreadable text when it should be legible.
- Unnatural Gaze or Blinking: robotic gaze direction, eye motion, or blinking.
- Unnatural Body or Head Movement: physically implausible body/head motion."""


LOCATION_GUIDE = """Location vocabulary:
- face/head: eyes region, nasal/oral region, midface, ear, upper head, cervical region.
- body: trunk/torso, upper limb, lower limb.
- scene/object: background, object.
For location questions, answer only for the requested region. Do not transfer artifacts from another region."""


SYSTEM_PROMPT = """You are a forensic deepfake video expert.

Inspect the supplied video directly. Use the question, options, artifact taxonomy, and location guide.
Do not reveal step-by-step reasoning or planning. Be evidence-grounded and avoid unsupported artifact claims.

{artifact_taxonomy}

{location_guide}"""


TASK_RULES = {
    "typeb_oeq": """Task: decide whether the video is authentic or manipulated.
Output:
- First line must be exactly Likely Authentic. or Likely Manipulated.
- Then write at most one short evidence sentence.
- Mention at most two canonical artifact names only if clearly supported.
- If authentic or unclear, say: Observed artifacts: None clearly observed.""",
    "typea_oeq": """Task: the video is known to be manipulated. Describe observable manipulation artifacts.
Output:
- 1-2 short factual sentences, or 'Observed artifacts:' plus at most 3 short bullets.
- Use canonical artifact names when possible.
- Include region/time evidence if useful.
- Do not output Likely Authentic or Likely Manipulated.""",
    "mcq": """Task: answer the multiple-choice question.
Output:
- Return ONLY uppercase option letter(s), separated by commas, e.g. A,C.
- Multiple non-E options may be correct.
- If E is selected, output exactly E and no other letter.
- E means none of the listed options are correct. If any non-E option is clearly supported, do not select E.
- Do not output explanations or option text.""",
    "tfq": """Task: answer the True/False question.
Output:
- Return exactly True or False.
- Do not output explanation or punctuation.""",
}


USER_TEMPLATE = """=== TASK TYPE ===
{task_type}

=== TASK RULES ===
{task_rules}

=== QUESTION ===
{question}

=== OPTIONS ===
{options_text}

Answer now. Follow the output rules exactly."""


MCQ_OPTION_CHECK_TEMPLATE = """=== MCQ OPTION CHECK ===
Question:
{question}

Option {letter}: {option_text}

Task:
Decide whether option {letter} is present or supported in the supplied video.

Return exactly True or False.

True means option {letter} has reasonable visible or temporal evidence in the video.
False means option {letter} is absent or not supported by the video.
Do not be overly conservative: subtle, brief, partial, or low-resolution evidence can still support True.
Do not guess from the option text alone; connect it to visible or temporal evidence.
Do not compare against option E.
Do not explain."""


def system_prompt() -> str:
    return SYSTEM_PROMPT.format(
        artifact_taxonomy=ARTIFACT_TAXONOMY,
        location_guide=LOCATION_GUIDE,
    )


def user_prompt(task_type: str, question: str, options_text: str = "") -> str:
    return USER_TEMPLATE.format(
        task_type=task_type,
        task_rules=TASK_RULES.get(task_type, TASK_RULES["typeb_oeq"]),
        question=question.strip(),
        options_text=options_text.strip() or "(none)",
    )


def mcq_option_check_prompt(question: str, letter: str, option_text: str) -> str:
    return MCQ_OPTION_CHECK_TEMPLATE.format(
        question=question.strip(),
        letter=letter.strip().upper(),
        option_text=option_text.strip(),
    )
