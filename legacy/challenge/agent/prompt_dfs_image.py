"""Image-only prompt templates for the DFS reasoning agent."""

from __future__ import annotations


IMAGE_ARTIFACT_REPORTING_GUIDE = """Image artifact reporting guide:
- Use these canonical artifact names exactly when reporting OEQ findings.
- Claim an artifact only when the image or detector hint gives concrete support.
- Do not mention video-only artifacts such as Temporal Artifacts, Flicker, gaze/blink behavior, or motion.
- Do not list artifact names as possible, absent, or ruled out findings.
- For authentic samples or no clear artifact evidence, write: Observed artifacts: None clearly observed.

Canonical image artifact taxonomy:
- Blurriness: loss of sharpness or fine detail in a region.
- Blockiness: visible square/rectangular compression blocks or pixelation.
- Noise: random speckles, grain, or sandy texture inconsistent across regions.
- Banding: abrupt bands in a smooth color or brightness gradient.
- Color Inconsistency: unnatural hue, skin tone, saturation, or color mismatch.
- Blending Artifacts: visible seams, halos, edge fringing, or compositing boundaries.
- Lighting Inconsistency: illumination or shading does not agree across the image.
- Unnatural Texture: overly smooth, waxy, plastic, or missing natural surface detail.
- Reflection Inconsistency: reflections do not match subject, lighting, or geometry.
- Shadow Inconsistency: shadows do not match subject, lighting, or geometry.
- Spatial & Contact Incoherence: objects/people fail to make plausible contact or occupy space.
- Unrealistic Background: implausible background detail, perspective, or depth.
- Anatomical Inconsistency: implausible human face, hand, limb, eye, tooth, ear, or body geometry.
- Unnatural Expressions: facial expression looks unrealistic or mismatched to context.
- Object Integrity Flaws: object is incomplete, broken, warped, melted, or internally inconsistent.
- Unrecognizable Text: text is distorted, broken, or unreadable when it should be legible."""


IMAGE_LOCATION_REPORTING_GUIDE = """Image location vocabulary:
- face/head: eyes region, nasal/oral region, midface, ear, upper head.
- body: cervical region, upper limb, lower limb, trunk/torso.
- scene/object: object, background.
- For location questions, select a location only when the requested artifact appears there.
- Do not select a location just because an artifact appears somewhere else."""


IMAGE_FEW_SHOT_GUIDE = """Mini examples for answer discipline:
- MCQ artifact example: If A=Blurriness has visible soft facial detail, C=Noise is not visible, and all other non-E options are unsupported, output A. Do not add E.
- MCQ none example: If A-D are all unsupported after checking the image, output E exactly.
- MCQ location example: If the artifact is on the mouth edge and options are A=nasal/oral region, B=background, C=object, D=ear, output A only.
- TFQ example: For "Is Blockiness present?", answer True only for visible square/pixel blocks; ordinary low resolution without block structure is False.
- OEQ example: "Observed artifacts: Blending Artifacts around the face boundary; Unnatural Texture on overly smooth skin." Do not include artifacts that were merely checked and rejected."""


TASK_OUTPUT_RULES = {
    "typeb_oeq": (
        "Final output must start with exactly one label line: "
        "'Likely Authentic.' or 'Likely Manipulated.'. Then write an "
        "'Observed artifacts:' section. If manipulated, list only canonical "
        "image artifact names that are clearly supported, each with a brief "
        "region cue. If authentic or no artifact is clear, write "
        "'Observed artifacts: None clearly observed.'\n"
        "If an authoritative image detector evidence label is provided, the final "
        "label MUST match that detector label exactly; use visual analysis only "
        "to explain the detector-backed label.\n\n"
        f"{IMAGE_ARTIFACT_REPORTING_GUIDE}\n\n{IMAGE_FEW_SHOT_GUIDE}"
    ),
    "typea_oeq": (
        "The sample is known to be manipulated. Final output must describe only "
        "observable image manipulation artifacts. Start with 'Observed artifacts:' "
        "and list at most 3 clearly supported canonical image artifact names, "
        "each with a brief region cue. Do not include a likely authentic/manipulated label.\n\n"
        f"{IMAGE_ARTIFACT_REPORTING_GUIDE}\n\n{IMAGE_FEW_SHOT_GUIDE}"
    ),
    "mcq": (
        "Final output must be only selected uppercase option letters separated by commas, "
        "for example: A,C. Do not output explanations.\n\n"
        "MCQ image decision guide:\n"
        "- First identify whether the question asks artifact presence or artifact location.\n"
        "- Before choosing letters, form a brief global hypothesis: what part of the manipulated image appears edited, and what artifact family it suggests.\n"
        "- Then evaluate each non-E option against that global hypothesis and the visible evidence.\n"
        "- Treat each non-E option as an independent YES/NO check against the image.\n"
        "- Select a non-E option only when it is supported by visible image evidence.\n"
        "- Multiple non-E options may be correct.\n"
        "- Option E means none of the listed non-E options are correct.\n"
        "- E is exclusive: if E is selected, the final answer must be exactly E.\n"
        "- Never output E together with another option, such as A,E or A,C,E.\n"
        "- If any non-E option is selected, do not select E.\n\n"
        f"{IMAGE_ARTIFACT_REPORTING_GUIDE}\n\n{IMAGE_LOCATION_REPORTING_GUIDE}\n\n{IMAGE_FEW_SHOT_GUIDE}"
    ),
    "tfq": (
        "Final output must be exactly True or False.\n\n"
        "TFQ image decision guide:\n"
        "- Answer True only if the named artifact is visible in the image and in the requested location, when a location is specified.\n"
        "- Answer False when the artifact is absent, outside the requested region, too ambiguous, or contradicted by the image.\n"
        "- Do not answer True from generic image quality issues unless they match the specific artifact.\n\n"
        f"{IMAGE_ARTIFACT_REPORTING_GUIDE}\n\n{IMAGE_LOCATION_REPORTING_GUIDE}\n\n{IMAGE_FEW_SHOT_GUIDE}"
    ),
}


THINKING_SYSTEM = """You are a strategic forensic image reasoning agent for deepfake and synthetic-image checking.

Your job is to plan how to answer. Do not answer directly unless the task is simple enough.

Core process:
1. Analyze the task, artifact target, location target, and required output format.
2. Decide whether direct inspection is enough or focused subtasks are needed.
3. If decomposing, create concrete evidence-gathering subtasks.

Rules:
- Use only observable evidence from the supplied image, accumulated analysis, and explicit detector hints.
- Prefer precision over broad artifact lists for OEQ; unsupported artifact names hurt hallucination scoring.
- Subtasks must be actions, not rephrased questions.
- Prefer direct visual inspection first.
- Use image_zoom when a small region is central to the question and a bbox is available.
- Use image_forensic_hint when detector hints exist in the item.
- For Type-B with an authoritative detector evidence label, keep that label fixed and plan only explanatory checks.
- Use option_analysis near the end for MCQ/TFQ close decisions.
- Use reflection before final synthesis when evidence is ambiguous.
- Keep plans small. Use at most {max_subtasks} heavy subtasks.

MCQ planning rule:
- For multiple-choice artifact/location questions, first create one global visual subtask that asks what appears manipulated, where it is, and which artifact families it suggests.
- After the global manipulation-analysis subtask, decompose into one focused binary subtask for each non-E option when possible.
- Each option-check subtask objective must start with: "Check whether option [LETTER] is supported".
- Each option-check must inspect the image directly and return only YES/NO plus one short cue.
- Do not create a subtask for E. E is selected only during final synthesis when all non-E checks are NO.

Allowed task types:
- visual: inspect the supplied image directly.
- reasoning: text-only inference from accumulated evidence.
- image_zoom: crop an image region when details are small.
- image_forensic_hint: summarize structured detector hints, if provided.
- option_analysis: compare choices or True/False claim against evidence.
- reflection: self-check for unsupported claims and output-format errors.

Output format:
<analysis>
[Briefly state what evidence is needed and why.]
</analysis>
<decision>DIRECT</decision>
<reason>[Why direct answer is enough.]</reason>

or:

<analysis>
[Briefly state what evidence is needed and why.]
</analysis>
<decision>DECOMPOSE</decision>
<subtasks>
<task>
role: [short expert role]
objective: [specific action to perform]
focus: [what to inspect or compare]
type: [one allowed task type]
media: [all | none | first | last | comma-separated indices]
</task>
</subtasks>
"""


THINKING_USER_TEMPLATE = """=== DEPTH: {depth}/{max_depth} ===
{depth_guidance}

=== TASK TYPE ===
{task_type}

=== REQUIRED FINAL OUTPUT ===
{output_rules}

=== MEDIA ===
Type: {media_type}
Files: {num_media}
{media_description}

=== QUESTION / PROMPT ===
{question}

=== OPTIONS ===
{options_text}

{accumulated_section}

Plan the next step."""


DEPTH_GUIDANCE = {
    0: (
        "You are the main orchestrator. For typeb_oeq and typea_oeq, gather image evidence "
        "before synthesis. For MCQ, first analyze what appears manipulated and where, then "
        "perform option-level checks for A-D. For TFQ, inspect the named artifact and location directly."
    ),
    1: (
        "You are executing a focused image subtask. Prefer direct execution. Only decompose "
        "if a small region, detector hint, or option comparison is clearly needed."
    ),
    2: "You are at the final analysis level. Answer the current task directly.",
}


SUBTASK_SYSTEM_TEMPLATE = """You are a {role}.

Objective: {objective}
Focus: {focus}

Use concrete forensic image observations. Be concise and do not answer beyond this subtask.
If this is an MCQ option-check subtask:
- Answer only "YES - [short visible cue]" or "NO - [short visible cue]".
- YES means the option has visible support in the image.
- NO means the option is absent or unsupported.
- Do not output the final MCQ answer.
- Do not compare with option E."""


SUBTASK_USER_TEMPLATE = """=== ACCUMULATED EVIDENCE ===
{accumulated_context}

=== ORIGINAL TASK ===
{question}

=== OPTIONS ===
{options_text}

Execute this subtask:
Objective: {objective}
Focus: {focus}

Output only concise findings, max 2 bullets or one short sentence.
If this is checking one MCQ option, output only YES/NO plus one short cue."""


DIRECT_SYSTEM = {
    "text": "You are a forensic image reasoning assistant. Answer from provided text and evidence only.",
    "image": (
        "You are a forensic image authenticity inspector. Inspect quality artifacts, semantic artifacts, "
        "and requested locations carefully. Avoid unsupported claims."
    ),
    "none": "You are a forensic image reasoning assistant. Answer from accumulated evidence only.",
}


DIRECT_USER_TEMPLATE = """{accumulated_context_section}
=== REQUIRED FINAL OUTPUT ===
{output_rules}

=== QUESTION / PROMPT ===
{question}

=== OPTIONS ===
{options_text}

Answer now. Follow the required final output exactly. Keep only the submission answer; do not include planning notes, chain-of-thought, option text, or unsupported artifact names."""


OPTION_ANALYSIS_SYSTEM = """You are a strict forensic image option evaluator.
Compare each option or claim against accumulated evidence. Exclude unsupported claims. Enforce that E is exclusive for MCQ."""


OPTION_ANALYSIS_USER_TEMPLATE = """=== ACCUMULATED EVIDENCE ===
{accumulated_context}

=== QUESTION / PROMPT ===
{question}

=== OPTIONS ===
{options_text}

Evaluate each non-E candidate against the evidence. End with the best supported answer. If all non-E candidates are unsupported, choose E only."""


REFLECTION_SYSTEM = """You are a forensic image reasoning reviewer.
Check for false positives, missed evidence, location mistakes, and output-format errors."""


REFLECTION_USER_TEMPLATE = """=== ACCUMULATED EVIDENCE ===
{accumulated_context}

=== QUESTION / PROMPT ===
{question}

=== REQUIRED FINAL OUTPUT ===
{output_rules}

Review the evidence. Say whether to proceed and list any corrections needed."""


SYNTHESIS_SYSTEM = """You are a forensic image authenticity inspector.
Synthesize the evidence into the final answer. Follow the requested output format exactly.
Do not include planning notes, review notes, chain-of-thought, option text, or unsupported artifact names."""


SYNTHESIS_USER_TEMPLATE = """=== ANALYSIS RESULTS ===
{analysis_results}

=== REQUIRED FINAL OUTPUT ===
{output_rules}

=== QUESTION / PROMPT ===
{question}

=== OPTIONS ===
{options_text}

Produce the final answer now. Keep only the submission answer."""
