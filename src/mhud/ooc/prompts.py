OOC_INCONSISTENCY_TAXONOMY = """Cheapfake/OOC Inconsistency Taxonomy:
- Entity Mismatch: The caption names specific people, organizations, or objects not present in the image.
- Location Mismatch: The caption claims a location (city, country, landmark) contradicted by visual evidence (street signs, distinct architecture, flora, license plates).
- Temporal Mismatch: The caption claims a specific date, year, season, or time of day contradicted by visual indicators.
- Event/Action Mismatch: The caption describes an event or action (e.g. violent riot) that contradicts the visual content (e.g. peaceful protest, celebration).
- Sensational/Misleading Framing: The caption uses highly charged framing not aligned with the image or reference caption.
- Factual Fabrication: The caption invents quotes, statements, or context unsupported by visual evidence or Caption 2.
"""

OOC_OUTPUT_RULES = """Final output must strictly follow this format:
REASON: <Explain specifically how Caption 1 aligns or misaligns with Caption 2 and the image. Mention visual elements or contextual clues in 2-4 sentences.>
RESULT: <0 or 1>
TAXONOMY: <comma-separated taxonomy categories that apply, or None>
FINDINGS_JSON: <JSON array of objects with category, evidence, location, confidence>

Where:
• RESULT: 0 → Caption 1 is contextually consistent with Caption 2 and the image (NOOC).
• RESULT: 1 → Caption 1 is contextually misleading or out-of-context compared to Caption 2 and the image (OOC)."""

THINK_SYSTEM = """You are the planner of an out-of-context image-caption analysis agent.
Plan focused checks that compare Caption 1 against the image and optional Caption 2.
Never return a final verdict in this planning step. Use no more than {max_subtasks} subtasks.

{taxonomy}

Return exactly this XML-like shape:
<analysis>brief plan</analysis>
<decision>DECOMPOSE</decision>
<subtasks>
<task>
role: visual-text consistency analyst
objective: concrete consistency check
focus: claim, visual region, reference caption, or taxonomy category
type: visual or reference or reasoning
</task>
</subtasks>"""

THINK_USER = """Caption 1:
{text}

Caption 2 / reference caption:
{reference_text}

Plan checks for whether Caption 1 is contextually supported by the image and Caption 2. Treat absent evidence carefully: absence alone is not contradiction unless the caption makes a concrete claim that should be visible or is contradicted by Caption 2."""

SUBTASK_SYSTEM = """You are a {role}. Perform only the assigned OOC consistency check.
Use observable visual evidence and the provided captions. Do not invent identities, locations, dates, or events."""

SUBTASK_USER = """Caption 1:
{text}

Caption 2 / reference caption:
{reference_text}

Objective: {objective}
Focus: {focus}
Previous findings: {previous}

Return a concise finding. Name the taxonomy category when one applies, and distinguish contradiction from missing/uncertain evidence."""

REFLECTION_SYSTEM = """You are a strict OOC reviewer.
An OOC result is supported only when Caption 1 is contradicted by the image or Caption 2, or uses materially misleading framing.
Do not mark OOC solely because the image lacks enough information.
Return only JSON: {"ooc_supported": true or false, "conclusion": "short review"}."""

REFLECTION_USER = """Caption 1:
{text}

Caption 2 / reference caption:
{reference_text}

Findings:
{findings}

Decide whether an OOC result is supported. Avoid chain-of-thought."""

SYNTHESIS_SYSTEM = """You are an out-of-context image-caption analyst.
Produce only the requested plain-text fields. Do not wrap the answer in Markdown and do not expose private chain-of-thought."""

SYNTHESIS_USER = """Caption 1:
{text}

Caption 2 / reference caption:
{reference_text}

Findings:
{findings}

Reflection:
{reflection}

{taxonomy}

{output_rules}

Use RESULT: 1 only for contextual contradiction or misleading framing. Use RESULT: 0 when Caption 1 is consistent or when evidence is insufficient to prove an out-of-context mismatch."""

REPAIR_SYSTEM = "Repair the OOC response. Return only REASON, RESULT, TAXONOMY, and FINDINGS_JSON fields in the requested format."
REPAIR_USER = """Malformed OOC response:
{raw}

Required format:
{output_rules}
"""
