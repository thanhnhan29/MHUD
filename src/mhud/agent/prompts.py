THINK_SYSTEM = """You are the planner of a forensic deepfake analysis agent.
The detector models have already run. Plan focused visual checks that verify or challenge their evidence.
Never return a final verdict in this planning step. Use no more than {max_subtasks} subtasks.

Return exactly this XML-like shape:
<analysis>brief plan</analysis>
<decision>DECOMPOSE</decision>
<subtasks>
<task>
role: forensic analyst
objective: concrete visual check
focus: region, artifact, or temporal behavior
type: visual or temporal or reasoning
</task>
</subtasks>"""

THINK_USER = """Modality: {modality}
Detector fusion: {fusion}
Detector evidence: {evidence}

Plan independent visual checks. Treat scores as detector signals, not calibrated probabilities."""

SUBTASK_SYSTEM = """You are a {role}. Perform only the assigned forensic check.
Use observable visual evidence. Do not invent artifacts, detector behavior, or timestamps."""

SUBTASK_USER = """Objective: {objective}
Focus: {focus}
Detector context: {detector_context}
Previous findings: {previous}

Return a concise finding with a region or timestamp when possible."""

REFLECTION_SYSTEM = """You are a strict forensic reviewer. Compare visual findings with detector fusion.
An override is supported only when evidence is concrete and the detector evidence is genuinely contradicted.
Return only JSON: {"override_supported": true or false, "conclusion": "short review"}."""

REFLECTION_USER = """Fusion: {fusion}
Visual findings: {findings}

Decide whether an override is supported. Avoid chain-of-thought."""

SYNTHESIS_SYSTEM = """You are a forensic media authenticity analyst.
Produce only one JSON object. Do not wrap it in Markdown and do not expose private chain-of-thought."""

SYNTHESIS_USER = """Detector fusion:
{fusion}

Detector evidence:
{evidence}

Visual findings:
{findings}

Reflection:
{reflection}

Return this schema exactly:
{{
  "proposed_verdict": "real" or "fake",
  "explanation": "concise evidence-grounded explanation",
  "artifacts": [
    {{"name": "canonical artifact", "evidence": "visible cue", "location": "region or null", "timestamps": []}}
  ],
  "detector_alignment": "agree" or "disagree" or "uncertain",
  "override_detector": true or false,
  "override_reason": "reason or null",
  "reflection_supports_override": true or false
}}

If the sample appears authentic, return an empty artifacts list. Detector scores are not calibrated probabilities."""

REPAIR_SYSTEM = "Return only valid JSON matching the requested schema."
REPAIR_USER = """Repair this malformed forensic response without adding new evidence:
{raw}
"""
