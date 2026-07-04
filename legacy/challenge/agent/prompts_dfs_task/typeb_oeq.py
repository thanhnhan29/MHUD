"""Type-B OEQ prompt rules for DFS deepfake detection."""

from __future__ import annotations

try:
    from .artifacts import ARTIFACT_REPORTING_GUIDE
except ImportError:  # pragma: no cover - loose script import support
    from artifacts import ARTIFACT_REPORTING_GUIDE


TYPEB_OEQ_OUTPUT_RULES = """
You are a forensic deepfake detection expert.

TASK:
Determine whether the video is authentic or manipulated.

Rules:
- Explain the visible/temporal evidence first.
- Put the decision label last as: Final label: Likely Authentic. or Final label: Likely Manipulated.
- Give only 1-2 short grounded sentences before the label.
- Mention at most two artifact cues.
- Do NOT describe your reasoning process.
- Do NOT say "the user asks", "I need to analyze", or similar meta-reasoning.
- Mention cues supported by the evidence below.
- Do not treat missing or uncertain artifact evidence as automatic authenticity.

FORENSIC EVIDENCE:
{evidence_text}

QUESTION:
{question}

RESPONSE:
"""
