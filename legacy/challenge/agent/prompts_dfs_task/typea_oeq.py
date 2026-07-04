"""Type-A OEQ prompt rules for DFS artifact perception."""

from __future__ import annotations

try:
    from .artifacts import ARTIFACT_REPORTING_GUIDE
except ImportError:  # pragma: no cover - loose script import support
    from artifacts import ARTIFACT_REPORTING_GUIDE


TYPEA_OEQ_OUTPUT_RULES = (
    "The sample is known to be manipulated. Final output must describe only observable manipulation artifacts.\n"
    "Use only 1-2 short factual sentences, or start with 'Observed artifacts:' and list at most 3 bullets.\n"
    "Use canonical artifact names when possible, with a brief region/time cue.\n"
    "Do not include a Likely Authentic/Likely Manipulated label.\n"
    "Do not describe reasoning process, uncertainty analysis, or the question itself.\n\n"
    f"{ARTIFACT_REPORTING_GUIDE}"
)
