"""MCQ prompt rules for DFS artifact and location option selection."""

from __future__ import annotations

try:
    from .artifacts import ARTIFACT_REPORTING_GUIDE, LOCATION_REPORTING_GUIDE
except ImportError:  # pragma: no cover - loose script import support
    from artifacts import ARTIFACT_REPORTING_GUIDE, LOCATION_REPORTING_GUIDE


MCQ_OUTPUT_RULES = f"""Final output must be only selected uppercase option letters separated by commas, for example: A,C. Do not output explanations.

MCQ decision guide:
- Inspect the video and the question wording first.
- Artifact questions ask which artifact categories are present.
- Location questions ask where any artifact appears, or where a named artifact appears.
- Treat each non-E option as an independent YES/NO visual check.
- Select a non-E option when the named artifact or location has reasonable visible or temporal evidence.
- Multiple non-E options may be correct. Do not force a single answer.
- Do not be overly conservative: subtle, brief, partial, or low-resolution evidence can still support an option.
- Option E is exclusive. If E is selected, the final answer must be exactly E and must not include any other letter.
- Select E only when every non-E option check is NO.
- The final answer must contain only letters such as A, C or E.
- Do not include analysis text.

{ARTIFACT_REPORTING_GUIDE}

{LOCATION_REPORTING_GUIDE}"""
