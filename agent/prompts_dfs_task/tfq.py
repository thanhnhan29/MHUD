"""TFQ prompt rules for DFS binary artifact and location verification."""

from __future__ import annotations

try:
    from .artifacts import ARTIFACT_REPORTING_GUIDE, LOCATION_REPORTING_GUIDE
except ImportError:  # pragma: no cover - loose script import support
    from artifacts import ARTIFACT_REPORTING_GUIDE, LOCATION_REPORTING_GUIDE


TFQ_OUTPUT_RULES = f"""Final output must be exactly True or False. Do not output punctuation or explanation.

TFQ decision guide:
- Identify whether the question asks artifact presence or location-specific presence.
- For artifact questions, answer True only if the named artifact category is visible/temporal in the video.
- For location questions, answer True only if the named artifact is in that region, or if the question asks for any artifact and one is visible in that region.
- Answer False when the artifact is absent, only weakly suggested, outside the requested region/time, or contradicted by the media.
- Do not answer True from generic video quality issues unless they match the specific artifact in the question.
- The final answer must be exactly True or False.
- Do not include analysis text.

{ARTIFACT_REPORTING_GUIDE}

{LOCATION_REPORTING_GUIDE}"""
