"""
Conservative defaults for the deepfake DFS agent.

The config is intentionally small: it controls recursion depth, token budgets,
media handling, and the initial generic tool set.  New tools can be added by
registering a handler in ``DeepfakeDFSAgent.tool_handlers`` and adding the tool
name to ``allowed_tools``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_ALLOWED_TOOLS = (
    "visual",
    "reasoning",
    "temporal_ground",
    "frame_selection",
    "cut_clip",
    "image_zoom",
    "option_analysis",
    "reflection",
)


@dataclass(slots=True)
class DFSAgentConfig:
    max_depth: int = 3
    max_subtasks_per_level: int = 3
    thinking_max_tokens: int = 512
    subtask_max_tokens: int = 512
    direct_max_tokens: int = 512
    synthesis_max_tokens: int = 512
    enable_reflection: bool = True
    enable_inter_reflection: bool = False
    video_target_frames: int = 16
    image_max_size: int = 1280
    allowed_tools: tuple[str, ...] = field(default_factory=lambda: DEFAULT_ALLOWED_TOOLS)

    @classmethod
    def from_dict(cls, values: dict | None) -> "DFSAgentConfig":
        if not values:
            return cls()
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        clean = {k: v for k, v in values.items() if k in allowed}
        return cls(**clean)


REASONING_CONFIG = DFSAgentConfig()
