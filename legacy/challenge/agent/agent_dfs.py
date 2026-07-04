"""
Depth-first recursive agent for TRIDENT deepfake / artifact checking.

This module intentionally avoids all SoccerNet-specific code.  It keeps the
useful recursive scaffold from the old agent and starts with generic forensic
tools that are easy to extend through ``tool_handlers``.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from .config_dfs import DFSAgentConfig, REASONING_CONFIG
    from .prompt_dfs import (
        CUT_CLIP_SYSTEM,
        CUT_CLIP_USER_TEMPLATE,
        DEPTH_GUIDANCE,
        DIRECT_SYSTEM,
        DIRECT_USER_TEMPLATE,
        FRAME_SELECTION_SYSTEM,
        FRAME_SELECTION_USER_TEMPLATE,
        OPTION_ANALYSIS_SYSTEM,
        OPTION_ANALYSIS_USER_TEMPLATE,
        REFLECTION_SYSTEM,
        REFLECTION_USER_TEMPLATE,
        SUBTASK_SYSTEM_TEMPLATE,
        SUBTASK_USER_TEMPLATE,
        SYNTHESIS_SYSTEM,
        SYNTHESIS_USER_TEMPLATE,
        TASK_OUTPUT_RULES,
        TEMPORAL_GROUND_SYSTEM,
        TEMPORAL_GROUND_USER_TEMPLATE,
        THINKING_SYSTEM,
        THINKING_USER_TEMPLATE,
    )
except ImportError:  # pragma: no cover - useful when run as a loose script
    from config_dfs import DFSAgentConfig, REASONING_CONFIG
    from prompt_dfs import (
        CUT_CLIP_SYSTEM,
        CUT_CLIP_USER_TEMPLATE,
        DEPTH_GUIDANCE,
        DIRECT_SYSTEM,
        DIRECT_USER_TEMPLATE,
        FRAME_SELECTION_SYSTEM,
        FRAME_SELECTION_USER_TEMPLATE,
        OPTION_ANALYSIS_SYSTEM,
        OPTION_ANALYSIS_USER_TEMPLATE,
        REFLECTION_SYSTEM,
        REFLECTION_USER_TEMPLATE,
        SUBTASK_SYSTEM_TEMPLATE,
        SUBTASK_USER_TEMPLATE,
        SYNTHESIS_SYSTEM,
        SYNTHESIS_USER_TEMPLATE,
        TASK_OUTPUT_RULES,
        TEMPORAL_GROUND_SYSTEM,
        TEMPORAL_GROUND_USER_TEMPLATE,
        THINKING_SYSTEM,
        THINKING_USER_TEMPLATE,
    )


@dataclass(slots=True)
class SubTask:
    task_id: int
    role: str
    objective: str
    focus: str
    task_type: str
    media_spec: str = "all"


@dataclass(slots=True)
class SubTaskResult:
    task: SubTask
    result: str
    depth: int


@dataclass(slots=True)
class ReasoningContext:
    question: str
    task_type: str
    media_type: str
    media_paths: list[str]
    options_text: str = ""
    item_id: str = ""
    original_item: dict[str, Any] = field(default_factory=dict)
    current_task: Optional[SubTask] = None
    accumulated_results: list[SubTaskResult] = field(default_factory=list)
    original_media_type: str = ""
    original_media_paths: list[str] = field(default_factory=list)

    @property
    def task_description(self) -> str:
        if self.current_task:
            return (
                f"[{self.current_task.role}]\n"
                f"Objective: {self.current_task.objective}\n"
                f"Focus: {self.current_task.focus}"
            )
        return self.question

    @property
    def accumulated_text(self) -> str:
        if not self.accumulated_results:
            return "No previous analysis."
        parts = []
        for result in self.accumulated_results:
            parts.append(
                f"--- Analysis #{result.task.task_id}: "
                f"{result.task.objective} ({result.task.task_type}) ---\n"
                f"{result.result}"
            )
        return "\n\n".join(parts)


class DeepfakeDFSAgent:
    """Recursive DFS agent for image/video forensic artifact checking."""

    _VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

    def __init__(
        self,
        llm_cfg: dict[str, Any],
        config: DFSAgentConfig | dict[str, Any] | None = None,
        custom_client: Any = None,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.config = (
            config
            if isinstance(config, DFSAgentConfig)
            else DFSAgentConfig.from_dict(config)
        )
        self.model_name = llm_cfg["model"]
        self.generate_cfg = llm_cfg.get("generate_cfg", {})
        self.client = custom_client or self._build_openai_client(llm_cfg)
        self.stage_log: list[dict[str, Any]] = []
        self.stage_log_path: str | None = None
        self._temp_files: list[str] = []
        self._last_llm_media_summary: dict[str, Any] | None = None

        self.tool_handlers: dict[str, Callable[[SubTask, ReasoningContext, int], str]] = {
            "visual": self._execute_leaf_task,
            "reasoning": self._execute_leaf_task,
            "temporal_ground": self._execute_temporal_ground,
            "frame_selection": self._execute_frame_selection,
            "cut_clip": self._execute_cut_clip,
            "image_zoom": self._execute_image_zoom,
            "option_analysis": self._execute_option_analysis,
            "reflection": self._execute_reflection,
        }

    @staticmethod
    def _build_openai_client(llm_cfg: dict[str, Any]) -> Any:
        from openai import OpenAI

        return OpenAI(
            base_url=llm_cfg["model_server"],
            api_key=llm_cfg.get("api_key", "EMPTY"),
        )

    def register_tool(
        self,
        name: str,
        handler: Callable[[SubTask, ReasoningContext, int], str],
    ) -> None:
        """Register a new tool handler without changing the DFS loop."""
        self.tool_handlers[name] = handler

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_item(
        self,
        item: dict[str, Any],
        data_root: str | Path | None = None,
        task_type: str | None = None,
    ) -> str:
        """Process one TRIDENT-style item and return a submission response."""
        inferred_task = self._infer_task_type(item, task_type)
        question = self._extract_question(item, inferred_task)
        media_paths = self._resolve_item_media(item, data_root)
        media_type = self._infer_media_type(item, media_paths)
        options_text = self._format_options(item)
        item_id = str(
            item.get("question_id")
            or item.get("sample_id")
            or item.get("id")
            or ""
        )

        ctx = ReasoningContext(
            question=question,
            task_type=inferred_task,
            media_type=media_type,
            media_paths=media_paths,
            options_text=options_text,
            item_id=item_id,
            original_item=item,
            original_media_type=media_type,
            original_media_paths=list(media_paths),
        )

        try:
            raw = self._reason(ctx, depth=0)
            return self._normalize_response(raw, inferred_task)
        finally:
            self._cleanup_temps()

    # ------------------------------------------------------------------
    # Recursive DFS reasoning
    # ------------------------------------------------------------------

    def _reason(self, ctx: ReasoningContext, depth: int = 0) -> str:
        if depth >= self.config.max_depth:
            return self._direct_answer(ctx, depth)

        thinking = self._think(ctx, depth)
        decision, subtasks, analysis = self._parse_thinking(thinking)
        if depth == 0 and ctx.task_type == "typeb_oeq" and (decision == "DIRECT" or not subtasks):
            decision = "DECOMPOSE"
            subtasks = self._default_typeb_initial_subtasks()
            analysis = (
                analysis
                or "Forced initial decomposition for typeb_oeq so visible video evidence is gathered before synthesis."
            )
        self._log(ctx.item_id, f"think_d{depth}", f"{decision} {len(subtasks)} tasks", thinking)

        if decision == "DIRECT" or not subtasks:
            return self._direct_answer(ctx, depth)

        accumulated = list(ctx.accumulated_results)
        if analysis:
            seed = SubTask(
                task_id=0,
                role="planner",
                objective="Planning analysis",
                focus="high-level evidence needs",
                task_type="reasoning",
                media_spec="none",
            )
            accumulated.append(SubTaskResult(seed, analysis, depth))

        if self.config.enable_reflection and not any(t.task_type == "reflection" for t in subtasks):
            max_id = max((t.task_id for t in subtasks), default=0)
            subtasks.append(
                SubTask(
                    task_id=max_id + 1,
                    role="forensic reviewer",
                    objective="Review evidence for false positives, missed artifacts, and output-format risk",
                    focus="unsupported artifact claims and final answer format",
                    task_type="reflection",
                    media_spec="none",
                )
            )

        for subtask in subtasks:
            handler = self.tool_handlers.get(subtask.task_type)
            if not handler:
                handler = self._execute_leaf_task

            result_text = handler(subtask, self._child_context(ctx, subtask, accumulated), depth + 1)
            sub_result = SubTaskResult(task=subtask, result=result_text, depth=depth + 1)
            accumulated.append(sub_result)
            self._log(ctx.item_id, f"subtask_d{depth+1}_{subtask.task_id}", subtask.objective, result_text)

        answer = self._synthesize(ctx, accumulated, depth)
        self._log(ctx.item_id, f"synthesize_d{depth}", "SYNTHESIZE", answer)
        return answer

    def _think(self, ctx: ReasoningContext, depth: int) -> str:
        depth_guide = DEPTH_GUIDANCE.get(
            min(depth, max(DEPTH_GUIDANCE)),
            DEPTH_GUIDANCE[max(DEPTH_GUIDANCE)],
        )
        acc_section = ""
        if ctx.accumulated_results:
            acc_section = f"=== PREVIOUS ANALYSIS ===\n{ctx.accumulated_text}"

        system = THINKING_SYSTEM.format(max_subtasks=self.config.max_subtasks_per_level)
        user = THINKING_USER_TEMPLATE.format(
            depth=depth,
            max_depth=self.config.max_depth,
            depth_guidance=depth_guide,
            task_type=ctx.task_type,
            output_rules=self._output_rules(ctx.task_type),
            media_type=ctx.media_type,
            num_media=len(ctx.media_paths),
            media_description=self._media_description(ctx.media_paths),
            question=ctx.task_description,
            options_text=ctx.options_text or "(none)",
            accumulated_section=acc_section,
        )
        return self._call_llm(system, [{"type": "text", "text": user}], self.config.thinking_max_tokens)

    def _parse_thinking(self, output: str) -> tuple[str, list[SubTask], str]:
        decision_match = re.search(
            r"<decision>\s*(DECOMPOSE|DIRECT)\s*</decision>",
            output,
            re.IGNORECASE,
        )
        decision = decision_match.group(1).upper() if decision_match else "DIRECT"

        analysis_match = re.search(r"<analysis>(.*?)</analysis>", output, re.DOTALL | re.IGNORECASE)
        analysis = analysis_match.group(1).strip() if analysis_match else ""

        if decision != "DECOMPOSE":
            return decision, [], analysis

        allowed = set(self.config.allowed_tools)
        subtasks: list[SubTask] = []
        for idx, match in enumerate(re.finditer(r"<task>(.*?)</task>", output, re.DOTALL | re.IGNORECASE), start=1):
            text = match.group(1)
            task_type = self._field(text, "type", "visual").lower().strip()
            if task_type not in allowed:
                task_type = "visual"
            subtasks.append(
                SubTask(
                    task_id=idx,
                    role=self._field(text, "role", "forensic analyst"),
                    objective=self._field(text, "objective", "inspect the media for artifacts"),
                    focus=self._field(text, "focus", "visible forensic evidence"),
                    task_type=task_type,
                    media_spec=self._field(text, "media", "all").lower(),
                )
            )

        heavy_count = 0
        filtered: list[SubTask] = []
        light_tools = {"temporal_ground", "frame_selection", "cut_clip", "image_zoom", "option_analysis", "reflection"}
        for task in subtasks:
            if task.task_type in light_tools:
                filtered.append(task)
            elif heavy_count < self.config.max_subtasks_per_level:
                filtered.append(task)
                heavy_count += 1
        return decision, filtered, analysis

    @staticmethod
    def _default_typeb_initial_subtasks() -> list[SubTask]:
        return [
            SubTask(
                task_id=1,
                role="visual forensic analyst",
                objective="Inspect the video for visible manipulation artifacts and authenticity cues before choosing the final Type-B label",
                focus="texture, blending boundaries, lighting, shadows, anatomy, objects, background, and compression-like artifacts",
                task_type="visual",
                media_spec="all",
            ),
            SubTask(
                task_id=2,
                role="temporal consistency analyst",
                objective="Check frame-to-frame motion consistency before choosing the final Type-B label",
                focus="warping, flicker, jitter, ghosting, gaze/blink behavior, body/head movement, and object stability",
                task_type="temporal_ground",
                media_spec="all",
            ),
        ]

    @staticmethod
    def _field(text: str, name: str, default: str = "") -> str:
        match = re.search(rf"{name}\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        return match.group(1).strip() if match else default

    def _child_context(
        self,
        ctx: ReasoningContext,
        task: SubTask,
        accumulated: list[SubTaskResult],
    ) -> ReasoningContext:
        media_paths = self._resolve_media(task.media_spec, ctx.media_paths)
        return ReasoningContext(
            question=ctx.question,
            task_type=ctx.task_type,
            media_type=ctx.media_type if media_paths else "none",
            media_paths=media_paths,
            options_text=ctx.options_text,
            item_id=ctx.item_id,
            original_item=ctx.original_item,
            current_task=task,
            accumulated_results=list(accumulated),
            original_media_type=ctx.original_media_type or ctx.media_type,
            original_media_paths=ctx.original_media_paths or ctx.media_paths,
        )

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _execute_leaf_task(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        return self._direct_answer(ctx, depth)

    def _direct_answer(self, ctx: ReasoningContext, depth: int) -> str:
        if ctx.current_task:
            task = ctx.current_task
            system = SUBTASK_SYSTEM_TEMPLATE.format(
                role=task.role,
                objective=task.objective,
                focus=task.focus,
            )
            user = SUBTASK_USER_TEMPLATE.format(
                accumulated_context=ctx.accumulated_text,
                question=ctx.question,
                options_text=ctx.options_text or "(none)",
                objective=task.objective,
                focus=task.focus,
            )
            max_tokens = self.config.subtask_max_tokens
        else:
            system = DIRECT_SYSTEM.get(ctx.media_type, DIRECT_SYSTEM["text"])
            acc_section = ""
            if ctx.accumulated_results:
                acc_section = f"=== ANALYSIS RESULTS ===\n{ctx.accumulated_text}\n\n"
            user = DIRECT_USER_TEMPLATE.format(
                accumulated_context_section=acc_section,
                output_rules=self._output_rules(ctx.task_type),
                question=ctx.question,
                options_text=ctx.options_text or "(none)",
            )
            max_tokens = self.config.direct_max_tokens

        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(system, content, max_tokens)

    def _execute_temporal_ground(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = TEMPORAL_GROUND_USER_TEMPLATE.format(
            objective=task.objective,
            focus=task.focus,
            question=ctx.question,
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(TEMPORAL_GROUND_SYSTEM, content, self.config.subtask_max_tokens)

    def _execute_frame_selection(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = FRAME_SELECTION_USER_TEMPLATE.format(
            objective=task.objective,
            focus=task.focus,
            question=ctx.question,
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(FRAME_SELECTION_SYSTEM, content, self.config.subtask_max_tokens)

    def _execute_cut_clip(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = CUT_CLIP_USER_TEMPLATE.format(
            objective=task.objective,
            focus=task.focus,
            question=ctx.question,
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(CUT_CLIP_SYSTEM, content, self.config.subtask_max_tokens)

    def _execute_image_zoom(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        media_paths = ctx.media_paths or ctx.original_media_paths
        image_paths = [p for p in media_paths if Path(p).suffix.lower() in self._IMAGE_EXTS]
        if not image_paths:
            return (
                "image_zoom requested, but no image file is available. For video, "
                "use temporal_ground or frame_selection to focus the inspection."
            )

        bbox = self._parse_bbox(task.focus)
        if not bbox:
            return "image_zoom requested, but focus does not contain a valid bbox x1,y1,x2,y2 in 0-1000 coordinates."

        try:
            from PIL import Image

            src = image_paths[0]
            img = Image.open(src).convert("RGB")
            width, height = img.size
            x1, y1, x2, y2 = bbox
            crop_box = (
                max(0, min(width, int(width * x1 / 1000))),
                max(0, min(height, int(height * y1 / 1000))),
                max(0, min(width, int(width * x2 / 1000))),
                max(0, min(height, int(height * y2 / 1000))),
            )
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                return f"Invalid crop box derived from focus={task.focus!r}."

            suffix = Path(src).suffix or ".jpg"
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False).name
            img.crop(crop_box).save(tmp, quality=95)
            self._temp_files.append(tmp)

            zoom_task = SubTask(
                task_id=task.task_id,
                role=task.role,
                objective=f"Inspect zoomed crop for: {task.objective}",
                focus=task.focus,
                task_type="visual",
                media_spec="all",
            )
            zoom_ctx = ReasoningContext(
                question=ctx.question,
                task_type=ctx.task_type,
                media_type="image",
                media_paths=[tmp],
                options_text=ctx.options_text,
                item_id=ctx.item_id,
                original_item=ctx.original_item,
                current_task=zoom_task,
                accumulated_results=ctx.accumulated_results,
                original_media_type=ctx.original_media_type,
                original_media_paths=ctx.original_media_paths,
            )
            return self._direct_answer(zoom_ctx, depth)
        except Exception as exc:
            return f"image_zoom failed: {exc}"

    def _execute_option_analysis(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = OPTION_ANALYSIS_USER_TEMPLATE.format(
            accumulated_context=ctx.accumulated_text,
            question=ctx.question,
            options_text=ctx.options_text or "(none)",
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(OPTION_ANALYSIS_SYSTEM, content, self.config.subtask_max_tokens)

    def _execute_reflection(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = REFLECTION_USER_TEMPLATE.format(
            accumulated_context=ctx.accumulated_text,
            question=ctx.question,
            output_rules=self._output_rules(ctx.task_type),
        )
        return self._call_llm(
            REFLECTION_SYSTEM,
            [{"type": "text", "text": user}],
            self.config.subtask_max_tokens,
        )

    def _synthesize(self, ctx: ReasoningContext, results: list[SubTaskResult], depth: int) -> str:
        analysis = []
        for result in results:
            analysis.append(
                f"--- Analysis #{result.task.task_id}: {result.task.objective} "
                f"({result.task.task_type}) ---\n{result.result}"
            )
        user = SYNTHESIS_USER_TEMPLATE.format(
            analysis_results="\n\n".join(analysis),
            output_rules=self._output_rules(ctx.task_type),
            question=ctx.question,
            options_text=ctx.options_text or "(none)",
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(SYNTHESIS_SYSTEM, content, self.config.synthesis_max_tokens)

    # ------------------------------------------------------------------
    # Input and output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_task_type(item: dict[str, Any], task_type: str | None) -> str:
        if task_type:
            return task_type
        raw = str(item.get("task_type") or item.get("task") or "").lower()
        if raw in {"typeb_oeq", "typea_oeq", "mcq", "tfq"}:
            return raw
        if item.get("question_id"):
            return "mcq" if item.get("options") else "tfq"
        return "typeb_oeq"

    @staticmethod
    def _extract_question(item: dict[str, Any], task_type: str) -> str:
        for key in ("question", "prompt", "Q"):
            if item.get(key):
                return str(item[key])
        if task_type == "typea_oeq":
            return "Describe the visible manipulation artifacts in this sample."
        if task_type == "typeb_oeq":
            return "Decide whether this sample is authentic or manipulated and explain visible evidence."
        return "Answer the artifact question for the supplied media."

    def _resolve_item_media(self, item: dict[str, Any], data_root: str | Path | None) -> list[str]:
        raw_paths = item.get("media_paths") or item.get("media_path") or item.get("fake_path") or []
        if isinstance(raw_paths, (str, Path)):
            raw_paths = [raw_paths]
        root = Path(data_root).resolve() if data_root else None
        paths: list[str] = []
        for raw in raw_paths:
            path = Path(raw)
            if not path.is_absolute() and root is not None:
                path = root / path
            paths.append(str(path))
        return paths

    def _infer_media_type(self, item: dict[str, Any], media_paths: list[str]) -> str:
        raw = str(item.get("modality") or "").lower()
        if raw in {"vid", "video"}:
            return "video"
        if raw in {"img", "image"}:
            return "image"
        if not media_paths:
            return "none"
        suffix = Path(media_paths[0]).suffix.lower()
        if suffix in self._VIDEO_EXTS:
            return "video"
        if suffix in self._IMAGE_EXTS:
            return "image"
        return "none"

    @staticmethod
    def _format_options(item: dict[str, Any]) -> str:
        options = item.get("options")
        if isinstance(options, dict):
            return "\n".join(f"{k}: {v}" for k, v in options.items())
        if isinstance(options, list):
            lines = []
            for idx, value in enumerate(options):
                label = chr(ord("A") + idx)
                lines.append(f"{label}: {value}")
            return "\n".join(lines)
        lines = []
        for key in sorted(item):
            if re.fullmatch(r"[A-E]|O\d+", str(key)):
                lines.append(f"{key}: {item[key]}")
        return "\n".join(lines)

    def _normalize_response(self, text: str, task_type: str) -> str:
        task_type = task_type.lower()
        stripped = (text or "").strip()
        visible = self._strip_thinking(stripped)
        target = visible or stripped

        if task_type == "tfq":
            matches = re.findall(r"\b(true|false)\b", target, re.IGNORECASE)
            if not matches and target != stripped:
                matches = re.findall(r"\b(true|false)\b", stripped, re.IGNORECASE)
            return matches[-1].title() if matches else "False"

        if task_type == "mcq":
            letters = []
            tail = "\n".join(target.splitlines()[-3:]).upper()
            for match in re.finditer(r"\b([A-E])\b", tail):
                letter = match.group(1)
                if letter not in letters:
                    letters.append(letter)
            return ",".join(letters) if letters else "A"

        if task_type == "typeb_oeq":
            label_match = re.search(
                r"(?im)^\s*(?:\d+\)\s*)?(Likely Authentic|Likely Manipulated)\.?",
                target,
            )
            if label_match:
                raw_label = label_match.group(1).lower()
                label = "Likely Authentic." if "authentic" in raw_label else "Likely Manipulated."
                body = (
                    target[: label_match.start()]
                    + target[label_match.end() :]
                ).strip()
            else:
                label = "Likely Manipulated." if "manipulated" in target.lower() else "Likely Authentic."
                body = target
            return f"{label}\n{body}".strip()

        return target

    @staticmethod
    def _strip_thinking(text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        end_tag = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
        if end_tag:
            cleaned = cleaned[end_tag.end() :].strip()
        start_tag = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
        if start_tag:
            cleaned = cleaned[: start_tag.start()].strip()
        return cleaned

    @staticmethod
    def _output_rules(task_type: str) -> str:
        return TASK_OUTPUT_RULES.get(task_type.lower(), TASK_OUTPUT_RULES["typeb_oeq"])

    # ------------------------------------------------------------------
    # Media helpers
    # ------------------------------------------------------------------

    def _resolve_media(self, spec: str, all_paths: list[str]) -> list[str]:
        if not all_paths:
            return []
        value = (spec or "all").strip().lower()
        if value == "none":
            return []
        if value == "all":
            return list(all_paths)
        if value == "first":
            return all_paths[:1]
        if value == "last":
            return all_paths[-1:]
        try:
            indices = [int(part.strip()) for part in value.split(",")]
            return [all_paths[idx] for idx in indices if 0 <= idx < len(all_paths)]
        except Exception:
            return list(all_paths)

    def _media_description(self, paths: list[str]) -> str:
        if not paths:
            return "No media files."
        return "\n".join(f"[{idx}] {Path(path).name}" for idx, path in enumerate(paths[:10]))

    def _content_with_media(self, text: str, media_type: str, paths: list[str]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for path in paths:
            suffix = Path(path).suffix.lower()
            if suffix in self._IMAGE_EXTS or (media_type == "image" and suffix not in self._VIDEO_EXTS):
                resized, is_temp = self._resize_image(path)
                content.append({"type": "image_url", "image_url": {"url": f"file://{resized}"}})
                if is_temp:
                    self._temp_files.append(resized)
            elif suffix in self._VIDEO_EXTS or media_type == "video":
                fps, max_pixels = self._compute_video_fps(path)
                content.append(
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": f"file://{path}",
                            "fps": fps,
                            "max_pixels": max_pixels,
                        },
                    }
                )
        content.append({"type": "text", "text": text})
        return content

    def _compute_video_fps(self, video_path: str) -> tuple[float, int]:
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return 1.0, 360 * 640
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            duration = frames / native_fps if native_fps > 0 else 0.0
        except Exception:
            return 1.0, 360 * 640

        if duration <= 0:
            return 1.0, 360 * 640
        fps = self.config.video_target_frames / duration
        fps = max(0.5, min(4.0, fps))
        max_pixels = 480 * 854 if duration <= 6 else 360 * 640
        return round(fps, 2), max_pixels

    def _resize_image(self, path: str) -> tuple[str, bool]:
        try:
            from PIL import Image

            img = Image.open(path)
            width, height = img.size
            max_size = self.config.image_max_size
            if width <= max_size and height <= max_size:
                return path, False
            ratio = min(max_size / width, max_size / height)
            resized = img.resize((int(width * ratio), int(height * ratio)), Image.LANCZOS)
            tmp = tempfile.NamedTemporaryFile(suffix=Path(path).suffix or ".jpg", delete=False).name
            resized.save(tmp, quality=95)
            return tmp, True
        except Exception:
            return path, False

    @staticmethod
    def _parse_bbox(focus: str) -> list[float] | None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", focus or "")
        if len(nums) < 4:
            return None
        values = [float(num) for num in nums[:4]]
        if any(math.isnan(v) for v in values):
            return None
        return values

    def _cleanup_temps(self) -> None:
        for path in self._temp_files:
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except Exception:
                pass
        self._temp_files = []

    # ------------------------------------------------------------------
    # LLM and logging
    # ------------------------------------------------------------------

    def _call_llm(self, system: str, user_content: list[dict[str, Any]], max_tokens: int = 512) -> str:
        self._last_llm_media_summary = self._summarize_user_content(user_content)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            **self.generate_cfg,
        )
        text = ""
        for chunk in stream:
            try:
                delta = chunk.choices[0].delta.content
            except Exception:
                delta = None
            if delta:
                text += delta
        return self._strip_thinking(text)

    def _log(self, item_id: str, stage: str, summary: str, output: str) -> None:
        record = {
            "item_id": item_id,
            "stage": stage,
            "summary": summary[:300],
            "output": output,
        }
        if self._last_llm_media_summary is not None:
            record["media"] = self._last_llm_media_summary
            self._last_llm_media_summary = None
        self.stage_log.append(record)
        if self.stage_log_path:
            try:
                Path(self.stage_log_path).write_text(
                    json.dumps(self.stage_log, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    @staticmethod
    def _summarize_user_content(content: list[dict[str, Any]]) -> dict[str, Any]:
        summary = {
            "image_url": 0,
            "video_url": 0,
            "text": 0,
            "paths": [],
        }
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in {"image_url", "video_url", "text"}:
                summary[item_type] += 1
            if item_type == "image_url":
                url = (item.get("image_url") or {}).get("url")
            elif item_type == "video_url":
                url = (item.get("video_url") or {}).get("url")
            else:
                url = None
            if isinstance(url, str):
                summary["paths"].append(url.replace("file://", ""))
        return summary
