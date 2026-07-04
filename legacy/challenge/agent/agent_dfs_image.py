"""Image-specialized DFS agent for TRIDENT."""

from __future__ import annotations

import json
import re
from typing import Any

try:
    from . import prompt_dfs_image as image_prompts
    from .agent_dfs import DeepfakeDFSAgent, ReasoningContext, SubTask, SubTaskResult
    from .config_dfs import DFSAgentConfig
except ImportError:  # pragma: no cover - loose script import support
    import prompt_dfs_image as image_prompts
    from agent_dfs import DeepfakeDFSAgent, ReasoningContext, SubTask, SubTaskResult
    from config_dfs import DFSAgentConfig


IMAGE_ALLOWED_TOOLS = (
    "visual",
    "reasoning",
    "image_zoom",
    "image_forensic_hint",
    "option_analysis",
    "reflection",
)


class DeepfakeDFSImageAgent(DeepfakeDFSAgent):
    """DFS agent that keeps the base media/LLM machinery but uses image prompts."""

    def __init__(
        self,
        llm_cfg: dict[str, Any],
        config: DFSAgentConfig | dict[str, Any] | None = None,
        custom_client: Any = None,
    ) -> None:
        super().__init__(llm_cfg, config=config, custom_client=custom_client)
        requested = tuple(tool for tool in self.config.allowed_tools if tool in IMAGE_ALLOWED_TOOLS)
        enabled = requested or IMAGE_ALLOWED_TOOLS
        if "image_forensic_hint" not in enabled:
            enabled = (*enabled, "image_forensic_hint")
        self.config.allowed_tools = enabled
        self.tool_handlers = {
            "visual": self._execute_leaf_task,
            "reasoning": self._execute_leaf_task,
            "image_zoom": self._execute_image_zoom,
            "image_forensic_hint": self._execute_image_forensic_hint,
            "option_analysis": self._execute_option_analysis,
            "reflection": self._execute_reflection,
        }
        self._forced_typeb_label: str | None = None

    def process_item(
        self,
        item: dict[str, Any],
        data_root: str | None = None,
        task_type: str | None = None,
    ) -> str:
        inferred_task = self._infer_task_type(item, task_type)
        self._forced_typeb_label = self._extract_forced_typeb_label(item) if inferred_task == "typeb_oeq" else None
        try:
            response = super().process_item(item, data_root=data_root, task_type=task_type)
            if inferred_task == "typeb_oeq" and self._forced_typeb_label:
                return self._force_typeb_label(response, self._forced_typeb_label)
            return response
        finally:
            self._forced_typeb_label = None

    def _reason(self, ctx: ReasoningContext, depth: int = 0) -> str:
        if depth >= self.config.max_depth:
            return self._direct_answer(ctx, depth)

        thinking = self._think(ctx, depth)
        decision, subtasks, analysis = self._parse_thinking(thinking)
        if depth == 0 and ctx.task_type == "mcq":
            decision = "DECOMPOSE"
            subtasks = self._default_mcq_initial_subtasks(ctx)
            analysis = analysis or "Forced MCQ decomposition: first identify the likely manipulation, then verify each non-E option."
        if depth == 0 and ctx.task_type in {"typeb_oeq", "typea_oeq"} and (decision == "DIRECT" or not subtasks):
            decision = "DECOMPOSE"
            subtasks = self._default_oeq_initial_subtasks(ctx.task_type)
            analysis = analysis or "Forced initial decomposition so visible image evidence is gathered before synthesis."
        self._log(ctx.item_id, f"think_d{depth}", f"{decision} {len(subtasks)} tasks", thinking)

        if decision == "DIRECT" or not subtasks:
            return self._direct_answer(ctx, depth)

        accumulated = list(ctx.accumulated_results)
        if analysis:
            seed = SubTask(
                task_id=0,
                role="planner",
                objective="Planning analysis",
                focus="high-level image evidence needs",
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
                    objective="Review image evidence for false positives, missed artifacts, location mistakes, and output-format risk",
                    focus="unsupported artifact claims and final answer format",
                    task_type="reflection",
                    media_spec="none",
                )
            )

        for subtask in subtasks:
            handler = self.tool_handlers.get(subtask.task_type) or self._execute_leaf_task
            result_text = handler(subtask, self._child_context(ctx, subtask, accumulated), depth + 1)
            sub_result = SubTaskResult(task=subtask, result=result_text, depth=depth + 1)
            accumulated.append(sub_result)
            self._log(ctx.item_id, f"subtask_d{depth+1}_{subtask.task_id}", subtask.objective, result_text)

        answer = self._synthesize(ctx, accumulated, depth)
        self._log(ctx.item_id, f"synthesize_d{depth}", "SYNTHESIZE", answer)
        return answer

    def _think(self, ctx: ReasoningContext, depth: int) -> str:
        depth_guide = image_prompts.DEPTH_GUIDANCE.get(
            min(depth, max(image_prompts.DEPTH_GUIDANCE)),
            image_prompts.DEPTH_GUIDANCE[max(image_prompts.DEPTH_GUIDANCE)],
        )
        acc_section = ""
        if ctx.accumulated_results:
            acc_section = f"=== PREVIOUS ANALYSIS ===\n{ctx.accumulated_text}"

        system = image_prompts.THINKING_SYSTEM.format(max_subtasks=self.config.max_subtasks_per_level)
        user = image_prompts.THINKING_USER_TEMPLATE.format(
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

    def _direct_answer(self, ctx: ReasoningContext, depth: int) -> str:
        if ctx.current_task:
            task = ctx.current_task
            system = image_prompts.SUBTASK_SYSTEM_TEMPLATE.format(
                role=task.role,
                objective=task.objective,
                focus=task.focus,
            )
            user = image_prompts.SUBTASK_USER_TEMPLATE.format(
                accumulated_context=ctx.accumulated_text,
                question=ctx.question,
                options_text=ctx.options_text or "(none)",
                objective=task.objective,
                focus=task.focus,
            )
            max_tokens = self.config.subtask_max_tokens
        else:
            system = image_prompts.DIRECT_SYSTEM.get(ctx.media_type, image_prompts.DIRECT_SYSTEM["text"])
            acc_section = ""
            if ctx.accumulated_results:
                acc_section = f"=== ANALYSIS RESULTS ===\n{ctx.accumulated_text}\n\n"
            user = image_prompts.DIRECT_USER_TEMPLATE.format(
                accumulated_context_section=acc_section,
                output_rules=self._output_rules(ctx.task_type),
                question=ctx.question,
                options_text=ctx.options_text or "(none)",
            )
            max_tokens = self.config.direct_max_tokens

        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(system, content, max_tokens)

    def _execute_image_forensic_hint(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        hints = (
            ctx.original_item.get("image_forensic_hints")
            or ctx.original_item.get("detector_hints")
            or ctx.original_item.get("forensic_hints")
            or ctx.original_item.get("trufor_hint")
        )
        if not hints:
            return "No image detector hints were provided for this item."
        try:
            text = json.dumps(hints, ensure_ascii=False, sort_keys=True)
        except TypeError:
            text = str(hints)
        forced = self._extract_forced_typeb_label(ctx.original_item)
        if forced and ctx.task_type == "typeb_oeq":
            label = "Likely Manipulated" if forced == "fake" else "Likely Authentic"
            return (
                f"Authoritative image detector evidence: final Type-B label MUST be {label}. "
                "Use the image only to explain visible artifacts or lack of artifacts; do not change this label. "
                f"Hints={text[:1600]}"
            )
        return (
            "Image detector hint summary: use these detector cues as evidence when they align with the question. "
            f"Hints={text[:1600]}"
        )

    def _execute_option_analysis(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = image_prompts.OPTION_ANALYSIS_USER_TEMPLATE.format(
            accumulated_context=ctx.accumulated_text,
            question=ctx.question,
            options_text=ctx.options_text or "(none)",
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(image_prompts.OPTION_ANALYSIS_SYSTEM, content, self.config.subtask_max_tokens)

    def _execute_reflection(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
        user = image_prompts.REFLECTION_USER_TEMPLATE.format(
            accumulated_context=ctx.accumulated_text,
            question=ctx.question,
            output_rules=self._output_rules(ctx.task_type),
        )
        return self._call_llm(
            image_prompts.REFLECTION_SYSTEM,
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
        user = image_prompts.SYNTHESIS_USER_TEMPLATE.format(
            analysis_results="\n\n".join(analysis),
            output_rules=self._output_rules(ctx.task_type),
            question=ctx.question,
            options_text=ctx.options_text or "(none)",
        )
        content = self._content_with_media(user, ctx.media_type, ctx.media_paths)
        return self._call_llm(image_prompts.SYNTHESIS_SYSTEM, content, self.config.synthesis_max_tokens)

    def _normalize_response(self, text: str, task_type: str) -> str:
        normalized = super()._normalize_response(text, task_type)
        if task_type.lower() == "typeb_oeq" and self._forced_typeb_label:
            return self._force_typeb_label(normalized, self._forced_typeb_label)
        if task_type.lower() != "mcq":
            return normalized
        letters: list[str] = []
        for part in normalized.upper().split(","):
            letter = part.strip()
            if letter in {"A", "B", "C", "D", "E"} and letter not in letters:
                letters.append(letter)
        if "E" in letters and len(letters) > 1:
            letters = [letter for letter in letters if letter != "E"]
        return ",".join(letters) if letters else "E"

    @classmethod
    def _extract_forced_typeb_label(cls, item: dict[str, Any]) -> str | None:
        hints = (
            item.get("image_forensic_hints")
            or item.get("detector_hints")
            or item.get("forensic_hints")
            or item.get("trufor_hint")
        )
        if not isinstance(hints, dict):
            return None
        for key in ("prediction", "pred_text", "pred_label", "label", "detector_label", "omniaid_label"):
            label = cls._normalize_detector_label(hints.get(key))
            if label:
                return label
        label = cls._normalize_detector_label(hints.get("pred"))
        if label:
            return label
        return None

    @staticmethod
    def _normalize_detector_label(value: Any) -> str | None:
        if isinstance(value, bool):
            return "fake" if value else "real"
        if isinstance(value, (int, float)):
            if value == 1:
                return "fake"
            if value == 0:
                return "real"
            return None
        text = str(value or "").strip().lower()
        if not text:
            return None
        if text in {"fake", "manipulated", "ai", "synthetic", "generated", "likely manipulated"}:
            return "fake"
        if text in {"real", "authentic", "natural", "camera", "likely authentic"}:
            return "real"
        if "likely manipulated" in text or "fake" in text or "synthetic" in text:
            return "fake"
        if "likely authentic" in text or "real" in text or "authentic" in text:
            return "real"
        return None

    @staticmethod
    def _force_typeb_label(response: str, forced_label: str) -> str:
        label_line = "Likely Manipulated." if forced_label == "fake" else "Likely Authentic."
        lines = [line for line in str(response or "").splitlines()]
        body_lines = []
        skipped_label = False
        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if not skipped_label and (
                lower.startswith("likely authentic")
                or lower.startswith("likely manipulated")
                or lower.startswith("final label:")
            ):
                skipped_label = True
                continue
            body_lines.append(line)
        body = "\n".join(body_lines).strip()
        if not body:
            body = "Observed artifacts: None clearly observed."
        return f"{label_line}\n{body}".strip()

    @staticmethod
    def _default_oeq_initial_subtasks(task_type: str) -> list[SubTask]:
        if task_type == "typea_oeq":
            objective = "Inspect the manipulated image for the clearest visible artifacts before writing Type-A evidence"
        else:
            objective = "Inspect the image for visible manipulation artifacts and authenticity cues before choosing the Type-B label"
        return [
            SubTask(
                task_id=1,
                role="image forensic analyst",
                objective=objective,
                focus="quality artifacts: blur, blocks, noise, banding, color, blending, lighting, and texture",
                task_type="visual",
                media_spec="all",
            ),
            SubTask(
                task_id=2,
                role="semantic artifact analyst",
                objective="Inspect semantic plausibility and localized artifact evidence in the image",
                focus="anatomy, expressions, object integrity, text, reflections, shadows, contact, and background",
                task_type="visual",
                media_spec="all",
            ),
        ]

    @staticmethod
    def _default_mcq_initial_subtasks(ctx: ReasoningContext) -> list[SubTask]:
        tasks = [
            SubTask(
                task_id=1,
                role="global manipulation analyst",
                objective="Identify what appears manipulated in the image before evaluating the MCQ options",
                focus=(
                    "edited region(s), likely artifact families, and whether the question is asking "
                    "artifact presence or artifact location"
                ),
                task_type="visual",
                media_spec="all",
            )
        ]
        next_id = 2
        for letter, option in DeepfakeDFSImageAgent._parse_mcq_options(ctx.options_text):
            if letter == "E":
                continue
            tasks.append(
                SubTask(
                    task_id=next_id,
                    role="MCQ option verifier",
                    objective=f"Check whether option {letter} is supported",
                    focus=(
                        f"Option {letter}: {option}. Compare this option with the global manipulation hypothesis "
                        "and direct visible evidence in the image."
                    ),
                    task_type="visual",
                    media_spec="all",
                )
            )
            next_id += 1
        if len(tasks) == 1:
            tasks.append(
                SubTask(
                    task_id=2,
                    role="MCQ option evaluator",
                    objective="Evaluate all non-E options after the global manipulation analysis",
                    focus="Use the options in the prompt; select E only if every non-E option is unsupported.",
                    task_type="option_analysis",
                    media_spec="all",
                )
            )
        else:
            tasks.append(
                SubTask(
                    task_id=next_id,
                    role="MCQ evidence integrator",
                    objective="Compare option-check results and decide the supported non-E letters or exclusive E",
                    focus="E is exclusive and must be used only when all non-E option checks are NO.",
                    task_type="option_analysis",
                    media_spec="none",
                )
            )
        return tasks

    @staticmethod
    def _parse_mcq_options(options_text: str) -> list[tuple[str, str]]:
        options: list[tuple[str, str]] = []
        for raw in (options_text or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            match = re.match(r"^([A-E])\s*[:\.]\s*(.+)$", line, flags=re.IGNORECASE)
            if match:
                options.append((match.group(1).upper(), match.group(2).strip()))
        return options

    @staticmethod
    def _default_typeb_initial_subtasks() -> list[SubTask]:
        return DeepfakeDFSImageAgent._default_oeq_initial_subtasks("typeb_oeq")

    @staticmethod
    def _output_rules(task_type: str) -> str:
        return image_prompts.TASK_OUTPUT_RULES.get(task_type.lower(), image_prompts.TASK_OUTPUT_RULES["typeb_oeq"])
