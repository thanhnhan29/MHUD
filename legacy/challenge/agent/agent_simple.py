"""One-shot TRIDENT video agent.

This agent intentionally does not do DFS.  Each item is answered with exactly
one LLM/VLM call, then normalized for the official submission format.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

try:
    from .prompt_simple import mcq_option_check_prompt, system_prompt, user_prompt
except ImportError:  # pragma: no cover - loose script import support
    from prompt_simple import mcq_option_check_prompt, system_prompt, user_prompt

try:
    from starter_kit.runtime.text import strip_modality_tags
except Exception:  # pragma: no cover - standalone fallback
    def strip_modality_tags(text: str) -> str:
        return re.sub(r"</?(?:video|image|audio)>", "", text or "", flags=re.IGNORECASE).strip()


class SimpleVideoAgent:
    _VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

    def __init__(
        self,
        llm_cfg: dict[str, Any],
        *,
        custom_client: Any = None,
        video_target_frames: int = 16,
        image_max_size: int = 1280,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.model_name = llm_cfg["model"]
        self.generate_cfg = llm_cfg.get("generate_cfg", {})
        self.client = custom_client or self._build_openai_client(llm_cfg)
        self.video_target_frames = video_target_frames
        self.image_max_size = image_max_size
        self.last_trace: dict[str, Any] = {}

    @staticmethod
    def _build_openai_client(llm_cfg: dict[str, Any]) -> Any:
        from openai import OpenAI

        return OpenAI(
            base_url=llm_cfg["model_server"],
            api_key=llm_cfg.get("api_key", "EMPTY"),
        )

    def process_item(
        self,
        item: dict[str, Any],
        data_root: str | Path | None = None,
        task_type: str | None = None,
    ) -> str:
        task = (task_type or item.get("task_type") or self._infer_task_type(item)).lower()
        media_paths = self._resolve_media_paths(item, data_root)
        question = self._question_text(item, task)
        options_text = self._format_options(item)
        system_text = str(item.get("system_hint") or "").strip() or system_prompt()

        if task == "mcq" and str(item.get("mcq_mode") or "").lower() == "tf_checks":
            return self._process_mcq_tf_checks(item, question, media_paths, system_prompt())

        if item.get("use_baseline_prompt", False) and item.get("prompt"):
            prompt_text = strip_modality_tags(str(item.get("prompt") or "")).strip()
        else:
            prompt_text = user_prompt(task, question, options_text)
        content = self._content_with_media(prompt_text, media_paths)

        raw = self._call_llm(system_text, content, self._max_tokens(task))
        response = self._normalize_response(raw, task)
        self.last_trace = {
            "task_type": task,
            "media_paths": media_paths,
            "question": question,
            "options": options_text,
            "prompt": prompt_text,
            "system_hint": system_text,
            "raw_response": raw,
            "response": response,
        }
        return response

    def _call_llm(self, system: str, user_content: list[dict[str, Any]], max_tokens: int) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
        result = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            stream=False,
            **self.generate_cfg,
        )
        try:
            content = result.choices[0].message.content
        except Exception:
            chunks = []
            for chunk in result:
                try:
                    delta = chunk.choices[0].delta.content
                except Exception:
                    delta = None
                if delta:
                    chunks.append(delta)
            content = "".join(chunks)
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
        return self._strip_thinking(str(content or ""))

    def _content_with_media(self, text: str, paths: list[str]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for path in paths:
            suffix = Path(path).suffix.lower()
            if suffix in self._VIDEO_EXTS:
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
            elif suffix in self._IMAGE_EXTS:
                content.append({"type": "image_url", "image_url": {"url": f"file://{path}"}})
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
        fps = max(0.2, min(2.0, self.video_target_frames / duration))
        return fps, 360 * 640

    @staticmethod
    def _infer_task_type(item: dict[str, Any]) -> str:
        raw = str(item.get("question_type") or "").lower()
        if item.get("options"):
            return "mcq"
        if item.get("question_id"):
            return "tfq"
        if raw in {"typea_oeq", "typeb_oeq", "mcq", "tfq"}:
            return raw
        return "typeb_oeq"

    @staticmethod
    def _question_text(item: dict[str, Any], task_type: str) -> str:
        if task_type in {"typea_oeq", "typeb_oeq"}:
            return str(item.get("prompt") or item.get("question") or "")
        return str(item.get("question") or item.get("prompt") or "")

    @staticmethod
    def _format_options(item: dict[str, Any]) -> str:
        options = item.get("options")
        if isinstance(options, dict):
            return "\n".join(f"{key}. {value}" for key, value in options.items())
        if isinstance(options, list):
            lines = [f"{chr(ord('A') + idx)}. {value}" for idx, value in enumerate(options)]
            return "\n".join(lines)
        return ""

    @staticmethod
    def _resolve_media_paths(item: dict[str, Any], data_root: str | Path | None) -> list[str]:
        raw = item.get("media_path") or item.get("media_paths")
        values = raw if isinstance(raw, list) else [raw]
        root = Path(data_root).expanduser() if data_root else None
        paths: list[str] = []
        for value in values:
            if not value:
                continue
            path = Path(str(value)).expanduser()
            if not path.is_absolute() and root is not None:
                path = root / path
            paths.append(os.path.abspath(path))
        return paths

    def _process_mcq_tf_checks(
        self,
        item: dict[str, Any],
        question: str,
        media_paths: list[str],
        system_text: str,
    ) -> str:
        options = self._option_items(item)
        checks: list[dict[str, Any]] = []
        selected: list[str] = []

        for letter, option_text in options:
            prompt_text = mcq_option_check_prompt(question, letter, option_text)
            content = self._content_with_media(prompt_text, media_paths)
            raw = self._call_llm(system_text, content, 8)
            answer = self._normalize_option_check(raw)
            checks.append(
                {
                    "letter": letter,
                    "option": option_text,
                    "raw_response": raw,
                    "answer": answer,
                    "prompt": prompt_text,
                }
            )
            if answer is True:
                selected.append(letter)

        response = ",".join(selected) if selected else "E"
        self.last_trace = {
            "task_type": "mcq",
            "mode": "tf_checks",
            "media_paths": media_paths,
            "question": question,
            "options": self._format_options(item),
            "system_hint": system_text,
            "mcq_option_checks": checks,
            "raw_response": "\n".join(f"{row['letter']}: {row['raw_response']}" for row in checks),
            "response": response,
        }
        return response

    def _option_items(self, item: dict[str, Any]) -> list[tuple[str, str]]:
        options = item.get("options")
        if isinstance(options, dict):
            out = []
            for key, value in options.items():
                letter = str(key).strip().upper()
                if letter in {"A", "B", "C", "D"}:
                    out.append((letter, str(value)))
            if out:
                return sorted(out)

        if isinstance(options, list):
            return [
                (chr(ord("A") + idx), str(value))
                for idx, value in enumerate(options[:4])
            ]

        text = str(item.get("question") or item.get("prompt") or "")
        parsed = []
        for match in re.finditer(r"(?m)^\s*([A-D])[\).:]\s*(.+?)\s*$", text):
            parsed.append((match.group(1).upper(), match.group(2).strip()))
        return parsed

    @staticmethod
    def _normalize_option_check(text: str) -> bool:
        matches = re.findall(r"\b(true|false|yes|no)\b", text or "", flags=re.IGNORECASE)
        if not matches:
            return False
        last = matches[-1].lower()
        return last in {"true", "yes"}

    @staticmethod
    def _strip_thinking(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
        end_tag = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
        if end_tag:
            cleaned = cleaned[end_tag.end() :].strip()
        return cleaned

    @staticmethod
    def _max_tokens(task_type: str) -> int:
        if task_type in {"mcq", "tfq"}:
            return 32
        if task_type == "typeb_oeq":
            return 256
        return 384

    def _normalize_response(self, text: str, task_type: str) -> str:
        target = (text or "").strip()
        task = task_type.lower()

        if task == "tfq":
            matches = re.findall(r"\b(true|false)\b", target, flags=re.IGNORECASE)
            return matches[-1].title() if matches else "False"

        if task == "mcq":
            letters: list[str] = []
            for match in re.finditer(r"\b([A-E])\b", target.upper()):
                letter = match.group(1)
                if letter not in letters:
                    letters.append(letter)
            non_e = [letter for letter in letters if letter != "E"]
            if non_e:
                return ",".join(non_e)
            if "E" in letters:
                return "E"
            return "E"

        if task == "typeb_oeq":
            label_match = re.search(r"(?i)\bLikely\s+(Authentic|Manipulated)\.?", target)
            if label_match:
                label = f"Likely {label_match.group(1).title()}."
                body = (target[: label_match.start()] + target[label_match.end() :]).strip()
            else:
                label = "Likely Manipulated." if "manipulated" in target.lower() else "Likely Authentic."
                body = target
            if not body:
                body = "Observed artifacts: None clearly observed."
            return f"{label}\n{body}".strip()

        return target or "Observed artifacts: None clearly observed."
