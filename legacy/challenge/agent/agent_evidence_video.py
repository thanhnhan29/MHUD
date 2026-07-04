"""Evidence-guided TRIDENT video agent.

This agent is intentionally not DFS. It runs short independent evidence checks
for predefined artifact groups, then makes one final task-specific decision.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from .prompt_evidence_video import (
        EVIDENCE_ASPECTS,
        EVIDENCE_SYSTEM_PROMPT,
        EvidenceAspect,
        evidence_prompt,
        final_system_prompt,
        final_user_prompt,
    )
except ImportError:  # pragma: no cover - loose script import support
    from prompt_evidence_video import (
        EVIDENCE_ASPECTS,
        EVIDENCE_SYSTEM_PROMPT,
        EvidenceAspect,
        evidence_prompt,
        final_system_prompt,
        final_user_prompt,
    )

try:
    from starter_kit.runtime.text import strip_modality_tags
except Exception:  # pragma: no cover - standalone fallback
    def strip_modality_tags(text: str) -> str:
        return re.sub(r"</?(?:video|image|audio)>", "", text or "", flags=re.IGNORECASE).strip()


class EvidenceVideoAgent:
    _VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

    def __init__(
        self,
        llm_cfg: dict[str, Any],
        *,
        custom_client: Any = None,
        video_target_frames: int = 16,
        evidence_workers: int = 4,
        evidence_max_tokens: int = 256,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.model_name = llm_cfg["model"]
        self.generate_cfg = llm_cfg.get("generate_cfg", {})
        self.client = custom_client or self._build_openai_client(llm_cfg)
        self.video_target_frames = video_target_frames
        self.evidence_workers = max(1, int(evidence_workers))
        self.evidence_max_tokens = max(64, int(evidence_max_tokens))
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
        aspects = self._select_aspects(task, question, options_text, item)

        evidence_rows = self._run_evidence_checks(media_paths, question, aspects)
        evidence_text = self._format_evidence(evidence_rows)
        final_prompt = final_user_prompt(task, question, options_text, evidence_text)
        final_content = [{"type": "text", "text": final_prompt}]
        raw = self._call_llm(final_system_prompt(task), final_content, self._final_max_tokens(task))
        response = self._normalize_response(raw, task)
        self.last_trace = {
            "task_type": task,
            "media_paths": media_paths,
            "question": question,
            "options": options_text,
            "selected_aspects": [aspect.key for aspect in aspects],
            "evidence": evidence_rows,
            "evidence_text": evidence_text,
            "final_prompt": final_prompt,
            "raw_response": raw,
            "response": response,
        }
        return response

    def _run_evidence_checks(
        self,
        media_paths: list[str],
        question: str,
        aspects: list[EvidenceAspect],
    ) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        if not aspects:
            return rows
        with ThreadPoolExecutor(max_workers=min(self.evidence_workers, len(aspects))) as executor:
            futures = {
                executor.submit(self._run_one_evidence_check, media_paths, question, aspect): aspect
                for aspect in aspects
            }
            for future in as_completed(futures):
                aspect = futures[future]
                try:
                    text = future.result()
                    error = ""
                except Exception as exc:  # noqa: BLE001
                    text = "verdict: uncertain\nevidence: check failed\nartifacts: none\nlocations: unknown"
                    error = f"{exc.__class__.__name__}: {exc}"
                rows.append(
                    {
                        "aspect_key": aspect.key,
                        "aspect_title": aspect.title,
                        "artifacts": ", ".join(aspect.artifacts),
                        "response": text,
                        "error": error,
                    }
                )
        rows.sort(key=lambda row: [aspect.key for aspect in aspects].index(row["aspect_key"]))
        return rows

    def _run_one_evidence_check(self, media_paths: list[str], question: str, aspect: EvidenceAspect) -> str:
        content = self._content_with_media(evidence_prompt(aspect, question), media_paths)
        raw = self._call_llm(EVIDENCE_SYSTEM_PROMPT, content, self.evidence_max_tokens)
        return self._compact_lines(raw, max_lines=4)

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

    def _select_aspects(
        self,
        task_type: str,
        question: str,
        options_text: str,
        item: dict[str, Any],
    ) -> list[EvidenceAspect]:
        if task_type in {"typea_oeq", "typeb_oeq"}:
            return list(EVIDENCE_ASPECTS)

        haystack = " ".join(
            str(value or "")
            for value in (
                question,
                options_text,
                item.get("artifact"),
                item.get("artifact_type"),
                item.get("location"),
                item.get("question_type"),
            )
        ).lower()
        selected: list[EvidenceAspect] = []
        for aspect in EVIDENCE_ASPECTS:
            artifact_hit = any(artifact.lower() in haystack for artifact in aspect.artifacts)
            keyword_hit = any(keyword in haystack for keyword in aspect.keywords)
            if artifact_hit or keyword_hit:
                selected.append(aspect)

        if not selected:
            selected = [
                aspect
                for aspect in EVIDENCE_ASPECTS
                if aspect.key in {"visual_quality", "color_lighting_shadow_reflection", "temporal_motion", "overall_realism"}
            ]
        if all(aspect.key != "overall_realism" for aspect in selected):
            selected.append(next(aspect for aspect in EVIDENCE_ASPECTS if aspect.key == "overall_realism"))
        return selected

    @staticmethod
    def _format_evidence(rows: list[dict[str, str]]) -> str:
        chunks = []
        for row in rows:
            response = row.get("response", "").strip()
            if row.get("error"):
                response = f"{response}\nerror: {row['error']}"
            chunks.append(f"[{row['aspect_title']}]\n{response}")
        return "\n\n".join(chunks)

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
            return strip_modality_tags(str(item.get("prompt") or item.get("question") or ""))
        return strip_modality_tags(str(item.get("question") or item.get("prompt") or ""))

    @staticmethod
    def _format_options(item: dict[str, Any]) -> str:
        options = item.get("options")
        if isinstance(options, dict):
            return "\n".join(f"{key}. {value}" for key, value in options.items())
        if isinstance(options, list):
            return "\n".join(f"{chr(ord('A') + idx)}. {value}" for idx, value in enumerate(options))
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

    @staticmethod
    def _strip_thinking(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
        end_tag = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
        if end_tag:
            cleaned = cleaned[end_tag.end() :].strip()
        return cleaned

    @staticmethod
    def _compact_lines(text: str, max_lines: int) -> str:
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        return "\n".join(lines[:max_lines]).strip()

    @staticmethod
    def _final_max_tokens(task_type: str) -> int:
        if task_type in {"mcq", "tfq"}:
            return 32
        if task_type == "typeb_oeq":
            return 160
        return 256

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
            return "E" if "E" in letters else "E"

        if task == "typeb_oeq":
            label_match = re.search(r"(?i)\bLikely\s+(Authentic|Manipulated)\.?", target)
            if label_match:
                label = f"Likely {label_match.group(1).title()}."
                body = (target[: label_match.start()] + target[label_match.end() :]).strip()
            else:
                manipulated_words = ("manipulated", "fake", "artifact", "inconsistency")
                label = "Likely Manipulated." if any(word in target.lower() for word in manipulated_words) else "Likely Authentic."
                body = target
            body = self._compact_lines(body, max_lines=3) or "Observed artifacts: None clearly observed."
            return f"{label}\n{body}".strip()

        return self._compact_lines(target, max_lines=6) or "Observed artifacts: None clearly observed."
