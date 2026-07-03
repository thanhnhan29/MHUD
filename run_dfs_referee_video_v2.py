"""
DFS-agent referee for TRIDENT video track.

Combines multi-source evidence (VideoVeritas strong model, old DFS output,
detector ensemble hints) with actual video analysis using the
``DeepfakeDFSAgent`` recursive reasoning pipeline.

Unlike the previous text-only LLM referee, this script:
1. Sends real video to the LLM for visual inspection via the DFS agent.
2. Injects external evidence into the prompt so the agent can cross-reference
   its own visual analysis with existing model outputs.
3. Uses the full DFS reasoning loop (think → decompose → subtasks → synthesize).
"""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import http.client
import json
import logging
import re
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import urlparse

from tqdm import tqdm

from agent.agent_dfs import DeepfakeDFSAgent
from agent.config_dfs import DFSAgentConfig
from starter_kit.blind_data import BlindBatch, BlindItem, expand_tasks, load_batches, task_info
from starter_kit.runtime.types import TaskSample
from validate_submission import TASKS, TASK_ID_FIELDS, load_expected_ids


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_DATA_ROOT = Path("/raid/hvtham/trident/data")
DEFAULT_MODEL = "/raid/hvtham/SoccerNet/Qwen3.5-9B"
DEFAULT_SERVER = "http://127.0.0.1:22002/v1"
DEFAULT_OUTPUT_ROOT = Path("starter_kit_outputs")
DEFAULT_WORKERS = 4

DEFAULT_STRONG_DIR = Path("/raid/hvtham/trident/ntkhoi/VideoVeritas/output_challenge")
DEFAULT_OLD_DIR = Path("/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video")
DEFAULT_TYPEB_EVIDENCE = Path("/raid/hvtham/trident/TRIDENT_MM26MGC/ensemble_typeb_outputs/private_test/evidence.jsonl")
DEFAULT_TRIDENT_DIR = Path("/raid/hvtham/trident")

ID_FIELDS = {
    "typeb_oeq": "sample_id",
    "typea_oeq": "sample_id",
    "mcq": "question_id",
    "tfq": "question_id",
}


# ---------------------------------------------------------------------------
# Lightweight OpenAI-compatible HTTP client (no SSL dependency)
# ---------------------------------------------------------------------------

class SimpleOpenAIHTTPClient:
    """Tiny OpenAI-compatible client for local http:// vLLM servers.

    The local Python in this workspace lacks the stdlib ``_ssl`` module, which
    can break the official OpenAI client even for an HTTP endpoint.  This client
    keeps the same ``client.chat.completions.create`` shape used by
    ``DeepfakeDFSAgent`` and posts directly to ``/chat/completions``.
    """

    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: float = 600.0) -> None:
        parsed = urlparse(base_url.rstrip("/"))
        if parsed.scheme and parsed.scheme != "http":
            raise ValueError("SimpleOpenAIHTTPClient only supports http:// endpoints.")
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or 80
        self._prefix = parsed.path.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self.chat = SimpleNamespace(completions=SimpleOpenAIHTTPCompletions(self))


class SimpleOpenAIHTTPCompletions:
    def __init__(self, client: SimpleOpenAIHTTPClient) -> None:
        self._client = client

    def create(self, **kwargs: Any) -> list[Any]:
        payload = dict(kwargs)
        extra_body = payload.pop("extra_body", None)
        if isinstance(extra_body, dict):
            payload.update(extra_body)
        payload["stream"] = False
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        if self._client._api_key:
            headers["Authorization"] = f"Bearer {self._client._api_key}"

        conn = http.client.HTTPConnection(
            self._client._host,
            self._client._port,
            timeout=self._client._timeout,
        )
        try:
            conn.request(
                "POST",
                f"{self._client._prefix}/chat/completions",
                body=body,
                headers=headers,
            )
            response = conn.getresponse()
            data = response.read()
        finally:
            conn.close()

        if response.status >= 400:
            detail = data.decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"vLLM request failed with HTTP {response.status}: {detail}")

        payload = json.loads(data.decode("utf-8"))
        content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
        return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=str(content)))])]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DFS-agent referee: combines multi-source evidence with real video DFS analysis.",
    )
    parser.add_argument("--split", default="private_test", choices=("train", "public_val", "private_test"))
    parser.add_argument("--task", default="all", help="One of: all, typeb_oeq, typea_oeq, mcq, tfq")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--submission-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)

    # Evidence sources
    parser.add_argument("--strong-dir", type=Path, default=DEFAULT_STRONG_DIR,
                        help="Directory with strong model (VideoVeritas) outputs per task.")
    parser.add_argument("--old-dir", type=Path, default=DEFAULT_OLD_DIR,
                        help="Directory with old DFS outputs per task.")
    parser.add_argument("--trident-dir", type=Path, default=DEFAULT_TRIDENT_DIR,
                        help="Directory with Trident outputs per task.")
    parser.add_argument("--typeb-evidence", type=Path, default=DEFAULT_TYPEB_EVIDENCE,
                        help="JSONL file with detector ensemble predictions for typeb_oeq.")

    parser.add_argument("--team-name", default="HCMUS-ComeMyWay_dfs_referee_v2")
    parser.add_argument(
        "--submission-scope",
        choices=("all", "task"),
        default="all",
        help="Write all submission files, or only the task files requested by this run.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-files", nargs="+", default=None)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)

    # DFS agent params
    parser.add_argument("--max-depth", type=int, default=DFSAgentConfig().max_depth)
    parser.add_argument("--max-subtasks", type=int, default=DFSAgentConfig().max_subtasks_per_level)
    parser.add_argument("--video-target-frames", type=int, default=16)
    parser.add_argument(
        "--reflection",
        action=argparse.BooleanOptionalAction,
        default=DFSAgentConfig().enable_reflection,
        help="Enable DFS reflection steps. Use --no-reflection to disable.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def sanitize_model_id(model_id: str) -> str:
    raw = str(model_id or "").rstrip("/")
    base = Path(raw).name or raw
    return base.replace(":", "_").replace("/", "_")


def _rich_output_path(output_root: Path, task_type: str, split: str, model_id: str, source_path: Path) -> Path:
    return output_root / "dfs_referee_v2" / task_type / sanitize_model_id(model_id) / split / f"{source_path.stem}.jsonl"


def _submission_dir(args: argparse.Namespace) -> Path:
    if args.submission_dir is not None:
        return args.submission_dir
    return Path("dfs_submissions") / f"{args.split}_video_dfs_referee_v2"


def _log_dir(args: argparse.Namespace) -> Path:
    if args.log_dir is not None:
        return args.log_dir
    return args.output_root / "dfs_referee_logs_v2" / sanitize_model_id(args.model) / args.split


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dfs_referee_video_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logger


# ---------------------------------------------------------------------------
# Evidence loading
# ---------------------------------------------------------------------------

def _read_evidence_jsonl(path: Path, id_field: str | None = None) -> dict[str, dict[str, Any]]:
    """Read a JSONL file into a dict keyed by record id."""
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(
                row.get(id_field or "record_id")
                or row.get("sample_id")
                or row.get("question_id")
                or ""
            ).strip()
            if key:
                rows[key] = row
    return rows


def _load_source_responses(base_dir: Path, task: str) -> dict[str, str]:
    """Load responses from a source directory for a given task."""
    id_field = TASK_ID_FIELDS[task]
    rows = _read_evidence_jsonl(base_dir / f"{task}.jsonl", id_field)
    return {key: str(row.get("response") or "") for key, row in rows.items()}


def _load_typeb_detector_evidence(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load detector ensemble predictions for typeb_oeq."""
    if path is None or not path.exists():
        return {}
    return _read_evidence_jsonl(path, "sample_id")


def _compact_text(text: str, limit: int = 1600) -> str:
    """Compact a text string to a max length."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


class EvidenceSources:
    """Holds all pre-loaded evidence from external sources."""

    def __init__(
        self,
        strong_dir: Path,
        old_dir: Path,
        trident_dir: Path,
        typeb_evidence_path: Path | None,
    ) -> None:
        self.strong: dict[str, dict[str, str]] = {}
        self.old: dict[str, dict[str, str]] = {}
        self.trident: dict[str, dict[str, str]] = {}
        self.detector: dict[str, dict[str, Any]] = {}

        # Load per-task responses from sources
        for task in TASKS:
            self.strong[task] = _load_source_responses(strong_dir, task)
            self.old[task] = _load_source_responses(old_dir, task)
            self.trident[task] = _load_source_responses(trident_dir, task)

        # Load detector ensemble predictions
        self.detector = _load_typeb_detector_evidence(typeb_evidence_path)

    def format_evidence_block(
        self,
        task: str,
        record_id: str,
        sample_id: str | None = None,
    ) -> str:
        """Format all available evidence for a record into a text block."""
        parts: list[str] = []
        lookup_id = record_id

        # Source A
        strong_text = self.strong.get(task, {}).get(lookup_id, "")
        if strong_text:
            parts.append(
                f"[SOURCE A]\n"
                f"{_compact_text(strong_text, limit=1800)}"
            )

        # Source B
        old_text = self.old.get(task, {}).get(lookup_id, "")
        if old_text:
            parts.append(
                f"[SOURCE B]\n"
                f"{_compact_text(old_text, limit=1800)}"
            )

        # Source C
        trident_text = self.trident.get(task, {}).get(lookup_id, "")
        if trident_text:
            parts.append(
                f"[SOURCE C]\n"
                f"{_compact_text(trident_text, limit=1800)}"
            )

        # Source D (typeb_oeq only)
        if task == "typeb_oeq":
            detector = self.detector.get(lookup_id)
            if detector:
                prediction = str(detector.get("prediction") or "").strip().lower()
                label = "Likely Manipulated" if prediction == "fake" else "Likely Authentic"
                reason = str(detector.get("decision_reason") or "").strip()
                parts.append(
                    f"[SOURCE D]\n"
                    f"Suggested label: {label}.\n"
                    f"Decision reason: {reason or 'N/A'}"
                )

        if not parts:
            return ""

        block = "\n\n".join(parts)
        return (
            f"=== REFERENCE PREDICTIONS ===\n"
            f"{block}\n"
            f"=== END REFERENCE PREDICTIONS ===\n\n"
            f"Instruction: We provide multiple reference predictions as context. They should "
            f"be treated as equal-standing options. Please perform your own independent "
            f"visual analysis of the video. Analyze the options, check for agreement or "
            f"discrepancies, and use your visual inspection to decide and produce the "
            f"final correct prediction."
        )


# ---------------------------------------------------------------------------
# Agent item builder
# ---------------------------------------------------------------------------

def _normalize_mc_options(question: str, options: Any) -> dict[str, str] | Any:
    if not isinstance(options, list):
        return options
    out = {chr(ord("A") + idx): str(value) for idx, value in enumerate(options)}
    if "none of the options are correct" in (question or "").lower():
        out.setdefault("E", "None of the options are correct")
    return out


def _agent_item(
    blind_item: BlindItem,
    task_type: str,
    evidence_sources: EvidenceSources,
) -> dict[str, Any]:
    """Build the item dict for DeepfakeDFSAgent.process_item().

    Injects external evidence into the prompt so the DFS agent sees it
    alongside the actual video.
    """
    sample: TaskSample = blind_item.sample
    meta = blind_item.metadata
    item: dict[str, Any] = {
        "task_type": task_type,
        "media_path": sample.fake_path,
        "modality": "video",
    }

    if task_type in {"typea_oeq", "typeb_oeq"}:
        item["sample_id"] = blind_item.record_id
        base_prompt = str(sample.prompt or "")
        evidence_block = evidence_sources.format_evidence_block(
            task=task_type,
            record_id=blind_item.record_id,
            sample_id=blind_item.record_id,
        )
        item["prompt"] = f"{base_prompt}\n\n{evidence_block}" if evidence_block else base_prompt
    else:
        question = str(meta.get("raw_question") or sample.prompt or "")
        item["question_id"] = blind_item.record_id
        item["sample_id"] = meta.get("sample_id") or sample.sample_id
        item["question"] = question
        item["question_type"] = meta.get("question_type")
        item["artifact_type"] = meta.get("artifact_type")

        evidence_block = evidence_sources.format_evidence_block(
            task=task_type,
            record_id=blind_item.record_id,
            sample_id=str(meta.get("sample_id") or sample.sample_id or ""),
        )
        if evidence_block:
            item["question"] = f"{question}\n\n{evidence_block}"

        if task_type == "mcq":
            item["options"] = _normalize_mc_options(question, meta.get("options"))
        else:
            item["artifact"] = meta.get("artifact")
            item["location"] = meta.get("location")

    return item


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------

def _existing_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = str(record.get("record_id") or record.get("sample_id") or record.get("question_id") or "").strip()
            if record_id:
                ids.add(record_id)
    return ids


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]], mode: str = "a") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


# ---------------------------------------------------------------------------
# Previews and trace formatting
# ---------------------------------------------------------------------------

def _preview(text: str, limit: int = 220) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    return compact[:limit] + ("..." if len(compact) > limit else "")


def _multiline_preview(text: str, limit: int = 900) -> str:
    stripped = (text or "").strip()
    if len(stripped) <= limit:
        return stripped
    clipped = stripped[:limit].rsplit("\n", 1)[0].strip()
    return (clipped or stripped[:limit].strip()) + "\n..."


def _log_stage_summary(
    logger: logging.Logger,
    *,
    task_type: str,
    record_id: str,
    stage_log: list[dict[str, Any]],
    response: str,
    latency_ms: float,
) -> None:
    logger.info(
        "item task=%s id=%s stages=%s latency_ms=%.1f response=%s",
        task_type,
        record_id,
        len(stage_log),
        latency_ms,
        _preview(response, limit=160),
    )
    for idx, stage in enumerate(stage_log, start=1):
        media = stage.get("media") if isinstance(stage, dict) else {}
        paths = media.get("paths") if isinstance(media, dict) else []
        first_media = Path(paths[0]).name if paths else "-"
        logger.info(
            "  stage[%02d] id=%s stage=%s summary=%s media(video_url=%s image_url=%s text=%s first=%s) output=%s",
            idx,
            record_id,
            stage.get("stage"),
            stage.get("summary"),
            media.get("video_url", 0) if isinstance(media, dict) else 0,
            media.get("image_url", 0) if isinstance(media, dict) else 0,
            media.get("text", 0) if isinstance(media, dict) else 0,
            first_media,
            _preview(str(stage.get("output") or ""), limit=240),
        )


def _trace_media(stage_log: list[dict[str, Any]], blind_item: BlindItem) -> str:
    for stage in stage_log:
        media = stage.get("media") if isinstance(stage, dict) else {}
        paths = media.get("paths") if isinstance(media, dict) else []
        if paths:
            first = Path(paths[0])
            return f"{first.name} ({first})"
    media_path = blind_item.metadata.get("media_path") or blind_item.sample.fake_path
    return str(media_path or "-")


def _trace_options(options: Any) -> list[str]:
    if isinstance(options, dict):
        return [f"{key}. {value}" for key, value in options.items()]
    if isinstance(options, list):
        return [f"{chr(ord('A') + idx)}. {value}" for idx, value in enumerate(options)]
    return []


def _trace_stage_line(index: int, stage: dict[str, Any]) -> str:
    name = str(stage.get("stage") or "")
    summary = _preview(str(stage.get("summary") or ""), limit=120)
    output = _multiline_preview(str(stage.get("output") or ""), limit=700)
    media = stage.get("media") if isinstance(stage, dict) else {}
    paths = media.get("paths") if isinstance(media, dict) else []
    media_hint = ""
    if paths:
        media_hint = f" media={Path(paths[0]).name}"

    if name.startswith("think"):
        return f"[{index:02d}] THINK -> {summary}\n  {output}"
    if name.startswith("subtask"):
        return f"[{index:02d}] >> {name}: {summary}{media_hint}\n  {output}"
    if name.startswith("direct"):
        return f"[{index:02d}] DIRECT: {summary}{media_hint}\n  {output}"
    if name.startswith("synthesize"):
        return f"[{index:02d}] SYNTHESIZE -> {summary}{media_hint}\n  {output}"
    return f"[{index:02d}] {name}: {summary}{media_hint}\n  {output}"


def _format_trace_block(
    *,
    task_type: str,
    batch: BlindBatch,
    blind_item: BlindItem,
    record: dict[str, Any],
    response: str,
    latency_ms: float,
    fallback_count: int,
    error: Optional[str],
    stage_log: list[dict[str, Any]],
    live_score: "LiveScoreTracker",
) -> str:
    meta = blind_item.metadata
    sample_id = meta.get("sample_id") or blind_item.sample.sample_id or "-"
    question = str(meta.get("raw_question") or blind_item.sample.prompt or "").strip()
    question = question.replace("<video>", "").strip()
    options = _trace_options(record.get("options") or meta.get("options"))
    if re.search(r"(?m)^\s*A\.", question):
        options = []
    gt = record.get("ground_truth")
    if gt is None and task_type == "typeb_oeq":
        gt = record.get("label")

    lines = [
        "=" * 72,
        f"ID {blind_item.record_id} | task={task_type} | sample={sample_id}",
        f"source={batch.source_path.name} | media={_trace_media(stage_log, blind_item)}",
    ]
    if question:
        # Don't dump injected evidence block in trace question preview
        question_preview = question.split("=== REFERENCE PREDICTIONS ===")[0].strip()
        lines.extend(["-" * 72, "QUESTION:", _multiline_preview(question_preview, limit=600)])
    if options:
        lines.extend(["OPTIONS:", *options])
    if gt is not None:
        lines.append(f"GT: {gt}")
    lines.extend(
        [
            "-" * 72,
            f"DFS TRACE ({len(stage_log)} stages, {latency_ms / 1000.0:.1f}s, retries={fallback_count})",
        ]
    )
    if not stage_log:
        lines.append("[no stage log captured]")
    for idx, stage in enumerate(stage_log, start=1):
        lines.append(_trace_stage_line(idx, stage))
    lines.extend(["-" * 72, f"FINAL -> {response}", f"SCORE -> {live_score.postfix()}"])
    if error:
        lines.append(f"ERROR -> {error}")
    lines.append("")
    return "\n".join(lines)


def _append_trace(path: Path, block: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(block)
        handle.write("\n")
        handle.flush()


# ---------------------------------------------------------------------------
# Parsing and scoring helpers
# ---------------------------------------------------------------------------

def _parse_typeb_label(text: str) -> Optional[str]:
    final_matches = re.findall(
        r"(?im)^\s*Final\s+label\s*:\s*(Likely Authentic|Likely Manipulated)\.?",
        text or "",
    )
    if final_matches:
        return "real" if "authentic" in final_matches[-1].lower() else "fake"

    label_matches = re.findall(
        r"(?im)^\s*(Likely Authentic|Likely Manipulated)\.?",
        text or "",
    )
    if label_matches:
        return "real" if "authentic" in label_matches[-1].lower() else "fake"

    for line in (text or "").splitlines():
        lower = line.strip().lower()
        if not lower:
            continue
        if "likely authentic" in lower:
            return "real"
        if "likely manipulated" in lower:
            return "fake"
        return None
    return None


def _parse_mc_choices(text: str) -> list[str]:
    head = " ".join((text or "").strip().splitlines()[:3]).upper()
    return sorted(set(re.findall(r"\b([A-E])\b", head)))


def _parse_tf_answer(text: str) -> Optional[str]:
    match = re.search(r"\b(true|false)\b", " ".join((text or "").splitlines()[:2]), flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def _bool_from_value(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    return None


def _normalize_choice_set(value: Any) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, list):
        return sorted({str(item).strip().upper() for item in value if str(item).strip().upper() in {"A", "B", "C", "D", "E"}})
    if isinstance(value, str):
        return sorted(set(re.findall(r"\b([A-E])\b", value.upper())))
    return None


def _infer_mcq_total_options(blind_item: BlindItem) -> Optional[int]:
    meta = blind_item.metadata
    question = str(meta.get("raw_question") or blind_item.sample.prompt or "")
    options = meta.get("options")
    if isinstance(options, list) and options:
        total = len(options)
        if "none of the options are correct" in question.lower():
            total += 1
        return total
    letters = sorted(set(re.findall(r"(?m)^\s*([A-E])\.", question)))
    return len(letters) if letters else None


def _score_mcq_selection(selected: Sequence[str], correct: Sequence[str], total_options: int) -> float:
    selected_set = {str(item).strip().upper() for item in selected if str(item).strip()}
    correct_set = {str(item).strip().upper() for item in correct if str(item).strip()}
    if not correct_set or total_options <= 0:
        return 0.0
    correct_count = len(correct_set)
    wrong_count = max(total_options - correct_count, 1)
    score = 0.0
    score += sum(1.0 / correct_count for option in selected_set if option in correct_set)
    score -= sum(1.0 / wrong_count for option in selected_set if option not in correct_set)
    return max(0.0, score)


class LiveScoreTracker:
    """Small batch-level score tracker for metrics available without OEQ mapping."""

    def __init__(self, task_type: str) -> None:
        self.task_type = task_type
        self.seen = 0
        self.invalid = 0
        self.correct = 0
        self.score_sum = 0.0
        self.available = task_type in {"typeb_oeq", "mcq", "tfq"}

    def update(self, blind_item: BlindItem, record: dict[str, Any]) -> None:
        if not self.available:
            return

        if self.task_type == "typeb_oeq":
            truth = str(blind_item.metadata.get("label") or "").strip().lower()
            pred = str(record.get("parsed_label") or "").strip().lower()
            if truth not in {"real", "fake"}:
                self.available = False
                return
            self.seen += 1
            if pred not in {"real", "fake"}:
                self.invalid += 1
                return
            if pred == truth:
                self.correct += 1
            return

        if self.task_type == "tfq":
            truth = _bool_from_value(blind_item.metadata.get("ground_truth"))
            pred = _bool_from_value(record.get("parsed_answer"))
            if truth is None:
                self.available = False
                return
            self.seen += 1
            if pred is None:
                self.invalid += 1
                return
            if pred == truth:
                self.correct += 1
            return

        if self.task_type == "mcq":
            truth = _normalize_choice_set(blind_item.metadata.get("ground_truth"))
            pred = _normalize_choice_set(record.get("parsed_choices"))
            total_options = _infer_mcq_total_options(blind_item)
            if truth is None:
                self.available = False
                return
            self.seen += 1
            if pred is None or total_options is None:
                self.invalid += 1
                return
            self.score_sum += _score_mcq_selection(pred, truth, total_options)

    def postfix(self) -> dict[str, str]:
        if self.task_type == "typea_oeq":
            return {"score": "n/a: OEQ-map"}
        if not self.available:
            return {"score": "n/a"}
        if self.seen <= 0:
            return {"score": "pending"}
        if self.task_type == "mcq":
            return {
                "mcq": f"{self.score_sum / self.seen:.3f}",
                "n": str(self.seen),
                "bad": str(self.invalid),
            }
        metric = "det" if self.task_type == "typeb_oeq" else "tfq"
        return {
            metric: f"{self.correct / self.seen:.3f}",
            "ok": f"{self.correct}/{self.seen}",
            "bad": str(self.invalid),
        }


# ---------------------------------------------------------------------------
# Record building
# ---------------------------------------------------------------------------

def _fallback_response(task_type: str) -> str:
    if task_type == "typeb_oeq":
        return "Likely Authentic.\nNo reliable analysis was produced."
    if task_type == "typea_oeq":
        return "No reliable artifact analysis was produced."
    if task_type == "mcq":
        return "E"
    if task_type == "tfq":
        return "False"
    return ""


def _build_record(
    *,
    task_type: str,
    split: str,
    model_id: str,
    source_path: Path,
    blind_item: BlindItem,
    response: str,
    latency_ms: float,
    fallback_count: int,
    error: Optional[str],
) -> dict[str, Any]:
    meta = task_info(task_type)
    record = {
        "task_type": task_type,
        "task_group": meta["task_group"],
        "official_task_name": meta["official_task_name"],
        "official_task_id": meta["official_task_id"],
        "task_definition": meta["task_definition"],
        "evaluation_scope": meta["evaluation_scope"],
        "split": split,
        "record_id": blind_item.record_id,
        "model_id": model_id,
        "response": response,
        "latency_ms": latency_ms,
        "fallback_count": fallback_count,
        "source_file": str(source_path),
        "sample": blind_item.sample.to_json(),
    }
    record.update(blind_item.metadata)
    if task_type == "typeb_oeq":
        record["parsed_label"] = _parse_typeb_label(response)
    elif task_type == "mcq":
        record["parsed_choices"] = _parse_mc_choices(response)
    elif task_type == "tfq":
        record["parsed_answer"] = _parse_tf_answer(response)
    if error:
        record["error"] = error
    return record


# ---------------------------------------------------------------------------
# DFS agent config & LLM config
# ---------------------------------------------------------------------------

def _agent_config(args: argparse.Namespace) -> DFSAgentConfig:
    return DFSAgentConfig.from_dict(
        {
            "max_depth": args.max_depth,
            "max_subtasks_per_level": args.max_subtasks,
            "video_target_frames": args.video_target_frames,
            "enable_reflection": args.reflection,
        }
    )


def _llm_cfg(args: argparse.Namespace) -> dict[str, Any]:
    generate_cfg: dict[str, Any] = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    }
    return {
        "model": args.model,
        "model_server": args.server,
        "api_key": args.api_key,
        "generate_cfg": generate_cfg,
    }


# ---------------------------------------------------------------------------
# Worker and processing
# ---------------------------------------------------------------------------

class WorkerState(threading.local):
    def __init__(self) -> None:
        self.agent: DeepfakeDFSAgent | None = None


def _process_one(
    *,
    args: argparse.Namespace,
    state: WorkerState,
    task_type: str,
    blind_item: BlindItem,
    evidence_sources: EvidenceSources,
) -> tuple[str, str, float, int, Optional[str], list[dict[str, Any]]]:
    attempts = 0
    last_error: Optional[str] = None
    response = ""
    start_ts = time.perf_counter()
    agent: DeepfakeDFSAgent | None = None
    start_len = 0

    while attempts <= args.max_retries:
        try:
            if state.agent is None:
                state.agent = DeepfakeDFSAgent(
                    _llm_cfg(args),
                    config=_agent_config(args),
                    custom_client=SimpleOpenAIHTTPClient(args.server, args.api_key),
                )
            agent = state.agent
            start_len = len(agent.stage_log)
            response = agent.process_item(
                _agent_item(blind_item, task_type, evidence_sources),
                data_root=args.data_root,
                task_type=task_type,
            )
            last_error = None
            break
        except Exception as exc:  # noqa: BLE001
            last_error = f"{exc.__class__.__name__}: {exc}"
            attempts += 1
            if attempts > args.max_retries:
                response = _fallback_response(task_type)
                break

    latency_ms = (time.perf_counter() - start_ts) * 1000.0
    stage_log = agent.stage_log[start_len:] if agent is not None else []
    if agent is not None:
        agent.stage_log = []
    return blind_item.record_id, response, latency_ms, max(0, attempts), last_error, stage_log


# ---------------------------------------------------------------------------
# Batch / task / submission
# ---------------------------------------------------------------------------

def _output_path_for_batch(args: argparse.Namespace, task_type: str, batch: BlindBatch) -> Path:
    return _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)


def _pending_items_for_batch(args: argparse.Namespace, task_type: str, batch: BlindBatch) -> tuple[Path, list[BlindItem], int]:
    output_path = _output_path_for_batch(args, task_type, batch)
    if args.overwrite and output_path.exists():
        return output_path, list(batch.items), 0
    seen = _existing_ids(output_path)
    pending = [item for item in batch.items if item.record_id not in seen]
    return output_path, pending, len(seen)


def _run_batch(
    *,
    args: argparse.Namespace,
    logger: logging.Logger,
    task_type: str,
    batch: BlindBatch,
    output_path: Path,
    pending: list[BlindItem],
    existing_count: int,
    progress: tqdm,
    live_score: LiveScoreTracker,
    reasoning_log_path: Path,
    errors_log_path: Path,
    trace_log_path: Path,
    evidence_sources: EvidenceSources,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output_path.exists():
        output_path.unlink()

    logger.info(
        "%s:%s %s pending=%s existing=%s output=%s",
        task_type, args.split, batch.source_path.name,
        len(pending), existing_count, output_path,
    )
    if not pending:
        return

    state = WorkerState()
    with output_path.open("a", encoding="utf-8") as out_handle:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(
                    _process_one,
                    args=args,
                    state=state,
                    task_type=task_type,
                    blind_item=item,
                    evidence_sources=evidence_sources,
                ): item
                for item in pending
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    record_id, response, latency_ms, fallback_count, error, stage_log = future.result()
                except Exception as exc:  # noqa: BLE001
                    record_id = item.record_id
                    response = _fallback_response(task_type)
                    latency_ms = 0.0
                    fallback_count = args.max_retries
                    error = f"{exc.__class__.__name__}: {exc}"
                    stage_log = []

                record = _build_record(
                    task_type=task_type,
                    split=args.split,
                    model_id=args.model,
                    source_path=batch.source_path,
                    blind_item=item,
                    response=response,
                    latency_ms=latency_ms,
                    fallback_count=fallback_count,
                    error=error,
                )
                out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_handle.flush()
                live_score.update(item, record)

                reasoning_row = {
                    "task_type": task_type,
                    "record_id": record_id,
                    "response": response,
                    "latency_ms": latency_ms,
                    "fallback_count": fallback_count,
                    "error": error,
                    "stage_log": stage_log,
                }
                _write_jsonl(reasoning_log_path, [reasoning_row])
                if error:
                    _write_jsonl(errors_log_path, [{**reasoning_row, "source_file": str(batch.source_path)}])
                    logger.error("%s:%s failed: %s", task_type, record_id, error)
                _append_trace(
                    trace_log_path,
                    _format_trace_block(
                        task_type=task_type,
                        batch=batch,
                        blind_item=item,
                        record=record,
                        response=response,
                        latency_ms=latency_ms,
                        fallback_count=fallback_count,
                        error=error,
                        stage_log=stage_log,
                        live_score=live_score,
                    ),
                )
                _log_stage_summary(
                    logger,
                    task_type=task_type,
                    record_id=record_id,
                    stage_log=stage_log,
                    response=response,
                    latency_ms=latency_ms,
                )
                progress.set_postfix(live_score.postfix(), refresh=False)
                progress.update(1)
    logger.info("%s:%s cumulative_live_score=%s", task_type, batch.source_path.name, live_score.postfix())


def _load_video_batches(args: argparse.Namespace, task_type: str) -> list[BlindBatch]:
    return load_batches(
        data_root=args.data_root.resolve(),
        task_type=task_type,
        split=args.split,
        allowed_modalities=["video"],
        max_samples=args.max_samples,
        question_files=args.question_files,
    )


def _run_task(
    *,
    args: argparse.Namespace,
    logger: logging.Logger,
    task_type: str,
    reasoning_log_path: Path,
    errors_log_path: Path,
    trace_log_path: Path,
    evidence_sources: EvidenceSources,
) -> None:
    batches = _load_video_batches(args, task_type)
    prepared: list[tuple[BlindBatch, Path, list[BlindItem], int]] = []
    total_pending = 0
    total_existing = 0
    total_items = 0
    for batch in batches:
        output_path, pending, existing_count = _pending_items_for_batch(args, task_type, batch)
        prepared.append((batch, output_path, pending, existing_count))
        total_pending += len(pending)
        total_existing += existing_count
        total_items += len(batch.items)

    logger.info(
        "%s:%s task_total items=%s pending=%s existing=%s batches=%s",
        task_type, args.split, total_items, total_pending, total_existing, len(batches),
    )
    if total_pending <= 0:
        logger.info("%s:%s no pending items", task_type, args.split)
        return

    live_score = LiveScoreTracker(task_type)
    progress = tqdm(
        total=total_pending,
        desc=f"{task_type}:all",
        unit="item",
        dynamic_ncols=True,
    )
    progress.set_postfix(live_score.postfix(), refresh=False)
    try:
        for batch, output_path, pending, existing_count in prepared:
            progress.set_description(f"{task_type}:{batch.source_path.stem}")
            _run_batch(
                args=args,
                logger=logger,
                task_type=task_type,
                batch=batch,
                output_path=output_path,
                pending=pending,
                existing_count=existing_count,
                progress=progress,
                live_score=live_score,
                reasoning_log_path=reasoning_log_path,
                errors_log_path=errors_log_path,
                trace_log_path=trace_log_path,
                evidence_sources=evidence_sources,
            )
    finally:
        progress.close()
    logger.info("%s:%s task_live_score=%s", task_type, args.split, live_score.postfix())


def _plan(args: argparse.Namespace, tasks: Sequence[str], evidence_sources: EvidenceSources) -> None:
    print(f"[DFS referee] split={args.split} data_root={args.data_root} model={args.model} server={args.server}")
    print(f"  strong_dir={args.strong_dir}")
    print(f"  old_dir={args.old_dir}")
    print(f"  typeb_evidence={args.typeb_evidence}")
    for task_type in tasks:
        batches = _load_video_batches(args, task_type)
        total = sum(len(batch.items) for batch in batches)
        strong_count = len(evidence_sources.strong.get(task_type, {}))
        old_count = len(evidence_sources.old.get(task_type, {}))
        trident_count = len(evidence_sources.trident.get(task_type, {}))
        print(f"  - {task_type}: batches={len(batches)} items={total} strong_evidence={strong_count} old_evidence={old_count} trident_evidence={trident_count}")
        for batch in batches:
            out = _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)
            print(f"      {batch.source_path.name}: {len(batch.items)} -> {out}")
    print(f"  detector_evidence={len(evidence_sources.detector)} samples")


# ---------------------------------------------------------------------------
# Submission materialization
# ---------------------------------------------------------------------------

def _record_modality(record: dict[str, Any]) -> str:
    value = str(record.get("modality") or "").strip().lower()
    if value:
        return "video" if value == "vid" else value
    sample = record.get("sample")
    if isinstance(sample, dict):
        value = str(sample.get("modality") or "").strip().lower()
        if value:
            return "video" if value == "vid" else value
    media_path = str(record.get("media_path") or "").lower()
    if "/video/" in media_path:
        return "video"
    return ""


def _record_id(record: dict[str, Any], task_type: str) -> str:
    id_field = ID_FIELDS[task_type]
    for key in (id_field, "record_id"):
        value = str(record.get(key) or "").strip()
        if value:
            return value
    sample = record.get("sample")
    if isinstance(sample, dict):
        return str(sample.get("sample_id") or "").strip()
    return ""


def _iter_prediction_records(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    for jsonl_path in sorted(path.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if _record_modality(row) == "video":
                    yield row


def materialize_submission(args: argparse.Namespace, tasks: Sequence[str], logger: logging.Logger) -> Path:
    submission_dir = _submission_dir(args)
    submission_dir.mkdir(parents=True, exist_ok=True)
    model_dir = sanitize_model_id(args.model)
    tasks_to_write = TASKS if args.submission_scope == "all" else tuple(task for task in TASKS if task in set(tasks))

    for task_type in tasks_to_write:
        id_field = ID_FIELDS[task_type]
        expected = load_expected_ids(args.data_root.resolve(), args.split, task_type, modality="video")
        prediction_dir = args.output_root / "dfs_referee_v2" / task_type / model_dir / args.split
        responses: dict[str, str] = {}
        if task_type in tasks:
            for record in _iter_prediction_records(prediction_dir) or []:
                rid = _record_id(record, task_type)
                if rid and rid not in responses:
                    responses[rid] = str(record.get("response") or "")

        rows = [{id_field: rid, "response": responses.get(rid, "")} for rid in expected]
        _write_jsonl(submission_dir / f"{task_type}.jsonl", rows, mode="w")
        missing = sum(1 for row in rows if not row["response"])
        logger.info("submission %s: wrote=%s missing_response=%s", task_type, len(rows), missing)

    # Create zip
    if not args.no_zip:
        zip_path = submission_dir / f"{args.team_name}_video.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for task in TASKS:
                task_file = submission_dir / f"{task}.jsonl"
                if task_file.exists():
                    archive.write(task_file, arcname=f"{task}.jsonl")
        logger.info("zip created: %s", zip_path)

    return submission_dir


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    tasks = expand_tasks(args.task)

    # Load all evidence sources upfront
    print(f"[DFS referee] Loading evidence sources...")
    evidence_sources = EvidenceSources(
        strong_dir=args.strong_dir,
        old_dir=args.old_dir,
        trident_dir=args.trident_dir,
        typeb_evidence_path=args.typeb_evidence if args.typeb_evidence.exists() else None,
    )
    print(f"  Strong (A): {sum(len(v) for v in evidence_sources.strong.values())} responses across {len(evidence_sources.strong)} tasks")
    print(f"  Old (B): {sum(len(v) for v in evidence_sources.old.values())} responses across {len(evidence_sources.old)} tasks")
    print(f"  Trident (C): {sum(len(v) for v in evidence_sources.trident.values())} responses across {len(evidence_sources.trident)} tasks")
    print(f"  Detector (D): {len(evidence_sources.detector)} samples")

    if args.dry_run:
        _plan(args, tasks, evidence_sources)
        return

    log_dir = _log_dir(args)
    logger = _setup_logging(log_dir)
    reasoning_log_path = log_dir / "reasoning.jsonl"
    errors_log_path = log_dir / "errors.jsonl"
    trace_log_path = log_dir / "trace.log"
    if args.overwrite:
        for path in (reasoning_log_path, errors_log_path, trace_log_path):
            if path.exists():
                path.unlink()

    logger.info(
        "start split=%s tasks=%s data_root=%s model=%s server=%s workers=%s "
        "max_depth=%s max_subtasks=%s reflection=%s video_target_frames=%s "
        "strong_dir=%s old_dir=%s trident_dir=%s typeb_evidence=%s",
        args.split,
        ",".join(tasks),
        args.data_root,
        args.model,
        args.server,
        args.workers,
        args.max_depth,
        args.max_subtasks,
        args.reflection,
        args.video_target_frames,
        args.strong_dir,
        args.old_dir,
        args.trident_dir,
        args.typeb_evidence,
    )
    logger.info(
        "evidence strong=%s old=%s trident=%s detector=%s",
        sum(len(v) for v in evidence_sources.strong.values()),
        sum(len(v) for v in evidence_sources.old.values()),
        sum(len(v) for v in evidence_sources.trident.values()),
        len(evidence_sources.detector),
    )
    logger.info("logs run=%s reasoning=%s trace=%s errors=%s", log_dir / "run.log", reasoning_log_path, trace_log_path, errors_log_path)

    for task_type in tasks:
        _run_task(
            args=args,
            logger=logger,
            task_type=task_type,
            reasoning_log_path=reasoning_log_path,
            errors_log_path=errors_log_path,
            trace_log_path=trace_log_path,
            evidence_sources=evidence_sources,
        )

    submission_dir = materialize_submission(args, tasks, logger)
    logger.info("done submission_dir=%s", submission_dir)
    print(f"[DFS referee] done. submission_dir={submission_dir}")


if __name__ == "__main__":
    main()
