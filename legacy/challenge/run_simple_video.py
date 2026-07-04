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
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import urlparse

from tqdm import tqdm

from agent.agent_simple import SimpleVideoAgent
from starter_kit.blind_data import BlindBatch, BlindItem, expand_tasks, load_batches, task_info, task_system_hint
from starter_kit.runtime.types import TaskSample

try:
    from validate_submission import load_expected_ids
except ModuleNotFoundError:
    def load_expected_ids(data_root: Path, split: str, task_type: str, modality: str = "video") -> list[str]:
        batches = load_batches(
            data_root=Path(data_root).resolve(),
            task_type=task_type,
            split=split,
            allowed_modalities=[modality],
            max_samples=None,
            question_files=None,
        )
        return [item.record_id for batch in batches for item in batch.items]


DEFAULT_DATA_ROOT = Path("/raid/hvtham/trident/data")
DEFAULT_MODEL = "/raid/hvtham/SoccerNet/Qwen3.5-9B"
DEFAULT_SERVER = "http://127.0.0.1:22002/v1"
DEFAULT_OUTPUT_ROOT = Path("starter_kit_outputs_simple")
DEFAULT_WORKERS = 4
TASKS = ("typeb_oeq", "typea_oeq", "mcq", "tfq")
ID_FIELDS = {
    "typeb_oeq": "sample_id",
    "typea_oeq": "sample_id",
    "mcq": "question_id",
    "tfq": "question_id",
}


class SimpleOpenAIHTTPClient:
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

    def create(self, **kwargs: Any) -> Any:
        payload = dict(kwargs)
        extra_body = payload.pop("extra_body", None)
        if isinstance(extra_body, dict):
            payload.update(extra_body)
        payload["stream"] = False
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._client._api_key:
            headers["Authorization"] = f"Bearer {self._client._api_key}"

        conn = http.client.HTTPConnection(self._client._host, self._client._port, timeout=self._client._timeout)
        try:
            conn.request("POST", f"{self._client._prefix}/chat/completions", body=body, headers=headers)
            response = conn.getresponse()
            data = response.read()
        finally:
            conn.close()

        if response.status >= 400:
            detail = data.decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"vLLM request failed with HTTP {response.status}: {detail}")

        decoded = json.loads(data.decode("utf-8"))
        content = decoded.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=str(content)))])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-shot simple VLM agent on TRIDENT video track.")
    parser.add_argument("--split", default="public_val", choices=("train", "public_val", "private_test"))
    parser.add_argument("--task", default="all", help="One of: all, typeb_oeq, typea_oeq, mcq, tfq")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--submission-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--submission-scope", choices=("all", "task"), default="all")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-files", nargs="+", default=None)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--video-target-frames", type=int, default=16)
    parser.add_argument(
        "--mcq-mode",
        choices=("single", "tf_checks"),
        default="single",
        help="MCQ strategy: one-shot prompt or independent True/False checks for each non-E option.",
    )
    return parser.parse_args()


def sanitize_model_id(model_id: str) -> str:
    raw = str(model_id or "").rstrip("/")
    base = Path(raw).name or raw
    return base.replace(":", "_").replace("/", "_")


def _rich_output_path(output_root: Path, task_type: str, split: str, model_id: str, source_path: Path) -> Path:
    return output_root / task_type / sanitize_model_id(model_id) / split / f"{source_path.stem}.jsonl"


def _submission_dir(args: argparse.Namespace) -> Path:
    if args.submission_dir is not None:
        return args.submission_dir
    return Path("simple_submissions") / f"{args.split}_video"


def _log_dir(args: argparse.Namespace) -> Path:
    if args.log_dir is not None:
        return args.log_dir
    return args.output_root / "simple_logs" / sanitize_model_id(args.model) / args.split


def _setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("simple_video_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]], mode: str = "a") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def _existing_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(row.get("record_id") or row.get("sample_id") or row.get("question_id") or "").strip()
            if rid:
                ids.add(rid)
    return ids


def _normalize_mc_options(question: str, options: Any) -> dict[str, str] | Any:
    if not isinstance(options, list):
        return options
    out = {chr(ord("A") + idx): str(value) for idx, value in enumerate(options)}
    if "none of the options are correct" in (question or "").lower():
        out.setdefault("E", "None of the options are correct")
    return out


def _agent_item(blind_item: BlindItem, task_type: str, mcq_mode: str = "single") -> dict[str, Any]:
    sample: TaskSample = blind_item.sample
    meta = blind_item.metadata
    item: dict[str, Any] = {
        "task_type": task_type,
        "media_path": sample.fake_path,
        "modality": "video",
        "prompt": sample.prompt,
        "system_hint": task_system_hint(task_type),
        "use_baseline_prompt": True,
    }
    if task_type in {"typea_oeq", "typeb_oeq"}:
        item["sample_id"] = blind_item.record_id
    else:
        question = str(meta.get("raw_question") or sample.prompt or "")
        item["question_id"] = blind_item.record_id
        item["sample_id"] = meta.get("sample_id") or sample.sample_id
        item["question"] = question
        item["question_type"] = meta.get("question_type")
        item["artifact_type"] = meta.get("artifact_type")
        if task_type == "mcq":
            item["options"] = _normalize_mc_options(question, meta.get("options"))
            item["mcq_mode"] = mcq_mode
        else:
            item["artifact"] = meta.get("artifact")
            item["location"] = meta.get("location")
    return item


def _parse_typeb_label(text: str) -> Optional[str]:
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
    letters: list[str] = []
    for match in re.finditer(r"\b([A-E])\b", (text or "").upper()):
        letter = match.group(1)
        if letter not in letters:
            letters.append(letter)
    non_e = [letter for letter in letters if letter != "E"]
    if non_e:
        return non_e
    return ["E"] if "E" in letters else []


def _parse_tf_answer(text: str) -> Optional[str]:
    match = re.search(r"\b(true|false)\b", text or "", flags=re.IGNORECASE)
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
            return {"mcq": f"{self.score_sum / self.seen:.3f}", "n": str(self.seen), "bad": str(self.invalid)}
        metric = "typeb_acc" if self.task_type == "typeb_oeq" else "tfq_acc"
        return {
            metric: f"{self.correct / self.seen:.3f}",
            "correct": str(self.correct),
            "total": str(self.seen),
            "bad": str(self.invalid),
        }


def _fallback_response(task_type: str) -> str:
    if task_type == "typeb_oeq":
        return "Likely Authentic.\nObserved artifacts: None clearly observed."
    if task_type == "typea_oeq":
        return "Observed artifacts: None clearly observed."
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
    raw_response: str,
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
        "split": split,
        "record_id": blind_item.record_id,
        "model_id": model_id,
        "response": response,
        "raw_response": raw_response,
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


class WorkerState(threading.local):
    def __init__(self) -> None:
        self.agent: SimpleVideoAgent | None = None


def _llm_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "model_server": args.server,
        "api_key": args.api_key,
        "generate_cfg": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    }


def _process_one(
    *,
    args: argparse.Namespace,
    state: WorkerState,
    task_type: str,
    blind_item: BlindItem,
) -> tuple[str, str, str, float, int, Optional[str], dict[str, Any]]:
    attempts = 0
    error: Optional[str] = None
    response = ""
    raw_response = ""
    trace: dict[str, Any] = {}
    start = time.perf_counter()
    while attempts <= args.max_retries:
        try:
            if state.agent is None:
                state.agent = SimpleVideoAgent(
                    _llm_cfg(args),
                    custom_client=SimpleOpenAIHTTPClient(args.server, args.api_key),
                    video_target_frames=args.video_target_frames,
                )
            response = state.agent.process_item(
                _agent_item(blind_item, task_type, args.mcq_mode),
                data_root=args.data_root,
                task_type=task_type,
            )
            trace = dict(state.agent.last_trace)
            raw_response = str(trace.get("raw_response") or "")
            error = None
            break
        except Exception as exc:  # noqa: BLE001
            error = f"{exc.__class__.__name__}: {exc}"
            attempts += 1
            if attempts > args.max_retries:
                response = _fallback_response(task_type)
                raw_response = ""
                break
    latency_ms = (time.perf_counter() - start) * 1000.0
    return blind_item.record_id, response, raw_response, latency_ms, max(0, attempts), error, trace


def _load_video_batches(args: argparse.Namespace, task_type: str) -> list[BlindBatch]:
    return load_batches(
        data_root=args.data_root.resolve(),
        task_type=task_type,
        split=args.split,
        allowed_modalities=["video"],
        max_samples=args.max_samples,
        question_files=args.question_files,
    )


def _pending_items(args: argparse.Namespace, task_type: str, batch: BlindBatch) -> tuple[Path, list[BlindItem], int]:
    output_path = _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)
    if args.overwrite and output_path.exists():
        return output_path, list(batch.items), 0
    seen = _existing_ids(output_path)
    pending = [item for item in batch.items if item.record_id not in seen]
    return output_path, pending, len(seen)


def _run_task(
    *,
    args: argparse.Namespace,
    logger: logging.Logger,
    task_type: str,
    responses_log_path: Path,
    errors_log_path: Path,
) -> None:
    batches = _load_video_batches(args, task_type)
    prepared = []
    total_pending = 0
    total_existing = 0
    for batch in batches:
        output_path, pending, existing = _pending_items(args, task_type, batch)
        prepared.append((batch, output_path, pending, existing))
        total_pending += len(pending)
        total_existing += existing

    logger.info("%s:%s batches=%s pending=%s existing=%s", task_type, args.split, len(batches), total_pending, total_existing)
    if total_pending <= 0:
        return

    live_score = LiveScoreTracker(task_type)
    progress = tqdm(total=total_pending, desc=f"simple:{task_type}", unit="item", dynamic_ncols=True)
    progress.set_postfix(live_score.postfix(), refresh=False)
    state = WorkerState()
    try:
        for batch, output_path, pending, existing in prepared:
            if args.overwrite and output_path.exists():
                output_path.unlink()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if not pending:
                continue
            with output_path.open("a", encoding="utf-8") as out_handle:
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                    futures = {
                        executor.submit(_process_one, args=args, state=state, task_type=task_type, blind_item=item): item
                        for item in pending
                    }
                    for future in as_completed(futures):
                        item = futures[future]
                        try:
                            record_id, response, raw_response, latency_ms, fallback_count, error, trace = future.result()
                        except Exception as exc:  # noqa: BLE001
                            record_id = item.record_id
                            response = _fallback_response(task_type)
                            raw_response = ""
                            latency_ms = 0.0
                            fallback_count = args.max_retries
                            error = f"{exc.__class__.__name__}: {exc}"
                            trace = {}

                        record = _build_record(
                            task_type=task_type,
                            split=args.split,
                            model_id=args.model,
                            source_path=batch.source_path,
                            blind_item=item,
                            response=response,
                            raw_response=raw_response,
                            latency_ms=latency_ms,
                            fallback_count=fallback_count,
                            error=error,
                        )
                        out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_handle.flush()
                        live_score.update(item, record)
                        row = {
                            "task_type": task_type,
                            "record_id": record_id,
                            "response": response,
                            "raw_response": raw_response,
                            "latency_ms": latency_ms,
                            "error": error,
                            "trace": trace,
                        }
                        _write_jsonl(responses_log_path, [row])
                        if error:
                            _write_jsonl(errors_log_path, [{**row, "source_file": str(batch.source_path)}])
                            logger.error("%s:%s failed %s", task_type, record_id, error)
                        else:
                            logger.info("%s:%s %.1fms response=%s", task_type, record_id, latency_ms, response.replace("\n", " | "))
                        progress.set_postfix(live_score.postfix(), refresh=False)
                        progress.update(1)
    finally:
        progress.close()
    logger.info("%s:%s live_score=%s", task_type, args.split, live_score.postfix())


def _plan(args: argparse.Namespace, tasks: Sequence[str]) -> None:
    print(f"[Simple video] split={args.split} data_root={args.data_root} model={args.model} server={args.server}")
    for task_type in tasks:
        batches = _load_video_batches(args, task_type)
        total = sum(len(batch.items) for batch in batches)
        print(f"  - {task_type}: batches={len(batches)} items={total}")
        for batch in batches:
            out = _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)
            print(f"      {batch.source_path.name}: {len(batch.items)} -> {out}")


def _iter_prediction_records(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    for jsonl_path in sorted(path.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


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


def materialize_submission(args: argparse.Namespace, tasks: Sequence[str], logger: logging.Logger) -> Path:
    submission_dir = _submission_dir(args)
    submission_dir.mkdir(parents=True, exist_ok=True)
    model_dir = sanitize_model_id(args.model)
    tasks_to_write = TASKS if args.submission_scope == "all" else tuple(task for task in TASKS if task in set(tasks))

    for task_type in tasks_to_write:
        id_field = ID_FIELDS[task_type]
        expected = load_expected_ids(args.data_root.resolve(), args.split, task_type, modality="video")
        prediction_dir = args.output_root / task_type / model_dir / args.split
        responses: dict[str, str] = {}
        if task_type in tasks:
            for record in _iter_prediction_records(prediction_dir) or []:
                rid = _record_id(record, task_type)
                if rid and rid not in responses:
                    responses[rid] = str(record.get("response") or "")
        rows = [{id_field: rid, "response": responses.get(rid, "")} for rid in expected]
        _write_jsonl(submission_dir / f"{task_type}.jsonl", rows, mode="w")
        logger.info("submission %s wrote=%s missing=%s", task_type, len(rows), sum(1 for row in rows if not row["response"]))

    return submission_dir


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    tasks = expand_tasks(args.task)

    if args.dry_run:
        _plan(args, tasks)
        return

    log_dir = _log_dir(args)
    logger = _setup_logging(log_dir)
    responses_log_path = log_dir / "responses.jsonl"
    errors_log_path = log_dir / "errors.jsonl"
    if args.overwrite:
        for path in (responses_log_path, errors_log_path):
            if path.exists():
                path.unlink()

    logger.info(
        "start simple split=%s tasks=%s model=%s server=%s workers=%s output_root=%s",
        args.split,
        ",".join(tasks),
        args.model,
        args.server,
        args.workers,
        args.output_root,
    )
    logger.info("mcq_mode=%s", args.mcq_mode)
    logger.info("logs run=%s responses=%s errors=%s", log_dir / "run.log", responses_log_path, errors_log_path)

    for task_type in tasks:
        _run_task(
            args=args,
            logger=logger,
            task_type=task_type,
            responses_log_path=responses_log_path,
            errors_log_path=errors_log_path,
        )

    submission_dir = materialize_submission(args, tasks, logger)
    logger.info("done submission_dir=%s", submission_dir)
    print(f"[Simple video] done. submission_dir={submission_dir}")


if __name__ == "__main__":
    main()
