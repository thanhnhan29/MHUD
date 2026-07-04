from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from tqdm import tqdm

from agent.agent_dfs_image import IMAGE_ALLOWED_TOOLS, DeepfakeDFSImageAgent
from agent.config_dfs import DFSAgentConfig
from run_dfs_video import (
    LiveScoreTracker,
    SimpleOpenAIHTTPClient,
    _append_trace,
    _existing_ids,
    _fallback_response,
    _format_trace_block,
    _log_stage_summary,
    _parse_mc_choices,
    _parse_tf_answer,
    _parse_typeb_label,
    _rich_output_path,
    _write_jsonl,
    sanitize_model_id,
)
from starter_kit.blind_data import BlindBatch, BlindItem, expand_tasks, load_batches, task_info
from starter_kit.runtime.types import TaskSample
from validate_submission import load_expected_ids


DEFAULT_DATA_ROOT = Path("/raid/hvtham/trident/data")
DEFAULT_MODEL = "/raid/hvtham/SoccerNet/Qwen3.5-9B"
DEFAULT_SERVER = "http://127.0.0.1:22002/v1"
DEFAULT_OUTPUT_ROOT = Path("starter_kit_outputs_image")
DEFAULT_WORKERS = 4
DEFAULT_MAX_SUBTASKS = 5
TASKS = ("typeb_oeq", "typea_oeq", "mcq", "tfq")
ID_FIELDS = {
    "typeb_oeq": "sample_id",
    "typea_oeq": "sample_id",
    "mcq": "question_id",
    "tfq": "question_id",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DFS deepfake agent on the TRIDENT image track.")
    parser.add_argument("--split", default="public_val", choices=("train", "public_val", "private_test"))
    parser.add_argument("--task", default="all", help="One of: all, typeb_oeq, typea_oeq, mcq, tfq")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--submission-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional explicit log directory for this run.")
    parser.add_argument(
        "--image-forensic-hints",
        type=Path,
        default=None,
        help="Optional JSONL of detector hints keyed by sample_id, question_id, or record_id.",
    )
    parser.add_argument(
        "--submission-scope",
        choices=("all", "task"),
        default="all",
        help="Write all submission files, or only the task files requested by this run.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-files", nargs="+", default=None, help="Optional MCQ/TFQ json files to run.")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-depth", type=int, default=DFSAgentConfig().max_depth)
    parser.add_argument("--max-subtasks", type=int, default=DEFAULT_MAX_SUBTASKS)
    parser.add_argument("--image-max-size", type=int, default=DFSAgentConfig().image_max_size)
    parser.add_argument(
        "--reflection",
        action=argparse.BooleanOptionalAction,
        default=DFSAgentConfig().enable_reflection,
        help="Enable DFS reflection steps. Use --no-reflection to disable.",
    )
    return parser.parse_args()


def _submission_dir(args: argparse.Namespace) -> Path:
    if args.submission_dir is not None:
        return args.submission_dir
    return Path("dfs_submissions") / f"{args.split}_image"


def _log_dir(args: argparse.Namespace) -> Path:
    if args.log_dir is not None:
        return args.log_dir
    return args.output_root / "dfs_image_logs" / sanitize_model_id(args.model) / args.split


def _setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dfs_image_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logger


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
    image_forensic_hints: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sample: TaskSample = blind_item.sample
    meta = blind_item.metadata
    item: dict[str, Any] = {
        "task_type": task_type,
        "media_path": sample.fake_path,
        "modality": "image",
    }
    hint = _hint_for_item(blind_item, image_forensic_hints)
    if hint:
        item["image_forensic_hints"] = hint

    if task_type in {"typea_oeq", "typeb_oeq"}:
        item["sample_id"] = blind_item.record_id
        item["prompt"] = sample.prompt
        if task_type == "typeb_oeq" and hint:
            item["prompt"] = f"{sample.prompt}\n\n{_format_typeb_image_evidence(hint)}"
    else:
        question = str(meta.get("raw_question") or sample.prompt or "")
        item["question_id"] = blind_item.record_id
        item["sample_id"] = meta.get("sample_id") or sample.sample_id
        item["question"] = question
        item["question_type"] = meta.get("question_type")
        item["artifact_type"] = meta.get("artifact_type")
        if task_type == "mcq":
            item["options"] = _normalize_mc_options(question, meta.get("options"))
        else:
            item["artifact"] = meta.get("artifact")
            item["location"] = meta.get("location")
    return item


def _format_typeb_image_evidence(hint: dict[str, Any]) -> str:
    label = _hint_label(hint)
    if label == "fake":
        final_label = "Likely Manipulated"
    elif label == "real":
        final_label = "Likely Authentic"
    else:
        final_label = "Unknown"
    fake_prob = hint.get("fake_prob")
    real_prob = hint.get("real_prob")
    prob_text = ""
    if fake_prob is not None or real_prob is not None:
        prob_text = f"\nOmniAID probabilities: real_prob={real_prob}, fake_prob={fake_prob}."
    return (
        "=== AUTHORITATIVE IMAGE DETECTOR EVIDENCE ===\n"
        "Detector: OmniAID-DINO.\n"
        f"Required Type-B final label: {final_label}.\n"
        f"{prob_text}\n"
        "This detector label is mandatory for Type-B. Do not change it. "
        "Use visual inspection only to explain the label with visible artifacts or absence of clear artifacts. "
        "Do not mention model internals in the final answer.\n"
        "=== END IMAGE DETECTOR EVIDENCE ==="
    )


def _hint_label(hint: dict[str, Any]) -> str | None:
    for key in ("prediction", "pred_text", "pred_label", "label", "detector_label", "omniaid_label"):
        value = str(hint.get(key) or "").strip().lower()
        if value in {"fake", "manipulated", "likely manipulated"}:
            return "fake"
        if value in {"real", "authentic", "likely authentic"}:
            return "real"
    pred = hint.get("pred")
    if pred == 1 or pred is True:
        return "fake"
    if pred == 0 or pred is False:
        return "real"
    return None


def _hint_for_item(
    blind_item: BlindItem,
    hints_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not hints_by_id:
        return None
    candidates = [
        blind_item.record_id,
        str(blind_item.metadata.get("sample_id") or ""),
        str(blind_item.sample.sample_id or ""),
    ]
    for key in candidates:
        if key and key in hints_by_id:
            return hints_by_id[key]
    return None


def _load_image_forensic_hints(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"image forensic hints file not found: {path}")
    hints_by_id: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}:{line_no}") from exc
            key = str(record.get("question_id") or record.get("sample_id") or record.get("record_id") or "").strip()
            if not key:
                continue
            if key in hints_by_id:
                raise ValueError(f"duplicate hint id in {path}: {key}")
            hints_by_id[key] = record
    return hints_by_id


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


class WorkerState(threading.local):
    def __init__(self) -> None:
        self.agent: DeepfakeDFSImageAgent | None = None


def _agent_config(args: argparse.Namespace) -> DFSAgentConfig:
    return DFSAgentConfig.from_dict(
        {
            "max_depth": args.max_depth,
            "max_subtasks_per_level": args.max_subtasks,
            "image_max_size": args.image_max_size,
            "enable_reflection": args.reflection,
            "allowed_tools": IMAGE_ALLOWED_TOOLS,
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


def _process_one(
    *,
    args: argparse.Namespace,
    state: WorkerState,
    task_type: str,
    blind_item: BlindItem,
) -> tuple[str, str, float, int, Optional[str], list[dict[str, Any]]]:
    attempts = 0
    last_error: Optional[str] = None
    response = ""
    start_ts = time.perf_counter()
    agent: DeepfakeDFSImageAgent | None = None
    start_len = 0

    while attempts <= args.max_retries:
        try:
            if state.agent is None:
                state.agent = DeepfakeDFSImageAgent(
                    _llm_cfg(args),
                    config=_agent_config(args),
                    custom_client=SimpleOpenAIHTTPClient(args.server, args.api_key),
                )
            agent = state.agent
            start_len = len(agent.stage_log)
            response = agent.process_item(
                _agent_item(
                    blind_item,
                    task_type,
                    getattr(args, "image_forensic_hints_by_id", None),
                ),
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
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output_path.exists():
        output_path.unlink()

    logger.info(
        "%s:%s %s pending=%s existing=%s output=%s",
        task_type,
        args.split,
        batch.source_path.name,
        len(pending),
        existing_count,
        output_path,
    )
    if not pending:
        return

    state = WorkerState()
    with output_path.open("a", encoding="utf-8") as out_handle:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(_process_one, args=args, state=state, task_type=task_type, blind_item=item): item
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


def _load_image_batches(args: argparse.Namespace, task_type: str) -> list[BlindBatch]:
    return load_batches(
        data_root=args.data_root.resolve(),
        task_type=task_type,
        split=args.split,
        allowed_modalities=["image"],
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
) -> None:
    batches = _load_image_batches(args, task_type)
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
        task_type,
        args.split,
        total_items,
        total_pending,
        total_existing,
        len(batches),
    )
    if total_pending <= 0:
        logger.info("%s:%s no pending items", task_type, args.split)
        return

    live_score = LiveScoreTracker(task_type)
    progress = tqdm(total=total_pending, desc=f"{task_type}:all", unit="item", dynamic_ncols=True)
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
            )
    finally:
        progress.close()
    logger.info("%s:%s task_live_score=%s", task_type, args.split, live_score.postfix())


def _plan(args: argparse.Namespace, tasks: Sequence[str]) -> None:
    print(f"[DFS image] split={args.split} data_root={args.data_root} model={args.model} server={args.server}")
    for task_type in tasks:
        batches = _load_image_batches(args, task_type)
        total = sum(len(batch.items) for batch in batches)
        print(f"  - {task_type}: batches={len(batches)} items={total}")
        for batch in batches:
            out = _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)
            print(f"      {batch.source_path.name}: {len(batch.items)} -> {out}")


def _record_modality(record: dict[str, Any]) -> str:
    value = str(record.get("modality") or "").strip().lower()
    if value:
        return "image" if value == "img" else value
    sample = record.get("sample")
    if isinstance(sample, dict):
        value = str(sample.get("modality") or "").strip().lower()
        if value:
            return "image" if value == "img" else value
    media_path = str(record.get("media_path") or "").lower()
    if "/image/" in media_path:
        return "image"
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
                if _record_modality(row) == "image":
                    yield row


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
        expected = load_expected_ids(args.data_root.resolve(), args.split, task_type, modality="image")
        prediction_dir = args.output_root / task_type / model_dir / args.split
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

    return submission_dir


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    args.image_forensic_hints_by_id = _load_image_forensic_hints(args.image_forensic_hints)
    tasks = expand_tasks(args.task)

    if args.dry_run:
        _plan(args, tasks)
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
        "start split=%s tasks=%s data_root=%s model=%s server=%s workers=%s max_depth=%s max_subtasks=%s reflection=%s image_max_size=%s hints=%s",
        args.split,
        ",".join(tasks),
        args.data_root,
        args.model,
        args.server,
        args.workers,
        args.max_depth,
        args.max_subtasks,
        args.reflection,
        args.image_max_size,
        args.image_forensic_hints,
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
        )

    submission_dir = materialize_submission(args, tasks, logger)
    logger.info("done submission_dir=%s", submission_dir)
    print(f"[DFS image] done. submission_dir={submission_dir}")


if __name__ == "__main__":
    main()
