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
from typing import Any, Optional, Sequence

from tqdm import tqdm

from agent.agent_evidence_video import EvidenceVideoAgent
from run_simple_video import (
    DEFAULT_DATA_ROOT,
    DEFAULT_MODEL,
    DEFAULT_SERVER,
    ID_FIELDS,
    TASKS,
    LiveScoreTracker,
    SimpleOpenAIHTTPClient,
    _agent_item,
    _build_record,
    _existing_ids,
    _fallback_response,
    _load_video_batches,
    _rich_output_path,
    _write_jsonl,
    materialize_submission,
    sanitize_model_id,
)
from starter_kit.blind_data import BlindBatch, BlindItem, expand_tasks


DEFAULT_OUTPUT_ROOT = Path("starter_kit_outputs_evidence")
DEFAULT_WORKERS = 2
DEFAULT_EVIDENCE_WORKERS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run evidence-guided VLM agent on TRIDENT video track.")
    parser.add_argument("--split", default="public_val", choices=("train", "public_val", "private_test"))
    parser.add_argument("--task", default="all", help="One of: all, typeb_oeq, typea_oeq, mcq, tfq")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--evidence-workers", type=int, default=DEFAULT_EVIDENCE_WORKERS)
    parser.add_argument("--evidence-max-tokens", type=int, default=256)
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
    return parser.parse_args()


def _submission_dir(args: argparse.Namespace) -> Path:
    if args.submission_dir is not None:
        return args.submission_dir
    return Path("evidence_submissions") / f"{args.split}_video"


def _log_dir(args: argparse.Namespace) -> Path:
    if args.log_dir is not None:
        return args.log_dir
    return args.output_root / "evidence_logs" / sanitize_model_id(args.model) / args.split


def _setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("evidence_video_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


class WorkerState(threading.local):
    def __init__(self) -> None:
        self.agent: EvidenceVideoAgent | None = None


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
                state.agent = EvidenceVideoAgent(
                    _llm_cfg(args),
                    custom_client=SimpleOpenAIHTTPClient(args.server, args.api_key),
                    video_target_frames=args.video_target_frames,
                    evidence_workers=args.evidence_workers,
                    evidence_max_tokens=args.evidence_max_tokens,
                )
            response = state.agent.process_item(_agent_item(blind_item, task_type), data_root=args.data_root, task_type=task_type)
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
    evidence_log_path: Path,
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

    logger.info(
        "%s:%s batches=%s pending=%s existing=%s item_workers=%s evidence_workers=%s",
        task_type,
        args.split,
        len(batches),
        total_pending,
        total_existing,
        args.workers,
        args.evidence_workers,
    )
    if total_pending <= 0:
        return

    live_score = LiveScoreTracker(task_type)
    progress = tqdm(total=total_pending, desc=f"evidence:{task_type}", unit="item", dynamic_ncols=True)
    progress.set_postfix(live_score.postfix(), refresh=False)
    state = WorkerState()
    try:
        for batch, output_path, pending, _existing in prepared:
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
                            "selected_aspects": trace.get("selected_aspects", []),
                            "evidence": trace.get("evidence", []),
                            "evidence_text": trace.get("evidence_text", ""),
                        }
                        _write_jsonl(evidence_log_path, [row])
                        if error:
                            _write_jsonl(errors_log_path, [{**row, "source_file": str(batch.source_path)}])
                            logger.error("%s:%s failed %s", task_type, record_id, error)
                        else:
                            logger.info(
                                "%s:%s %.1fms aspects=%s response=%s",
                                task_type,
                                record_id,
                                latency_ms,
                                ",".join(trace.get("selected_aspects", [])),
                                response.replace("\n", " | "),
                            )
                        progress.set_postfix(live_score.postfix(), refresh=False)
                        progress.update(1)
    finally:
        progress.close()
    logger.info("%s:%s live_score=%s", task_type, args.split, live_score.postfix())


def _plan(args: argparse.Namespace, tasks: Sequence[str]) -> None:
    print(
        f"[Evidence video] split={args.split} data_root={args.data_root} model={args.model} "
        f"server={args.server} workers={args.workers} evidence_workers={args.evidence_workers}"
    )
    for task_type in tasks:
        batches = _load_video_batches(args, task_type)
        total = sum(len(batch.items) for batch in batches)
        print(f"  - {task_type}: batches={len(batches)} items={total}")
        for batch in batches:
            out = _rich_output_path(args.output_root, task_type, args.split, args.model, batch.source_path)
            print(f"      {batch.source_path.name}: {len(batch.items)} -> {out}")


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
    evidence_log_path = log_dir / "evidence.jsonl"
    errors_log_path = log_dir / "errors.jsonl"
    if args.overwrite:
        for path in (evidence_log_path, errors_log_path):
            if path.exists():
                path.unlink()

    logger.info(
        "start evidence split=%s tasks=%s model=%s server=%s workers=%s evidence_workers=%s output_root=%s",
        args.split,
        ",".join(tasks),
        args.model,
        args.server,
        args.workers,
        args.evidence_workers,
        args.output_root,
    )
    logger.info("logs run=%s evidence=%s errors=%s", log_dir / "run.log", evidence_log_path, errors_log_path)
    logger.info("submission id fields=%s", {task: ID_FIELDS[task] for task in TASKS})

    for task_type in tasks:
        _run_task(
            args=args,
            logger=logger,
            task_type=task_type,
            evidence_log_path=evidence_log_path,
            errors_log_path=errors_log_path,
        )

    args.submission_dir = _submission_dir(args)
    submission_dir = materialize_submission(args, tasks, logger)
    logger.info("done submission_dir=%s", submission_dir)
    print(f"[Evidence video] done. submission_dir={submission_dir}")


if __name__ == "__main__":
    main()
