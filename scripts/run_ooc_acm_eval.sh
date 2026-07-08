#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/cpu13374/Selab/TRIDENT_MM26MGC}"
DATASET_JSON="${DATASET_JSON:-/mnt/c/Users/CPU13374/Selab/images_test_acm/public_test_acm.json}"
IMAGE_ROOT="${IMAGE_ROOT:-/mnt/c/Users/CPU13374/Selab/images_test_acm}"
OUTPUT_JSONL="${OUTPUT_JSONL:-$PROJECT_ROOT/.runtime/ooc_acm_predictions.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-/home/cpu13374/miniforge3/envs/mhud-api/bin/python}"
LIMIT=""
RESUME=0

usage() {
  cat <<'EOF'
Run OOC DFS on the ACM public test JSONL and compute metrics.

Usage:
  scripts/run_ooc_acm_eval.sh [--limit N] [--resume] [--output PATH]

Environment overrides:
  PROJECT_ROOT   default: /home/cpu13374/Selab/TRIDENT_MM26MGC
  DATASET_JSON   default: /mnt/c/Users/CPU13374/Selab/images_test_acm/public_test_acm.json
  IMAGE_ROOT     default: /mnt/c/Users/CPU13374/Selab/images_test_acm
  OUTPUT_JSONL   default: $PROJECT_ROOT/.runtime/ooc_acm_predictions.jsonl
  PYTHON_BIN     default: /home/cpu13374/miniforge3/envs/mhud-api/bin/python

Before running, make sure vLLM is up and LLM_MODEL matches the served model.
Example:
  cd ~/Selab/TRIDENT_MM26MGC
  set -a; source .env; set +a
  export LLM_MODEL=../Qwen3.5-4B
  scripts/run_ooc_acm_eval.sh --limit 10
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit)
      LIMIT="${2:?--limit requires a number}"
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --output)
      OUTPUT_JSONL="${2:?--output requires a path}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cd "$PROJECT_ROOT"
mkdir -p "$(dirname "$OUTPUT_JSONL")"

export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" - "$DATASET_JSON" "$IMAGE_ROOT" "$OUTPUT_JSONL" "$LIMIT" "$RESUME" <<'PY'
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from mhud.ooc import OOCDFSAgent


dataset_json = Path(sys.argv[1])
image_root = Path(sys.argv[2])
output_jsonl = Path(sys.argv[3])
limit = int(sys.argv[4]) if sys.argv[4] else None
resume = sys.argv[5] == "1"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "?:??"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def progress_bar(done_count: int, total_count: int, width: int = 28) -> str:
    if total_count <= 0:
        return "[" + "-" * width + "]"
    filled = int(width * done_count / total_count)
    filled = min(width, max(0, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def print_progress(
    *,
    done_count: int,
    total_count: int,
    started_at: float,
    metrics_payload: dict,
    last_index: int | None = None,
    last_status: str | None = None,
    last_pred: int | None = None,
    final: bool = False,
) -> None:
    elapsed = time.perf_counter() - started_at
    rate = done_count / elapsed if elapsed > 0 else 0.0
    remaining = total_count - done_count
    eta = remaining / rate if rate > 0 and remaining > 0 else 0.0
    percent = (done_count / total_count * 100.0) if total_count else 100.0
    sec_per_item = elapsed / done_count if done_count else 0.0
    suffix = (
        f"{percent:6.2f}% {done_count}/{total_count} "
        f"{progress_bar(done_count, total_count)} "
        f"elapsed {format_duration(elapsed)} "
        f"eta {format_duration(eta)} "
        f"{sec_per_item:.1f}s/it "
        f"acc {metrics_payload.get('accuracy', 0):.4f} "
        f"mf1 {metrics_payload.get('macro_f1', 0):.4f}"
    )
    if last_index is not None:
        suffix += f" idx {last_index}"
    if last_status is not None:
        suffix += f" {last_status}"
    if last_pred is not None:
        suffix += f" pred {last_pred}"
    end = "\n" if final else "\r"
    print(suffix, end=end, flush=True)


def load_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["_line_no"] = line_no
            rows.append(item)
    return rows


def load_done(path: Path):
    done = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[item.get("index")] = item
    return done


def metrics(records):
    usable = [r for r in records if r.get("status") == "ok"]
    if not usable:
        return {"n": 0}
    tp = sum(1 for r in usable if r["gold"] == 1 and r["pred"] == 1)
    tn = sum(1 for r in usable if r["gold"] == 0 and r["pred"] == 0)
    fp = sum(1 for r in usable if r["gold"] == 0 and r["pred"] == 1)
    fn = sum(1 for r in usable if r["gold"] == 1 and r["pred"] == 0)
    acc = (tp + tn) / len(usable)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p0 = tn / (tn + fn) if tn + fn else 0.0
    r0 = tn / (tn + fp) if tn + fp else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    macro_f1 = (f1 + f1_0) / 2
    return {
        "n": len(usable),
        "accuracy": acc,
        "precision_ooc": precision,
        "recall_ooc": recall,
        "f1_ooc": f1,
        "f1_nooc": f1_0,
        "macro_f1": macro_f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


async def main():
    if not dataset_json.is_file():
        raise SystemExit(f"Dataset JSONL not found: {dataset_json}")
    if not image_root.is_dir():
        raise SystemExit(f"Image root not found: {image_root}")

    rows = load_rows(dataset_json)
    if limit is not None:
        rows = rows[:limit]
    done = load_done(output_jsonl) if resume else {}
    mode = "a" if resume else "w"
    all_records = list(done.values()) if resume else []

    print(f"dataset={dataset_json}")
    print(f"image_root={image_root}")
    print(f"output={output_jsonl}")
    print(f"rows={len(rows)} resume_done={len(done)}")
    print(f"label_counts={dict(Counter(int(r['context_label']) for r in rows))}")
    print(f"llm_base={os.getenv('MHUD_NATIVE_LLM_BASE_URL') or os.getenv('LLM_BASE_URL')}")
    print(f"llm_model={os.getenv('LLM_MODEL')}")

    agent = OOCDFSAgent.from_env()
    started = time.perf_counter()
    if all_records:
        print_progress(
            done_count=len(all_records),
            total_count=len(rows),
            started_at=started,
            metrics_payload=metrics(all_records),
        )
    with output_jsonl.open(mode, encoding="utf-8") as out:
        for idx, row in enumerate(rows):
            if idx in done:
                continue
            image_path = image_root / row["img_local_path"]
            gold = int(row["context_label"])
            record = {
                "index": idx,
                "img_local_path": row["img_local_path"],
                "gold": gold,
                "caption1": row.get("caption1", ""),
                "caption2": row.get("caption2", ""),
            }
            try:
                result = await agent.run(
                    text=row.get("caption1", ""),
                    reference_text=row.get("caption2", ""),
                    image_path=image_path,
                    request_id=f"acm-{idx}",
                )
                record.update({
                    "status": "ok",
                    "pred": int(result.result),
                    "label": result.label,
                    "explanation": result.explanation,
                    "taxonomy": result.taxonomy,
                    "findings": [f.model_dump(mode="json") for f in result.findings],
                    "llm": result.llm.model_dump(mode="json"),
                    "timings": result.timings,
                })
            except Exception as exc:
                record.update({
                    "status": "error",
                    "pred": None,
                    "label": None,
                    "error": f"{exc.__class__.__name__}: {exc}",
                })
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            all_records.append(record)
            m = metrics(all_records)
            print_progress(
                done_count=len(all_records),
                total_count=len(rows),
                started_at=started,
                metrics_payload=m,
                last_index=idx,
                last_status=record["status"],
                last_pred=record.get("pred"),
            )

    elapsed = time.perf_counter() - started
    final = metrics(all_records)
    print_progress(
        done_count=len(all_records),
        total_count=len(rows),
        started_at=started,
        metrics_payload=final,
        final=True,
    )
    print("FINAL_METRICS " + json.dumps(final, ensure_ascii=False, sort_keys=True))
    print(f"elapsed_seconds={elapsed:.1f}")


asyncio.run(main())
PY
