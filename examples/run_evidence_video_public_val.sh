#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
SERVER="${SERVER:-http://127.0.0.1:22002/v1}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
WORKERS="${WORKERS:-2}"
EVIDENCE_WORKERS="${EVIDENCE_WORKERS:-4}"
TASK="${TASK:-all}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/starter_kit_outputs_evidence}"
SUBMISSION_DIR="${SUBMISSION_DIR:-$ROOT_DIR/evidence_submissions/public_val_video}"
MODEL_TAG="$(basename "${MODEL%/}")"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/evidence_parallel_logs/$MODEL_TAG/public_val}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      TASK="$2"
      shift 2
      ;;
    --task=*)
      TASK="${1#--task=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$TASK" == "all" ]]; then
  TASK_LIST=(typeb_oeq typea_oeq mcq tfq)
else
  TASK_LIST=("$TASK")
fi

mkdir -p "$LOG_ROOT"
echo "[Evidence video] split=public_val tasks=${TASK_LIST[*]} workers=$WORKERS evidence_workers=$EVIDENCE_WORKERS logs=$LOG_ROOT"

PIDS=()
PID_TASKS=()
for task in "${TASK_LIST[@]}"; do
  TASK_LOG_DIR="$LOG_ROOT/$task"
  mkdir -p "$TASK_LOG_DIR"
  echo "[Evidence video] start task=$task console_log=$TASK_LOG_DIR/console.log"
  (
    cd "$ROOT_DIR"
    python3 "$ROOT_DIR/run_evidence_video.py" \
      --split public_val \
      --task "$task" \
      --data-root "$DATA_ROOT" \
      --model "$MODEL" \
      --server "$SERVER" \
      --workers "$WORKERS" \
      --evidence-workers "$EVIDENCE_WORKERS" \
      --output-root "$OUTPUT_ROOT" \
      --submission-dir "$SUBMISSION_DIR" \
      --log-dir "$TASK_LOG_DIR" \
      --submission-scope task \
      "${EXTRA_ARGS[@]}"
  ) >"$TASK_LOG_DIR/console.log" 2>&1 &
  PIDS+=("$!")
  PID_TASKS+=("$task")
done

STATUS=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  task="${PID_TASKS[$idx]}"
  if wait "$pid"; then
    echo "[Evidence video] done task=$task"
  else
    code="$?"
    STATUS=1
    echo "[Evidence video] failed task=$task exit=$code log=$LOG_ROOT/$task/console.log" >&2
  fi
done

exit "$STATUS"
