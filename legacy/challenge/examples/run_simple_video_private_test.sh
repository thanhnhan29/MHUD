#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
SERVER="${SERVER:-http://127.0.0.1:22002/v1}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
WORKERS="${WORKERS:-4}"
TASK="${TASK:-all}"
MCQ_MODE="${MCQ_MODE:-single}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/starter_kit_outputs_simple}"
SUBMISSION_DIR="${SUBMISSION_DIR:-$ROOT_DIR/simple_submissions/private_test_video}"
MODEL_TAG="$(basename "${MODEL%/}")"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/simple_parallel_logs/$MODEL_TAG/private_test}"

EXTRA_ARGS=()
DRY_RUN=0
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
    --dry-run)
      DRY_RUN=1
      EXTRA_ARGS+=("$1")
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
echo "[Simple video] split=private_test tasks=${TASK_LIST[*]} workers=$WORKERS mcq_mode=$MCQ_MODE logs=$LOG_ROOT"

PIDS=()
PID_TASKS=()
for task in "${TASK_LIST[@]}"; do
  TASK_LOG_DIR="$LOG_ROOT/$task"
  mkdir -p "$TASK_LOG_DIR"
  echo "[Simple video] start task=$task console_log=$TASK_LOG_DIR/console.log"
  (
    cd "$ROOT_DIR"
    python3 "$ROOT_DIR/run_simple_video.py" \
      --split private_test \
      --task "$task" \
      --data-root "$DATA_ROOT" \
      --model "$MODEL" \
      --server "$SERVER" \
      --workers "$WORKERS" \
      --mcq-mode "$MCQ_MODE" \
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
    echo "[Simple video] done task=$task"
  else
    code="$?"
    STATUS=1
    echo "[Simple video] failed task=$task exit=$code log=$LOG_ROOT/$task/console.log" >&2
  fi
done

if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[Simple video] dry-run complete; skip validation"
  exit 0
fi

python3 "$ROOT_DIR/validate_submission.py" \
  --submission "$SUBMISSION_DIR" \
  --data-root "$DATA_ROOT" \
  --split private_test \
  --task "$TASK" \
  --modality video >"$LOG_ROOT/validate.log" 2>&1
echo "[Simple video] validation log=$LOG_ROOT/validate.log"
