#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/run_image_public_val_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE")
exec 2>&1

MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
SERVER="${SERVER:-http://127.0.0.1:22002/v1}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
WORKERS="${WORKERS:-2}"
TASK="${TASK:-all}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/starter_kit_outputs_image}"
SUBMISSION_DIR="${SUBMISSION_DIR:-$ROOT_DIR/dfs_submissions/public_val_image}"
MODEL_TAG="$(basename "${MODEL%/}")"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/dfs_image_parallel_logs/$MODEL_TAG/public_val}"
DEFAULT_IMAGE_FORENSIC_HINTS="$ROOT_DIR/omniaid_outputs/public_val_typeb_image/evidence.jsonl"
IMAGE_FORENSIC_HINTS="${IMAGE_FORENSIC_HINTS:-$DEFAULT_IMAGE_FORENSIC_HINTS}"

EXTRA_ARGS=()
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      if [[ $# -lt 2 ]]; then
        echo "[DFS image] missing value for --task" >&2
        exit 2
      fi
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
echo "[DFS image] split=public_val tasks=${TASK_LIST[*]} workers=$WORKERS"
echo "[DFS image] output_root=$OUTPUT_ROOT"
echo "[DFS image] logs=$LOG_ROOT"

PIDS=()
PID_TASKS=()
for task in "${TASK_LIST[@]}"; do
  TASK_LOG_DIR="$LOG_ROOT/$task"
  mkdir -p "$TASK_LOG_DIR"
  echo "[DFS image] start task=$task console_log=$TASK_LOG_DIR/console.log"
  TASK_EXTRA_ARGS=("${EXTRA_ARGS[@]}")
  if [[ "$task" == "typeb_oeq" && -f "$IMAGE_FORENSIC_HINTS" ]]; then
    TASK_EXTRA_ARGS+=(--image-forensic-hints "$IMAGE_FORENSIC_HINTS")
    echo "[DFS image] task=$task using image evidence=$IMAGE_FORENSIC_HINTS"
  fi
  (
    cd "$ROOT_DIR"
    python3 "$ROOT_DIR/run_dfs_image.py" \
      --split public_val \
      --task "$task" \
      --data-root "$DATA_ROOT" \
      --model "$MODEL" \
      --server "$SERVER" \
      --workers "$WORKERS" \
      --output-root "$OUTPUT_ROOT" \
      --submission-dir "$SUBMISSION_DIR" \
      --log-dir "$TASK_LOG_DIR" \
      --submission-scope task \
      "${TASK_EXTRA_ARGS[@]}"
  ) >"$TASK_LOG_DIR/console.log" 2>&1 &
  PIDS+=("$!")
  PID_TASKS+=("$task")
done

STATUS=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  task="${PID_TASKS[$idx]}"
  if wait "$pid"; then
    echo "[DFS image] done task=$task log=$LOG_ROOT/$task/console.log"
  else
    code="$?"
    STATUS=1
    echo "[DFS image] failed task=$task exit=$code log=$LOG_ROOT/$task/console.log" >&2
  fi
done

if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DFS image] dry-run complete; skip scoring"
  exit 0
fi

SCORE_LOG="$LOG_ROOT/evaluate_public_val.log"
echo "[DFS image] scoring public_val log=$SCORE_LOG"
if python3 "$ROOT_DIR/evaluate_predictions.py" \
  --split public_val \
  --task "$TASK" \
  --predictions-root "$OUTPUT_ROOT" \
  --data-root "$DATA_ROOT" \
  --model "$MODEL" >"$SCORE_LOG" 2>&1; then
  echo "[DFS image] scoring complete log=$SCORE_LOG"
else
  echo "[DFS image] scoring failed or OEQ evaluator unavailable; predictions are kept. log=$SCORE_LOG" >&2
fi
