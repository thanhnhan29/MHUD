#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
SERVER="${SERVER:-http://127.0.0.1:22002/v1}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
WORKERS="${WORKERS:-1}"
SOURCE_SUBMISSION_DIR="${SOURCE_SUBMISSION_DIR:-$ROOT_DIR/dfs_submissions/private_test_video}"
SUBMISSION_DIR="${SUBMISSION_DIR:-$ROOT_DIR/ensemble_dfs/private_test_video}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/ensemble_dfs/starter_kit_outputs}"
EVIDENCE_PATH="${EVIDENCE_PATH:-$ROOT_DIR/ensemble_typeb_outputs/private_test/evidence.jsonl}"
MODEL_TAG="$(basename "${MODEL%/}")"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/dfs_parallel_logs/$MODEL_TAG/private_test/typeb_oeq}"

EXTRA_ARGS=()
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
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

for file in mcq.jsonl tfq.jsonl typea_oeq.jsonl; do
  if [[ ! -f "$SOURCE_SUBMISSION_DIR/$file" ]]; then
    echo "[ensemble DFS] missing source file: $SOURCE_SUBMISSION_DIR/$file" >&2
    exit 2
  fi
done
if [[ ! -f "$EVIDENCE_PATH" ]]; then
  echo "[ensemble DFS] missing evidence file: $EVIDENCE_PATH" >&2
  exit 2
fi

mkdir -p "$SUBMISSION_DIR" "$LOG_ROOT"
for file in mcq.jsonl tfq.jsonl typea_oeq.jsonl; do
  if ! cp "$SOURCE_SUBMISSION_DIR/$file" "$SUBMISSION_DIR/$file"; then
    echo "[ensemble DFS] copy failed for $file; trying hard link to avoid extra disk usage" >&2
    ln -f "$SOURCE_SUBMISSION_DIR/$file" "$SUBMISSION_DIR/$file"
  fi
done

echo "[ensemble DFS] source_submission=$SOURCE_SUBMISSION_DIR"
echo "[ensemble DFS] target_submission=$SUBMISSION_DIR"
echo "[ensemble DFS] evidence=$EVIDENCE_PATH"
echo "[ensemble DFS] logs=$LOG_ROOT"

(
  cd "$ROOT_DIR"
  python3 "$ROOT_DIR/run_dfs_video.py" \
    --split private_test \
    --task typeb_oeq \
    --data-root "$DATA_ROOT" \
    --model "$MODEL" \
    --server "$SERVER" \
    --workers "$WORKERS" \
    --output-root "$OUTPUT_ROOT" \
    --submission-dir "$SUBMISSION_DIR" \
    --log-dir "$LOG_ROOT" \
    --submission-scope task \
    --typeb-ensemble-evidence "$EVIDENCE_PATH" \
    "${EXTRA_ARGS[@]}"
) >"$LOG_ROOT/console.log" 2>&1

echo "[ensemble DFS] typeb done console_log=$LOG_ROOT/console.log"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[ensemble DFS] dry-run complete; skip validation"
  exit 0
fi

python3 "$ROOT_DIR/validate_submission.py" \
  --submission "$SUBMISSION_DIR" \
  --data-root "$DATA_ROOT" \
  --split private_test \
  --task all \
  --modality video >"$LOG_ROOT/validate.log" 2>&1

echo "[ensemble DFS] validation log=$LOG_ROOT/validate.log"
