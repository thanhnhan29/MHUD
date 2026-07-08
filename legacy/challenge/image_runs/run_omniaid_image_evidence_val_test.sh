#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
THRESHOLD="${THRESHOLD:-0.68}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/omniaid_outputs}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threshold)
      if [[ $# -lt 2 ]]; then
        echo "[OmniAID evidence] missing value for --threshold" >&2
        exit 2
      fi
      THRESHOLD="$2"
      shift 2
      ;;
    --threshold=*)
      THRESHOLD="${1#--threshold=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "$OUTPUT_ROOT"

for split in public_val private_test; do
  OUT_DIR="$OUTPUT_ROOT/${split}_typeb_image"
  mkdir -p "$OUT_DIR"
  echo "[OmniAID evidence] split=$split threshold=$THRESHOLD"
  python3 "$ROOT_DIR/run_omniaid_image_evidence.py" \
    --split "$split" \
    --data-root "$DATA_ROOT" \
    --threshold "$THRESHOLD" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --device "$DEVICE" \
    --output "$OUT_DIR/evidence.jsonl" \
    --metrics-out "$OUT_DIR/metrics.json" \
    --overwrite \
    "${EXTRA_ARGS[@]}"
done

echo "[OmniAID evidence] public_val evidence=$OUTPUT_ROOT/public_val_typeb_image/evidence.jsonl"
echo "[OmniAID evidence] private_test evidence=$OUTPUT_ROOT/private_test_typeb_image/evidence.jsonl"
