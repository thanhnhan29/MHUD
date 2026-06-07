#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
TASK="${TASK:-all}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/starter_kit_outputs}"

python3 "$ROOT_DIR/run_baseline.py" \
  --split public_val \
  --task "$TASK" \
  --data-root "$DATA_ROOT" \
  --model "$MODEL" \
  --output-root "$OUTPUT_ROOT" \
  --modalities video \
  "$@"
