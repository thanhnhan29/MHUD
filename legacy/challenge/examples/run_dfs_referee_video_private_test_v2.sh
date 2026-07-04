#!/usr/bin/env bash
set -euo pipefail

cd /raid/hvtham/trident/TRIDENT_MM26MGC

OUT_DIR="${OUT_DIR:-/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video_dfs_referee_v2}"
STRONG_DIR="${STRONG_DIR:-/raid/hvtham/trident/ntkhoi/VideoVeritas/output_challenge}"
OLD_DIR="${OLD_DIR:-/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video}"
TRIDENT_DIR="${TRIDENT_DIR:-/raid/hvtham/trident}"
TYPEB_EVIDENCE="${TYPEB_EVIDENCE:-/raid/hvtham/trident/TRIDENT_MM26MGC/ensemble_typeb_outputs/private_test/evidence.jsonl}"
DATA_ROOT="${DATA_ROOT:-/raid/hvtham/trident/data}"
MODEL="${MODEL:-/raid/hvtham/SoccerNet/Qwen3.5-9B}"
SERVER="${SERVER:-http://127.0.0.1:22002/v1}"
WORKERS="${WORKERS:-4}"
MAX_DEPTH="${MAX_DEPTH:-3}"
MAX_SUBTASKS="${MAX_SUBTASKS:-3}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
EXTRA_ARGS=("$@")

python3 run_dfs_referee_video_v2.py \
  --split private_test \
  --data-root "$DATA_ROOT" \
  --strong-dir "$STRONG_DIR" \
  --old-dir "$OLD_DIR" \
  --trident-dir "$TRIDENT_DIR" \
  --typeb-evidence "$TYPEB_EVIDENCE" \
  --submission-dir "$OUT_DIR" \
  --team-name HCMUS-ComeMyWay_dfs_referee_v2 \
  --model "$MODEL" \
  --server "$SERVER" \
  --workers "$WORKERS" \
  --max-depth "$MAX_DEPTH" \
  --max-subtasks "$MAX_SUBTASKS" \
  --video-target-frames "$VIDEO_FRAMES" \
  --overwrite \
  "${EXTRA_ARGS[@]}"

python3 validate_submission.py \
  --submission "$OUT_DIR" \
  --data-root "$DATA_ROOT" \
  --split private_test \
  --task all \
  --modality video \
  --allow-extra-keys
