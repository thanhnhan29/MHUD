#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VF_DIR="$ROOT_DIR/videofact-wacv-2024"

CONDA_ENV="${CONDA_ENV:-videofact}"
CONDA_SOLVER="${CONDA_SOLVER:-classic}"
VIDEO_PATH="${1:-/raid/hvtham/trident/data/OEQ/public_val/media/video/00/s_0039a6d2b55b79f1e371ad0e.mp4}"
OUTPUT_DIR="${2:-$ROOT_DIR/videofact_smoke_outputs/$(date +%Y%m%d_%H%M%S)}"
VIDEOFACT_TYPE="${3:-${VIDEOFACT_TYPE:-both}}"
MAX_NUM_SAMPLES="${MAX_NUM_SAMPLES:-8}"
SAMPLE_EVERY="${SAMPLE_EVERY:-30}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
FORCE_CPU="${FORCE_CPU:-0}"

export CONDA_SOLVER
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-videofact-$USER}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export OPENCV_OPENCL_RUNTIME="${OPENCV_OPENCL_RUNTIME:-disabled}"

if [[ "$FORCE_CPU" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
fi

if [[ ! -d "$VF_DIR" ]]; then
  echo "[VideoFACT] repo not found: $VF_DIR" >&2
  exit 1
fi

if [[ ! -f "$VIDEO_PATH" ]]; then
  echo "[VideoFACT] video not found: $VIDEO_PATH" >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  echo "[VideoFACT] conda command not found" >&2
  exit 1
fi

conda activate "$CONDA_ENV"

cd "$VF_DIR"
mkdir -p weights "$OUTPUT_DIR"

if [[ "$VIDEOFACT_TYPE" != "df" && "$VIDEOFACT_TYPE" != "xfer" && "$VIDEOFACT_TYPE" != "both" ]]; then
  echo "[VideoFACT] VIDEOFACT_TYPE must be 'df', 'xfer', or 'both', got: $VIDEOFACT_TYPE" >&2
  exit 1
fi

if [[ "$VIDEOFACT_TYPE" == "both" ]]; then
  MODEL_TYPES=(df xfer)
else
  MODEL_TYPES=("$VIDEOFACT_TYPE")
fi

for model_type in "${MODEL_TYPES[@]}"; do
  CKPT_PATH="weights/videofact_${model_type}.ckpt"
  if [[ ! -f "$CKPT_PATH" ]]; then
    echo "[VideoFACT] missing checkpoint: $VF_DIR/$CKPT_PATH" >&2
    exit 1
  fi
done

echo "[VideoFACT] env=$CONDA_ENV"
echo "[VideoFACT] force_cpu=$FORCE_CPU"
echo "[VideoFACT] type=$VIDEOFACT_TYPE models=${MODEL_TYPES[*]}"
echo "[VideoFACT] video=$VIDEO_PATH"
echo "[VideoFACT] output=$OUTPUT_DIR"
echo "[VideoFACT] max_samples=$MAX_NUM_SAMPLES sample_every=$SAMPLE_EVERY batch_size=$BATCH_SIZE"

python3 - "$VIDEO_PATH" "$OUTPUT_DIR" "$VIDEOFACT_TYPE" "$MAX_NUM_SAMPLES" "$SAMPLE_EVERY" "$BATCH_SIZE" "$NUM_WORKERS" <<'PY'
import json
import sys
from pathlib import Path

print("[VideoFACT] python import inference_single...", flush=True)
from inference_single import get_videofact_model, load_single_video, process_single_video
try:
    import cv2
    cv2.setNumThreads(0)
except Exception:
    pass
try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

video_path = sys.argv[1]
output_dir = Path(sys.argv[2])
requested_type = sys.argv[3]
max_num_samples = int(sys.argv[4])
sample_every = int(sys.argv[5])
batch_size = int(sys.argv[6])
num_workers = int(sys.argv[7])

thresholds = {"df": 0.33, "xfer": 0.40}
model_types = ["df", "xfer"] if requested_type == "both" else [requested_type]
summaries = {}

for model_type in model_types:
    model_output_dir = output_dir / model_type if requested_type == "both" else output_dir
    model_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[VideoFACT] loading model={model_type}...", flush=True)
    model = get_videofact_model(model_type)
    print(f"[VideoFACT] loading video for model={model_type}...", flush=True)
    dataloader = load_single_video(
        video_path=video_path,
        shuffle=False,
        max_num_samples=max_num_samples,
        sample_every=sample_every,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    print(f"[VideoFACT] processing model={model_type} frames={len(dataloader)}...", flush=True)
    results = process_single_video(model, dataloader, output_dir=str(model_output_dir))
    scores = [float(score) for _frame_path, _frame_idx, score in results]
    summaries[model_type] = {
        "model_type": model_type,
        "threshold": thresholds[model_type],
        "output_dir": str(model_output_dir.resolve()),
        "num_frames": len(results),
        "mean_fake_score": sum(scores) / len(scores) if scores else None,
        "max_fake_score": max(scores) if scores else None,
        "min_fake_score": min(scores) if scores else None,
        "decision_by_mean": "fake" if scores and (sum(scores) / len(scores)) > thresholds[model_type] else "real",
        "decision_by_max": "fake" if scores and max(scores) > thresholds[model_type] else "real",
        "frames": [
            {"frame_path": frame_path, "frame_idx": int(frame_idx), "fake_score": float(score)}
            for frame_path, frame_idx, score in results
        ],
    }

mean_scores = [item["mean_fake_score"] for item in summaries.values() if item["mean_fake_score"] is not None]
max_scores = [item["max_fake_score"] for item in summaries.values() if item["max_fake_score"] is not None]
fake_votes_mean = sum(1 for item in summaries.values() if item["decision_by_mean"] == "fake")
fake_votes_max = sum(1 for item in summaries.values() if item["decision_by_max"] == "fake")

summary = {
    "video_path": video_path,
    "requested_type": requested_type,
    "output_dir": str(output_dir.resolve()),
    "num_models": len(summaries),
    "models": summaries,
    "ensemble": {
        "mean_of_mean_scores": sum(mean_scores) / len(mean_scores) if mean_scores else None,
        "max_of_max_scores": max(max_scores) if max_scores else None,
        "decision_by_any_mean": "fake" if fake_votes_mean > 0 else "real",
        "decision_by_any_max": "fake" if fake_votes_max > 0 else "real",
        "fake_votes_mean": fake_votes_mean,
        "fake_votes_max": fake_votes_max,
    },
}
summary_path = output_dir / "summary.json"
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
compact = {
    "video_path": summary["video_path"],
    "requested_type": summary["requested_type"],
    "output_dir": summary["output_dir"],
    "ensemble": summary["ensemble"],
    "models": {
        key: {k: v for k, v in value.items() if k != "frames"}
        for key, value in summaries.items()
    },
}
print(json.dumps(compact, ensure_ascii=False, indent=2))
print(f"[VideoFACT] wrote {summary_path}")
PY
