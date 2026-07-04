#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=5
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-MM_Det}"
VIDEO="${1:-/raid/hvtham/trident/data/OEQ/public_val/media/video/00/s_0039a6d2b55b79f1e371ad0e.mp4}"
OUTPUT="${2:-$ROOT_DIR/mmdet_smoke_outputs/$(date +%Y%m%d_%H%M%S).json}"
CKPT="${CKPT:-$ROOT_DIR/MM-Det/weights/MM-Det/curent_model.pth}"
LMM_CKPT="${LMM_CKPT:-$ROOT_DIR/MM-Det/weights/llava-7b-1.5-rfrd}"
VQVAE_CKPT="${VQVAE_CKPT:-$ROOT_DIR/MM-Det/weights/vqvae/model.pt}"
ST_CKPT="${ST_CKPT:-$ROOT_DIR/MM-Det/weights/ViT/vit_base_r50_s16_224.orig_in21k/jx_vit_base_resnet50_224_in21k-6f7c7740.pth}"
ST_PRETRAINED="${ST_PRETRAINED:-0}"
MODE="${MODE:-vqvae}"
MM_SOURCE="${MM_SOURCE:-raw_pil}"
DEVICE="${DEVICE:-auto}"
THRESHOLD="${THRESHOLD:-0.5}"
WINDOW_SIZE="${WINDOW_SIZE:-10}"

if [[ "$MODE" == "vqvae" && ! -f "$VQVAE_CKPT" && -f "$ROOT_DIR/MM-Det/weights/vqvaq/model.pt" ]]; then
  VQVAE_CKPT="$ROOT_DIR/MM-Det/weights/vqvaq/model.pt"
fi

export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export OPENCV_OPENCL_RUNTIME="${OPENCV_OPENCL_RUNTIME:-disabled}"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
else
  echo "[MM-Det] conda not found; using current python" >&2
fi

echo "[MM-Det] video=$VIDEO"
echo "[MM-Det] ckpt=$CKPT"
echo "[MM-Det] lmm_ckpt=$LMM_CKPT"
echo "[MM-Det] vqvae_ckpt=$VQVAE_CKPT"
echo "[MM-Det] st_ckpt=$ST_CKPT"
echo "[MM-Det] st_pretrained=$ST_PRETRAINED"
echo "[MM-Det] mode=$MODE"
echo "[MM-Det] mm_source=$MM_SOURCE"
echo "[MM-Det] output=$OUTPUT"

EXTRA_ARGS=()
if [[ "$ST_PRETRAINED" == "1" ]]; then
  EXTRA_ARGS+=(--st-pretrained)
  if [[ -f "$ST_CKPT" ]]; then
    EXTRA_ARGS+=(--st-ckpt "$ST_CKPT")
  fi
fi

python3 "$ROOT_DIR/run_mmdet_video.py" \
  --video "$VIDEO" \
  --ckpt "$CKPT" \
  --lmm-ckpt "$LMM_CKPT" \
  --vqvae-ckpt "$VQVAE_CKPT" \
  --mode "$MODE" \
  --mm-source "$MM_SOURCE" \
  --device "$DEVICE" \
  --threshold "$THRESHOLD" \
  --window-size "$WINDOW_SIZE" \
  --output "$OUTPUT" \
  "${EXTRA_ARGS[@]}"
