#!/usr/bin/env bash
set -eo pipefail

export VLLM_USE_FLASHINFER_SAMPLER=0
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_BIN="${VLLM_BIN:-/home/stackops/miniconda3/envs/vllm124/bin/vllm}"
MODEL_REF="${1:-${QWEN_MODEL_PATH:-/home/stackops/SoccerNet/Qwen3.5-9B}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-9B}"
GPU_ID="${GPU_ID:-0}"
LISTEN_HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${PORT:-22002}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

if [[ -f /home/stackops/miniconda3/etc/profile.d/conda.sh ]]; then
  # Keep the launcher independent from the currently activated environment.
  source /home/stackops/miniconda3/etc/profile.d/conda.sh
if [[ "${CONDA_DEFAULT_ENV:-}" != "vllm124" ]]; then
    conda activate vllm124
  fi
fi
export CUDA_HOME="${CONDA_PREFIX:-/home/stackops/miniconda3/envs/vllm124}"
export CUDA_PATH="$CUDA_HOME"
export CUDA_TARGET="$CUDA_HOME/targets/x86_64-linux"
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -d "$CUDA_TARGET" ]]; then
  export CPATH="$CUDA_TARGET/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$CUDA_TARGET/lib:$CUDA_TARGET/lib/stubs:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$CUDA_TARGET/lib:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/home/stackops/miniconda3/envs/vllm124}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
set -u

if [[ ! -x "$VLLM_BIN" ]]; then
  echo "ERROR: vLLM executable not found: $VLLM_BIN" >&2
  echo "Set VLLM_BIN=/path/to/vllm or install vLLM in vllm124." >&2
  exit 1
fi

if [[ "$MODEL_REF" == /* || "$MODEL_REF" == ./* || "$MODEL_REF" == ../* ]]; then
  if [[ ! -d "$MODEL_REF" ]]; then
    echo "ERROR: local model directory not found: $MODEL_REF" >&2
    echo "Usage: $0 /path/to/Qwen3.5-9B" >&2
    exit 1
  fi
fi

echo "Starting vLLM"
echo "  model: $MODEL_REF"
echo "  served name: $SERVED_MODEL_NAME"
echo "  GPU: $GPU_ID"
echo "  endpoint: http://$LISTEN_HOST:$PORT/v1"

exec env CUDA_VISIBLE_DEVICES="$GPU_ID" \
  "$VLLM_BIN" serve "$MODEL_REF" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$LISTEN_HOST" \
  --port "$PORT" \
  --dtype bfloat16 \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len "$MAX_MODEL_LEN" \
  --trust-remote-code
