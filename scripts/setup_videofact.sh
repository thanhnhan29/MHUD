#!/usr/bin/env bash
set -euo pipefail

# Install VideoFACT in its own environment. This intentionally does not modify
# the vLLM environment, DFD-FCG environment, or rclone configuration.

CONDA_BIN="${CONDA_BIN:-/home/stackops/miniconda3/bin/conda}"
ENV_NAME="${VIDEOFACT_ENV_NAME:-videofact}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_ROOT="$PROJECT_ROOT/.third_party/src/videofact-wacv-2024"
CONDA_ROOT="$(cd "$(dirname "$CONDA_BIN")/.." && pwd)"

if [[ ! -x "$CONDA_BIN" ]]; then
  echo "Conda executable not found: $CONDA_BIN" >&2
  exit 1
fi
if [[ ! -d "$SOURCE_ROOT" ]]; then
  echo "VideoFACT source not found: $SOURCE_ROOT" >&2
  exit 1
fi

if ! "$CONDA_BIN" env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  "$CONDA_BIN" create -y -n "$ENV_NAME" python=3.10 pip ffmpeg
fi

VF_PY="$CONDA_ROOT/envs/$ENV_NAME/bin/python"
"$VF_PY" -m pip install --upgrade pip
"$VF_PY" -m pip install \
  torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128

requirements_file="$(mktemp /tmp/videofact-requirements.XXXXXX.txt)"
trap 'rm -f "$requirements_file"' EXIT
grep -v -E '^(torch|torchvision|torchaudio|triton|nvidia-.*|sympy|typing_extensions|opencv-python)([<=>]|$)' \
  "$SOURCE_ROOT/requirements.txt" > "$requirements_file"
"$VF_PY" -m pip install --no-deps -r "$requirements_file" opencv-python-headless==4.9.0.80
"$VF_PY" -m pip install setuptools==80.9.0 packaging==24.2 typing-extensions==4.10.0

echo "VideoFACT environment ready: $VF_PY"
"$VF_PY" -c 'import torch, torchvision, decord, lightning, cv2; print({"torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.cuda.is_available(), "cuda_version": torch.version.cuda, "decord": decord.__version__, "lightning": lightning.__version__, "cv2": cv2.__version__})'
