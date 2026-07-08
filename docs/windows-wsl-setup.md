# Windows + WSL2 detector setup

This guide rebuilds OmniAID, DFD-FCG, VideoFACT, and the MHUD API after this
repository has been copied from another machine. vLLM and the multimodal LLM
are intentionally left for a separate setup.

Tested configuration: Ubuntu WSL2, RTX 5060 Ti 16 GiB, Miniforge, Python
3.10/3.12, and PyTorch 2.8.0 with CUDA 12.8 wheels.

Do not reuse a copied Conda prefix, `.venv`, or `pkgs/` cache. These contain
absolute paths and native binaries and must be rebuilt on the destination host.

## 1. Verify WSL and the GPU

From PowerShell:

```powershell
wsl --status
wsl -l -v
wsl -d Ubuntu -- nvidia-smi
```

Ubuntu must use WSL version 2 and `nvidia-smi` must list the GPU. Install the
NVIDIA driver on Windows only; do not install a Linux display driver in WSL.

Enter Ubuntu and, when sudo access is available, install host utilities:

```bash
wsl -d Ubuntu
sudo apt-get update
sudo apt-get install -y git git-lfs curl wget rsync build-essential \
  ffmpeg libgl1 libglib2.0-0
```

Without sudo, continue and install FFmpeg through Conda below.

## 2. Create a Linux working copy

Keep the Windows directory as an archive. Model I/O is faster in the WSL
filesystem, and this avoids stale `/raid/...` symlinks:

```bash
mkdir -p ~/Selab/TRIDENT_MM26MGC
rsync -aL \
  --exclude=/pkgs/ \
  --exclude=/DFD-FCG/.venv/ \
  --exclude=/DFD-FCG/resources/ \
  --exclude=/models/models--Qwen--Qwen3-8B/ \
  --exclude=/.runtime/requests/ \
  /mnt/c/Users/CPU13374/Selab/TRIDENT_MM26MGC/ \
  ~/Selab/TRIDENT_MM26MGC/
cd ~/Selab/TRIDENT_MM26MGC
```

`DFD-FCG/resources/` is not needed for inference and commonly contains broken
dataset symlinks after a machine-to-machine copy.

## 3. Restore source and verify weights

Always use clean source checkouts from the pinned manifest. A transferred
OmniAID directory can contain weights while source/config files are missing.

```bash
python3 scripts/bootstrap_backends.py
python3 scripts/bootstrap_backends.py --verify-only
```

Verify the copied weights:

```bash
sha256sum \
  models/omniaid/checkpoint_omniaid_dino.pth \
  models/dfd-fcg/weights.ckpt \
  models/videofact/videofact_df.ckpt
```

Expected hashes, in order:

```text
536e2079c79f49c3a0610bd2013a4aefb62285f0bf236918cbb30de1574d77c2
70a47c827ede1ddca716404ec518913e26eb316ab57e41528fb191aaae7e4db6
ed35bbe1ff818db6b936e23181b524f440b3fc9f09104f6ce0e621d1875a1625
```

This should print no zero-length DINO files:

```bash
find models/omniaid/models--facebook--dinov3-vitl16-pretrain-lvd1689m \
  -type f -size 0 -print
```

## 4. Install Miniforge and create environments

```bash
curl -L --fail --retry 3 \
  -o /tmp/Miniforge3-Linux-x86_64.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
~/miniforge3/bin/conda config --set channel_priority strict
~/miniforge3/bin/conda init bash

~/miniforge3/bin/conda create -y -n omniaid python=3.10 pip
~/miniforge3/bin/conda create -y -n dfd-fcg python=3.10 pip ffmpeg
~/miniforge3/bin/conda create -y -n videofact python=3.10 pip ffmpeg
~/miniforge3/bin/conda create -y -n mhud-api python=3.12 pip
```

## 5. Install detector dependencies

Install RTX 50-series-compatible PyTorch first:

```bash
for env in omniaid dfd-fcg videofact; do
  ~/miniforge3/bin/conda run -n "$env" python -m pip install \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
done
```

OmniAID:

```bash
grep -v -e extra-index-url .third_party/src/OmniAID/requirements.txt \
  | grep -v -e '^torch==' | grep -v -e '^torchvision==' \
  > /tmp/omniaid-requirements.txt
~/miniforge3/envs/omniaid/bin/python -m pip install \
  -r /tmp/omniaid-requirements.txt
```

DFD-FCG (filter obsolete GPU/runtime pins):

```bash
grep -v -e '^torch==' .third_party/src/DFD-FCG/requirements.txt \
  | grep -v -e '^torchvision==' | grep -v -e '^torchaudio==' \
  | grep -v -e '^triton==' | grep -v -e '^bitsandbytes==' \
  | grep -v -e '^nvidia-' | grep -v -e '^sympy==' \
  | grep -v -e '^typing-extensions==' | grep -v -e '^opencv-python==' \
  > /tmp/dfd-requirements.txt
~/miniforge3/envs/dfd-fcg/bin/python -m pip install \
  -r /tmp/dfd-requirements.txt
~/miniforge3/envs/dfd-fcg/bin/python -m pip uninstall -y opencv-python
~/miniforge3/envs/dfd-fcg/bin/python -m pip install \
  --force-reinstall --no-deps opencv-python-headless==4.9.0.80
~/miniforge3/envs/dfd-fcg/bin/python -m pip install \
  setuptools==80.9.0 packaging==24.2
~/miniforge3/envs/dfd-fcg/bin/python -m pip install --upgrade \
  torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

VideoFACT:

```bash
grep -v -e '^torch==' .third_party/src/videofact-wacv-2024/requirements.txt \
  | grep -v -e '^torchvision==' | grep -v -e '^torchaudio==' \
  | grep -v -e '^triton==' | grep -v -e '^nvidia-' \
  | grep -v -e '^sympy==' | grep -v -e '^typing_extensions==' \
  | grep -v -e '^opencv-python==' \
  > /tmp/videofact-requirements.txt
~/miniforge3/envs/videofact/bin/python -m pip install \
  -r /tmp/videofact-requirements.txt opencv-python-headless==4.9.0.80
~/miniforge3/envs/videofact/bin/python -m pip install \
  setuptools==80.9.0 packaging==24.2 typing-extensions==4.10.0
~/miniforge3/envs/videofact/bin/python -m pip install --upgrade \
  torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

API:

```bash
~/miniforge3/envs/mhud-api/bin/python -m pip install -e ".[video,dev]"
```

## 6. Create a Torch 2.8-compatible DFD config

Torch 2.8 removed `LinearLR(verbose=...)`. Preserve the original config and
create a runtime copy without that key:

```bash
mkdir -p configs
sed '/^lr_scheduler:/,/^[^[:space:]]/ {
  /^[[:space:]]\{2\}verbose:/d
}' .third_party/src/DFD-FCG/checkpoint/setting.yaml \
  > configs/dfd-setting-cu128.yaml
```

## 7. Configure `.env`

Add or replace these values. Change `/home/cpu13374` for another WSL user:

```env
MHUD_OMNIAID_PYTHON=/home/cpu13374/miniforge3/envs/omniaid/bin/python
MHUD_DFD_PYTHON=/home/cpu13374/miniforge3/envs/dfd-fcg/bin/python
MHUD_VIDEOFACT_PYTHON=/home/cpu13374/miniforge3/envs/videofact/bin/python
MHUD_API_PYTHON=/home/cpu13374/miniforge3/envs/mhud-api/bin/python
OMNIAID_SOURCE=/home/cpu13374/Selab/TRIDENT_MM26MGC/.third_party/src/OmniAID
OMNIAID_CHECKPOINT=/home/cpu13374/Selab/TRIDENT_MM26MGC/models/omniaid/checkpoint_omniaid_dino.pth
OMNIAID_DINO_PATH=/home/cpu13374/Selab/TRIDENT_MM26MGC/models/omniaid/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51
DFD_SOURCE=/home/cpu13374/Selab/TRIDENT_MM26MGC/.third_party/src/DFD-FCG
DFD_CHECKPOINT=/home/cpu13374/Selab/TRIDENT_MM26MGC/models/dfd-fcg/weights.ckpt
DFD_CONFIG=/home/cpu13374/Selab/TRIDENT_MM26MGC/configs/dfd-setting-cu128.yaml
VIDEOFACT_SOURCE=/home/cpu13374/Selab/TRIDENT_MM26MGC/.third_party/src/videofact-wacv-2024
VIDEOFACT_DF_CHECKPOINT=/home/cpu13374/Selab/TRIDENT_MM26MGC/models/videofact/videofact_df.ckpt
MHUD_DFD_ENABLED=true
MHUD_VIDEOFACT_ENABLED=true
OMNIAID_GPU=0
DFD_GPU=0
VIDEOFACT_GPU=
MHUD_NATIVE_LLM_BASE_URL=http://127.0.0.1:22002/v1
```

VideoFACT is deliberately placed on CPU. DFD-FCG requires CUDA.

## 8. Validate

Ensure pip did not downgrade the CUDA stack:

```bash
for env in omniaid dfd-fcg videofact; do
  ~/miniforge3/bin/conda run -n "$env" python -c \
    "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
done
```

Each env must report `2.8.0+cu128`, `0.23.0+cu128`, CUDA `12.8`, and `True`.

```bash
PYTHONPATH=src ~/miniforge3/envs/mhud-api/bin/python \
  -m unittest discover -s tests -p 'test_*.py' -v
~/miniforge3/envs/mhud-api/bin/python \
  scripts/run_native.py doctor --modalities both
```

Before vLLM is installed, doctor should fail only on the vLLM connection. All
detector imports, CUDA checks, source/config/checkpoint paths, DINO, and API
dependencies must be `OK`.

## 9. Check real worker readiness

Load one worker at a time on a 16 GiB GPU:

```bash
set -a; source .env; set +a
export PYTHONPATH="$PWD:$PWD/src"

CUDA_VISIBLE_DEVICES=0 "$MHUD_OMNIAID_PYTHON" \
  -m workers.native omniaid --port 8101
CUDA_VISIBLE_DEVICES=0 "$MHUD_DFD_PYTHON" \
  -m workers.native dfd-fcg --port 8102
CUDA_VISIBLE_DEVICES= "$MHUD_VIDEOFACT_PYTHON" \
  -m workers.native videofact --port 8103
```

Run one command at a time. From another terminal query its matching port and
expect `"ready": true`:

```bash
curl http://127.0.0.1:8101/health/ready
curl http://127.0.0.1:8102/health/ready
curl http://127.0.0.1:8103/health/ready
```

The first DFD load may download an additional OpenCLIP backbone of about
890 MiB. Stop each worker with `Ctrl+C` before starting the next.

## Troubleshooting

- `ModuleNotFoundError: pkg_resources`: install `setuptools<81` in that env.
- Torch becomes 2.4/2.5 or CUDA 12.1/12.4: re-run the CUDA 12.8 install.
- `No action for key "lr_scheduler.verbose"`: point `DFD_CONFIG` at the runtime
  config created in section 6.
- DFD says source/config/checkpoint is missing: verify `DFD_SOURCE`,
  `DFD_CONFIG`, and `DFD_CHECKPOINT` with `test -d`/`test -s`.
- `pip check` asks for `opencv-python`: the runtime intentionally uses
  `opencv-python-headless`. Accept it if `import cv2` and DFD readiness pass.
- `pip check` calls Decord unsupported: use `import decord` and VideoFACT
  readiness as the runtime acceptance test.

