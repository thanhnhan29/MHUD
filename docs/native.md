# Native Conda deployment

Docker is not required. Each detector runs as a persistent process under its
own existing Conda environment, while the API uses `vllm124`. The worker HTTP
server uses only Python's standard library, so `fastapi` and `pydantic` do not
need to be installed into the detector environments.

## One-shot mode

For one file at a time, the shortest path does not start an API or worker
server:

```bash
python3 scripts/analyze.py /path/to/video.mp4 \
  --vllm http://127.0.0.1:22002/v1 \
  --gpu 5
```

The command runs the real detectors in their respective Conda environments,
waits for them, invokes DFS through the already-running vLLM endpoint, prints
`REAL — ...` or `FAKE — ...`, and removes its temporary workspace. It does not
start or stop vLLM. Useful options:

```text
--gpu ID             OmniAID or DFD-FCG GPU
--videofact-gpu ID   VideoFACT GPU; empty by default means CPU
--no-dfd             do not load DFD-FCG; use VideoFACT only
--no-videofact       do not load VideoFACT; use DFD-FCG only
--model ID           optional; auto-detected when vLLM serves one model
--json               print the full structured response
--keep-workspace     preserve intermediate detector JSON and logs
```

Models are reloaded for every one-shot command. The persistent mode later in
this document avoids reload cost and is intended for an external API.

VideoFACT can also be disabled persistently:

```env
MHUD_VIDEOFACT_ENABLED=false
```

or per invocation:

```bash
python3 scripts/analyze.py /path/to/video.mp4 --gpu 5 --no-videofact
```

To run only VideoFACT instead:

```env
MHUD_DFD_ENABLED=false
MHUD_VIDEOFACT_ENABLED=true
```

```bash
python3 scripts/analyze.py /path/to/video.mp4 --no-dfd --videofact-gpu ''
```

VideoFACT-only fusion uses the conservative `0.95` fake threshold and marks
evidence strength low. An empty `--videofact-gpu` means CPU.

## Verified local environments and files

The launcher auto-detects these environments on this machine:

```text
/raid/hvtham/TTPhuc/envs/omniaid
/raid/hvtham/TTPhuc/envs/dfd-fcg
/raid/hvtham/TTPhuc/envs/videofact
/raid/hvtham/TTPhuc/envs/vllm124
```

It also discovers the existing sources and weights without copying them:

```text
OmniAID/checkpoint_omniaid_dino.pth
OmniAID/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/...
DFD-FCG/checkpoint/weights.ckpt
videofact-wacv-2024/weights/videofact_df.ckpt
```

Override environment locations when moving the project to another machine:

```bash
export MHUD_OMNIAID_PYTHON=/path/to/envs/omniaid/bin/python
export MHUD_DFD_PYTHON=/path/to/envs/dfd-fcg/bin/python
export MHUD_VIDEOFACT_PYTHON=/path/to/envs/videofact/bin/python
export MHUD_API_PYTHON=/path/to/envs/vllm124/bin/python
```

Source and checkpoint paths can likewise be overridden with
`OMNIAID_SOURCE`, `OMNIAID_CHECKPOINT`, `OMNIAID_DINO_PATH`, `DFD_SOURCE`,
`DFD_CHECKPOINT`, `VIDEOFACT_SOURCE`, and `VIDEOFACT_DF_CHECKPOINT`.

## Start or reuse vLLM

First check whether vLLM is already running:

```bash
curl http://127.0.0.1:22002/v1/models
```

On this machine the verified served model ID is
`/raid/hvtham/SoccerNet/Qwen3.5-9B`. If the endpoint is not running, select a
GPU with enough free memory and start it separately:

```bash
GPU_ID=5  # change this after checking nvidia-smi
CUDA_VISIBLE_DEVICES="$GPU_ID" /raid/hvtham/TTPhuc/envs/vllm124/bin/vllm serve \
  /raid/hvtham/SoccerNet/Qwen3.5-9B \
  --served-model-name /raid/hvtham/SoccerNet/Qwen3.5-9B \
  --host 127.0.0.1 --port 22002 --max-model-len 25000
```

Configure MHUD:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
MHUD_API_KEY=change-me
MHUD_NATIVE_LLM_BASE_URL=http://127.0.0.1:22002/v1
LLM_MODEL=/raid/hvtham/SoccerNet/Qwen3.5-9B
```

The native launcher reads `.env`. `MHUD_NATIVE_LLM_BASE_URL` exists because a
Docker API uses `host.docker.internal`, whereas a native API uses localhost.

## Validate before serving

```bash
python3 scripts/run_native.py doctor --modalities image
python3 scripts/run_native.py doctor --modalities video
```

Doctor verifies Conda imports, source paths, checkpoints, DINO, API dependencies,
CUDA for DFD-FCG, the vLLM endpoint, and that `LLM_MODEL` exactly matches a
served model ID. DFD-FCG cannot run without CUDA.

Individual detector commands are useful for isolating a model problem:

```bash
/raid/hvtham/TTPhuc/envs/omniaid/bin/python \
  scripts/run_detector.py omniaid path/to/image.png --device cuda

GPU_ID=5  # example; select a device with enough free VRAM
CUDA_VISIBLE_DEVICES="$GPU_ID" /raid/hvtham/TTPhuc/envs/dfd-fcg/bin/python \
  scripts/run_detector.py dfd-fcg path/to/video.mp4

CUDA_VISIBLE_DEVICES="$GPU_ID" /raid/hvtham/TTPhuc/envs/videofact/bin/python \
  scripts/run_detector.py videofact path/to/video.mp4
```

Each command loads the real checkpoint and prints its complete detector evidence
JSON. It does not invoke DFS or vLLM.

## Start the complete API

Image only:

```bash
OMNIAID_GPU_ID=1  # example
python3 scripts/run_native.py serve --modalities image \
  --omniaid-gpu "$OMNIAID_GPU_ID" --host 0.0.0.0 --port 8080
```

Video only:

```bash
VIDEOFACT_GPU_ID=7
python3 scripts/run_native.py serve --modalities video \
  --no-dfd --videofact-gpu "$VIDEOFACT_GPU_ID" \
  --host 0.0.0.0 --port 8080
```

Image and video:

```bash
OMNIAID_GPU_ID=1   # examples
DFD_GPU_ID=5
VIDEOFACT_GPU_ID=7
python3 scripts/run_native.py serve --modalities both \
  --omniaid-gpu "$OMNIAID_GPU_ID" --dfd-gpu "$DFD_GPU_ID" \
  --videofact-gpu "$VIDEOFACT_GPU_ID" \
  --host 0.0.0.0 --port 8080
```

The API starts immediately while models load. Wait until readiness succeeds:

```bash
curl http://127.0.0.1:8080/health/ready
```

Then submit media:

```bash
curl -X POST http://127.0.0.1:8080/v1/analyze \
  -H "Authorization: Bearer change-me" \
  -F "file=@path/to/video.mp4"
```

`Ctrl+C` stops the API and all worker child processes. Source media is copied
into `.runtime/requests` and removed after success or failure.

## Verified real executions

The following were run against the actual checkpoints and the live
`Qwen3.5-9B` vLLM endpoint, rather than fake workers:

- image: OmniAID → fusion → six DFS stages → response, about 14 seconds after readiness;
- video: DFD-FCG + VideoFACT → calibrated fusion → six DFS stages → response, about 103 seconds for the bundled DFD sample.

The measured times are examples, not service-level guarantees.

## External access

Binding `--host 0.0.0.0` makes the API reachable on the host network, but does
not by itself provide Internet routing or TLS. Expose only port 8080 (preferably
through Caddy/Nginx HTTPS or a private tunnel), set `MHUD_API_KEY`, and keep
ports 8101–8103 and 22002 private. Port forwarding or a tunnel is still needed
when the host is behind NAT.
