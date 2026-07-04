# MHUD

MHUD is a self-hosted, detector-first deepfake analysis agent for images and
videos. A request cannot reach the LLM until the configured forensic detector
workers have completed. Their structured evidence is fused and then reviewed by
a depth-first visual reasoning agent served by an external OpenAI-compatible
vLLM endpoint.

## Runtime flow

```text
multipart upload
  -> OmniAID (image) or DFD-FCG + VideoFACT (video)
  -> calibrated evidence fusion
  -> DFS visual checks and reflection through vLLM
  -> hybrid verdict guardrail
  -> structured JSON response
```

This repository is intended for self-hosted research. VideoFACT is
non-commercial, and the inspected DFD-FCG checkout did not include a clear
redistribution license. See [third-party notes](third_party/README.md).

## Simplest usage: media path to text

When vLLM is already running, no API server or Docker is needed. One command
loads the appropriate real detectors, runs fusion and DFS, prints the answer,
then exits:

```bash
python3 scripts/analyze.py /path/to/video.mp4 \
  --vllm http://127.0.0.1:22002/v1 \
  --gpu 5
```

Example output:

```text
FAKE — Visual analysis reveals unnatural smoothing and a loss of fine texture detail...
```

`--gpu` is used by OmniAID for images or DFD-FCG for videos. VideoFACT uses CPU
by default; pass `--videofact-gpu 7` to put it on a GPU. If vLLM serves exactly
one model, its model ID is detected automatically. Add `--json` for the complete
structured result.

Disable VideoFACT and use only DFD-FCG with `--no-videofact`, or persist this in
`.env` with `MHUD_VIDEOFACT_ENABLED=false`. DFD-only results always report low
evidence strength because the second detector is absent.

Conversely, disable DFD-FCG with `--no-dfd` or `MHUD_DFD_ENABLED=false`.
VideoFACT-only mode skips face preprocessing and is faster, but uses the strict
single-detector fake threshold `0.95` and always reports low evidence strength.

This one-shot command reloads detector models on every invocation. Use the
persistent API mode below when processing multiple files or serving external
clients.

## Quick start without Docker

Requirements:

- an external OpenAI-compatible multimodal vLLM server
- the existing `omniaid`, `dfd-fcg`, `videofact`, and `vllm124` Conda environments
- detector source and weights (the native runner discovers the existing checkout layout automatically)

```bash
cp .env.example .env
```

Set these values in `.env`; `LLM_MODEL` must exactly match the ID returned by
the vLLM models endpoint:

```env
MHUD_API_KEY=change-me
MHUD_NATIVE_LLM_BASE_URL=http://127.0.0.1:22002/v1
LLM_MODEL=/raid/hvtham/SoccerNet/Qwen3.5-9B
```

Check environments, weights, CUDA and vLLM:

```bash
python3 scripts/run_native.py doctor --modalities both
curl http://127.0.0.1:22002/v1/models
```

Run all services with the existing Conda environments:

```bash
python3 scripts/run_native.py serve --modalities both \
  --omniaid-gpu 1 --dfd-gpu 5 --videofact-gpu 7 \
  --host 0.0.0.0 --port 8080
```

Choose GPU IDs after checking `nvidia-smi`; the values above are examples, not
reserved devices. An empty GPU value forces the compatible worker to CPU. For
example, this tested video setup keeps VideoFACT on CPU:

```bash
python3 scripts/run_native.py serve --modalities video \
  --no-dfd --videofact-gpu '' --host 0.0.0.0
```

DFD-FCG requires CUDA. OmniAID and VideoFACT can run on CPU for verification,
although startup/inference is slower. Stop the process group with `Ctrl+C`.

Analyze one file:

```bash
curl -X POST http://localhost:8080/v1/analyze \
  -H "Authorization: Bearer change-me" \
  -F "file=@sample.mp4"
```

Run an individual real detector directly, without HTTP or vLLM:

```bash
/raid/hvtham/TTPhuc/envs/omniaid/bin/python \
  scripts/run_detector.py omniaid sample.png

CUDA_VISIBLE_DEVICES=5 /raid/hvtham/TTPhuc/envs/dfd-fcg/bin/python \
  scripts/run_detector.py dfd-fcg sample.mp4

/raid/hvtham/TTPhuc/envs/videofact/bin/python \
  scripts/run_detector.py videofact sample.mp4
```

Use the same key configured in `.env`. If `MHUD_API_KEY` is empty, the
authorization header is not required.

See [native deployment](docs/native.md) for vLLM startup, environment overrides,
readiness checks, and Internet exposure. Docker Compose remains optional and is
documented in [deployment notes](docs/deployment.md).

## Python client

```python
from mhud import MHUDClient

client = MHUDClient("http://localhost:8080", api_key="optional")
result = client.analyze("sample.jpg")
print(result.verdict, result.explanation)
```

Install the client/API package into a new environment if desired. The native
launcher does not require installation because it uses the existing Conda envs:

```bash
python3 -m pip install -e ".[video,dev]"
```

The local orchestrator is also public:

```python
from mhud import ForensicAgent

result = await ForensicAgent.from_env().analyze("sample.mp4")
```

## API

- `POST /v1/analyze`: synchronous multipart image/video analysis
- `GET /v1/models`: configured detector readiness and license metadata
- `GET /health/live`: API process liveness
- `GET /health/ready`: vLLM and worker readiness

Image uploads are limited to 20 MiB. Video uploads are limited to 200 MiB and
300 seconds by default. All limits and timeouts are configurable through `.env`.
Remote media URLs and batch jobs are intentionally outside v1.

## Development

The core tests do not require detector weights or a GPU:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v
```

GPU tests are opt-in and require the native or Compose workers to be ready.

## Repository layout

- `src/mhud`: public package, orchestration, DFS agent, fusion and API
- `workers`: persistent detector worker services
- `third_party`: pinned source manifest, patches and license notes
- `docker` / `compose.yaml`: optional container deployment

See [architecture](docs/architecture.md), [API contract](docs/api.md), and
[deployment notes](docs/deployment.md).
