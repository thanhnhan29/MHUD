# Docker deployment

Docker is optional. For the existing per-model Conda environments, use the
[native deployment guide](native.md). The native path has been exercised with
the real detector checkpoints and vLLM endpoint.

## Profiles and GPUs

Compose provides an `image` profile for OmniAID and a `video` profile for
DFD-FCG plus VideoFACT. Configure visible devices with `OMNIAID_GPU`, `DFD_GPU`,
and `VIDEOFACT_GPU`; no GPU index is hard-coded in application code.

Set `MHUD_ENABLED_MODALITIES` to match the started profiles. For example:

```env
MHUD_ENABLED_MODALITIES=video
DFD_GPU=0
VIDEOFACT_GPU=1
```

Then run:

```bash
docker compose --profile video up --build
```

## External vLLM

MHUD does not start vLLM. `LLM_BASE_URL` must point to a running multimodal
OpenAI-compatible endpoint. The default Compose URL uses
`host.docker.internal:22002/v1` and maps the Linux host gateway.

The default transport sends sampled video frames as base64 images, so vLLM does
not need access to the request volume. `MHUD_LLM_NATIVE_VIDEO=true` is available
only when vLLM supports `video_url` and sees the same filesystem path.

## Sources and weights

Run `scripts/bootstrap_backends.py` before building worker images. It clones
pinned commits into ignored `.third_party/src` and refuses to alter dirty
checkouts. Model weights are mounted read-only from `MHUD_MODEL_DIR`.

Never commit model files. Read the restrictions in `third_party/README.md`
before redistributing containers.

## Operational behavior

- worker concurrency defaults to one
- DFD and VideoFACT run concurrently across workers
- request media is deleted after response or failure
- failed individual video detectors produce warnings; total detector failure
  stops before vLLM
- no job queue, object store, rate limiter or remote URL downloader is included
