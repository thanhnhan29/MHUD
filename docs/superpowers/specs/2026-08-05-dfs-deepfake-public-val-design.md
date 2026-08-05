# DFS Deepfake Inference on TRIDENT Public Validation Video

## Goal

Provide one reproducible command that selects or accepts a TRIDENT `public_val`
video, runs the configured VideoFACT detector, sends detector evidence plus
sampled frames through the existing detector-aware DFS agent, and writes a
structured result under `MHUD/.runtime/`.

## Scope and constraints

- Use only `~/trident/OEQ/public_val` media; do not use `private_test`.
- Use VideoFACT only; DFD-FCG and OmniAID are not required for this flow.
- Do not invoke OOC code or alter unrelated research code.
- Do not use or modify rclone state, archives, or remotes.
- Reuse the existing `ForensicAgent`, fusion, DFS prompts, and OpenAI-compatible
  client instead of duplicating inference logic.
- Fail before detector/LLM inference when the dataset has not been restored,
  the video path is invalid, or the vLLM endpoint is not ready.

## Data restoration

The existing TRIDENT helper restores only the public validation video shard:

```bash
python3 ~/trident/tools/download_and_extract_media.py \
  --manifest-file ~/trident/media_shards/media_shards.json \
  --dataset-root ~/trident \
  --split public_val \
  --modality video
```

The inference script does not download media. It discovers the manifest at
`~/trident/OEQ/public_val/manifest_video.csv` and resolves each `media_path`
relative to `~/trident/OEQ/public_val`.

## Architecture

`run_dfs_deepfake.py` has four focused responsibilities:

1. Resolve and validate a requested public-validation sample or deterministic
   first sample from the public video manifest.
2. Check vLLM readiness through `GET /v1/models` and validate the requested
   model ID before any expensive detector work.
3. Invoke the existing VideoFACT worker entry point in the configured
   `videofact` environment, producing standard `DetectorEvidence` JSON.
4. Construct `Settings` with DFD disabled and VideoFACT enabled, run the
   existing `ForensicAgent` using the static detector evidence, and serialize
   `AnalysisResult` with selection metadata.

The script will support `--video`, `--sample-id`, `--data-root`, `--vllm`,
`--model`, `--videofact-gpu`, `--output`, and `--json`. It will run the real
VideoFACT subprocess rather than silently substituting a fake detector.

## Output and errors

The output JSON contains the selected sample ID, source path, split, model,
and the existing `AnalysisResult`. The default output is
`.runtime/public-val/<sample_id>.json`; a custom output path is honored.

Errors are actionable and occur before inference where possible: missing
manifest/media, missing VideoFACT Python/checkpoint, unavailable vLLM, or
served-model mismatch. Detector logs remain beside the output in the runtime
directory.

## Testing

Tests cover manifest selection, public-val path confinement, vLLM model
validation, and the detector-evidence-to-DFS boundary. Tests do not require a
GPU or live vLLM; the existing core suite remains unchanged. A real smoke test
will be run only after the user has started Qwen3.5-9B vLLM and VideoFACT is
installed with its checkpoint.
