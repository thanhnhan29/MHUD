# DFS Deepfake Public Validation Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a tested VideoFACT-only command for running the existing DFS deepfake analysis on TRIDENT `public_val` videos through Qwen3.5-9B vLLM.

**Architecture:** A thin CLI resolves a public-validation video and checks vLLM readiness, runs the existing VideoFACT detector subprocess, then injects the resulting standard evidence into the existing `ForensicAgent` so fusion, frame selection, DFS stages, guardrails, and JSON schemas remain canonical. Runtime files are isolated under `MHUD/.runtime/public-val/`.

**Tech Stack:** Python 3.10, argparse, csv, pathlib, asyncio, existing MHUD Pydantic schemas/service, VideoFACT worker, OpenAI-compatible vLLM.

## Global Constraints

- Use only `~/trident/OEQ/public_val` media; do not use `private_test`.
- Use VideoFACT only; DFD-FCG and OmniAID are not required for this flow.
- Do not invoke OOC code or alter unrelated research code.
- Do not use or modify rclone state, archives, or remotes.
- Reuse the existing `ForensicAgent`, fusion, DFS prompts, and OpenAI-compatible client.
- Fail before expensive inference when public media, VideoFACT, or vLLM is unavailable.

### Task 1: Add public-val selection helpers

**Files:**
- Create: `tests/unit/test_public_val_inference.py`
- Create: `scripts/run_dfs_deepfake.py`

**Interfaces:**
- Produce `resolve_public_video(data_root: Path, sample_id: str | None, video: Path | None) -> tuple[str, Path]`.
- Produce `check_vllm(base_url: str, model: str | None) -> str`.

- [ ] **Step 1: Write failing tests**

Add tests for selecting a manifest sample, rejecting a path outside `OEQ/public_val`, and rejecting a missing vLLM model. Use temporary directories and a local HTTP server fixture only for the HTTP contract.

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python -m pytest tests/unit/test_public_val_inference.py -q
```

Expected: FAIL because `scripts/run_dfs_deepfake.py` does not exist.

- [ ] **Step 3: Implement only selection/readiness helpers**

Use `csv.DictReader`, require `sample_id` and `media_path`, resolve media relative to `data_root / "OEQ/public_val"`, enforce `candidate.is_relative_to(public_root)`, require an existing file, query `GET {base_url}/models`, and accept the configured model or the sole served model.

- [ ] **Step 4: Run tests and verify they pass**

Run the same pytest command; expected: PASS.

- [ ] **Step 5: Commit the helper boundary**

```bash
git add scripts/run_dfs_deepfake.py tests/unit/test_public_val_inference.py
git commit -m "feat: add public validation video selection"
```

### Task 2: Add VideoFACT-only DFS orchestration

**Files:**
- Modify: `scripts/run_dfs_deepfake.py`
- Modify: `tests/unit/test_public_val_inference.py`

**Interfaces:**
- Add `run_videofact(video: Path, output: Path, gpu: str, python: Path) -> DetectorEvidence`.
- Add async `run_analysis(video: Path, evidence: DetectorEvidence, vllm: str, model: str, output: Path) -> AnalysisResult`.
- CLI command: `python scripts/run_dfs_deepfake.py [--video PATH | --sample-id ID]`.

- [ ] **Step 1: Write failing orchestration tests**

Test that VideoFACT-only settings disable DFD, static evidence is passed to `ForensicAgent`, and output serialization includes sample metadata. Patch only the detector subprocess and LLM boundary; do not load model weights.

- [ ] **Step 2: Run tests and verify failure**

```bash
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python -m pytest tests/unit/test_public_val_inference.py -q
```

Expected: FAIL because the orchestration functions are absent.

- [ ] **Step 3: Implement minimal orchestration**

Run `scripts/run_detector.py videofact` with `CUDA_VISIBLE_DEVICES`, parse its JSON as `DetectorEvidence`, create a static detector coordinator, build `Settings` with `dfd_enabled=False`, `videofact_enabled=True`, configured vLLM URL/model, and call `ForensicAgent.analyze`. Preserve detector logs and write one JSON result.

- [ ] **Step 4: Run focused and existing tests**

```bash
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python -m pytest tests/unit/test_public_val_inference.py -q
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python -m unittest discover -s tests -p 'test_*.py' -q
```

Expected: focused tests and the existing suite pass.

- [ ] **Step 5: Commit orchestration**

```bash
git add scripts/run_dfs_deepfake.py tests/unit/test_public_val_inference.py
git commit -m "feat: run VideoFACT evidence through DFS"
```

### Task 3: Restore one public video and run verification

**Files:**
- No source changes; runtime data only under `~/trident/OEQ/public_val/media/video` and `MHUD/.runtime/public-val/`.

- [ ] **Step 1: Restore only public-val video media**

```bash
/home/stackops/miniconda3/envs/mhud-api/bin/python \
  ~/trident/tools/download_and_extract_media.py \
  --manifest-file ~/trident/media_shards/media_shards.json \
  --dataset-root ~/trident \
  --split public_val \
  --modality video
```

- [ ] **Step 2: Verify one media path**

```bash
find ~/trident/OEQ/public_val/media/video -type f | head -1
```

Expected: at least one readable video file.

- [ ] **Step 3: Run CLI preflight**

```bash
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python \
  scripts/run_dfs_deepfake.py --help
```

- [ ] **Step 4: Run real smoke test after vLLM and VideoFACT are ready**

```bash
PYTHONPATH=src /home/stackops/miniconda3/envs/mhud-api/bin/python \
  scripts/run_dfs_deepfake.py \
  --data-root ~/trident \
  --vllm http://127.0.0.1:22002/v1 \
  --model Qwen3.5-9B \
  --videofact-gpu 0 \
  --json
```

Expected: a JSON file under `MHUD/.runtime/public-val/` containing detector evidence, fusion, DFS result, timings, and warnings.
