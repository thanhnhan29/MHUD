# DFS-Only Public Validation Batch Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run visual-only DFS deepfake assessments for up to 500 TRIDENT `public_val` videos with concurrent Qwen3.5-9B requests and resumable JSONL output.

**Architecture:** The batch runner resolves manifest rows, samples uniform video frames through the existing media helper, calls `DeepfakeDFSAgent` directly with no detector evidence, and writes one result or failure record per sample. An asyncio semaphore limits in-flight samples so vLLM can continuous-batch requests without launching detector workers.

**Tech Stack:** Python 3.10, asyncio, csv, existing MHUD media/DFS/LLM modules, OpenAI-compatible vLLM.

## Global Constraints

- Use only `~/trident/OEQ/public_val` media; never use `private_test`.
- Do not call DFD-FCG, VideoFACT, OmniAID, OOC, or rclone.
- Label every result `method=dfs_visual_only` and `evidence_strength=low`.
- Preserve raw LLM text when parsing fails; never fabricate detector evidence.
- Write resumable output under `MHUD/.runtime/public-val-dfs/`.

### Task 1: Add DFS-only batch runner

**Files:**
- Create: `scripts/run_public_val_dfs_batch.py`
- Modify: `tests/unit/test_public_val_inference.py`

- [ ] Write failing tests for limit selection, resume IDs, and visual-only result metadata.
- [ ] Run focused tests and observe failure because the runner is absent.
- [ ] Implement bounded asyncio workers, `--limit`, `--concurrency`, `--resume`, `--output`, and vLLM preflight.
- [ ] Use `DeepfakeDFSAgent` with an empty evidence list and a low-strength neutral `FusionResult` whose method is `dfs_visual_only`.
- [ ] Write one JSON line per completed or failed sample and flush after each line.
- [ ] Run focused tests and the full existing suite.
- [ ] Run CLI help and a no-vLLM preflight smoke test.
