#!/usr/bin/env python3
"""Batch visual-only DFS inference for TRIDENT public validation videos."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_dfs_deepfake import check_vllm, load_dotenv, public_root  # noqa: E402
from mhud.agent.dfs import DeepfakeDFSAgent  # noqa: E402
from mhud.core.config import Settings  # noqa: E402
from mhud.core.schemas import FusionResult  # noqa: E402
from mhud.llm.client import OpenAICompatibleLLM  # noqa: E402
from mhud.llm.media import prepare_media_content  # noqa: E402
from mhud.media.manager import MediaManager  # noqa: E402


def load_manifest(data_root: Path) -> list[dict[str, str]]:
    manifest = public_root(data_root) / "manifest_video.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Public video manifest not found: {manifest}")
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Public video manifest is empty: {manifest}")
    return rows


def select_rows(
    rows: list[dict[str, str]],
    *,
    limit: int,
    completed: set[str],
) -> list[dict[str, str]]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    selected = []
    for row in rows[:limit]:
        sample_id = str(row.get("sample_id") or "").strip()
        if sample_id and sample_id not in completed:
            selected.append(row)
    return selected


def load_completed_ids(output: Path) -> set[str]:
    if not output.is_file():
        return set()
    completed: set[str] = set()
    for line in output.read_text(encoding="utf-8").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        sample_id = str(payload.get("sample_id") or "").strip()
        if sample_id and payload.get("status") == "ok":
            completed.add(sample_id)
    return completed


def visual_only_fusion() -> FusionResult:
    return FusionResult(
        label="real",
        method="dfs_visual_only",
        evidence_strength="low",
        details={"detectors": "disabled", "interpretation": "visual-only DFS; not calibrated detector output"},
    )


def build_dfs_metadata(stages: list[str]) -> dict[str, Any]:
    return {"mode": "visual_only", "stages": list(stages), "calls": len(stages)}


def resolve_row_video(data_root: Path, row: dict[str, str]) -> tuple[str, Path]:
    sample_id = str(row.get("sample_id") or "").strip()
    relative = str(row.get("media_path") or "").strip()
    if not sample_id or not relative:
        raise ValueError(f"Manifest row is missing sample_id or media_path: {row}")
    root = public_root(data_root)
    video = (root / relative).resolve()
    try:
        video.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manifest media path escapes public_val: {relative}") from exc
    if not video.is_file():
        raise FileNotFoundError(f"Media referenced by manifest not found: {video}")
    return sample_id, video


async def analyze_one(
    *,
    data_root: Path,
    row: dict[str, str],
    vllm: str,
    model: str,
    request_root: Path,
    target_frames: int,
) -> dict[str, Any]:
    sample_id, video = resolve_row_video(data_root, row)
    settings = replace(
        Settings.from_env(),
        llm_base_url=vllm.rstrip("/"),
        llm_model=model,
        llm_native_video=False,
        request_root=request_root,
        enabled_modalities=("video",),
    )
    media_manager = MediaManager(settings)
    asset = media_manager.ingest_path(video, request_id=sample_id)
    started = time.perf_counter()
    try:
        media_content = prepare_media_content(asset, [], target_frames=target_frames, native_video=False)
        llm = OpenAICompatibleLLM(settings.llm_base_url, model, settings.llm_api_key, settings.llm_timeout)
        dfs = DeepfakeDFSAgent(
            llm,
            max_depth=settings.max_depth,
            max_subtasks=settings.max_subtasks,
            reflection=settings.reflection,
        )
        draft = await dfs.analyze(asset, media_content, [], visual_only_fusion())
        return {
            "sample_id": sample_id,
            "split": "public_val",
            "video": str(video),
            "status": "ok",
            "method": "dfs_visual_only",
            "evidence_strength": "low",
            "verdict": draft.proposed_verdict,
            "analysis": draft.model_dump(mode="json"),
            "dfs": build_dfs_metadata(dfs.stage_summaries),
            "timings": {"dfs_ms": round((time.perf_counter() - started) * 1000.0, 3)},
            "model": model,
        }
    finally:
        media_manager.cleanup(asset)


async def run_batch(
    *,
    data_root: Path,
    rows: list[dict[str, str]],
    vllm: str,
    model: str,
    output: Path,
    concurrency: int,
    target_frames: int,
) -> None:
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    request_root = output.parent / "requests"
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(row: dict[str, str]) -> dict[str, Any]:
        async with semaphore:
            try:
                return await analyze_one(
                    data_root=data_root,
                    row=row,
                    vllm=vllm,
                    model=model,
                    request_root=request_root,
                    target_frames=target_frames,
                )
            except Exception as exc:
                sample_id = str(row.get("sample_id") or "")
                return {
                    "sample_id": sample_id,
                    "split": "public_val",
                    "status": "error",
                    "method": "dfs_visual_only",
                    "error": f"{type(exc).__name__}: {exc}",
                    "model": model,
                }

    tasks = [asyncio.create_task(bounded(row)) for row in rows]
    with output.open("a", encoding="utf-8") as handle:
        with tqdm(total=len(tasks), desc="DFS public_val", unit="sample") as progress:
            for task in asyncio.as_completed(tasks):
                result = await task
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                progress.update(1)
                progress.set_postfix(last=result.get("status", "unknown"), refresh=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DFS-only batch inference on TRIDENT public_val videos")
    parser.add_argument("--data-root", type=Path, default=Path("~/trident"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument("--vllm", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/public-val-dfs/results.jsonl")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    vllm = args.vllm or os.getenv("MHUD_NATIVE_LLM_BASE_URL", "http://127.0.0.1:22002/v1")
    model = args.model or os.getenv("LLM_MODEL")
    served_model = check_vllm(vllm, model)
    rows = load_manifest(data_root)
    completed = set() if args.no_resume else load_completed_ids(output)
    selected = select_rows(rows, limit=args.limit, completed=completed)
    print(f"Selected {len(selected)} sample(s); concurrency={args.concurrency}; model={served_model}")
    asyncio.run(
        run_batch(
            data_root=data_root,
            rows=selected,
            vllm=vllm,
            model=served_model,
            output=output,
            concurrency=args.concurrency,
            target_frames=args.target_frames,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
