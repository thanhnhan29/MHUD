#!/usr/bin/env python3
"""Batch detector-guided DFS inference for TRIDENT public validation videos."""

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
from mhud.agent.artifact_parser import parse_artifacts_with_llm  # noqa: E402
from mhud.agent.dfs import DeepfakeDFSAgent  # noqa: E402
from mhud.agent.guardrails import apply_hybrid_guardrail  # noqa: E402
from mhud.artifacts import track_artifact_labels  # noqa: E402
from mhud.core.config import FusionThresholds, Settings  # noqa: E402
from mhud.core.schemas import DetectorEvidence, FusionResult  # noqa: E402
from mhud.detectors.fusion import fuse_evidence  # noqa: E402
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


def build_dfs_metadata(
    stages: list[str],
    *,
    mode: str = "visual_only",
    artifact_parser_calls: int = 0,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "stages": list(stages),
        "calls": len(stages),
        "artifact_parser_calls": artifact_parser_calls,
    }


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _label_or_none(value: Any) -> str | None:
    label = str(value or "").strip().lower()
    return label if label in {"real", "fake"} else None


def detector_evidence_from_score_row(row: dict[str, Any]) -> list[DetectorEvidence]:
    """Convert one public detector-score row into the normal MHUD evidence schema."""

    thresholds = row.get("thresholds") or {}
    dfd_score = _float_or_none(row.get("dfd_mean_score"))
    dfd_label = _label_or_none(row.get("dfd_prediction"))
    dfd_status = str(row.get("dfd_status") or "error").strip().lower()
    dfd_ok = dfd_status == "ok" and dfd_score is not None and dfd_label is not None
    vf_mean_score = _float_or_none(row.get("videofact_mean_score"))
    vf_max_score = _float_or_none(row.get("videofact_max_score"))
    # The exported VideoFACT prediction/decision_reason is based on the
    # highest frame score. Use that same score for fusion while retaining the
    # mean score in details for analysis.
    vf_score = vf_max_score if vf_max_score is not None else vf_mean_score
    vf_label = _label_or_none(row.get("videofact_prediction"))
    vf_ok = vf_score is not None and vf_label is not None
    source_details = {
        "source": "public_val_detector_score_file",
        "sample_id": row.get("sample_id") or row.get("question_id"),
        "decision_reason": row.get("decision_reason"),
        "imported_prediction": _label_or_none(row.get("prediction")),
        "mean_score": dfd_score,
        "max_score": _float_or_none(row.get("dfd_max_score")),
        "score_used_for_fusion": "mean_score",
        "thresholds": thresholds,
    }
    dfd = DetectorEvidence(
        name="dfd-fcg",
        version="score-file",
        modality="video",
        status="ok" if dfd_ok else "error",
        label=dfd_label,
        fake_score=dfd_score,
        threshold=_float_or_none(thresholds.get("tau_dfd_fake")),
        details=source_details,
        error=None if dfd_ok else f"Imported detector status is {dfd_status!r} or score/label is missing",
    )
    vf_details = {
        **source_details,
        "mean_score": vf_mean_score,
        "max_score": vf_max_score,
        "score_used_for_fusion": "max_score" if vf_max_score is not None else "mean_score",
        "model_type": row.get("videofact_model_type"),
    }
    videofact = DetectorEvidence(
        name="videofact",
        version=str(row.get("videofact_model_type") or "score-file"),
        modality="video",
        status="ok" if vf_ok else "error",
        label=vf_label,
        fake_score=vf_score,
        threshold=_float_or_none(thresholds.get("tau_vf_mid")),
        details=vf_details,
        error=None if vf_ok else "VideoFACT score or label is missing from detector score file",
    )
    return [dfd, videofact]


def _thresholds_from_score_row(row: dict[str, Any]) -> FusionThresholds:
    raw = row.get("thresholds") or {}
    defaults = FusionThresholds()
    return FusionThresholds(
        dfd_real=_float_or_none(raw.get("tau_dfd_real")) if _float_or_none(raw.get("tau_dfd_real")) is not None else defaults.dfd_real,
        dfd_fake=_float_or_none(raw.get("tau_dfd_fake")) if _float_or_none(raw.get("tau_dfd_fake")) is not None else defaults.dfd_fake,
        videofact_mid=_float_or_none(raw.get("tau_vf_mid")) if _float_or_none(raw.get("tau_vf_mid")) is not None else defaults.videofact_mid,
        videofact_missing=_float_or_none(raw.get("tau_vf_missing")) if _float_or_none(raw.get("tau_vf_missing")) is not None else defaults.videofact_missing,
        boundary_window=defaults.boundary_window,
    )


def fusion_from_detector_score_row(row: dict[str, Any], evidence: list[DetectorEvidence]) -> FusionResult:
    fusion = fuse_evidence("video", evidence, _thresholds_from_score_row(row))
    return fusion.model_copy(update={
        "details": {
            **fusion.details,
            "imported_prediction": _label_or_none(row.get("prediction")),
            "imported_decision_reason": row.get("decision_reason"),
            "score_file_thresholds": row.get("thresholds") or {},
        }
    })


def load_detector_score_index(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Detector score JSONL not found: {path}")
    index: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        # The checked-in score export has one legacy first-line ``r{...}``
        # prefix; tolerate that export typo without changing the source file.
        if line.startswith("r{"):
            line = line[1:]
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid detector score JSON at {path}:{line_number}") from exc
        sample_id = str(row.get("sample_id") or row.get("question_id") or "").strip()
        if not sample_id:
            raise ValueError(f"Detector score row at {path}:{line_number} has no sample_id/question_id")
        if sample_id in index:
            raise ValueError(f"Duplicate detector score for sample {sample_id}: {path}:{line_number}")
        row["sample_id"] = sample_id
        index[sample_id] = row
    if not index:
        raise ValueError(f"Detector score JSONL is empty: {path}")
    return index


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
    detector_score_row: dict[str, Any],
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
        detector_evidence = detector_evidence_from_score_row(detector_score_row)
        detector_fusion = fusion_from_detector_score_row(detector_score_row, detector_evidence)
        media_content = prepare_media_content(asset, [], target_frames=target_frames, native_video=False)
        llm = OpenAICompatibleLLM(settings.llm_base_url, model, settings.llm_api_key, settings.llm_timeout)
        dfs = DeepfakeDFSAgent(
            llm,
            max_depth=settings.max_depth,
            max_subtasks=settings.max_subtasks,
            reflection=settings.reflection,
        )
        draft = await dfs.analyze(asset, media_content, detector_evidence, detector_fusion)
        verdict, guarded_fusion, guardrail_warnings = apply_hybrid_guardrail(draft, detector_fusion, "video")
        parser_started = time.perf_counter()
        allowed_labels = track_artifact_labels(row.get("track_id") or detector_score_row.get("track_id"))
        artifact_parse = await parse_artifacts_with_llm(
            llm,
            raw_analysis=draft.model_dump(mode="json"),
            allowed_labels=allowed_labels,
        )
        detector_score_audit = {
            key: value for key, value in detector_score_row.items() if key != "ground_truth"
        }
        return {
            "sample_id": sample_id,
            "split": "public_val",
            "video": str(video),
            "status": "ok",
            "track_id": row.get("track_id") or detector_score_row.get("track_id"),
            "method": "dfs_detector_guided",
            "evidence_strength": guarded_fusion.evidence_strength,
            "verdict": verdict,
            "detectors": [item.model_dump(mode="json") for item in detector_evidence],
            "detector_score_input": detector_score_audit,
            "detector_fusion": detector_fusion.model_dump(mode="json"),
            "fusion": guarded_fusion.model_dump(mode="json"),
            "guardrail_warnings": guardrail_warnings,
            "analysis": draft.model_dump(mode="json"),
            "artifact_parser": artifact_parse.model_dump(mode="json"),
            "artifact_labels": artifact_parse.artifact_labels,
            "allowed_artifact_labels": allowed_labels,
            "dfs": build_dfs_metadata(
                dfs.stage_summaries,
                mode="detector_guided",
                artifact_parser_calls=1,
            ),
            "timings": {
                "dfs_ms": round((parser_started - started) * 1000.0, 3),
                "artifact_parser_ms": round((time.perf_counter() - parser_started) * 1000.0, 3),
                "total_ms": round((time.perf_counter() - started) * 1000.0, 3),
            },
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
    detector_scores: dict[str, dict[str, Any]],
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
                    detector_score_row=detector_scores[str(row.get("sample_id") or "")],
                )
            except Exception as exc:
                sample_id = str(row.get("sample_id") or "")
                return {
                    "sample_id": sample_id,
                    "split": "public_val",
                    "status": "error",
                    "method": "dfs_detector_guided",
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
    parser = argparse.ArgumentParser(description="Run detector-guided DFS batch inference on TRIDENT public_val videos")
    parser.add_argument("--data-root", type=Path, default=Path("~/trident"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument("--vllm", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--detector-scores", type=Path, default=ROOT.parent / "public_val_video_predictions_balacc_heuristic.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/public-val-dfs-detector/results.jsonl")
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
    detector_scores = load_detector_score_index(args.detector_scores.expanduser().resolve())
    completed = set() if args.no_resume else load_completed_ids(output)
    selected = select_rows(rows, limit=args.limit, completed=completed)
    missing_scores = [str(row.get("sample_id") or "") for row in selected if str(row.get("sample_id") or "") not in detector_scores]
    if missing_scores:
        raise KeyError(f"Detector score file is missing {len(missing_scores)} selected sample(s), e.g. {missing_scores[:3]}")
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
            detector_scores=detector_scores,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
