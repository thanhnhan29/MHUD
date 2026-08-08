#!/usr/bin/env python3
"""Run DFS inference on the video subset of SoccerNet VQA test.zip.

The VQA archive contains questions backed by videos, images, or no media. This
runner scans only ``*.mp4`` files and writes one result per unique video. It is
visual-only DFS by design: the OOD archive has no TRIDENT detector-score file.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DATASET_ROOT = WORKSPACE / "OOD/2026SoccerNetChallenge-VQA/extracted/test"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_dfs_deepfake import check_vllm, load_dotenv  # noqa: E402
from mhud.agent.artifact_parser import parse_artifacts_with_llm  # noqa: E402
from mhud.agent.dfs import DeepfakeDFSAgent  # noqa: E402
from mhud.agent.guardrails import apply_hybrid_guardrail  # noqa: E402
from mhud.artifacts import ALL_ARTIFACT_LABELS  # noqa: E402
from mhud.core.config import FusionThresholds, Settings  # noqa: E402
from mhud.core.schemas import DetectorEvidence, FusionResult  # noqa: E402
from mhud.detectors.fusion import fuse_evidence  # noqa: E402
from mhud.llm.client import OpenAICompatibleLLM  # noqa: E402
from mhud.llm.media import prepare_media_content  # noqa: E402
from mhud.media.manager import MediaManager  # noqa: E402


def _sample_id(relative_video: str) -> str:
    digest = hashlib.sha1(relative_video.encode("utf-8")).hexdigest()[:16]
    return f"ood_{digest}"


def _material_path(dataset_root: Path, raw: str) -> Path:
    relative = str(raw or "").strip().lstrip("/")
    return (dataset_root / relative).resolve()


def _load_question_video_links(dataset_root: Path, questions_json: Path | None) -> dict[str, list[str]]:
    if questions_json is None or not questions_json.is_file():
        return {}
    payload = json.loads(questions_json.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list of questions: {questions_json}")
    links: dict[str, list[str]] = {}
    for question in payload:
        if not isinstance(question, dict):
            continue
        question_id = str(question.get("question_id") or question.get("id") or "").strip()
        if not question_id:
            continue
        for material in question.get("materials") or []:
            if Path(str(material)).suffix.lower() != ".mp4":
                continue
            resolved = _material_path(dataset_root, str(material))
            links.setdefault(str(resolved), []).append(question_id)
    return links


def discover_videos(dataset_root: Path, questions_json: Path | None = None) -> list[dict[str, Any]]:
    """Return one row per MP4, ignoring images and questions without media."""

    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OOD dataset directory not found: {root}")
    links = _load_question_video_links(root, questions_json)
    rows: list[dict[str, Any]] = []
    candidates = (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".mp4")
    for video in sorted(candidates, key=lambda path: path.as_posix().lower()):
        resolved = video.resolve()
        relative = resolved.relative_to(root).as_posix()
        rows.append({
            "sample_id": _sample_id(relative),
            "video": str(resolved),
            "relative_video": relative,
            "question_ids": links.get(str(resolved), []),
        })
    if not rows:
        raise ValueError(f"No .mp4 videos found below {root}")
    return rows


def select_rows(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    completed: set[str],
) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("limit must be non-negative; use 0 for all videos")
    candidates = rows if limit == 0 else rows[:limit]
    return [row for row in candidates if str(row.get("sample_id") or "") not in completed]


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


def detector_evidence_from_payload(payload: dict[str, Any]) -> DetectorEvidence:
    """Validate one persistent-worker response against the MHUD schema."""

    return DetectorEvidence.model_validate(payload)


def fusion_from_videofact_evidence(evidence: DetectorEvidence) -> FusionResult:
    if evidence.status != "ok":
        raise RuntimeError(evidence.error or "VideoFACT returned an error")
    return fuse_evidence("video", [evidence], FusionThresholds())


class VideoFACTClient:
    """Keep one VideoFACT checkpoint loaded while the OOD batch is running."""

    def __init__(self, *, python: Path, gpu: str, log_path: Path, max_samples: int, sample_every: int) -> None:
        self.python = python.expanduser().resolve()
        self.gpu = str(gpu)
        self.log_path = log_path.expanduser().resolve()
        self.max_samples = max_samples
        self.sample_every = sample_every
        self.process: subprocess.Popen[str] | None = None
        self._io_lock = threading.Lock()
        self._log_handle = None

    def start(self) -> None:
        if not self.python.is_file():
            raise FileNotFoundError(f"VideoFACT Python not found: {self.python}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in [str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")] if value
        )
        env["VIDEOFACT_MODEL_TYPE"] = "df"
        env["VIDEOFACT_MAX_SAMPLES"] = str(self.max_samples)
        env["VIDEOFACT_SAMPLE_EVERY"] = str(self.sample_every)
        env["MHUD_VIDEOFACT_ENABLED"] = "true"
        if self.gpu.strip():
            env["CUDA_VISIBLE_DEVICES"] = self.gpu.strip()
        env.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
        Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [str(self.python), str(ROOT / "scripts/videofact_worker.py")],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_handle,
            text=True,
            bufsize=1,
        )
        ready = self._read_response()
        if ready.get("type") != "ready":
            raise RuntimeError(f"VideoFACT worker did not become ready: {ready}; see {self.log_path}")

    def _read_response(self) -> dict[str, Any]:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("VideoFACT worker is not started")
        line = self.process.stdout.readline()
        if not line:
            detail = self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if self.log_path.exists() else ""
            raise RuntimeError(f"VideoFACT worker exited before responding; see {self.log_path}\n{detail}")
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise RuntimeError("VideoFACT worker returned a non-object response")
        return payload

    def infer(self, video: Path, request_id: str) -> DetectorEvidence:
        with self._io_lock:
            if self.process is None or self.process.stdin is None:
                raise RuntimeError("VideoFACT worker is not started")
            self.process.stdin.write(json.dumps({
                "request_id": request_id,
                "media_path": str(video),
                "modality": "video",
            }) + "\n")
            self.process.stdin.flush()
            payload = self._read_response()
        if payload.get("status") == "error":
            raise RuntimeError(str(payload.get("error") or "VideoFACT inference failed"))
        return detector_evidence_from_payload(payload)

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is not None:
            try:
                if process.stdin is not None:
                    with self._io_lock:
                        process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                        process.stdin.flush()
                process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                if process.stdin is not None:
                    process.stdin.close()
                if process.stdout is not None:
                    process.stdout.close()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


def visual_only_fusion() -> FusionResult:
    return FusionResult(
        label="real",
        method="dfs_visual_only",
        evidence_strength="low",
        details={
            "detectors": "disabled",
            "interpretation": "visual-only DFS on OOD video; not calibrated detector output",
        },
    )


def build_dfs_metadata(stages: list[str], *, artifact_parser_calls: int) -> dict[str, Any]:
    return {
        "mode": "visual_only",
        "stages": list(stages),
        "calls": len(stages),
        "artifact_parser_calls": artifact_parser_calls,
    }


async def analyze_one(
    *,
    row: dict[str, Any],
    vllm: str,
    model: str,
    request_root: Path,
    target_frames: int,
    parse_artifacts: bool,
    videofact: VideoFACTClient | None,
) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    video = Path(str(row["video"])).expanduser().resolve()
    detector_evidence: list[DetectorEvidence] = []
    if videofact is not None:
        evidence = await asyncio.to_thread(videofact.infer, video, sample_id)
        detector_evidence = [evidence]
        detector_fusion = fusion_from_videofact_evidence(evidence)
        method = "dfs_videofact_guided_ood"
    else:
        detector_fusion = visual_only_fusion()
        method = "dfs_visual_only_ood"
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
        llm = OpenAICompatibleLLM(settings.llm_base_url, model, settings.llm_api_key, settings.llm_timeout)
        dfs = DeepfakeDFSAgent(
            llm,
            max_depth=settings.max_depth,
            max_subtasks=settings.max_subtasks,
            reflection=settings.reflection,
        )
        media_content = prepare_media_content(asset, [], target_frames=target_frames, native_video=False)
        draft = await dfs.analyze(asset, media_content, detector_evidence, detector_fusion)
        verdict, fusion, guardrail_warnings = apply_hybrid_guardrail(draft, detector_fusion, "video")

        parser_started = time.perf_counter()
        artifact_parse = None
        artifact_parser_called = bool(parse_artifacts and verdict == "fake")
        if parse_artifacts:
            artifact_parse = await parse_artifacts_with_llm(
                llm,
                raw_analysis=draft.model_dump(mode="json"),
                allowed_labels=list(ALL_ARTIFACT_LABELS),
                final_verdict=verdict,
            )
        parser_ms = (time.perf_counter() - parser_started) * 1000.0
        result: dict[str, Any] = {
            "sample_id": sample_id,
            "split": "ood_test",
            "source": "2026SoccerNetChallenge-VQA",
            "video": str(video),
            "relative_video": row["relative_video"],
            "question_ids": row.get("question_ids", []),
            "status": "ok",
            "method": method,
            "evidence_strength": fusion.evidence_strength,
            "verdict": verdict,
            "detectors": [item.model_dump(mode="json") for item in detector_evidence],
            "detector_fusion": detector_fusion.model_dump(mode="json"),
            "fusion": fusion.model_dump(mode="json"),
            "guardrail_warnings": guardrail_warnings,
            "analysis": draft.model_dump(mode="json"),
            "dfs": build_dfs_metadata(
                dfs.stage_summaries,
                artifact_parser_calls=int(artifact_parser_called),
            ),
            "timings": {
                "dfs_ms": round((parser_started - started) * 1000.0, 3),
                "artifact_parser_ms": round(parser_ms, 3),
                "total_ms": round((time.perf_counter() - started) * 1000.0, 3),
            },
            "model": model,
        }
        if artifact_parse is not None:
            result["artifact_parser"] = artifact_parse.model_dump(mode="json")
            result["artifact_labels"] = artifact_parse.artifact_labels
            result["allowed_artifact_labels"] = list(ALL_ARTIFACT_LABELS)
        return result
    finally:
        media_manager.cleanup(asset)


async def run_batch(
    *,
    rows: list[dict[str, Any]],
    vllm: str,
    model: str,
    output: Path,
    concurrency: int,
    target_frames: int,
    parse_artifacts: bool,
    videofact: VideoFACTClient | None,
) -> None:
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    request_root = output.parent / "requests"
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                return await analyze_one(
                    row=row,
                    vllm=vllm,
                    model=model,
                    request_root=request_root,
                    target_frames=target_frames,
                    parse_artifacts=parse_artifacts,
                    videofact=videofact,
                )
            except Exception as exc:
                return {
                    "sample_id": row.get("sample_id"),
                    "split": "ood_test",
                    "source": "2026SoccerNetChallenge-VQA",
                    "video": row.get("video"),
                    "relative_video": row.get("relative_video"),
                    "question_ids": row.get("question_ids", []),
                    "status": "error",
                    "method": "dfs_videofact_guided_ood" if videofact is not None else "dfs_visual_only_ood",
                    "error": f"{type(exc).__name__}: {exc}",
                    "model": model,
                }

    tasks = [asyncio.create_task(bounded(row)) for row in rows]
    with output.open("a", encoding="utf-8") as handle:
        with tqdm(total=len(tasks), desc="DFS OOD videos", unit="video") as progress:
            for task in asyncio.as_completed(tasks):
                result = await task
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                progress.update(1)
                progress.set_postfix(last=result.get("status", "unknown"), refresh=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VideoFACT-guided DFS on OOD SoccerNet VQA MP4 files")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--videos-root", type=Path, default=None, help="Optional directory to scan instead of dataset-root")
    parser.add_argument("--questions-json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Number of videos; 0 means all")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument("--vllm", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/ood-vqa-dfs/results.jsonl")
    parser.add_argument("--videofact-python", type=Path, default=None)
    parser.add_argument("--videofact-gpu", default=os.getenv("VIDEOFACT_GPU", "0"))
    parser.add_argument("--videofact-max-samples", type=int, default=8)
    parser.add_argument("--videofact-sample-every", type=int, default=30)
    parser.add_argument("--no-videofact", action="store_true", help="Run visual-only DFS without VideoFACT")
    parser.add_argument("--no-artifact-parser", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    videos_root = (args.videos_root or dataset_root).expanduser().resolve()
    questions_json = args.questions_json
    if questions_json is None:
        candidate = dataset_root / "test.json"
        questions_json = candidate if candidate.is_file() else None
    else:
        questions_json = questions_json.expanduser().resolve()
    output = args.output.expanduser().resolve()
    vllm = args.vllm or os.getenv("MHUD_NATIVE_LLM_BASE_URL", "http://127.0.0.1:22002/v1")
    model = args.model or os.getenv("LLM_MODEL")
    served_model = check_vllm(vllm, model)
    rows = discover_videos(videos_root, questions_json)
    completed = set() if args.no_resume else load_completed_ids(output)
    selected = select_rows(rows, limit=args.limit, completed=completed)
    print(
        f"Discovered {len(rows)} MP4 video(s); selected {len(selected)}; "
        f"concurrency={args.concurrency}; model={served_model}; "
        f"videofact={'disabled' if args.no_videofact else 'df'}"
    )
    videofact = None
    try:
        if not args.no_videofact:
            videofact_python = args.videofact_python or Path(
                os.getenv("MHUD_VIDEOFACT_PYTHON", "/home/stackops/miniconda3/envs/videofact/bin/python")
            )
            videofact = VideoFACTClient(
                python=videofact_python,
                gpu=args.videofact_gpu,
                log_path=output.parent / "videofact_worker.log",
                max_samples=args.videofact_max_samples,
                sample_every=args.videofact_sample_every,
            )
            print(f"Loading VideoFACT once with {videofact_python} ...", flush=True)
            videofact.start()
        asyncio.run(
            run_batch(
                rows=selected,
                vllm=vllm,
                model=served_model,
                output=output,
                concurrency=args.concurrency,
                target_frames=args.target_frames,
                parse_artifacts=not args.no_artifact_parser,
                videofact=videofact,
            )
        )
    finally:
        if videofact is not None:
            videofact.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
