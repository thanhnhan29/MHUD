#!/usr/bin/env python3
"""Run VideoFACT-only deepfake detection followed by the existing DFS agent."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SPLIT = Path("OEQ/public_val")


def load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'").strip())


def public_root(data_root: Path) -> Path:
    return (data_root.expanduser().resolve() / PUBLIC_SPLIT).resolve()


def resolve_public_video(
    data_root: Path,
    sample_id: str | None,
    video: Path | None,
) -> tuple[str, Path]:
    if sample_id and video:
        raise ValueError("Use either --sample-id or --video, not both")
    root = public_root(data_root)

    if video:
        candidate = video.expanduser().resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Video must be inside {root}: {candidate}") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Video not found: {candidate}")
        return candidate.stem, candidate

    if not root.is_dir():
        raise FileNotFoundError(f"TRIDENT public_val directory not found: {root}")

    manifest = root / "manifest_video.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Public video manifest not found: {manifest}")
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Public video manifest is empty: {manifest}")
    chosen = next((row for row in rows if row.get("sample_id") == sample_id), None) if sample_id else rows[0]
    if chosen is None:
        raise KeyError(f"Sample ID not found in public video manifest: {sample_id}")
    chosen_id = str(chosen.get("sample_id") or "").strip()
    relative = str(chosen.get("media_path") or "").strip()
    if not chosen_id or not relative:
        raise ValueError(f"Manifest row is missing sample_id or media_path: {chosen}")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manifest media path escapes public_val: {relative}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Media referenced by manifest not found: {candidate}")
    return chosen_id, candidate


def check_vllm(base_url: str, model: str | None) -> str:
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"vLLM is not ready at {url}: {exc}") from exc
    served = [str(item.get("id")) for item in body.get("data", []) if item.get("id")]
    if model and model in served:
        return model
    if not model and len(served) == 1:
        return served[0]
    if model:
        raise RuntimeError(f"Configured model {model!r} is not served; available: {served}")
    raise RuntimeError(f"Pass --model; vLLM serves multiple/no models: {served}")


def run_videofact(video: Path, output: Path, gpu: str, python: Path) -> Any:
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".log")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    command = [
        str(python),
        str(ROOT / "scripts/run_detector.py"),
        "videofact",
        str(video),
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    log_path.write_text(
        (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else ""),
        encoding="utf-8",
    )
    if completed.returncode or not output.is_file():
        raise RuntimeError(f"VideoFACT failed; see {log_path}")
    sys.path.insert(0, str(ROOT / "src"))
    from mhud.core.schemas import DetectorEvidence

    return DetectorEvidence.model_validate_json(output.read_text(encoding="utf-8"))


async def run_analysis(video: Path, evidence: Any, vllm: str, model: str, output: Path) -> Any:
    sys.path.insert(0, str(ROOT / "src"))
    from mhud.core.config import Settings
    from mhud.service import ForensicAgent

    settings = replace(
        Settings.from_env(),
        llm_base_url=vllm.rstrip("/"),
        llm_model=model,
        dfd_enabled=False,
        dfd_url=None,
        videofact_enabled=True,
        videofact_url=None,
        enabled_modalities=("video",),
        request_root=output.parent / "requests",
    )
    agent = ForensicAgent.from_settings(settings)

    class StaticDetector:
        async def detect(self, _media: Any) -> list[Any]:
            return [evidence]

    agent.detectors = StaticDetector()
    result = await agent.analyze(video)
    return result


def build_payload(sample_id: str, video: Path, model: str, analysis: Any) -> dict[str, Any]:
    analysis_payload = analysis.model_dump(mode="json") if hasattr(analysis, "model_dump") else analysis
    return {
        "sample_id": sample_id,
        "split": "public_val",
        "video": str(video),
        "model": model,
        "analysis": analysis_payload,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VideoFACT-only DFS deepfake inference")
    parser.add_argument("--data-root", type=Path, default=Path("~/trident"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--sample-id")
    parser.add_argument("--vllm", default=os.getenv("MHUD_NATIVE_LLM_BASE_URL", "http://127.0.0.1:22002/v1"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL"))
    parser.add_argument("--videofact-gpu", default=os.getenv("VIDEOFACT_GPU", "0"))
    parser.add_argument("--videofact-python", type=Path, default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    sample_id, video = resolve_public_video(args.data_root, args.sample_id, args.video)
    model = check_vllm(args.vllm, args.model)
    api_python = args.videofact_python or Path(
        os.getenv("MHUD_VIDEOFACT_PYTHON", "/home/stackops/miniconda3/envs/videofact/bin/python")
    )
    runtime = ROOT / ".runtime/public-val"
    runtime.mkdir(parents=True, exist_ok=True)
    output = args.output.expanduser().resolve() if args.output else runtime / f"{sample_id}.json"
    evidence_path = output.with_name(output.stem + ".videofact.json")
    evidence = run_videofact(video, evidence_path, args.videofact_gpu, api_python)
    result = asyncio.run(run_analysis(video, evidence, args.vllm, model, output))
    payload = build_payload(sample_id, video, model, result)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload if args.json else payload["analysis"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
