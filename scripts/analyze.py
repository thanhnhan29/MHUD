#!/usr/bin/env python3
"""One media path in, one forensic answer out; no Docker or API server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"").strip("'"))


def env_python(name: str, key: str) -> Path:
    explicit = os.getenv(f"MHUD_{key}_PYTHON")
    candidates = [
        Path(explicit).expanduser() if explicit else None,
        Path("/raid/hvtham/TTPhuc/envs") / name / "bin/python",
        Path.home() / "miniconda3/envs" / name / "bin/python",
        Path.home() / "anaconda3/envs" / name / "bin/python",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot find Conda env {name!r}; set MHUD_{key}_PYTHON")


def modality(path: Path) -> str:
    with path.open("rb") as handle:
        head = handle.read(32)
    if head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) or (
        head.startswith(b"RIFF") and head[8:12] == b"WEBP"
    ):
        return "image"
    if (len(head) >= 12 and head[4:8] == b"ftyp") or head.startswith(b"\x1aE\xdf\xa3") or (
        head.startswith(b"RIFF") and head[8:12] == b"AVI "
    ):
        return "video"
    raise ValueError(f"Unsupported image/video content: {path}")


def served_model(base_url: str, configured: str | None) -> str:
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as response:
        body = json.loads(response.read().decode("utf-8"))
    models = [str(item["id"]) for item in body.get("data", []) if item.get("id")]
    if configured and configured in models:
        return configured
    if len(models) == 1:
        return models[0]
    if configured:
        raise RuntimeError(f"Configured model {configured!r} is not served; available: {models}")
    raise RuntimeError(f"Pass --model; vLLM serves multiple models: {models}")


def detector_commands(
    media: Path,
    media_type: str,
    workspace: Path,
    gpu: str,
    vf_gpu: str,
    use_dfd: bool,
    use_videofact: bool,
):
    common = [str(ROOT / "scripts/run_detector.py")]
    if media_type == "image":
        return [
            (
                "omniaid",
                env_python("omniaid", "OMNIAID"),
                common + ["omniaid", str(media), "--output", str(workspace / "omniaid.json")],
                gpu,
            )
        ]
    commands = []
    if use_dfd:
        commands.append((
            "dfd-fcg",
            env_python("dfd-fcg", "DFD"),
            common + ["dfd-fcg", str(media), "--output", str(workspace / "dfd-fcg.json")],
            gpu,
        ))
    if use_videofact:
        commands.append((
            "videofact",
            env_python("videofact", "VIDEOFACT"),
            common + ["videofact", str(media), "--output", str(workspace / "videofact.json")],
            vf_gpu,
        ))
    return commands


def run_detectors(
    media: Path,
    media_type: str,
    workspace: Path,
    gpu: str,
    vf_gpu: str,
    use_dfd: bool,
    use_videofact: bool,
) -> list[Path]:
    running = []
    for name, python, arguments, visible_gpu in detector_commands(
        media, media_type, workspace, gpu, vf_gpu, use_dfd, use_videofact
    ):
        output_path = workspace / f"{name}.json"
        log_path = workspace / f"{name}.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
        env["CUDA_VISIBLE_DEVICES"] = visible_gpu
        if name == "omniaid" and visible_gpu == "":
            env["OMNIAID_DEVICE"] = "cpu"
        print(f"[{name}] loading and analyzing...", file=sys.stderr, flush=True)
        log = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen([str(python), *arguments], cwd=ROOT, env=env, stdout=log, stderr=None)
        running.append((name, process, log, log_path, output_path))

    evidence_paths = []
    failures = []
    for name, process, log, log_path, output_path in running:
        code = process.wait()
        log.close()
        if code or not output_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            failures.append(f"{name} failed with exit code {code}\n{tail}")
        else:
            print(f"[{name}] done", file=sys.stderr, flush=True)
            evidence_paths.append(output_path)
    if failures and not (media_type == "video" and evidence_paths):
        raise RuntimeError("\n\n".join(failures))
    for failure in failures:
        print(f"[warning] {failure}", file=sys.stderr)
    return evidence_paths


async def finalize(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from mhud.core.config import Settings
    from mhud.core.schemas import DetectorEvidence
    from mhud.service import ForensicAgent

    evidence = [
        DetectorEvidence.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
        for path in args.evidence
    ]

    class StaticDetectors:
        async def detect(self, _media):
            return evidence

    settings = replace(
        Settings.from_env(),
        llm_base_url=args.vllm.rstrip("/"),
        llm_model=args.model,
        request_root=Path(args.request_root),
        enabled_modalities=(args.media_type,),
    )
    agent = ForensicAgent.from_settings(settings)
    agent.detectors = StaticDetectors()
    result = await agent.analyze(args.media)
    Path(args.result).write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")


def parent(args: argparse.Namespace) -> None:
    media = args.media.expanduser().resolve()
    if not media.is_file():
        raise FileNotFoundError(media)
    media_type = modality(media)
    model = served_model(args.vllm, args.model or os.getenv("LLM_MODEL"))
    runtime = ROOT / ".runtime/one-shot"
    runtime.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="analysis-", dir=runtime))
    try:
        use_dfd = not args.no_dfd and os.getenv(
            "MHUD_DFD_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        use_videofact = not args.no_videofact and os.getenv(
            "MHUD_VIDEOFACT_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if media_type == "video" and not (use_dfd or use_videofact):
            raise ValueError("At least one video detector must be enabled")
        evidence = run_detectors(
            media, media_type, workspace, args.gpu, args.videofact_gpu, use_dfd, use_videofact
        )
        request_root = workspace / "requests"
        request_root.mkdir()
        result_path = workspace / "result.json"
        api_python = env_python(args.api_env, "API")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")])
        command = [
            str(api_python), str(Path(__file__).resolve()), str(media), "--finalize",
            "--media-type", media_type,
            "--vllm", args.vllm, "--model", model,
            "--request-root", str(request_root), "--result", str(result_path),
        ]
        for path in evidence:
            command.extend(["--evidence", str(path)])
        print("[dfs] calling vLLM...", file=sys.stderr, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"{result['verdict'].upper()} — {result['explanation']}")
    finally:
        if args.keep_workspace:
            print(f"Workspace kept at {workspace}", file=sys.stderr)
        else:
            shutil.rmtree(workspace, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze one image/video and print the forensic answer")
    parser.add_argument("media", type=Path, nargs="?")
    parser.add_argument("--vllm", default=None, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:22002/v1")
    parser.add_argument("--model", help="Served model ID; auto-detected when vLLM serves exactly one model")
    parser.add_argument("--gpu", default="0", help="GPU for OmniAID or DFD-FCG")
    parser.add_argument("--videofact-gpu", default="", help="VideoFACT GPU; empty means CPU")
    parser.add_argument("--no-dfd", action="store_true", help="Disable DFD-FCG and use VideoFACT only")
    parser.add_argument("--no-videofact", action="store_true", help="Disable VideoFACT and use DFD-FCG only")
    parser.add_argument("--api-env", default="vllm124")
    parser.add_argument("--json", action="store_true", help="Print complete structured result instead of one text line")
    parser.add_argument("--keep-workspace", action="store_true")
    parser.add_argument("--finalize", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--media-type", choices=("image", "video"), help=argparse.SUPPRESS)
    parser.add_argument("--evidence", action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--request-root", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.media:
        parser.error("media path is required")
    return args


def main() -> None:
    load_dotenv()
    args = parse_args()
    args.vllm = args.vllm or os.getenv("MHUD_NATIVE_LLM_BASE_URL", "http://127.0.0.1:22002/v1")
    if args.finalize:
        asyncio.run(finalize(args))
    else:
        parent(args)


if __name__ == "__main__":
    main()
