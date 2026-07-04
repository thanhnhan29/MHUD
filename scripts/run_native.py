#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv() -> None:
    path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        if key:
            os.environ.setdefault(key, value)


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    env_name: str
    env_key: str
    module_name: str
    port: int
    gpu_key: str


SPECS = {
    "omniaid": ProcessSpec("omniaid", "omniaid", "OMNIAID", "omniaid", 8101, "OMNIAID_GPU"),
    "dfd-fcg": ProcessSpec("dfd-fcg", "dfd-fcg", "DFD", "dfd-fcg", 8102, "DFD_GPU"),
    "videofact": ProcessSpec("videofact", "videofact", "VIDEOFACT", "videofact", 8103, "VIDEOFACT_GPU"),
}


def python_for(env_name: str, env_key: str) -> Path:
    explicit = os.getenv(f"MHUD_{env_key}_PYTHON")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"MHUD_{env_key}_PYTHON does not exist: {path}")
    candidates = [
        Path("/raid/hvtham/TTPhuc/envs") / env_name / "bin/python",
        Path.home() / "miniconda3/envs" / env_name / "bin/python",
        Path.home() / "anaconda3/envs" / env_name / "bin/python",
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Cannot find Conda env {env_name!r}; set MHUD_{env_key}_PYTHON to its Python executable"
    )


def _env_enabled(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def videofact_enabled(args: argparse.Namespace) -> bool:
    return not args.no_videofact and _env_enabled("MHUD_VIDEOFACT_ENABLED", True)


def dfd_enabled(args: argparse.Namespace) -> bool:
    return not args.no_dfd and _env_enabled("MHUD_DFD_ENABLED", True)


def selected_detectors(
    modalities: str,
    include_dfd: bool = True,
    include_videofact: bool = True,
) -> list[ProcessSpec]:
    if modalities == "image":
        return [SPECS["omniaid"]]
    video_detectors = ([SPECS["dfd-fcg"]] if include_dfd else []) + (
        [SPECS["videofact"]] if include_videofact else []
    )
    if modalities == "video":
        return video_detectors
    return [SPECS["omniaid"], *video_detectors]


def common_env(request_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in [str(PROJECT_ROOT), str(PROJECT_ROOT / "src"), existing] if value
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["MHUD_REQUEST_ROOT"] = str(request_root)
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".runtime/matplotlib"))
    native_llm_url = env.get("MHUD_NATIVE_LLM_BASE_URL")
    if native_llm_url:
        env["LLM_BASE_URL"] = native_llm_url
    elif "host.docker.internal" in env.get("LLM_BASE_URL", ""):
        env["LLM_BASE_URL"] = env["LLM_BASE_URL"].replace("host.docker.internal", "127.0.0.1")
    return env


def worker_command(spec: ProcessSpec) -> list[str]:
    python = python_for(spec.env_name, spec.env_key)
    return [str(python), "-m", "workers.native", spec.module_name, "--port", str(spec.port)]


def probe(url: str, timeout: float = 2.0) -> tuple[bool, dict]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status == 200 and bool(body.get("ready", True)), body
    except urllib.error.HTTPError as exc:
        try:
            return False, json.loads(exc.read().decode("utf-8"))
        except Exception:
            return False, {"error": str(exc)}
    except Exception as exc:
        return False, {"error": f"{exc.__class__.__name__}: {exc}"}


def doctor(args: argparse.Namespace) -> int:
    request_root = (PROJECT_ROOT / ".runtime/requests").resolve()
    env = common_env(request_root)
    failures = 0
    use_dfd = dfd_enabled(args)
    use_videofact = videofact_enabled(args)
    if args.modalities in {"video", "both"} and not (use_dfd or use_videofact):
        print("No video detector enabled", file=sys.stderr)
        return 1
    for spec in selected_detectors(args.modalities, use_dfd, use_videofact):
        python = python_for(spec.env_name, spec.env_key)
        imports = {
            "omniaid": "import transformers,torchvision,PIL",
            "dfd-fcg": "import lightning,face_alignment,torchvision,cv2",
            "videofact": "import lightning,decord,torchvision,cv2",
        }[spec.name]
        code = (
            f"{imports}; import json,sys,torch; "
            "print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,"
            "'cuda':torch.cuda.is_available(),'devices':torch.cuda.device_count()}))"
        )
        if spec.name == "dfd-fcg":
            code += "; sys.exit(0 if torch.cuda.is_available() else 2)"
        completed = subprocess.run([str(python), "-c", code], env=env, text=True, capture_output=True)
        print(f"{spec.name}: python={python}")
        if completed.stdout.strip():
            print(f"  {completed.stdout.strip()}")
        if completed.returncode or completed.stderr.strip():
            print(f"  {completed.stderr.strip()}")
        failures += int(completed.returncode != 0)

    sys.path.insert(0, str(PROJECT_ROOT))
    from workers.common.paths import (
        dfd_checkpoint,
        dfd_source,
        omniaid_checkpoint,
        omniaid_config,
        omniaid_dino_path,
        omniaid_source,
        videofact_checkpoint,
        videofact_source,
    )

    path_checks = {}
    if args.modalities in {"image", "both"}:
        source = omniaid_source()
        path_checks.update({
            "OmniAID source": source,
            "OmniAID config": omniaid_config(source),
            "OmniAID checkpoint": omniaid_checkpoint(),
            "OmniAID DINO": Path(omniaid_dino_path()),
        })
    if args.modalities in {"video", "both"}:
        if use_dfd:
            path_checks.update({
                "DFD-FCG source": dfd_source(),
                "DFD-FCG checkpoint": dfd_checkpoint(),
            })
        if use_videofact:
            path_checks.update({
                "VideoFACT source": videofact_source(),
                "VideoFACT checkpoint": videofact_checkpoint(),
            })
    for label, path in path_checks.items():
        exists = path.exists()
        print(f"{label}: {'OK' if exists else 'MISSING'} {path}")
        failures += int(not exists)

    api_python = python_for(args.api_env, "API")
    completed = subprocess.run(
        [str(api_python), "-c", "import fastapi,httpx,pydantic,uvicorn,multipart; print('API dependencies OK')"],
        env=env,
        text=True,
        capture_output=True,
    )
    print(f"api: python={api_python}")
    print(f"  {(completed.stdout or completed.stderr).strip()}")
    failures += int(completed.returncode != 0)

    llm_ready, llm_body = probe(env.get("LLM_BASE_URL", "http://127.0.0.1:22002/v1").rstrip("/") + "/models")
    print(f"vLLM: ready={llm_ready} {llm_body}")
    failures += int(not llm_ready)
    if llm_ready:
        configured_model = env.get("LLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
        served_models = [str(item.get("id")) for item in llm_body.get("data", []) if item.get("id")]
        model_match = configured_model in served_models
        print(
            f"vLLM model: {'OK' if model_match else 'MISMATCH'} "
            f"configured={configured_model!r} served={served_models}"
        )
        failures += int(not model_match)
    return 1 if failures else 0


def terminate(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 10
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


def serve(args: argparse.Namespace) -> int:
    request_root = (PROJECT_ROOT / ".runtime/requests").resolve()
    request_root.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / ".runtime/matplotlib").mkdir(parents=True, exist_ok=True)
    env = common_env(request_root)
    env["MHUD_ENABLED_MODALITIES"] = "image,video" if args.modalities == "both" else args.modalities
    use_dfd = dfd_enabled(args)
    use_videofact = videofact_enabled(args)
    if args.modalities in {"video", "both"} and not (use_dfd or use_videofact):
        raise ValueError("At least one video detector must be enabled")
    env["MHUD_DFD_ENABLED"] = "true" if use_dfd else "false"
    if not use_dfd:
        env["DFD_WORKER_URL"] = ""
        print("DFD-FCG disabled; video analysis will not run face-crop inference", flush=True)
    env["MHUD_VIDEOFACT_ENABLED"] = "true" if use_videofact else "false"
    if not use_videofact:
        env["VIDEOFACT_WORKER_URL"] = ""
        print("VideoFACT disabled; video analysis will use DFD-FCG only", flush=True)
    processes: list[subprocess.Popen] = []

    for spec in selected_detectors(args.modalities, use_dfd, use_videofact):
        worker_env = env.copy()
        gpu = getattr(args, spec.gpu_key.lower())
        worker_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if spec.name == "omniaid" and str(gpu) == "":
            worker_env["OMNIAID_DEVICE"] = "cpu"
        command = worker_command(spec)
        print(f"Starting {spec.name}: {' '.join(command)} (physical GPU {gpu})", flush=True)
        processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=worker_env))

    if not args.detectors_only:
        api_python = python_for(args.api_env, "API")
        command = [
            str(api_python),
            "-m",
            "uvicorn",
            "mhud.api.app:app",
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        print(f"Starting API: {' '.join(command)}", flush=True)
        processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=env))

    stopping = False

    def stop(_signum=None, _frame=None):
        nonlocal stopping
        if not stopping:
            stopping = True
            print("Stopping MHUD processes...", flush=True)
            terminate(processes)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not stopping:
            for process in processes:
                return_code = process.poll()
                if return_code is not None:
                    print(f"Process {process.args} exited with code {return_code}", file=sys.stderr)
                    stop()
                    return return_code or 1
            time.sleep(1)
    finally:
        stop()
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Run MHUD natively with existing Conda environments")
    subparsers = root.add_subparsers(dest="command", required=True)
    for name in ("doctor", "serve"):
        command = subparsers.add_parser(name)
        command.add_argument("--modalities", choices=("image", "video", "both"), default="both")
        command.add_argument("--api-env", default="vllm124")
        command.add_argument("--no-dfd", action="store_true", help="Disable DFD-FCG and use VideoFACT only")
        command.add_argument("--no-videofact", action="store_true", help="Disable VideoFACT and use DFD-FCG only")
    serve_parser = subparsers.choices["serve"]
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument("--detectors-only", action="store_true")
    serve_parser.add_argument("--omniaid-gpu", default=os.getenv("OMNIAID_GPU", "0"))
    serve_parser.add_argument("--dfd-gpu", default=os.getenv("DFD_GPU", "0"))
    serve_parser.add_argument("--videofact-gpu", default=os.getenv("VIDEOFACT_GPU", "0"))
    return root


def main() -> None:
    load_dotenv()
    args = parser().parse_args()
    raise SystemExit(doctor(args) if args.command == "doctor" else serve(args))


if __name__ == "__main__":
    main()
