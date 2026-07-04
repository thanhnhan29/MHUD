#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from workers.common.contracts import WorkerInferRequest


def build_backend(name: str):
    if name == "omniaid":
        from workers.omniaid.backend import OmniAIDBackend

        return OmniAIDBackend(), "image"
    if name == "dfd-fcg":
        from workers.dfd_fcg.backend import DFDFCGBackend

        return DFDFCGBackend(), "video"
    if name == "videofact":
        from workers.videofact.backend import VideoFACTBackend

        return VideoFACTBackend(), "video"
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one real MHUD detector without Docker or the API")
    parser.add_argument("detector", choices=("omniaid", "dfd-fcg", "videofact"))
    parser.add_argument("media", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", help="OmniAID device, for example cuda or cpu")
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args()

    source = args.media.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output_path = args.output.expanduser().resolve() if args.output else None
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".runtime/matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    if args.device:
        os.environ["OMNIAID_DEVICE"] = args.device

    workspace_root = PROJECT_ROOT / ".runtime/direct"
    workspace_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=f"{args.detector}-", dir=workspace_root))
    media_path = workspace / f"media{source.suffix.lower()}"
    shutil.copyfile(source, media_path)
    original_cwd = Path.cwd()
    try:
        backend, modality = build_backend(args.detector)
        print(f"Loading {backend.name} with {sys.executable}", file=sys.stderr, flush=True)
        backend.load()
        print(f"Running {backend.name} on {source}", file=sys.stderr, flush=True)
        result = backend.infer(
            WorkerInferRequest(
                request_id=str(uuid.uuid4()),
                media_path=str(media_path),
                modality=modality,
            )
        )
        output = json.dumps(result, ensure_ascii=False, indent=2)
        print(output)
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(output + "\n", encoding="utf-8")
    finally:
        os.chdir(original_cwd)
        if args.keep_workspace:
            print(f"Workspace kept at {workspace}", file=sys.stderr)
        else:
            shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    main()
