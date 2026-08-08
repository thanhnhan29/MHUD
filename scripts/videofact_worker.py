#!/usr/bin/env python3
"""Persistent stdin/stdout worker for one VideoFACT model instance."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from workers.common.contracts import WorkerInferRequest  # noqa: E402
from workers.videofact.backend import VideoFACTBackend  # noqa: E402


def main() -> int:
    backend = VideoFACTBackend()
    try:
        backend.load()
    except Exception as exc:
        print(f"VideoFACT load failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps({"type": "ready", "name": backend.name, "version": backend.version}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if payload.get("type") == "shutdown":
                break
            request = WorkerInferRequest.from_mapping(payload)
            result = backend.infer(request)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
