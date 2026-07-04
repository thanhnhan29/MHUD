from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from workers.common.contracts import WorkerInferRequest


def _backend(name: str):
    if name == "omniaid":
        from workers.omniaid.backend import OmniAIDBackend

        return OmniAIDBackend()
    if name == "dfd-fcg":
        from workers.dfd_fcg.backend import DFDFCGBackend

        return DFDFCGBackend()
    if name == "videofact":
        from workers.videofact.backend import VideoFACTBackend

        return VideoFACTBackend()
    raise ValueError(f"Unknown backend: {name}")


def _safe_media_path(raw: str) -> Path:
    root = Path(os.getenv("MHUD_REQUEST_ROOT", "/tmp/mhud/requests")).expanduser().resolve()
    path = Path(raw).expanduser().resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"media_path must be an existing file inside {root}")
    return path


class WorkerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, backend):
        super().__init__(address, WorkerHandler)
        self.backend = backend
        self.inference_lock = __import__("threading").Lock()


class WorkerHandler(BaseHTTPRequestHandler):
    server: WorkerServer

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[{self.server.backend.name}] {fmt % args}\n")

    def _json(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/health/live":
            self._json(200, {"live": True})
            return
        if self.path == "/health/ready":
            backend = self.server.backend
            self._json(
                200 if backend.ready else 503,
                {
                    "ready": backend.ready,
                    "name": backend.name,
                    "version": backend.version,
                    "error": backend.load_error,
                },
            )
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/infer":
            self._json(404, {"error": "not_found"})
            return
        backend = self.server.backend
        if not backend.ready:
            self._json(503, {"detail": backend.load_error or "model is not ready"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1024 * 1024:
                raise ValueError("invalid request body length")
            payload = json.loads(self.rfile.read(length))
            request = WorkerInferRequest.from_mapping(payload)
            request = WorkerInferRequest(
                request_id=request.request_id,
                media_path=str(_safe_media_path(request.media_path)),
                modality=request.modality,
            )
            with self.server.inference_lock:
                result = backend.infer(request)
            self._json(200, result)
        except ValueError as exc:
            self._json(422, {"detail": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"detail": f"{exc.__class__.__name__}: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one MHUD detector in its native Conda environment")
    parser.add_argument("backend", choices=("omniaid", "dfd-fcg", "videofact"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()

    backend = _backend(args.backend)
    try:
        backend.load()
        backend.ready = True
        backend.load_error = None
    except Exception as exc:
        backend.ready = False
        backend.load_error = f"{exc.__class__.__name__}: {exc}"
        traceback.print_exc()
    server = WorkerServer((args.host, args.port), backend)
    print(
        f"{backend.name} listening on http://{args.host}:{args.port} "
        f"ready={backend.ready}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
