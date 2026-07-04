from __future__ import annotations

import argparse
import json

from mhud.client import MHUDClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mhud", description="MHUD deepfake analysis client")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="Analyze one image or video")
    analyze.add_argument("path")
    analyze.add_argument("--server", default="http://127.0.0.1:8080")
    analyze.add_argument("--api-key", default=None)
    analyze.add_argument("--timeout", type=float, default=1200.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "analyze":
        result = MHUDClient(args.server, args.api_key, args.timeout).analyze(args.path)
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
