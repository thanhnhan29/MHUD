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
    ooc = subparsers.add_parser("ooc", help="Analyze text-image out-of-context consistency")
    ooc.add_argument("--text", required=True, help="Caption 1 / claim to verify")
    ooc.add_argument("--image", required=True, help="Image path")
    ooc.add_argument("--reference-text", default=None, help="Optional Caption 2 / reference caption")
    ooc.add_argument("--server", default="http://127.0.0.1:8080")
    ooc.add_argument("--api-key", default=None)
    ooc.add_argument("--timeout", type=float, default=1200.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "analyze":
        result = MHUDClient(args.server, args.api_key, args.timeout).analyze(args.path)
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif args.command == "ooc":
        result = MHUDClient(args.server, args.api_key, args.timeout).analyze_ooc(
            text=args.text,
            image_path=args.image,
            reference_text=args.reference_text,
        )
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
