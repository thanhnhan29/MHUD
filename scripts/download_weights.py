#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "third_party/manifest.yaml").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or download MHUD detector weights")
    parser.add_argument("--model-dir", type=Path, default=Path(os.getenv("MHUD_MODEL_DIR", ROOT / "models")))
    parser.add_argument("--download", action="store_true", help="Download weights with direct URLs")
    args = parser.parse_args()
    failed = False
    for name, spec in MANIFEST["weights"].items():
        destination = args.model_dir / spec["path"]
        is_directory = spec.get("kind") == "directory"
        present = destination.is_dir() if is_directory else destination.is_file() and destination.stat().st_size > 0
        if present:
            expected_hash = spec.get("sha256")
            if expected_hash and not is_directory:
                actual_hash = sha256(destination)
                if actual_hash != expected_hash:
                    failed = True
                    print(f"CHECKSUM MISMATCH {name}: expected={expected_hash} actual={actual_hash}")
                    continue
            size_text = "directory" if is_directory else f"{destination.stat().st_size} bytes"
            print(f"OK {name}: {destination} ({size_text})")
            continue
        url = spec.get("url")
        if args.download and url and not is_directory:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".partial")
            print(f"Downloading {name} -> {destination}")
            try:
                with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                temporary.replace(destination)
                expected_hash = spec.get("sha256")
                if expected_hash and sha256(destination) != expected_hash:
                    destination.unlink(missing_ok=True)
                    raise RuntimeError(f"Checksum mismatch after downloading {name}")
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
        else:
            failed = True
            source = url or "manual download required; see upstream README"
            print(f"MISSING {name}: {destination}\n  source: {source}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
