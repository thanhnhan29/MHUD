#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> int:
    return subprocess.run(command, cwd=ROOT).returncode


def main() -> int:
    checks = [
        [sys.executable, "scripts/bootstrap_backends.py", "--verify-only"],
        [sys.executable, "scripts/download_weights.py"],
        [sys.executable, "-m", "compileall", "-q", "src", "workers"],
    ]
    failed = False
    for command in checks:
        failed |= run(command) != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
