#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "third_party/manifest.yaml"
SOURCE_ROOT = ROOT / ".third_party/src"


def run(command: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=check)


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def dirty(repo: Path) -> bool:
    return bool(run(["git", "status", "--porcelain"], repo).stdout.strip())


def dirty_paths(repo: Path) -> set[str]:
    output = run(["git", "status", "--porcelain"], repo).stdout
    return {line[3:].strip() for line in output.splitlines() if len(line) >= 4}


def patch_paths(patch_path: Path) -> set[str]:
    paths: set[str] = set()
    for line in patch_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("+++ b/"):
            paths.add(line[6:])
    return paths


def current_commit(repo: Path) -> str:
    return run(["git", "rev-parse", "HEAD"], repo).stdout.strip()


def apply_patch(repo: Path, patch_path: Path) -> str:
    forward = run(["git", "apply", "--check", str(patch_path)], repo, check=False)
    if forward.returncode == 0:
        run(["git", "apply", str(patch_path)], repo)
        return "applied"
    reverse = run(["git", "apply", "--reverse", "--check", str(patch_path)], repo, check=False)
    if reverse.returncode == 0:
        return "already-applied"
    raise RuntimeError(f"Patch cannot be applied cleanly: {patch_path}\n{forward.stderr.strip()}")


def prepare_source(name: str, spec: dict, verify_only: bool) -> list[str]:
    target = SOURCE_ROOT / name
    messages: list[str] = []
    if not target.exists():
        if verify_only:
            return [f"MISSING source {name}: {target}"]
        SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", spec["url"], str(target)], ROOT)
    if not (target / ".git").exists():
        raise RuntimeError(f"Refusing non-git source directory: {target}")
    expected = spec["commit"]
    actual = current_commit(target)
    if actual != expected:
        if dirty(target):
            raise RuntimeError(f"Refusing to checkout another commit in dirty repository: {target}")
        if verify_only:
            messages.append(f"WRONG commit {name}: expected={expected} actual={actual}")
        else:
            run(["git", "fetch", "--all", "--tags"], target)
            run(["git", "checkout", "--detach", expected], target)
    allowed_dirty: set[str] = set()
    for relative in spec.get("patches", []):
        allowed_dirty.update(patch_paths(ROOT / relative))
    unexpected_dirty = dirty_paths(target) - allowed_dirty
    if unexpected_dirty:
        raise RuntimeError(f"Refusing checkout with unrelated changes: {target}: {sorted(unexpected_dirty)}")
    for relative in spec.get("patches", []):
        patch_path = ROOT / relative
        if verify_only:
            forward = run(["git", "apply", "--check", str(patch_path)], target, check=False)
            reverse = run(["git", "apply", "--reverse", "--check", str(patch_path)], target, check=False)
            state = "pending" if forward.returncode == 0 else "applied" if reverse.returncode == 0 else "invalid"
        else:
            state = apply_patch(target, patch_path)
        prefix = state.upper() if state in {"pending", "invalid"} else "OK"
        messages.append(f"{prefix} patch {name}/{patch_path.name}: {state}")
    messages.append(f"{name}: {current_commit(target)} ({spec['license']})")
    return messages


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare pinned MHUD detector sources")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--include-experimental", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest()
    failed = False
    for name, spec in manifest["sources"].items():
        if spec.get("experimental") and not args.include_experimental:
            continue
        try:
            for message in prepare_source(name, spec, args.verify_only):
                print(message)
                failed |= message.startswith(("MISSING", "WRONG", "PENDING", "INVALID"))
        except Exception as exc:
            failed = True
            print(f"ERROR {name}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
