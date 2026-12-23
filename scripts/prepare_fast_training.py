#!/usr/bin/env python3
"""Prepare a separate, verified AnteZero training checkout with compute fixes.

The published-model runtime stays at the exact upstream pin. No packages
are reinstalled, and the original source checkout is not modified.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

from bootstrap import ROOT, UPSTREAM_COMMIT

PATCH = ROOT / "scripts" / "patches" / "antezero-training-compute.patch"
MANIFEST = PATCH.with_suffix(".json")


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root: Path, files: dict, key: str) -> None:
    for name, hashes in files.items():
        if digest(root / name) != hashes[key]:
            raise RuntimeError(f"unexpected source hash: {name}")


def prepare(source: Path, target: Path) -> Path:
    source, target = source.resolve(), target.resolve()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pin = manifest["upstream_commit"]
    if pin != UPSTREAM_COMMIT or digest(PATCH) != manifest["patch_sha256"]:
        raise RuntimeError("training patch does not match the current pinned upstream")
    if target == source or source in target.parents:
        raise RuntimeError("training checkout must be outside the original source")
    if target.exists():
        if git(target, "rev-parse", "HEAD") != pin:
            raise RuntimeError("existing training checkout has a different upstream revision")
        verify_files(target, manifest["files"], "after_sha256")
        changed = set(git(target, "diff", "HEAD", "--name-only").splitlines())
        if changed != set(manifest["files"]):
            raise RuntimeError("existing training checkout has additional changes")
        return target

    # Clone only from existing local objects, without any network operation.
    # A Git worktree shares history but never changes the source working tree.
    if git(source, "rev-parse", "--verify", f"{pin}^{{commit}}") != pin:
        raise RuntimeError("run the pinned simulator setup first")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-C", str(source), "worktree", "add", "--detach", str(target), pin],
        check=True,
    )
    verify_files(target, manifest["files"], "before_sha256")
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(target), "apply", "--check", str(PATCH)], check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(target), "apply", str(PATCH)], check=True)
    verify_files(target, manifest["files"], "after_sha256")
    if set(git(target, "diff", "HEAD", "--name-only").splitlines()) != set(manifest["files"]):
        raise RuntimeError("training patch changed an unexpected file")
    return target


def main() -> None:
    source = Path(os.environ.get("BARLO_UPSTREAM_DIR", ROOT / ".third_party" / "antezero")).expanduser()
    target = ROOT / ".third_party" / "antezero-fast-training"
    try:
        path = prepare(source, target)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cannot prepare training checkout: {exc}") from exc
    print(f"Verified training checkout: {path}\nPython source: {path / 'agent' / 'src'}")


if __name__ == "__main__":
    main()
