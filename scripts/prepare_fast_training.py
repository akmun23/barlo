#!/usr/bin/env python3
"""Prepare a separate, verified AnteZero training checkout with compute fixes.

The published-model runtime stays at the exact upstream pin. No packages
are reinstalled, and the original source checkout is not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from bootstrap import ROOT, UPSTREAM_COMMIT

PATCH = ROOT / "scripts" / "patches" / "antezero-training-compute.patch"
NATIVE_CACHE_PATCH = ROOT / "scripts" / "patches" / "antezero-native-cache.patch"


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root: Path, files: dict, key: str) -> None:
    for name, hashes in files.items():
        if digest(root / name) != hashes[key]:
            raise RuntimeError(f"unexpected source hash: {name}")


def prepare(source: Path, target: Path, patch: Path = PATCH) -> Path:
    source, target = source.resolve(), target.resolve()
    manifest = json.loads(patch.with_suffix(".json").read_text(encoding="utf-8"))
    pin = manifest["upstream_commit"]
    if pin != UPSTREAM_COMMIT or digest(patch) != manifest["patch_sha256"]:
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
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(target), "apply", "--check", str(patch)], check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(target), "apply", str(patch)], check=True)
    verify_files(target, manifest["files"], "after_sha256")
    if set(git(target, "diff", "HEAD", "--name-only").splitlines()) != set(manifest["files"]):
        raise RuntimeError("training patch changed an unexpected file")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-cache", action="store_true", help="prepare isolated native cache source instead")
    args = parser.parse_args()
    source = Path(os.environ.get("BARLO_UPSTREAM_DIR", ROOT / ".third_party" / "antezero")).expanduser()
    patch, name = (NATIVE_CACHE_PATCH, "antezero-native-cache") if args.native_cache else (PATCH, "antezero-fast-training")
    target = ROOT / ".third_party" / name
    try:
        path = prepare(source, target, patch)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cannot prepare training checkout: {exc}") from exc
    if args.native_cache:
        print(f"Verified native cache checkout: {path}\nNative source: {path / 'sim' / 'py' / 'Cargo.toml'}")
    else:
        print(f"Verified training checkout: {path}\nPython source: {path / 'agent' / 'src'}")


if __name__ == "__main__":
    main()
