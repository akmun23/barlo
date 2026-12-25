"""Both compute patches are tied to the exact pinned source and file hashes."""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.mark.parametrize("name", ["antezero-training-compute", "antezero-native-cache"])
def test_manifest_matches_patch(name):
    patch = ROOT / "scripts" / "patches" / (name + ".patch")
    manifest = json.loads(patch.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["patch_sha256"] == digest(patch.read_bytes())
    assert manifest["upstream_commit"] == "4475dadcdebca50653143f1a6d8185f82c69ddc3"
    paths = {line.removeprefix("--- a/") for line in patch.read_text(encoding="utf-8").splitlines()
             if line.startswith("--- a/")}
    assert paths == set(manifest["files"])
    if name == "antezero-native-cache":
        assert paths == {"sim/src/balatro/hand_eval.rs", "sim/src/balatro/obs.rs"}


def test_prepares_verified_source_and_refuses_extra_changes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    prepare = importlib.import_module("prepare_fast_training")
    src, dst = tmp_path / "source", tmp_path / "target"
    src.mkdir()
    git(src, "init", "-q")
    git(src, "config", "core.autocrlf", "false")
    before, after = b"before\n", b"after\n"
    (src / "sample").write_bytes(before)
    git(src, "add", "sample")
    git(src, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "pin")
    pin = git(src, "rev-parse", "HEAD")
    monkeypatch.setattr(prepare, "UPSTREAM_COMMIT", pin)
    patch = tmp_path / "sample.patch"
    patch.write_bytes(b"--- a/sample\n+++ b/sample\n@@ -1 +1 @@\n-before\n+after\n")
    patch.with_suffix(".json").write_text(json.dumps({
        "upstream_commit": pin,
        "patch_sha256": digest(patch.read_bytes()),
        "files": {"sample": {"before_sha256": digest(before), "after_sha256": digest(after)}},
    }), encoding="utf-8")
    assert prepare.prepare(src, dst, patch) == dst.resolve()
    assert (src / "sample").read_bytes() == before
    assert (dst / "sample").read_bytes() == after
    assert prepare.prepare(src, dst, patch) == dst.resolve()
    (dst / "sample").write_bytes(b"other\n")
    with pytest.raises(RuntimeError, match="unexpected source hash"):
        prepare.prepare(src, dst, patch)
