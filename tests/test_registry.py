from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from barlo.models import registry as reg


def test_registry_entries_valid():
    from barlo.models.contracts import BASELINE_CONTRACT

    raw = reg.load_registry()
    assert raw["version"] == 1
    assert raw["hf_repo"] == "nickzltk/barlo"
    assert {"barlo-green", "barlo-blue", "barlo-general"} <= set(raw["models"])
    for name, entry in raw["models"].items():
        e = reg.get_entry(name)
        assert e.id == name
        assert len(e.sha256) == 64 and all(c in "0123456789abcdef" for c in e.sha256)
        assert e.bytes > 0
        assert e.file.endswith(".pt")
        assert e.hf_repo in e.url and e.revision in e.url
        assert len(e.safetensors_sha256) == 64
        assert e.safetensors_bytes > 0
        assert len(e.model_json_sha256) == 64
        assert e.model_json_bytes > 0
        if e.format == "barlo-safetensors-v1":
            assert e.min_client_version == "0.1.0"
            assert e.contract == BASELINE_CONTRACT
        elif e.format == "barlo-safetensors-v2":
            assert e.contract["arch"] == {"id": "policy", "version": 2}
            assert e.contract["runtime"] == "candle-policy-v2"
            assert e.min_client_version == "1.2.0"
        elif e.format == "barlo-safetensors-v4":
            assert e.contract["arch"] == {"id": "entity-policy", "version": 1}
            assert e.contract["runtime"] == "candle-entity-v1"
            assert e.min_client_version == "1.4.0"
        else:
            assert e.format == "barlo-safetensors-v3"


def test_resolve_alias():
    assert reg.resolve_name("barlo-green") == "barlo-green"
    assert reg.resolve_name("green") == "barlo-green"
    assert reg.resolve_name("GENERAL") == "barlo-general"
    with pytest.raises(SystemExit):
        reg.resolve_name("does-not-exist")


def test_verify_file(tmp_path: Path):
    entry = reg.get_entry("barlo-green")
    data = b"hello"
    p = tmp_path / "x.pt"
    p.write_bytes(data)
    # Size check rejects it
    with pytest.raises(ValueError):
        reg.verify_file(p, entry)
    # Build a matching entry for this tiny file
    good = reg.ModelEntry(
        id="tiny",
        hf_repo=entry.hf_repo,
        file="tiny.pt",
        revision=entry.revision,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
    )
    reg.verify_file(p, good)
    p.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        reg.verify_file(p, good)


def test_cache_dir_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("BARLO_CACHE", str(tmp_path / "c"))
    assert reg.cache_dir() == tmp_path / "c"
    entry = reg.get_entry("barlo-green")
    assert reg.resolve_cache_path(entry) == tmp_path / "c" / "models" / "barlo-green.pt"


def test_registry_files_exist():
    root = reg.find_repo_root()
    assert root is not None
    raw = json.loads((root / "models" / "registry.json").read_text(encoding="utf-8"))
    for name, item in raw["models"].items():
        assert (root / item["card"]).is_file(), name
        assert (root / item["metrics"]).is_file(), name
        assert (root / item["config"]).is_file(), name


def test_committed_registry_signature_verifies():
    from barlo.models.signing import public_key_base64_from_document, verify_signature

    root = reg.find_repo_root()
    assert root is not None
    models_dir = root / "models"
    message = (models_dir / "registry.json").read_bytes()
    signature = (models_dir / "registry.json.minisig").read_text(encoding="utf-8")
    public_key = public_key_base64_from_document(
        (models_dir / "registry.json.pub").read_text(encoding="utf-8")
    )
    verify_signature(message, signature, public_key)


def test_play_defaults_match_declared_deck_and_stake(monkeypatch):
    from barlo import cli
    from barlo.play import runner

    calls = []

    def capture(model, **kwargs):
        calls.append(model)
        return {}

    monkeypatch.setattr(runner, "run_game", capture)
    for args, expected in [
        ([], "barlo-green"),
        (["--deck", "red"], "barlo-general"),
        (["--deck", "plasma", "--stake", "gold"], "barlo-plasma"),
        (["--deck", "erratic"], "barlo-erratic"),
        (["--deck", "blue"], "barlo-blue"),
        (["--deck", "green", "--stake", "white"], "barlo-general"),
        (["--deck", "red", "--model", "barlo-green"], "barlo-green"),
    ]:
        cli.main(["play", "--quiet", *args])
        assert calls[-1] == expected
