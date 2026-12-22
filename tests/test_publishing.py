from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from barlo.models.contracts import BASELINE_CONTRACT
from barlo.models.publishing import (
    PublishError,
    artifact_for,
    build_registry_entry,
    git_blob_oid,
    publish_exported_model,
    sha256_file,
    verify_hf_tree,
)
from barlo.models.signing import (
    generate_private_key,
    public_key_base64,
    public_key_base64_from_document,
    public_key_document,
    sign_bytes,
    verify_signature,
)


def _safetensors_bytes(header: dict) -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + b"\x00\x00\x00\x00"


def _write_export(tmp_path: Path, pt_bytes: bytes = b"checkpoint-weights") -> tuple[Path, dict]:
    export_dir = tmp_path / "export"
    export_dir.mkdir(parents=True)
    pt_path = tmp_path / "checkpoint.pt"
    pt_path.write_bytes(pt_bytes)
    safetensors_path = export_dir / "model.safetensors"
    safetensors_path.write_bytes(
        _safetensors_bytes({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    )
    manifest = {
        "format": "barlo-safetensors-v1",
        "min_client_version": "0.1.0",
        "contract": dict(BASELINE_CONTRACT),
        "arch": "policy",
        "config": {
            "arch": "policy",
            "d_model": 384,
            "layers": 8,
            "heads": 12,
            "deck_emb": True,
            "value_bins": 0,
            "value_range": [-2.0, 78.0],
        },
        "model_id": "barlo-green",
        "source": {
            "file": "barlo_green/model.pt",
            "sha256": sha256_file(pt_path),
            "bytes": pt_path.stat().st_size,
        },
        "safetensors": {
            "file": "model.safetensors",
            "sha256": sha256_file(safetensors_path),
            "bytes": safetensors_path.stat().st_size,
        },
        "tensors": {"w": {"shape": [1], "dtype": "float32"}},
    }
    (export_dir / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return export_dir, manifest


def _mock_tree(safetensors_path: Path, model_json_path: Path) -> list[dict]:
    return [
        {
            "type": "file",
            "path": "barlo_green/model.safetensors",
            "size": safetensors_path.stat().st_size,
            "lfs": {
                "oid": sha256_file(safetensors_path),
                "size": safetensors_path.stat().st_size,
            },
        },
        {
            "type": "file",
            "path": "barlo_green/model.json",
            "size": model_json_path.stat().st_size,
            "oid": git_blob_oid(model_json_path),
        },
    ]


def test_minisign_sign_and_verify_roundtrip():
    key = generate_private_key()
    pub = public_key_base64(key)
    doc = public_key_document(key)
    assert public_key_base64_from_document(doc) == pub
    msg = b'{"version": 1}'
    sig = sign_bytes(msg, key, "timestamp:1\tfile:registry.json\tprehashed")
    verify_signature(msg, sig, pub)
    with pytest.raises(ValueError):
        verify_signature(msg + b" ", sig, pub)
    with pytest.raises(ValueError):
        verify_signature(msg, sig, public_key_base64(generate_private_key()))
    lines = sig.splitlines()
    lines[2] = lines[2] + "tampered"
    with pytest.raises(ValueError):
        verify_signature(msg, "\n".join(lines) + "\n", pub)


def test_verify_hf_tree_accepts_matching_lfs_and_blob_entries(tmp_path: Path):
    export_dir, _ = _write_export(tmp_path)
    st = artifact_for(export_dir / "model.safetensors", "barlo_green/model.safetensors")
    mj = artifact_for(export_dir / "model.json", "barlo_green/model.json")
    tree = _mock_tree(export_dir / "model.safetensors", export_dir / "model.json")
    verify_hf_tree("nickzltk/barlo", "rev123", [st, mj], tree=tree)
    verify_hf_tree(
        "nickzltk/barlo",
        "rev123",
        [st, mj],
        fetch_json=lambda _url: tree,
    )


@pytest.mark.parametrize("mutation", ["missing", "size", "lfs_oid", "blob_oid"])
def test_verify_hf_tree_rejects_mismatches(tmp_path: Path, mutation: str):
    export_dir, _ = _write_export(tmp_path)
    st = artifact_for(export_dir / "model.safetensors", "barlo_green/model.safetensors")
    mj = artifact_for(export_dir / "model.json", "barlo_green/model.json")
    tree = _mock_tree(export_dir / "model.safetensors", export_dir / "model.json")
    if mutation == "missing":
        tree = [tree[0]]
    elif mutation == "size":
        tree[0]["size"] += 1
    elif mutation == "lfs_oid":
        tree[0]["lfs"]["oid"] = "0" * 64
    else:
        tree[1]["oid"] = "0" * 40
    with pytest.raises(PublishError):
        verify_hf_tree("nickzltk/barlo", "rev123", [st, mj], tree=tree)


def test_publish_flow_updates_registry_and_signs(tmp_path: Path):
    model_id = "barlo-green"
    export_dir, manifest = _write_export(tmp_path)
    pt_path = tmp_path / "checkpoint.pt"
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hf_repo": "nickzltk/barlo",
                "models": {
                    model_id: {
                        "display_name": "Barlo Green — Green Deck",
                        "description": "test",
                        "file": "barlo_green/model.pt",
                        "revision": "oldrev",
                        "sha256": "a" * 64,
                        "bytes": 123,
                        "headline": "36%",
                        "decks": ["b_green"],
                        "stakes": [8],
                    },
                    "barlo-blue": {"file": "barlo_blue/model.pt", "revision": "keep", "sha256": "b" * 64, "bytes": 1},
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    st_artifact = artifact_for(export_dir / "model.safetensors", "barlo_green/model.safetensors")
    mj_artifact = artifact_for(export_dir / "model.json", "barlo_green/model.json")
    tree = _mock_tree(export_dir / "model.safetensors", export_dir / "model.json")
    calls = []

    class FakeApi:
        def create_commit(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(oid="newcommit123456")

    key = generate_private_key()
    result = publish_exported_model(
        registry_path,
        model_id,
        export_dir,
        pt_file=pt_path,
        api=FakeApi(),
        tree=tree,
        signing_key=key,
    )
    assert result["revision"] == "newcommit123456"
    assert len(calls) == 1
    op_paths = [op["path_in_repo"] for op in calls[0]["operations"]]
    assert op_paths == ["barlo_green/model.safetensors", "barlo_green/model.json"]
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = registry["models"][model_id]
    assert entry["revision"] == "newcommit123456"
    assert entry["display_name"] == "Barlo Green — Green Deck"
    assert entry["headline"] == "36%"
    assert entry["sha256"] == sha256_file(pt_path)
    assert entry["bytes"] == pt_path.stat().st_size
    assert entry["safetensors_file"] == "barlo_green/model.safetensors"
    assert entry["safetensors_sha256"] == st_artifact.sha256
    assert entry["safetensors_bytes"] == st_artifact.size
    assert entry["model_json_file"] == "barlo_green/model.json"
    assert entry["model_json_sha256"] == mj_artifact.sha256
    assert entry["model_json_bytes"] == mj_artifact.size
    assert entry["format"] == "barlo-safetensors-v1"
    assert entry["min_client_version"] == "0.1.0"
    assert entry["contract"] == BASELINE_CONTRACT
    # Other model entries are untouched.
    assert registry["models"]["barlo-blue"]["revision"] == "keep"
    sig_path = tmp_path / "registry.json.minisig"
    assert sig_path.is_file()
    verify_signature(registry_path.read_bytes(), sig_path.read_text(encoding="utf-8"), public_key_base64(key))
    assert manifest["safetensors"]["sha256"] == st_artifact.sha256


def test_publish_flow_tree_mismatch_aborts_before_registry_update(tmp_path: Path):
    model_id = "barlo-green"
    export_dir, _ = _write_export(tmp_path)
    registry_path = tmp_path / "registry.json"
    original = {
        "version": 1,
        "hf_repo": "nickzltk/barlo",
        "models": {
            model_id: {
                "file": "barlo_green/model.pt",
                "revision": "oldrev",
                "sha256": "a" * 64,
                "bytes": 123,
            }
        },
    }
    registry_path.write_text(json.dumps(original, indent=2), encoding="utf-8")

    class FakeApi:
        def create_commit(self, **kwargs):
            return SimpleNamespace(oid="newcommit")

    bad_tree = _mock_tree(export_dir / "model.safetensors", export_dir / "model.json")
    bad_tree[0]["lfs"]["oid"] = "f" * 64
    with pytest.raises(PublishError):
        publish_exported_model(
            registry_path,
            model_id,
            export_dir,
            api=FakeApi(),
            tree=bad_tree,
            signing_key=generate_private_key(),
        )
    assert json.loads(registry_path.read_text(encoding="utf-8")) == original
    assert not (tmp_path / "registry.json.minisig").exists()


def test_build_registry_entry_requires_complete_pt_metadata(tmp_path: Path):
    export_dir, _ = _write_export(tmp_path)
    st = artifact_for(export_dir / "model.safetensors", "barlo_green/model.safetensors")
    mj = artifact_for(export_dir / "model.json", "barlo_green/model.json")
    with pytest.raises(PublishError):
        build_registry_entry({"file": "barlo_green/model.pt"}, revision="rev", safetensors=st, model_json=mj)
    entry = build_registry_entry(
        {"file": "barlo_green/model.pt", "sha256": "a" * 64, "bytes": 5},
        revision="rev",
        safetensors=st,
        model_json=mj,
    )
    assert entry["revision"] == "rev"
    assert entry["safetensors_sha256"] == hashlib.sha256((export_dir / "model.safetensors").read_bytes()).hexdigest()
    assert entry["model_json_sha256"] == hashlib.sha256((export_dir / "model.json").read_bytes()).hexdigest()
    assert entry["contract"] == BASELINE_CONTRACT


def test_publish_refuses_unreleased_client_before_upload(tmp_path: Path):
    model_id = "barlo-green"
    export_dir, manifest = _write_export(tmp_path)
    manifest["min_client_version"] = "9.9.9"
    (export_dir / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hf_repo": "nickzltk/barlo",
                "models": {
                    model_id: {"file": "barlo_green/model.pt", "revision": "old", "sha256": "a" * 64, "bytes": 1}
                },
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class FakeApi:
        def create_commit(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(oid="newcommit")

    with pytest.raises(PublishError, match="compatibility gate"):
        publish_exported_model(
            registry_path,
            model_id,
            export_dir,
            api=FakeApi(),
            tree=_mock_tree(export_dir / "model.safetensors", export_dir / "model.json"),
            signing_key=generate_private_key(),
            min_client_version="9.9.9",
        )
    assert calls == []
    assert json.loads(registry_path.read_text(encoding="utf-8"))["models"][model_id]["revision"] == "old"


def test_publish_refuses_contract_change_under_v1_format(tmp_path: Path):
    export_dir, manifest = _write_export(tmp_path)
    manifest["contract"]["obs_schema"] = "barlo-obs-v2"
    (export_dir / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hf_repo": "nickzltk/barlo",
                "models": {
                    "barlo-green": {
                        "file": "barlo_green/model.pt",
                        "revision": "old",
                        "sha256": "a" * 64,
                        "bytes": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PublishError, match="invalid exported manifest"):
        publish_exported_model(
            registry_path,
            "barlo-green",
            export_dir,
            api=SimpleNamespace(),
            tree=[],
            signing_key=generate_private_key(),
        )


def test_publish_refuses_tensor_manifest_mismatch(tmp_path: Path):
    export_dir, manifest = _write_export(tmp_path)
    manifest["tensors"]["w"]["shape"] = [2]
    (export_dir / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hf_repo": "nickzltk/barlo",
                "models": {
                    "barlo-green": {
                        "file": "barlo_green/model.pt",
                        "revision": "old",
                        "sha256": "a" * 64,
                        "bytes": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PublishError, match="invalid exported manifest"):
        publish_exported_model(
            registry_path,
            "barlo-green",
            export_dir,
            api=SimpleNamespace(),
            tree=[],
            signing_key=generate_private_key(),
        )
