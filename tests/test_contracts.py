"""Model contracts, registry, release integrity, signing and publication."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from barlo.models import registry as reg
from barlo.models.contracts import (
    BASELINE_CONTRACT,
    ENV_SCHEMA_V1,
    ENV_SCHEMA_V2,
    FORMAT_CONTRACTS,
    FORMAT_V1,
    FORMAT_V2,
    FORMAT_V3,
    HAND_REORDER_CONTRACT,
    HAND_REORDER_PATCH_SHA256,
    POLICY_V2_CONTRACT,
    RELEASED_CLIENTS,
    ContractError,
    ensure_supported_contract,
    format_for_selection_verbs,
    normalize_contract,
    read_safetensors_header,
    validate_export_action_schema,
    validate_for_release,
    validate_manifest,
    validate_policy_config,
    validate_registry_entry,
    validate_safetensors_manifest,
)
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


def _manifest(**overrides):
    manifest = {
        "format": FORMAT_V1,
        "min_client_version": "0.1.0",
        "contract": copy.deepcopy(BASELINE_CONTRACT),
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
        "source": {"file": "barlo_green/model.pt", "sha256": "a" * 64, "bytes": 10},
        "safetensors": {"file": "model.safetensors", "sha256": "b" * 64, "bytes": 20},
        "tensors": {"w": {"shape": [1], "dtype": "float32"}},
    }
    manifest.update(overrides)
    return manifest


def test_legacy_v1_manifest_normalizes_to_baseline():
    legacy = _manifest()
    del legacy["contract"]
    del legacy["min_client_version"]
    assert validate_manifest(legacy) == BASELINE_CONTRACT
    entry = {"format": FORMAT_V1, "min_client_version": "0.1.0"}
    assert validate_registry_entry(entry, model_id="barlo-green") == BASELINE_CONTRACT
    # Pre-v1.1 legacy entry (no format/min_client_version) stays loadable.
    assert validate_registry_entry({"file": "x/model.pt"}, model_id="legacy") == BASELINE_CONTRACT


def test_non_v1_format_requires_explicit_contract():
    manifest = _manifest(format=FORMAT_V3)
    del manifest["contract"]
    with pytest.raises(ContractError, match="explicit contract"):
        validate_manifest(manifest)


def test_contract_block_validation_rejects_missing_extra_and_bad_values():
    manifest = _manifest()
    del manifest["contract"]["runtime"]
    with pytest.raises(ContractError, match="missing fields"):
        validate_manifest(manifest)

    manifest = _manifest()
    manifest["contract"]["typo"] = True
    with pytest.raises(ContractError, match="unknown fields"):
        validate_manifest(manifest)

    manifest = _manifest()
    manifest["contract"]["arch"] = {"id": "policy", "version": 0}
    with pytest.raises(ContractError, match="positive integer"):
        validate_manifest(manifest)

    manifest = _manifest()
    manifest["contract"]["required_features"] = ["obs.last_tarot_planet"]
    with pytest.raises(ContractError, match="baseline contract"):
        validate_manifest(manifest)


def test_changed_contract_requires_format_or_client_version_bump():
    changed = copy.deepcopy(BASELINE_CONTRACT)
    changed["obs_schema"] = "barlo-obs-v2"
    with pytest.raises(ContractError, match="baseline contract"):
        normalize_contract(changed, format=FORMAT_V1)

    future_format = "barlo-safetensors-v6"
    assert normalize_contract(changed, format=future_format) == changed
    with pytest.raises(ContractError, match="does not support format"):
        validate_for_release(changed, format=future_format, min_client_version="0.1.0")

    clients = copy.deepcopy(RELEASED_CLIENTS)
    clients["0.2.0"] = {
        "formats": [FORMAT_V1, future_format],
        "obs_schemas": ["barlo-obs-v1", "barlo-obs-v2"],
        "action_schemas": ["barlo-actions-v1"],
        "env_schemas": ["barlo-env-v1"],
        "sim_commits": [BASELINE_CONTRACT["sim_commit"]],
        "arch": [{"id": "policy", "version": 1}],
        "runtimes": ["candle-policy-v1"],
        "state_kinds": ["stateless"],
        "features": [],
    }
    validate_for_release(changed, format=future_format, min_client_version="0.2.0", released_clients=clients)
    # A changed contract on the old format must raise min_client_version above
    # every released client that supports the old format.
    with pytest.raises(ContractError, match="already-shipped gate"):
        validate_for_release(changed, format=FORMAT_V1, min_client_version="0.2.0", released_clients=clients)


def test_release_gate_requires_released_client_and_supported_features():
    with pytest.raises(ContractError, match="not a released client"):
        validate_for_release(BASELINE_CONTRACT, format=FORMAT_V1, min_client_version="9.9.9")

    changed = copy.deepcopy(BASELINE_CONTRACT)
    changed["required_features"] = ["obs.last_tarot_planet"]
    clients = copy.deepcopy(RELEASED_CLIENTS)
    clients["0.2.0"] = {
        **copy.deepcopy(RELEASED_CLIENTS["0.1.0"]),
        "formats": [FORMAT_V1, "barlo-safetensors-v4"],
        "features": [],
    }
    with pytest.raises(ContractError, match="does not support features"):
        validate_for_release(
            changed, format="barlo-safetensors-v4", min_client_version="0.2.0", released_clients=clients
        )


def test_policy_v2_manifest_accepts_config_driven_value_head():
    manifest = _manifest(
        format=FORMAT_V2,
        contract=copy.deepcopy(POLICY_V2_CONTRACT),
        arch="policy",
        min_client_version="1.2.0",
        config={
            "arch": "policy",
            "d_model": 384,
            "layers": 8,
            "heads": 12,
            "deck_emb": True,
            "value_bins": 64,
            "value_range": [-2.0, 78.0],
        },
    )
    assert validate_manifest(manifest) == POLICY_V2_CONTRACT
    validate_for_release(POLICY_V2_CONTRACT, format=FORMAT_V2, min_client_version="1.2.0")
    validate_policy_config(manifest["config"], arch_version=2)
    with pytest.raises(ContractError, match="value_range"):
        validate_policy_config(
            {"arch": "policy", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 64},
            arch_version=2,
        )
    # v1 remains fixed to the published baseline.
    with pytest.raises(ContractError, match="value_bins"):
        validate_policy_config(manifest["config"], arch_version=1)
    # Old released clients cannot publish a v2 model.
    with pytest.raises(ContractError, match="does not support format"):
        validate_for_release(POLICY_V2_CONTRACT, format=FORMAT_V2, min_client_version="1.1.0")


def test_policy_v1_config_is_fixed_for_shipped_client():
    validate_policy_config(
        {"arch": "policy", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0}
    )
    with pytest.raises(ContractError, match="d_model"):
        validate_policy_config(
            {"arch": "policy", "d_model": 256, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0}
        )
    with pytest.raises(ContractError, match="unsupported model config arch"):
        validate_policy_config(
            {"arch": "other", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0}
        )


def test_ensure_supported_contract_fails_closed_for_new_contract():
    ensure_supported_contract(BASELINE_CONTRACT)
    changed = copy.deepcopy(BASELINE_CONTRACT)
    changed["obs_schema"] = "barlo-obs-v2"
    with pytest.raises(ContractError, match="update barlo"):
        ensure_supported_contract(changed)


def test_safetensors_header_and_manifest_match(tmp_path: Path):
    path = tmp_path / "model.safetensors"
    header = {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    path.write_bytes(_safetensors_bytes(header))
    assert read_safetensors_header(path) == {"w": {"shape": [1], "dtype": "float32"}}
    validate_safetensors_manifest(path, {"w": {"shape": [1], "dtype": "float32"}})
    with pytest.raises(ContractError, match="shape mismatch"):
        validate_safetensors_manifest(path, {"w": {"shape": [2], "dtype": "float32"}})
    with pytest.raises(ContractError, match="missing tensors"):
        validate_safetensors_manifest(path, {"other": {"shape": [1], "dtype": "float32"}})


def _v3_source():
    return {
        **_manifest()["source"],
        "env_schema": ENV_SCHEMA_V2,
        "env_patch_sha256": HAND_REORDER_PATCH_SHA256,
    }


def _v3_shapes():
    return {
        "sel_verb.weight": [33, 384],
        "glob_head.weight": [22, 384],
        "glob_head.bias": [22],
    }


def test_hand_reorder_contract_belongs_to_format_v3_only():
    manifest = _manifest(
        format=FORMAT_V3,
        contract=copy.deepcopy(HAND_REORDER_CONTRACT),
        min_client_version="1.3.0",
        tensors={name: {"shape": shape, "dtype": "float32"} for name, shape in _v3_shapes().items()},
        source=_v3_source(),
    )
    assert validate_manifest(manifest) == HAND_REORDER_CONTRACT
    bad = copy.deepcopy(manifest)
    bad["source"]["env_patch_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="pinned patch"):
        validate_manifest(bad)
    changed = {k for k, v in HAND_REORDER_CONTRACT.items() if v != BASELINE_CONTRACT[k]}
    assert changed == {"action_schema", "env_schema"}

    with pytest.raises(ContractError, match="defined baseline contract"):
        normalize_contract(HAND_REORDER_CONTRACT, format=FORMAT_V1)
    with pytest.raises(ContractError, match="defined baseline contract"):
        normalize_contract(BASELINE_CONTRACT, format=FORMAT_V3)
    for field in changed:
        half = {**HAND_REORDER_CONTRACT, field: BASELINE_CONTRACT[field]}
        for format in FORMAT_CONTRACTS:
            with pytest.raises(ContractError, match="defined baseline contract"):
                normalize_contract(half, format=format)


def test_hand_reorder_models_cannot_be_released_or_run_yet():
    with pytest.raises(ContractError, match="does not support format"):
        validate_for_release(HAND_REORDER_CONTRACT, format=FORMAT_V3, min_client_version="1.2.0")
    validate_for_release(HAND_REORDER_CONTRACT, format=FORMAT_V3, min_client_version="1.3.0")
    with pytest.raises(ContractError, match="update barlo"):
        ensure_supported_contract(HAND_REORDER_CONTRACT)


def test_selection_verb_rows_must_match_the_action_schema():
    assert format_for_selection_verbs(32) == FORMAT_V1
    assert format_for_selection_verbs(33) == FORMAT_V3
    with pytest.raises(ContractError, match="34 selection verbs"):
        format_for_selection_verbs(34)
    for format, rows, other in [(FORMAT_V1, 32, 33), (FORMAT_V3, 33, 32)]:
        manifest = _manifest(format=format, contract=copy.deepcopy(FORMAT_CONTRACTS[format]))
        shapes = _v3_shapes() if format == FORMAT_V3 else {"sel_verb.weight": [rows, 384]}
        manifest["tensors"] = {name: {"shape": shape, "dtype": "float32"} for name, shape in shapes.items()}
        if format == FORMAT_V3:
            manifest["min_client_version"] = "1.3.0"
            manifest["source"] = _v3_source()
        validate_manifest(manifest)
        manifest["tensors"]["sel_verb.weight"]["shape"][0] = other
        with pytest.raises(ContractError, match="selection verbs"):
            validate_manifest(manifest)


def test_hand_reorder_export_provenance_and_unreleased_gate():
    shapes = _v3_shapes()
    assert validate_export_action_schema(shapes, ENV_SCHEMA_V2, "1.3.0") == FORMAT_V3
    with pytest.raises(ContractError, match="requires barlo-env-v2"):
        validate_export_action_schema(shapes, ENV_SCHEMA_V1, "1.3.0")
    for released in ("0.1.0", "1.0.0", "1.1.0", "1.2.0"):
        with pytest.raises(ContractError, match="1.3.0 or newer"):
            validate_export_action_schema(shapes, ENV_SCHEMA_V2, released)
    with pytest.raises(ContractError, match="22-row glob_head.weight"):
        validate_export_action_schema({**shapes, "glob_head.weight": [21, 384]}, ENV_SCHEMA_V2, "1.3.0")
    with pytest.raises(ContractError, match="value_bins"):
        validate_policy_config({**_manifest()["config"], "value_bins": 64})
    patch = Path(__file__).resolve().parents[1] / "patches/antezero-env-v2.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == HAND_REORDER_PATCH_SHA256


def test_successor_is_unreleased_and_exact():
    from barlo.models.contracts import FORMAT_V5, SUCCESSOR_CONTRACT, validate_successor_receipt

    assert normalize_contract(SUCCESSOR_CONTRACT, format=FORMAT_V5) == SUCCESSOR_CONTRACT
    for version in RELEASED_CLIENTS:
        with pytest.raises(ContractError, match="does not support format"):
            validate_for_release(SUCCESSOR_CONTRACT, format=FORMAT_V5, min_client_version=version)
    with pytest.raises(ContractError, match="not a released client"):
        validate_for_release(SUCCESSOR_CONTRACT, format=FORMAT_V5, min_client_version="1.4.1+successor.1")
    for minimum in ("1.4.1", "1.4.1+other"):
        with pytest.raises(ContractError, match="newer than"):
            validate_manifest(
                dict(format=FORMAT_V5, contract=SUCCESSOR_CONTRACT, arch="successor", min_client_version=minimum)
            )
    for field in SUCCESSOR_CONTRACT:
        with pytest.raises(ContractError):
            normalize_contract({**SUCCESSOR_CONTRACT, field: None}, format=FORMAT_V5)
    with pytest.raises(ContractError, match="unsupported successor schema"):
        validate_successor_receipt({"actions": ["PLAY"]})
    with pytest.raises(ContractError, match="update barlo"):
        ensure_supported_contract(SUCCESSOR_CONTRACT)


def test_successor_tensor_schema():
    from barlo.models.contracts import expected_successor_tensors, validate_successor_tensors

    config = dict(_manifest()["config"], value_bins=64, value_range=[-2.0, 42.0])
    shapes = expected_successor_tensors(config)
    assert shapes["computed.history.weight"] == [384, 673]
    assert shapes["sel_verb.weight"] == [33, 384]
    tensors = {k: dict(shape=v, dtype="float32") for k, v in shapes.items()}
    validate_successor_tensors(config, tensors)
    for bad in (dict(shape=[384, 672], dtype="float32"), dict(shape=[384, 673], dtype="float16")):
        with pytest.raises(ContractError, match="computed.history"):
            validate_successor_tensors(config, {**tensors, "computed.history.weight": bad})
    tensors.pop("computed.ordered_prefix.position")
    with pytest.raises(ContractError, match="tensor list"):
        validate_successor_tensors(config, tensors)


# Model registry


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
    public_key = public_key_base64_from_document((models_dir / "registry.json.pub").read_text(encoding="utf-8"))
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


# Release and publication


def _safetensors_bytes(header: dict) -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + b"\x00\x00\x00\x00"


def _write_export(tmp_path: Path, pt_bytes: bytes = b"checkpoint-weights") -> tuple[Path, dict]:
    export_dir = tmp_path / "export"
    export_dir.mkdir(parents=True)
    pt_path = tmp_path / "checkpoint.pt"
    pt_path.write_bytes(pt_bytes)
    safetensors_path = export_dir / "model.safetensors"
    safetensors_path.write_bytes(_safetensors_bytes({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}))
    manifest = _manifest(
        model_id="barlo-green",
        source={
            "file": "barlo_green/model.pt",
            "sha256": sha256_file(pt_path),
            "bytes": pt_path.stat().st_size,
        },
        safetensors={
            "file": "model.safetensors",
            "sha256": sha256_file(safetensors_path),
            "bytes": safetensors_path.stat().st_size,
        },
    )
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
