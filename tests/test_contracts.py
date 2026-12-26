from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path

import pytest

from barlo.models.contracts import (
    BASELINE_CONTRACT,
    ENV_SCHEMA_V1,
    ENV_SCHEMA_V2,
    FORMAT_CONTRACTS,
    FORMAT_V1,
    FORMAT_V2,
    HAND_REORDER_CONTRACT,
    HAND_REORDER_PATCH_SHA256,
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
    manifest = _manifest(format="barlo-safetensors-v3")
    del manifest["contract"]
    with pytest.raises(ContractError, match="explicit contract"):
        validate_manifest(manifest)


def test_hand_reorder_contract_belongs_to_format_v2_only():
    manifest = _manifest(
        format=FORMAT_V2, contract=copy.deepcopy(HAND_REORDER_CONTRACT), min_client_version="1.2.0",
        tensors={name: {"shape": shape, "dtype": "float32"} for name, shape in _v2_shapes().items()},
        source=_v2_source(),
    )
    assert validate_manifest(manifest) == HAND_REORDER_CONTRACT
    bad = copy.deepcopy(manifest)
    bad["source"]["env_patch_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="pinned patch"):
        validate_manifest(bad)
    changed = {k for k, v in HAND_REORDER_CONTRACT.items() if v != BASELINE_CONTRACT[k]}
    assert changed == {"action_schema", "env_schema"}

    # Neither format takes the other's contract, nor half of it.
    with pytest.raises(ContractError, match="baseline contract"):
        normalize_contract(HAND_REORDER_CONTRACT, format=FORMAT_V1)
    with pytest.raises(ContractError, match="baseline contract"):
        normalize_contract(BASELINE_CONTRACT, format=FORMAT_V2)
    for field in changed:
        half = {**HAND_REORDER_CONTRACT, field: BASELINE_CONTRACT[field]}
        for format in FORMAT_CONTRACTS:
            with pytest.raises(ContractError, match="baseline contract"):
                normalize_contract(half, format=format)


def test_hand_reorder_models_cannot_be_released_or_run_yet():
    # No released client runs them, and neither does the installed simulator.
    for version in RELEASED_CLIENTS:
        with pytest.raises(ContractError, match="does not support format"):
            validate_for_release(HAND_REORDER_CONTRACT, format=FORMAT_V2, min_client_version=version)
    with pytest.raises(ContractError, match="update barlo"):
        ensure_supported_contract(HAND_REORDER_CONTRACT)


def test_selection_verb_rows_must_match_the_action_schema():
    assert format_for_selection_verbs(32) == FORMAT_V1
    assert format_for_selection_verbs(33) == FORMAT_V2
    with pytest.raises(ContractError, match="34 selection verbs"):
        format_for_selection_verbs(34)
    for format, rows, other in [(FORMAT_V1, 32, 33), (FORMAT_V2, 33, 32)]:
        manifest = _manifest(format=format, contract=copy.deepcopy(FORMAT_CONTRACTS[format]))
        shapes = _v2_shapes() if format == FORMAT_V2 else {"sel_verb.weight": [rows, 384]}
        manifest["tensors"] = {name: {"shape": shape, "dtype": "float32"} for name, shape in shapes.items()}
        if format == FORMAT_V2:
            manifest["min_client_version"] = "1.2.0"
            manifest["source"] = _v2_source()
        validate_manifest(manifest)
        manifest["tensors"]["sel_verb.weight"]["shape"][0] = other
        with pytest.raises(ContractError, match="selection verbs"):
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

    v3_format = "barlo-safetensors-v3"
    assert normalize_contract(changed, format=v3_format) == changed
    with pytest.raises(ContractError, match="does not support format"):
        validate_for_release(changed, format=v3_format, min_client_version="0.1.0")

    clients = copy.deepcopy(RELEASED_CLIENTS)
    clients["0.2.0"] = {
        "formats": [FORMAT_V1, v3_format],
        "obs_schemas": ["barlo-obs-v1", "barlo-obs-v2"],
        "action_schemas": ["barlo-actions-v1"],
        "env_schemas": ["barlo-env-v1"],
        "sim_commits": [BASELINE_CONTRACT["sim_commit"]],
        "arch": [{"id": "policy", "version": 1}],
        "runtimes": ["candle-policy-v1"],
        "state_kinds": ["stateless"],
        "features": [],
    }
    validate_for_release(changed, format=v3_format, min_client_version="0.2.0", released_clients=clients)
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
        "formats": [FORMAT_V1, "barlo-safetensors-v3"],
        "features": [],
    }
    with pytest.raises(ContractError, match="does not support features"):
        validate_for_release(changed, format="barlo-safetensors-v3", min_client_version="0.2.0", released_clients=clients)


def test_policy_v1_config_is_fixed_for_shipped_client():
    validate_policy_config({"arch": "policy", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0})
    with pytest.raises(ContractError, match="d_model"):
        validate_policy_config(
            {"arch": "policy", "d_model": 256, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0}
        )
    with pytest.raises(ContractError, match="unsupported model config arch"):
        validate_policy_config({"arch": "other", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True, "value_bins": 0})


def test_ensure_supported_contract_fails_closed_for_new_contract():
    ensure_supported_contract(BASELINE_CONTRACT)
    changed = copy.deepcopy(BASELINE_CONTRACT)
    changed["obs_schema"] = "barlo-obs-v2"
    with pytest.raises(ContractError, match="update barlo"):
        ensure_supported_contract(changed)


def test_safetensors_header_and_manifest_match(tmp_path: Path):
    path = tmp_path / "model.safetensors"
    header = {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00\x00\x00")
    assert read_safetensors_header(path) == {"w": {"shape": [1], "dtype": "float32"}}
    validate_safetensors_manifest(path, {"w": {"shape": [1], "dtype": "float32"}})
    with pytest.raises(ContractError, match="shape mismatch"):
        validate_safetensors_manifest(path, {"w": {"shape": [2], "dtype": "float32"}})
    with pytest.raises(ContractError, match="missing tensors"):
        validate_safetensors_manifest(path, {"other": {"shape": [1], "dtype": "float32"}})

def _v2_source():
    return {**_manifest()["source"], "env_schema": ENV_SCHEMA_V2, "env_patch_sha256": HAND_REORDER_PATCH_SHA256}


def _v2_shapes():
    return {"sel_verb.weight": [33, 384], "glob_head.weight": [22, 384], "glob_head.bias": [22]}


def test_hand_reorder_export_provenance_and_unreleased_gate():
    shapes = _v2_shapes()
    assert validate_export_action_schema(shapes, ENV_SCHEMA_V2, "1.2.0") == FORMAT_V2
    with pytest.raises(ContractError, match="requires barlo-env-v2"):
        validate_export_action_schema(shapes, ENV_SCHEMA_V1, "1.2.0")
    for released in ("0.1.0", "1.0.0", "1.1.0"):
        with pytest.raises(ContractError, match="newer than 1.1.0"):
            validate_export_action_schema(shapes, ENV_SCHEMA_V2, released)
    with pytest.raises(ContractError, match="22-row glob_head.weight"):
        validate_export_action_schema({**shapes, "glob_head.weight": [21, 384]}, ENV_SCHEMA_V2, "1.2.0")
    with pytest.raises(ContractError, match="value_bins"):
        validate_policy_config({**_manifest()["config"], "value_bins": 64})
    patch = Path(__file__).resolve().parents[1] / "patches/antezero-env-v2.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == HAND_REORDER_PATCH_SHA256
    with pytest.raises(ContractError, match="not a released client"):
        validate_for_release(HAND_REORDER_CONTRACT, format=FORMAT_V2, min_client_version="1.2.0")


def test_unreleased_export_has_checked_provenance(tmp_path):
    import importlib.util

    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    path = Path(__file__).resolve().parents[1] / "scripts/export_inference.py"
    spec = importlib.util.spec_from_file_location("contract_export", path)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    # Synthetic action-head shape fixture only, not a trained or playable model.
    config = _manifest()["config"]
    pt = tmp_path / "synthetic.pt"
    state = {name: torch.zeros(shape) for name, shape in _v2_shapes().items()}
    torch.save({"model": state, "config": config}, pt)

    rejected = tmp_path / "rejected"
    with pytest.raises(SystemExit, match="requires barlo-env-v2"):
        exporter.export(pt, rejected)
    assert not rejected.exists()

    out = tmp_path / "unreleased"
    exporter.export(pt, out, min_client_version="1.2.0", env_schema=ENV_SCHEMA_V2)
    manifest = json.loads((out / "model.json").read_text())
    assert manifest["format"] == FORMAT_V2
    assert manifest["source"]["env_patch_sha256"] == HAND_REORDER_PATCH_SHA256
    assert manifest["source"]["env_schema"] == ENV_SCHEMA_V2
    assert validate_manifest(manifest) == HAND_REORDER_CONTRACT
    with pytest.raises(ContractError, match="not a released client"):
        validate_for_release(HAND_REORDER_CONTRACT, format=FORMAT_V2, min_client_version="1.2.0")

    torch.save({"model": state, "config": {**config, "value_bins": 64}}, pt)
    with pytest.raises(SystemExit, match="value_bins"):
        exporter.export(pt, rejected, min_client_version="1.2.0", env_schema=ENV_SCHEMA_V2)
    assert not rejected.exists()
