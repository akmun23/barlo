from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

import pytest

from barlo.models.contracts import (
    BASELINE_CONTRACT,
    FORMAT_CONTRACTS,
    FORMAT_V1,
    FORMAT_V2,
    HAND_REORDER_CONTRACT,
    RELEASED_CLIENTS,
    ContractError,
    ensure_supported_contract,
    format_for_selection_verbs,
    normalize_contract,
    read_safetensors_header,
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
    manifest = _manifest(format=FORMAT_V2, contract=copy.deepcopy(HAND_REORDER_CONTRACT))
    assert validate_manifest(manifest) == HAND_REORDER_CONTRACT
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
        manifest["tensors"] = {"sel_verb.weight": {"shape": [rows, 384], "dtype": "float32"}}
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
