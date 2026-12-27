"""Versioned model/client compatibility contracts.

Canonical rules live in ``CONTRACTS.md`` §Model/client compatibility protocol.
This module is the single source of truth for the v1 contract identifiers, the
released-client compatibility table, and manifest/registry validation used by
the exporter, publish pipeline, CLI and eval tooling.

``model.json`` is a declarative contract/routing manifest, never executable
code. A released client must never load or run a model whose contract it does
not fully understand.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

FORMAT_V1 = "barlo-safetensors-v1"
# v2: config-driven policy v2 (HL-Gauss value head / dimensions), actions/env v1.
FORMAT_V2 = "barlo-safetensors-v2"
# v3: unreleased hand-reorder contract (actions v2 + env v2, policy v1).
FORMAT_V3 = "barlo-safetensors-v3"
# v4: entity-token observation + factored op action space (AnteZero v0.2.0
# architecture family). Separate from the old flat-policy formats.
FORMAT_V4 = "barlo-safetensors-v4"
OBS_SCHEMA_V1 = "barlo-obs-v1"
ACTION_SCHEMA_V1 = "barlo-actions-v1"
ACTION_SCHEMA_V2 = "barlo-actions-v2"  # v1 + REORDER_HAND (action 152, selection verb 32)
ENV_SCHEMA_V1 = "barlo-env-v1"
ENV_SCHEMA_V2 = "barlo-env-v2"
OBS_SCHEMA_ENTITY = "barlo-obs-entity-v1"
ACTION_SCHEMA_FACTORED = "barlo-actions-factored-v1"
ENV_SCHEMA_ENTITY = "barlo-env-entity-v1"
HAND_REORDER_PATCH_SHA256 = "ae304a3262f6ef0773b9c6cffe7dfed21d86737dc973a5597de946453301d743"
SIM_COMMIT = "4475dadcdebca50653143f1a6d8185f82c69ddc3"
ARCH_POLICY_V1 = {"id": "policy", "version": 1}
ARCH_POLICY_V2 = {"id": "policy", "version": 2}
ARCH_ENTITY_V1 = {"id": "entity-policy", "version": 1}
RUNTIME_CANDLE_POLICY_V1 = "candle-policy-v1"
RUNTIME_CANDLE_POLICY_V2 = "candle-policy-v2"
RUNTIME_CANDLE_ENTITY = "candle-entity-v1"
STATE_STATELESS = {"kind": "stateless"}

BASELINE_CONTRACT: dict[str, Any] = {
    "obs_schema": OBS_SCHEMA_V1,
    "action_schema": ACTION_SCHEMA_V1,
    "env_schema": ENV_SCHEMA_V1,
    "sim_commit": SIM_COMMIT,
    "arch": copy.deepcopy(ARCH_POLICY_V1),
    "runtime": RUNTIME_CANDLE_POLICY_V1,
    "state": copy.deepcopy(STATE_STATELESS),
    "required_features": [],
    "optional_features": [],
}

# Policy v2 is the config-driven same-family policy contract: dimensions and
# the value head (scalar or HL-Gauss bins over value_range) are declared in the
# manifest and validated by the client. It must use format v2 so shipped v1
# clients reject it before download.
POLICY_V2_CONTRACT: dict[str, Any] = {
    **copy.deepcopy(BASELINE_CONTRACT),
    "arch": copy.deepcopy(ARCH_POLICY_V2),
    "runtime": RUNTIME_CANDLE_POLICY_V2,
}

HAND_REORDER_CONTRACT: dict[str, Any] = {
    **copy.deepcopy(BASELINE_CONTRACT),
    "action_schema": ACTION_SCHEMA_V2,
    "env_schema": ENV_SCHEMA_V2,
}

ENTITY_CONTRACT: dict[str, Any] = {
    **copy.deepcopy(BASELINE_CONTRACT),
    "obs_schema": OBS_SCHEMA_ENTITY,
    "action_schema": ACTION_SCHEMA_FACTORED,
    "env_schema": ENV_SCHEMA_ENTITY,
    "arch": copy.deepcopy(ARCH_ENTITY_V1),
    "runtime": RUNTIME_CANDLE_ENTITY,
}

# Unreleased. The schema digest covers model_schema(native_receipt_fields(...))
# from successor_actor, including ordered action/selector names and Fool IDs.
FORMAT_V5 = "barlo-safetensors-v5"
ENV_SCHEMA_SUCCESSOR = "barlo-env-successor-v1"
SUCCESSOR_SCHEMA_SHA256 = "7ed14a0f6b722ac5c23f9feed27e866c23bf2da1c4316f8165bcea56889b4709"
SUCCESSOR_CONTRACT = {
    "obs_schema": "barlo-obs-successor-v1",
    "action_schema": "barlo-actions-successor-v1",
    "env_schema": ENV_SCHEMA_SUCCESSOR,
    "sim_commit": "14558ea4d05e44e9d2446eaf372495b184651cd1",
    "arch": {"id": "successor", "version": 1},
    "runtime": "candle-successor-v1",
    "state": {"kind": "public-run-v1"},
    "required_features": [
        "computed-v1", "public-context-673-v1", "order-proposals-v1",
        "ordered-prefix-v1", "pointer-facts-v1",
    ],
    "optional_features": [],
}

# The contract of each defined format. The format is the gate released clients
# check, so a format never covers a second contract.
FORMAT_CONTRACTS = {
    FORMAT_V1: BASELINE_CONTRACT,
    FORMAT_V2: POLICY_V2_CONTRACT,
    FORMAT_V3: HAND_REORDER_CONTRACT,
    FORMAT_V4: ENTITY_CONTRACT,
    FORMAT_V5: SUCCESSOR_CONTRACT,
}

# Selection verbs of each action schema: the rows of the sel_verb embedding.
SELECTION_VERBS = {ACTION_SCHEMA_V1: 32, ACTION_SCHEMA_V2: 33}

# Architecture configs supported by the currently shipped client for policy v1
# (client policy.rs is not yet config-driven for other dimensions).
POLICY_V1_CONFIG = {
    "d_model": 384,
    "layers": 8,
    "heads": 12,
    "deck_emb": True,
    "value_bins": 0,
}

# Released barlo-client versions -> contracts they understand. Update this
# table with every client release (CONTRACTS.md §Model/client compatibility
# protocol). Publishing refuses a model requiring an unreleased client.
RELEASED_CLIENTS: dict[str, dict[str, Any]] = {
    "0.1.0": {
        "formats": [FORMAT_V1],
        "obs_schemas": [OBS_SCHEMA_V1],
        "action_schemas": [ACTION_SCHEMA_V1],
        "env_schemas": [ENV_SCHEMA_V1],
        "sim_commits": [SIM_COMMIT],
        "arch": [copy.deepcopy(ARCH_POLICY_V1)],
        "runtimes": [RUNTIME_CANDLE_POLICY_V1],
        "state_kinds": ["stateless"],
        "features": [],
    },
    "1.1.0": {
        "formats": [FORMAT_V1],
        "obs_schemas": [OBS_SCHEMA_V1],
        "action_schemas": [ACTION_SCHEMA_V1],
        "env_schemas": [ENV_SCHEMA_V1],
        "sim_commits": [SIM_COMMIT],
        "arch": [copy.deepcopy(ARCH_POLICY_V1)],
        "runtimes": [RUNTIME_CANDLE_POLICY_V1],
        "state_kinds": ["stateless"],
        "features": [],
    },
    "1.2.0": {
        "formats": [FORMAT_V1, FORMAT_V2],
        "obs_schemas": [OBS_SCHEMA_V1],
        "action_schemas": [ACTION_SCHEMA_V1],
        "env_schemas": [ENV_SCHEMA_V1],
        "sim_commits": [SIM_COMMIT],
        "arch": [copy.deepcopy(ARCH_POLICY_V1), copy.deepcopy(ARCH_POLICY_V2)],
        "runtimes": [RUNTIME_CANDLE_POLICY_V1, RUNTIME_CANDLE_POLICY_V2],
        "state_kinds": ["stateless"],
        "features": [],
    },
    "1.3.0": {
        "formats": [FORMAT_V1, FORMAT_V2, FORMAT_V3],
        "obs_schemas": [OBS_SCHEMA_V1],
        "action_schemas": [ACTION_SCHEMA_V1, ACTION_SCHEMA_V2],
        "env_schemas": [ENV_SCHEMA_V1, ENV_SCHEMA_V2],
        "sim_commits": [SIM_COMMIT],
        "arch": [copy.deepcopy(ARCH_POLICY_V1), copy.deepcopy(ARCH_POLICY_V2)],
        "runtimes": [RUNTIME_CANDLE_POLICY_V1, RUNTIME_CANDLE_POLICY_V2],
        "state_kinds": ["stateless"],
        "features": [],
    },
    "1.4.0": {
        "formats": [FORMAT_V1, FORMAT_V2, FORMAT_V3, FORMAT_V4],
        "obs_schemas": [OBS_SCHEMA_V1, OBS_SCHEMA_ENTITY],
        "action_schemas": [ACTION_SCHEMA_V1, ACTION_SCHEMA_V2, ACTION_SCHEMA_FACTORED],
        "env_schemas": [ENV_SCHEMA_V1, ENV_SCHEMA_V2, ENV_SCHEMA_ENTITY],
        "sim_commits": [SIM_COMMIT],
        "arch": [
            copy.deepcopy(ARCH_POLICY_V1),
            copy.deepcopy(ARCH_POLICY_V2),
            copy.deepcopy(ARCH_ENTITY_V1),
        ],
        "runtimes": [RUNTIME_CANDLE_POLICY_V1, RUNTIME_CANDLE_POLICY_V2, RUNTIME_CANDLE_ENTITY],
        "state_kinds": ["stateless"],
        "features": [],
    },
}
LATEST_RELEASED_CLIENT = "1.4.0"


class ContractError(ValueError):
    """Raised when a model manifest/registry contract is missing or unsupported."""


def _nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field} must be a non-empty string")
    return value


def _sha256_hex(value: Any, field: str) -> str:
    text = _nonempty_str(value, field).lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ContractError(f"{field} must be a 64-character hex sha256")
    return text


def _positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ContractError(f"{field} must be a positive integer")
    return value


def _features(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ContractError(f"{field} must be a list of non-empty strings")
    if len(set(value)) != len(value):
        raise ContractError(f"{field} contains duplicate feature names")
    return list(value)


def normalize_contract(raw: Any, *, format: str) -> dict[str, Any]:
    """Validate and normalize a manifest/registry ``contract`` block.

    Legacy v1 manifests/entries without a block normalize to the v1 baseline.
    Any other format must carry an explicit, complete contract block.
    """
    format = _nonempty_str(format, "format")
    if raw is None:
        if format == FORMAT_V1:
            return copy.deepcopy(BASELINE_CONTRACT)
        raise ContractError(f"model format {format!r} requires an explicit contract block")
    if not isinstance(raw, dict):
        raise ContractError("contract must be an object")
    expected_keys = set(BASELINE_CONTRACT)
    missing = sorted(expected_keys - set(raw))
    extra = sorted(set(raw) - expected_keys)
    if missing:
        raise ContractError(f"contract is missing fields: {', '.join(missing)}")
    if extra:
        raise ContractError(f"contract has unknown fields: {', '.join(extra)}")

    arch = raw["arch"]
    if not isinstance(arch, dict) or set(arch) != {"id", "version"}:
        raise ContractError("contract.arch must be an object with exactly 'id' and 'version'")
    arch_id = _nonempty_str(arch["id"], "contract.arch.id")
    arch_version = _positive_int(arch["version"], "contract.arch.version")

    state = raw["state"]
    if not isinstance(state, dict) or not isinstance(state.get("kind"), str) or not state["kind"].strip():
        raise ContractError("contract.state must be an object with a non-empty 'kind'")
    state_kind = state["kind"].strip()
    if format == FORMAT_V5:
        if raw != SUCCESSOR_CONTRACT:
            raise ContractError("successor format requires its defined baseline contract")
        return copy.deepcopy(SUCCESSOR_CONTRACT)
    if state_kind != "stateless":
        raise ContractError(
            f"stateful contract.state kind {state_kind!r} is not supported by this tooling yet"
        )

    sim_commit = _nonempty_str(raw["sim_commit"], "contract.sim_commit").lower()
    if len(sim_commit) != 40 or any(c not in "0123456789abcdef" for c in sim_commit):
        raise ContractError("contract.sim_commit must be a 40-character hex commit")

    required = _features(raw["required_features"], "contract.required_features")
    optional = _features(raw["optional_features"], "contract.optional_features")
    overlap = sorted(set(required) & set(optional))
    if overlap:
        raise ContractError(f"features cannot be both required and optional: {', '.join(overlap)}")

    normalized = {
        "obs_schema": _nonempty_str(raw["obs_schema"], "contract.obs_schema"),
        "action_schema": _nonempty_str(raw["action_schema"], "contract.action_schema"),
        "env_schema": _nonempty_str(raw["env_schema"], "contract.env_schema"),
        "sim_commit": sim_commit,
        "arch": {"id": arch_id, "version": arch_version},
        "runtime": _nonempty_str(raw["runtime"], "contract.runtime"),
        "state": {"kind": state_kind},
        "required_features": required,
        "optional_features": optional,
    }
    defined = FORMAT_CONTRACTS.get(format)
    if defined is not None and normalized != defined:
        raise ContractError(
            f"format {format!r} only supports its defined baseline contract; "
            "bump format (and min_client_version) for a changed contract"
        )
    if normalized["arch"] == ARCH_POLICY_V1 and normalized["runtime"] != RUNTIME_CANDLE_POLICY_V1:
        raise ContractError("policy v1 requires runtime 'candle-policy-v1'")
    if normalized["arch"] == ARCH_POLICY_V2 and normalized["runtime"] != RUNTIME_CANDLE_POLICY_V2:
        raise ContractError("policy v2 requires runtime 'candle-policy-v2'")
    if normalized["arch"] == ARCH_ENTITY_V1 and normalized["runtime"] != RUNTIME_CANDLE_ENTITY:
        raise ContractError("entity-policy v1 requires runtime 'candle-entity-v1'")
    return normalized


def _validate_value_range(value: Any, *, required: bool) -> None:
    if value is None:
        if required:
            raise ContractError("config.value_range is required when value_bins > 0")
        return
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        raise ContractError("config.value_range must be two numbers")
    lo, hi = float(value[0]), float(value[1])
    if not (lo < hi) or lo != lo or hi != hi:
        raise ContractError("config.value_range must be finite and ordered low < high")


def validate_policy_config(config: Any, *, arch_version: int = 1) -> None:
    """Validate the model config against what the released client can execute."""
    if not isinstance(config, dict):
        raise ContractError("model config must be an object")
    if config.get("arch", "policy") != "policy":
        raise ContractError(f"unsupported model config arch: {config.get('arch')!r}")
    if arch_version == 1:
        for key, expected in POLICY_V1_CONFIG.items():
            actual = config.get(key)
            if actual != expected:
                raise ContractError(
                    f"policy v1 requires config.{key}={expected!r} (got {actual!r}); "
                    "smaller/newer configs need config-driven client support and a new contract"
                )
        return
    if arch_version != 2:
        raise ContractError(f"unsupported policy config arch version: {arch_version}")
    for key in ("d_model", "layers", "heads"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ContractError(f"config.{key} must be a positive integer")
    d_model = config["d_model"]
    heads = config["heads"]
    if d_model % heads != 0:
        raise ContractError(
            f"config.d_model={d_model} must be divisible by config.heads={heads}"
        )
    if config.get("deck_emb") is not True:
        raise ContractError("policy v2 requires config.deck_emb=true")
    value_bins = config.get("value_bins", 0)
    if not isinstance(value_bins, int) or isinstance(value_bins, bool) or value_bins < 0:
        raise ContractError("config.value_bins must be a non-negative integer")
    _validate_value_range(config.get("value_range"), required=value_bins > 0)


ENTITY_TOK_VOCAB = [13, 335, 5, 15, 9, 5, 5, 256, 32]
ENTITY_GLOB_VOCAB = [6, 9, 16, 31, 31, 25, 25, 13, 335, 335]
ENTITY_TOK_FLOAT = 30
ENTITY_GLOB_FLOAT = 216
ENTITY_OP_FLOAT = 7
ENTITY_MAX_HAND = 32
ENTITY_MAX_DEST = 32
ENTITY_FX_COLS = 105


def validate_entity_config(config: Any) -> None:
    """Validate the config for the entity-policy architecture family."""
    if not isinstance(config, dict):
        raise ContractError("model config must be an object")
    if config.get("arch") != "entity-policy":
        raise ContractError(f"entity-policy model config requires arch='entity-policy' (got {config.get('arch')!r})")
    for key in ("d_model", "layers", "heads"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ContractError(f"config.{key} must be a positive integer")
    ff_mult = config.get("ff_mult", 4)
    if not isinstance(ff_mult, int) or isinstance(ff_mult, bool) or ff_mult <= 0:
        raise ContractError("config.ff_mult must be a positive integer")
    if config["d_model"] % config["heads"] != 0:
        raise ContractError(
            f"config.d_model={config['d_model']} must be divisible by config.heads={config['heads']}"
        )
    dropout = config.get("dropout", 0.0)
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or dropout < 0:
        raise ContractError("config.dropout must be a non-negative number")
    for key in ("allow_skip", "deck_tokens", "build_previews", "order_gain", "null_sorts"):
        if key in config and not isinstance(config[key], bool):
            raise ContractError(f"config.{key} must be a boolean")
    pc = config.get("play_candidates", 8)
    if not isinstance(pc, int) or isinstance(pc, bool) or not 0 <= pc <= 48:
        raise ContractError("config.play_candidates must be an integer in 0..=48")
    mr = config.get("max_rearranges", 2)
    if not isinstance(mr, int) or isinstance(mr, bool) or not 0 <= mr <= 255:
        raise ContractError("config.max_rearranges must be an integer in 0..=255")


def validate_successor_receipt(receipt: Any) -> None:
    if not isinstance(receipt, dict):
        raise ContractError("successor checkpoint requires a schema receipt")
    provenance = {"native", "actor_code_sha", "action_table_sha"}
    schema = {k: v for k, v in receipt.items() if k not in provenance}
    data = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != SUCCESSOR_SCHEMA_SHA256:
        raise ContractError("unsupported successor schema, actions or context layout")


def expected_successor_tensors(config: dict[str, Any]) -> dict[str, list[int]]:
    validate_policy_config(config, arch_version=2)
    if (set(config) != {*POLICY_V1_CONFIG, "arch", "value_range"}
            or config["value_bins"] != 64 or config["value_range"] != [-2.0, 42.0]
            or config["layers"] > 8 or config["d_model"] > 384):
        raise ContractError("unsupported successor policy config")
    d = config["d_model"]
    out = {"readout": [d], "sel_stop": [d], "glob_ctx.weight": [2*d, 79]}
    for name, rows in {
        "deck_emb": 20, "stake_emb": 10, "center": 301, "rank": 16, "suit": 6,
        "edition": 6, "seal": 6, "group": 11, "slot": 24, "blind": 32, "boss": 32,
        "tag": 26, "sel_verb": 33, "count_emb": 17, "hand_emb": 13, "computed.fool": 64,
    }.items():
        out[name + ".weight"] = [rows, d]

    def linear(name, rows, cols):
        out[name + ".weight"] = [rows, cols]
        out[name + ".bias"] = [rows]

    for name, rows, cols in [
        ("num", d, 33), ("glob.0", 2*d, 162), ("glob.2", d, 2*d),
        ("deck.0", 2*d, 411), ("deck.2", d, 2*d), ("verb_head", 11, d),
        ("glob_head", 22, d), ("v.0", d, d), ("v.2", 64, d),
        ("sel_q.0", d, 2*d), ("sel_q.2", d, d), ("sel_k", d, d),
        ("sel_cond", d, d), ("jmove_gate", 1, d),
        ("computed.glob.0", 128, 34), ("computed.glob.2", d, 128),
        ("computed.item.0", 128, 11), ("computed.item.2", d, 128),
        ("computed.pick.0", 64, 44), ("computed.pick.2", 1, 64),
    ]:
        linear(name, rows, cols)
    out["norm.weight"] = out["norm.bias"] = [d]
    for i in range(config["layers"]):
        p = f"enc.layers.{i}."
        out[p + "self_attn.in_proj_weight"] = [3*d, d]
        out[p + "self_attn.in_proj_bias"] = [3*d]
        linear(p + "self_attn.out_proj", d, d)
        linear(p + "linear1", 4*d, d)
        linear(p + "linear2", d, 4*d)
        for norm in ("norm1", "norm2"):
            out[p + norm + ".weight"] = out[p + norm + ".bias"] = [d]
    out["computed.history.weight"] = [d, 673]
    out["computed.successor_order.gate.weight"] = [1, 7]
    out["computed.successor_order.pick.weight"] = [1, 7]
    out["computed.ordered_prefix.position"] = [24, d]
    out["computed.ordered_prefix.ordinal.weight"] = [d, 24]
    return out


def validate_successor_tensors(config, tensors):
    expected = expected_successor_tensors(config)
    if set(expected) != set(tensors):
        raise ContractError(f"successor tensor list mismatch: {sorted(set(expected) ^ set(tensors))}")
    for name, shape in expected.items():
        if tensors[name]["shape"] != shape or tensors[name]["dtype"] != "float32":
            raise ContractError(f"successor tensor {name} must be float32 {shape}")


def expected_entity_tensors(config: dict[str, Any]) -> dict[str, list[int]]:
    d = int(config["d_model"])
    layers = int(config["layers"])
    ff = d * int(config.get("ff_mult", 4))
    n_kinds = 22
    n_centers = 335
    out: dict[str, list[int]] = {}
    for i, v in enumerate(ENTITY_TOK_VOCAB):
        out[f"tok_emb.{i}.weight"] = [v, d]
    out["tok_lin.weight"] = [d, ENTITY_TOK_FLOAT]
    out["tok_lin.bias"] = [d]
    for i, v in enumerate(ENTITY_GLOB_VOCAB):
        out[f"glob_emb.{i}.weight"] = [v, d]
    out["glob_lin.weight"] = [d, ENTITY_GLOB_FLOAT]
    out["glob_lin.bias"] = [d]
    out["in_norm.weight"] = [d]
    out["in_norm.bias"] = [d]
    for i in range(layers):
        p = f"encoder.layers.{i}"
        for s, shape in [
            ("self_attn.in_proj_weight", [3 * d, d]),
            ("self_attn.in_proj_bias", [3 * d]),
            ("self_attn.out_proj.weight", [d, d]),
            ("self_attn.out_proj.bias", [d]),
            ("linear1.weight", [ff, d]),
            ("linear1.bias", [ff]),
            ("linear2.weight", [d, ff]),
            ("linear2.bias", [d]),
            ("norm1.weight", [d]),
            ("norm1.bias", [d]),
            ("norm2.weight", [d]),
            ("norm2.bias", [d]),
        ]:
            out[f"{p}.{s}"] = shape
    out["out_norm.weight"] = [d]
    out["out_norm.bias"] = [d]
    out["op_kind.weight"] = [n_kinds, d]
    out["op_tgt.weight"] = [d, d]
    out["op_tgt.bias"] = [d]
    out["op_feat.weight"] = [d, 5 + ENTITY_OP_FLOAT]
    out["op_feat.bias"] = [d]
    out["op_cards.weight"] = [d, d]
    out["op_cards.bias"] = [d]
    out["op_score.0.weight"] = [d, 2 * d]
    out["op_score.0.bias"] = [d]
    out["op_score.2.weight"] = [1, d]
    out["op_score.2.bias"] = [1]
    out["ptr_q0.0.weight"] = [d, 3 * d]
    out["ptr_q0.0.bias"] = [d]
    out["ptr_q0.2.weight"] = [d, d]
    out["ptr_q0.2.bias"] = [d]
    out["ptr_k.weight"] = [d, d]
    out["ptr_k.bias"] = [d]
    out["ptr_upd.weight"] = [d, d]
    out["ptr_upd.bias"] = [d]
    out["ptr_norm.weight"] = [d]
    out["ptr_norm.bias"] = [d]
    out["ptr_stop.weight"] = [1, d]
    out["ptr_stop.bias"] = [1]
    out["dst_q.0.weight"] = [d, 3 * d]
    out["dst_q.0.bias"] = [d]
    out["dst_q.2.weight"] = [d, d]
    out["dst_q.2.bias"] = [d]
    out["dst_k.weight"] = [d, d]
    out["dst_k.bias"] = [d]
    out["dst_pos.weight"] = [ENTITY_MAX_DEST, d]
    out["value.0.weight"] = [d, d]
    out["value.0.bias"] = [d]
    out["value.2.weight"] = [1, d]
    out["value.2.bias"] = [1]
    out["fx"] = [n_centers, ENTITY_FX_COLS]
    out["fx_lin.weight"] = [d, ENTITY_FX_COLS]
    return out


def validate_entity_tensor_manifest(config: dict[str, Any], tensors: dict[str, dict[str, Any]]) -> None:
    expected = expected_entity_tensors(config)
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing tensors: {', '.join(missing[:5])}")
        if extra:
            parts.append(f"unexpected tensors: {', '.join(extra[:5])}")
        raise ContractError("entity-policy tensor list mismatch: " + "; ".join(parts))
    for name, shape in expected.items():
        meta = tensors[name]
        if meta["shape"] != shape:
            raise ContractError(f"tensor {name!r} shape mismatch: {meta['shape']} != {shape}")
        if meta["dtype"] != "float32":
            raise ContractError(f"tensor {name!r} must be float32 for entity-policy v1")


def format_for_selection_verbs(rows: int) -> str:
    """The format of a baseline-config policy whose sel_verb embedding has this many rows."""
    if rows == SELECTION_VERBS[ACTION_SCHEMA_V1]:
        return FORMAT_V1
    if rows == SELECTION_VERBS[ACTION_SCHEMA_V2]:
        return FORMAT_V3
    raise ContractError(f"no action schema has {rows} selection verbs")


def validate_export_action_schema(
    shapes: dict[str, list[int]], env_schema: str, min_client_version: str
) -> str:
    """Identify the baseline-config export format and reject shape/environment conflicts.

    Policy v2 exports are identified from their config instead (see
    scripts/export_inference.py); this helper covers baseline-config policy v1
    and the unreleased hand-reorder action schema.
    """
    verb_shape = shapes.get("sel_verb.weight", [])
    if len(verb_shape) != 2 or verb_shape[1] != POLICY_V1_CONFIG["d_model"]:
        raise ContractError("sel_verb.weight must be a two-dimensional policy v1 embedding")
    format = format_for_selection_verbs(verb_shape[0])
    if FORMAT_CONTRACTS[format]["env_schema"] != env_schema:
        raise ContractError(
            f"checkpoint action schema requires {FORMAT_CONTRACTS[format]['env_schema']}"
        )
    if format == FORMAT_V3:
        if shapes.get("glob_head.weight") != [22, POLICY_V1_CONFIG["d_model"]]:
            raise ContractError("hand reorder requires a 22-row glob_head.weight")
        if shapes.get("glob_head.bias") != [22]:
            raise ContractError("hand reorder requires a 22-row glob_head.bias")
        if _version_tuple(min_client_version) < (1, 3, 0):
            raise ContractError("unreleased hand reorder requires client version 1.3.0 or newer")
    return format


def _validate_tensor_manifest(tensors: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(tensors, dict) or not tensors:
        raise ContractError("tensors must be a non-empty object")
    out: dict[str, dict[str, Any]] = {}
    for name, meta in tensors.items():
        if not isinstance(name, str) or not name:
            raise ContractError("tensor names must be non-empty strings")
        if not isinstance(meta, dict) or set(meta) != {"shape", "dtype"}:
            raise ContractError(f"tensor {name!r} must have exactly 'shape' and 'dtype'")
        shape = meta["shape"]
        if not isinstance(shape, list) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in shape
        ):
            raise ContractError(f"tensor {name!r} shape must be a list of non-negative integers")
        dtype = _nonempty_str(meta["dtype"], f"tensor {name}.dtype")
        out[name] = {"shape": list(shape), "dtype": dtype}
    return out


def validate_manifest(manifest: Any) -> dict[str, Any]:
    """Validate a ``model.json`` manifest and return its normalized contract."""
    if not isinstance(manifest, dict):
        raise ContractError("model.json must be an object")
    format = _nonempty_str(manifest.get("format"), "format")
    contract = normalize_contract(manifest.get("contract"), format=format)
    if "min_client_version" in manifest:
        _nonempty_str(manifest["min_client_version"], "min_client_version")
    arch = contract["arch"]
    if arch["id"] == "policy":
        validate_policy_config(manifest.get("config"), arch_version=int(arch["version"]))
    elif format == FORMAT_V5:
        if manifest.get("arch") != "successor":
            raise ContractError("expected successor manifest architecture")
        extra = set(manifest) - {
            "format", "min_client_version", "contract", "arch", "config", "source",
            "safetensors", "tensors", "successor_contract", "model_id", "provenance",
        }
        if extra:
            raise ContractError(f"unknown successor manifest fields: {sorted(extra)}")
        minimum = _nonempty_str(manifest.get("min_client_version"), "min_client_version")
        if minimum != "1.4.1+successor.1" and _version_tuple(minimum) <= (1, 4, 1):
            raise ContractError("successor requires a client newer than 1.4.1")
        validate_successor_receipt(manifest.get("successor_contract"))
    elif arch["id"] == "entity-policy":
        validate_entity_config(manifest.get("config"))
    else:
        raise ContractError(f"unsupported model contract arch: {arch!r}")

    st = manifest.get("safetensors")
    if not isinstance(st, dict):
        raise ContractError("model.json is missing the safetensors metadata object")
    _sha256_hex(st.get("sha256"), "safetensors.sha256")
    _positive_int(st.get("bytes"), "safetensors.bytes")
    if st.get("file") != "model.safetensors":
        raise ContractError("safetensors.file must be 'model.safetensors'")

    source = manifest.get("source")
    if source is not None:
        if not isinstance(source, dict):
            raise ContractError("source must be an object when present")
        _sha256_hex(source.get("sha256"), "source.sha256")
        _positive_int(source.get("bytes"), "source.bytes")

    tensors = _validate_tensor_manifest(manifest.get("tensors"))
    if contract["arch"] in (ARCH_POLICY_V1, ARCH_POLICY_V2):
        for name, meta in tensors.items():
            if meta["dtype"] != "float32":
                raise ContractError(
                    f"tensor {name!r} must be float32 for policy v{contract['arch']['version']}"
                )
    if format == FORMAT_V5:
        validate_successor_tensors(manifest.get("config"), tensors)
    if contract["arch"] == ARCH_ENTITY_V1:
        validate_entity_tensor_manifest(manifest["config"], tensors)
    verbs = SELECTION_VERBS.get(contract["action_schema"])
    shape = tensors.get("sel_verb.weight", {}).get("shape")
    if verbs is not None and shape is not None and shape[:1] != [verbs]:
        raise ContractError(
            f"tensor 'sel_verb.weight' has shape {shape} but {contract['action_schema']} "
            f"has {verbs} selection verbs"
        )
    if format == FORMAT_V3:
        if not isinstance(source, dict) or source.get("env_schema") != ENV_SCHEMA_V2:
            raise ContractError("hand reorder export must declare source.env_schema")
        if source.get("env_patch_sha256") != HAND_REORDER_PATCH_SHA256:
            raise ContractError("hand reorder export source.env_patch_sha256 is not the pinned patch")
        validate_export_action_schema(
            {name: meta["shape"] for name, meta in tensors.items()},
            contract["env_schema"],
            _nonempty_str(manifest.get("min_client_version"), "min_client_version"),
        )
    return contract


def validate_registry_entry(entry: Any, *, model_id: str = "") -> dict[str, Any]:
    """Validate the compatibility fields of a registry entry; return its contract."""
    prefix = f"model {model_id}: " if model_id else ""
    if not isinstance(entry, dict):
        raise ContractError(f"{prefix}registry entry must be an object")
    try:
        raw_format = entry.get("format")
        raw_contract = entry.get("contract")
        raw_min = entry.get("min_client_version")
        if raw_format is None and raw_contract is None:
            # Legacy v1 entry from before the v1.1 client fields: still valid
            # for the Python loader (not downloadable by barlo-client).
            format = FORMAT_V1
        else:
            format = _nonempty_str(raw_format, "format")
        if raw_min is not None:
            _nonempty_str(raw_min, "min_client_version")
        elif raw_contract is not None or format != FORMAT_V1:
            raise ContractError("min_client_version is required")
        contract = normalize_contract(raw_contract, format=format)
        for key in ("safetensors_sha256", "model_json_sha256"):
            if key in entry:
                _sha256_hex(entry[key], key)
        for key in ("safetensors_bytes", "model_json_bytes"):
            if key in entry:
                _positive_int(entry[key], key)
    except ContractError as exc:
        raise ContractError(f"{prefix}{exc}") from exc
    return contract


def ensure_supported_contract(contract: dict[str, Any], *, consumer: str = "barlo CLI") -> None:
    """Fail closed when the local Python tooling cannot execute a contract."""
    if contract not in (BASELINE_CONTRACT, POLICY_V2_CONTRACT):
        raise ContractError(
            f"{consumer} supports only policy v1/v2 with obs {OBS_SCHEMA_V1}, "
            f"actions {ACTION_SCHEMA_V1} and env {ENV_SCHEMA_V1}; "
            f"model requires obs={contract.get('obs_schema')} "
            f"action={contract.get('action_schema')} env={contract.get('env_schema')} "
            f"arch={contract.get('arch')} — update barlo"
        )


def _version_tuple(version: str) -> tuple[int, int, int]:
    core = version.strip().lstrip("v").split("-", 1)[0].split("+", 1)[0]
    parts = core.split(".")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise ContractError(f"invalid client version {version!r}")
    nums = [int(p) for p in parts] + [0] * (3 - len(parts))
    return nums[0], nums[1], nums[2]


def validate_for_release(
    contract: dict[str, Any],
    *,
    format: str,
    min_client_version: str,
    released_clients: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Refuse to publish a model whose contract no released client supports."""
    clients = RELEASED_CLIENTS if released_clients is None else released_clients
    format = _nonempty_str(format, "format")
    min_client_version = _nonempty_str(min_client_version, "min_client_version")
    _version_tuple(min_client_version)
    if min_client_version not in clients:
        raise ContractError(
            f"min_client_version {min_client_version!r} is not a released client in the "
            f"compatibility table ({', '.join(sorted(clients))}); publish the supporting client first"
        )
    support = clients[min_client_version]
    checks = [
        ("format", format, support.get("formats", [])),
        ("obs_schema", contract["obs_schema"], support.get("obs_schemas", [])),
        ("action_schema", contract["action_schema"], support.get("action_schemas", [])),
        ("env_schema", contract["env_schema"], support.get("env_schemas", [])),
        ("sim_commit", contract["sim_commit"], support.get("sim_commits", [])),
        ("arch", contract["arch"], support.get("arch", [])),
        ("runtime", contract["runtime"], support.get("runtimes", [])),
        ("state", contract["state"]["kind"], support.get("state_kinds", [])),
    ]
    for field, value, supported in checks:
        if value not in supported:
            raise ContractError(
                f"released client {min_client_version} does not support {field}={value!r}"
            )
    supported_features = set(support.get("features", []))
    unsupported = sorted(
        (set(contract["required_features"]) | set(contract["optional_features"])) - supported_features
    )
    if unsupported:
        raise ContractError(
            f"released client {min_client_version} does not support features: {', '.join(unsupported)}"
        )

    if contract != BASELINE_CONTRACT and format == FORMAT_V1:
        old_versions = [v for v, sup in clients.items() if FORMAT_V1 in sup.get("formats", [])]
        if old_versions:
            newest_old = max(_version_tuple(v) for v in old_versions)
            if _version_tuple(min_client_version) <= newest_old:
                raise ContractError(
                    "a changed model contract must fail an already-shipped gate: bump format "
                    f"from {FORMAT_V1!r} and/or raise min_client_version above "
                    f"every released client that supports it"
                )


_DTYPE_MAP = {
    "F32": "float32",
    "F64": "float64",
    "F16": "float16",
    "BF16": "bfloat16",
}


def read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Read tensor names/shapes/dtypes from a safetensors header (stdlib only)."""
    path = Path(path)
    try:
        with path.open("rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ContractError(f"{path}: not a safetensors file (short header)")
            header_len = struct.unpack("<Q", prefix)[0]
            if header_len <= 0 or header_len > 100_000_000:
                raise ContractError(f"{path}: invalid safetensors header length {header_len}")
            raw = f.read(header_len)
            if len(raw) != header_len:
                raise ContractError(f"{path}: truncated safetensors header")
    except OSError as exc:
        raise ContractError(f"{path}: cannot read safetensors file: {exc}") from exc
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"{path}: invalid safetensors header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ContractError(f"{path}: safetensors header must be an object")
    out: dict[str, dict[str, Any]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ContractError(f"{path}: invalid tensor metadata for {name!r}")
        shape = meta.get("shape")
        dtype = meta.get("dtype")
        if not isinstance(shape, list) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in shape
        ):
            raise ContractError(f"{path}: invalid shape for tensor {name!r}")
        if not isinstance(dtype, str) or dtype not in _DTYPE_MAP:
            raise ContractError(f"{path}: unsupported dtype {dtype!r} for tensor {name!r}")
        out[name] = {"shape": shape, "dtype": _DTYPE_MAP[dtype]}
    return out


def validate_safetensors_manifest(path: Path, tensors: Any) -> None:
    """Assert the safetensors file matches the manifest's full tensor list."""
    manifest = _validate_tensor_manifest(tensors)
    actual = read_safetensors_header(path)
    missing = sorted(set(manifest) - set(actual))
    extra = sorted(set(actual) - set(manifest))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing tensors: {', '.join(missing[:5])}")
        if extra:
            parts.append(f"unexpected tensors: {', '.join(extra[:5])}")
        raise ContractError("safetensors tensor list mismatch: " + "; ".join(parts))
    for name, expected in manifest.items():
        got = actual[name]
        if got["shape"] != expected["shape"]:
            raise ContractError(
                f"tensor {name!r} shape mismatch: manifest {expected['shape']} != file {got['shape']}"
            )
        if got["dtype"] != expected["dtype"]:
            raise ContractError(
                f"tensor {name!r} dtype mismatch: manifest {expected['dtype']!r} != file {got['dtype']!r}"
            )
