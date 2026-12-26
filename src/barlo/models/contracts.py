"""Versioned model/client compatibility contracts.

Canonical rules live in ``CONTRACTS.md`` §Model/client compatibility protocol.
This module is the single source of truth for the contract identifiers, the
released-client compatibility table, and manifest/registry validation used by
the exporter, publish pipeline, CLI and eval tooling.

``model.json`` is a declarative contract/routing manifest, never executable
code. A released client must never load or run a model whose contract it does
not fully understand.
"""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any

FORMAT_V1 = "barlo-safetensors-v1"
FORMAT_V2 = "barlo-safetensors-v2"
OBS_SCHEMA_V1 = "barlo-obs-v1"
ACTION_SCHEMA_V1 = "barlo-actions-v1"
ACTION_SCHEMA_V2 = "barlo-actions-v2"  # v1 + REORDER_HAND (action 152, selection verb 32)
ENV_SCHEMA_V1 = "barlo-env-v1"
# SIM_COMMIT with patches/antezero-env-v2.patch and the option hand_reorder on.
ENV_SCHEMA_V2 = "barlo-env-v2"
HAND_REORDER_PATCH_SHA256 = "ae304a3262f6ef0773b9c6cffe7dfed21d86737dc973a5597de946453301d743"
SIM_COMMIT = "4475dadcdebca50653143f1a6d8185f82c69ddc3"
ARCH_POLICY_V1 = {"id": "policy", "version": 1}
RUNTIME_CANDLE_POLICY_V1 = "candle-policy-v1"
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

HAND_REORDER_CONTRACT: dict[str, Any] = {
    **copy.deepcopy(BASELINE_CONTRACT),
    "action_schema": ACTION_SCHEMA_V2,
    "env_schema": ENV_SCHEMA_V2,
}

# The contract of each defined format. The format is the gate that released
# clients check, so a format never covers a second contract.
FORMAT_CONTRACTS = {FORMAT_V1: BASELINE_CONTRACT, FORMAT_V2: HAND_REORDER_CONTRACT}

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
}
LATEST_RELEASED_CLIENT = "0.1.0"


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
            f"format {format!r} only supports its baseline contract; "
            "bump format (and min_client_version) for a changed contract"
        )
    return normalized


def validate_policy_config(config: Any) -> None:
    """Validate the model config against what the released client can execute."""
    if not isinstance(config, dict):
        raise ContractError("model config must be an object")
    if config.get("arch", "policy") != "policy":
        raise ContractError(f"unsupported model config arch: {config.get('arch')!r}")
    for key, expected in POLICY_V1_CONFIG.items():
        actual = config.get(key)
        if actual != expected:
            raise ContractError(
                f"policy v1 requires config.{key}={expected!r} (got {actual!r}); "
                "smaller/newer configs need config-driven client support and a new contract"
            )


def format_for_selection_verbs(rows: int) -> str:
    """The format of a policy whose sel_verb embedding has this many rows."""
    for format, contract in FORMAT_CONTRACTS.items():
        if SELECTION_VERBS[contract["action_schema"]] == rows:
            return format
    raise ContractError(f"no action schema has {rows} selection verbs")


def validate_export_action_schema(shapes: dict[str, list[int]], env_schema: str, min_client_version: str) -> str:
    """Identify the export format and reject shape/environment conflicts.

    A 33-row embedding alone does not establish that the policy was trained
    with hand reordering. The producer must explicitly attest that environment.
    """
    verb_shape = shapes.get("sel_verb.weight", [])
    if len(verb_shape) != 2 or verb_shape[1] != POLICY_V1_CONFIG["d_model"]:
        raise ContractError("sel_verb.weight must be a two-dimensional policy v1 embedding")
    format = format_for_selection_verbs(verb_shape[0])
    if FORMAT_CONTRACTS[format]["env_schema"] != env_schema:
        raise ContractError(f"checkpoint action schema requires {FORMAT_CONTRACTS[format]['env_schema']}")
    if format == FORMAT_V2:
        if shapes.get("glob_head.weight") != [22, POLICY_V1_CONFIG["d_model"]]:
            raise ContractError("hand reorder requires a 22-row glob_head.weight")
        if shapes.get("glob_head.bias") != [22]:
            raise ContractError("hand reorder requires a 22-row glob_head.bias")
        if _version_tuple(min_client_version) <= (1, 1, 0):
            raise ContractError("unreleased hand reorder requires a client version newer than 1.1.0")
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
    validate_policy_config(manifest.get("config"))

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
    if contract["arch"] == ARCH_POLICY_V1:
        for name, meta in tensors.items():
            if meta["dtype"] != "float32":
                raise ContractError(f"tensor {name!r} must be float32 for policy v1")
    verbs = SELECTION_VERBS.get(contract["action_schema"])
    shape = tensors.get("sel_verb.weight", {}).get("shape")
    if verbs is not None and shape is not None and shape[:1] != [verbs]:
        raise ContractError(
            f"tensor 'sel_verb.weight' has shape {shape} but {contract['action_schema']} "
            f"has {verbs} selection verbs"
        )
    if format == FORMAT_V2:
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
    if contract != BASELINE_CONTRACT:
        raise ContractError(
            f"{consumer} supports only the v1 baseline contract "
            f"(obs {OBS_SCHEMA_V1}, action {ACTION_SCHEMA_V1}, env {ENV_SCHEMA_V1}, "
            f"arch {ARCH_POLICY_V1['id']}/{ARCH_POLICY_V1['version']}); "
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
