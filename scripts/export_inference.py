#!/usr/bin/env python3
"""Export a Barlo/AnteZero `model.pt` checkpoint to client-friendly files.

Writes `model.safetensors` (tensors keep their torch state-dict names) and
`model.json` (architecture config + tensor manifest) next to the input or in
`--out`. The safetensors file is what `barlo-client` downloads and runs with
candle; `model.pt` remains available for torch users.

Usage:
    python scripts/export_inference.py path/to/model.pt --out out_dir
    python scripts/export_inference.py path/to/model.pt --model-id barlo-green

Requires `torch`, `numpy` and `safetensors` (publish/development only; the
client never needs Python or torch at runtime).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from barlo.models.contracts import (
    ENTITY_GLOB_FLOAT,
    ENTITY_GLOB_VOCAB,
    ENTITY_MAX_HAND,
    ENTITY_OP_FLOAT,
    ENTITY_TOK_FLOAT,
    ENTITY_TOK_VOCAB,
    ENV_SCHEMA_SUCCESSOR,
    ENV_SCHEMA_V1,
    ENV_SCHEMA_V2,
    FORMAT_CONTRACTS,
    FORMAT_V1,
    FORMAT_V2,
    FORMAT_V3,
    FORMAT_V4,
    FORMAT_V5,
    HAND_REORDER_PATCH_SHA256,
    ContractError,
    validate_entity_config,
    validate_export_action_schema,
    validate_manifest,
    validate_policy_config,
    validate_safetensors_manifest,
    validate_successor_receipt,
    validate_successor_tensors,
)

FORMAT = FORMAT_V1


def _policy_arch_version(config: dict) -> int:
    """Choose the contract: unchanged baseline stays v1; other valid policy
    configs (dimensions, value head) use the config-driven policy v2 contract."""
    v1_fields = {k: config.get(k) for k in ("d_model", "layers", "heads", "deck_emb", "value_bins")}
    baseline = {
        "d_model": 384,
        "layers": 8,
        "heads": 12,
        "deck_emb": True,
        "value_bins": 0,
    }
    return 1 if v1_fields == baseline else 2


def _normalize_policy_config(config: dict, arch_version: int) -> dict:
    cfg = dict(config)
    bins = int(cfg.get("value_bins", 0) or 0)
    cfg["value_bins"] = bins
    if "value_range" not in cfg or cfg.get("value_range") is None:
        lo = cfg.get("value_min")
        hi = cfg.get("value_max")
        if lo is not None and hi is not None:
            cfg["value_range"] = [float(lo), float(hi)]
    if cfg.get("value_range") is not None:
        cfg["value_range"] = [float(cfg["value_range"][0]), float(cfg["value_range"][1])]
    validate_policy_config(cfg, arch_version=arch_version)
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_entity_checkpoint(
    checkpoint: dict,
    model_pt: Path,
    out_dir: Path,
    model_id: str | None,
    source_name: str | None,
    min_client_version: str | None,
    provenance: dict[str, str] | None,
    source_metadata: dict[str, str] | None,
) -> None:
    """Export an upstream AnteZero v0.2.0-style entity-token checkpoint."""
    import torch
    from safetensors.torch import save_file

    obs = checkpoint.get("obs_schema")
    if not isinstance(obs, dict):
        raise SystemExit(f"{model_pt}: entity checkpoint is missing obs_schema")
    expected = {
        "MAX_TOKENS": 200,
        "TOK_INT": 9,
        "TOK_FLOAT": ENTITY_TOK_FLOAT,
        "GLOB_INT": 10,
        "GLOB_FLOAT": ENTITY_GLOB_FLOAT,
        "MAX_OPS": 96,
        "OP_INT": 8,
        "OP_FLOAT": ENTITY_OP_FLOAT,
        "MAX_HAND": ENTITY_MAX_HAND,
        "N_ZONES": 13,
        "N_CENTERS": 335,
        "N_OPS_KINDS": 22,
    }
    for key, want in expected.items():
        if obs.get(key) != want:
            raise SystemExit(
                f"{model_pt}: unsupported entity observation schema {key}={obs.get(key)!r} (expected {want})"
            )
    if obs.get("TOK_VOCAB") != ENTITY_TOK_VOCAB or obs.get("GLOB_VOCAB") != ENTITY_GLOB_VOCAB:
        raise SystemExit(f"{model_pt}: unsupported entity token/global vocabularies")
    raw = checkpoint.get("config")
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), dict):
        raise SystemExit(f"{model_pt}: entity checkpoint is missing config.model")
    mc = raw["model"]
    ec = raw.get("env") if isinstance(raw.get("env"), dict) else {}
    config = {
        "arch": "entity-policy",
        "d_model": int(mc["d_model"]),
        "layers": int(mc["n_layers"]),
        "heads": int(mc["n_heads"]),
        "ff_mult": int(mc.get("ff_mult", 4)),
        "dropout": float(mc.get("dropout", 0.0)),
        "play_candidates": int(ec.get("play_candidates", 8)),
        "allow_skip": bool(ec.get("allow_skip", False)),
        "deck_tokens": bool(ec.get("deck_tokens", False)),
        "build_previews": bool(ec.get("build_previews", True)),
        "order_gain": bool(ec.get("order_gain", True)),
        "null_sorts": True,
        "max_rearranges": 2,
    }
    try:
        validate_entity_config(config)
    except ContractError as exc:
        raise SystemExit(f"{model_pt}: {exc}") from exc
    if min_client_version is None:
        min_client_version = "1.4.0"
    state = checkpoint["model"]
    tensors = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise SystemExit(f"{model_pt}: non-tensor state entry: {name}")
        tensors[name] = tensor.detach().cpu().to(torch.float32).contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = out_dir / "model.safetensors"
    save_file(tensors, str(safetensors_path))
    manifest = {
        "format": FORMAT_V4,
        "min_client_version": min_client_version,
        "contract": copy.deepcopy(FORMAT_CONTRACTS[FORMAT_V4]),
        "arch": "entity-policy",
        "config": config,
        "source": {
            "file": source_name or model_pt.name,
            "sha256": sha256_file(model_pt),
            "bytes": model_pt.stat().st_size,
            **{k: v for k, v in (source_metadata or {}).items() if v},
        },
        "safetensors": {
            "file": "model.safetensors",
            "sha256": sha256_file(safetensors_path),
            "bytes": safetensors_path.stat().st_size,
        },
        "tensors": {
            name: {"shape": list(t.shape), "dtype": "float32"}
            for name, t in tensors.items()
        },
    }
    if model_id:
        manifest["model_id"] = model_id
    if provenance:
        manifest["provenance"] = {k: v for k, v in provenance.items() if v}
    try:
        validate_manifest(manifest)
        validate_safetensors_manifest(safetensors_path, manifest["tensors"])
    except ContractError as exc:
        safetensors_path.unlink(missing_ok=True)
        raise SystemExit(f"{model_pt}: exported manifest failed validation: {exc}") from exc
    (out_dir / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {safetensors_path} ({manifest['safetensors']['bytes']} bytes, sha256 {manifest['safetensors']['sha256']})")
    print(f"wrote {out_dir / 'model.json'} ({len(tensors)} tensors)")


def export(
    model_pt: Path,
    out_dir: Path,
    model_id: str | None = None,
    source_name: str | None = None,
    min_client_version: str | None = None,
    env_schema: str = ENV_SCHEMA_V1,
    provenance: dict[str, str] | None = None,
    source_metadata: dict[str, str] | None = None,
) -> None:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(model_pt, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "config" not in checkpoint:
        raise SystemExit(f"{model_pt}: not a Barlo model checkpoint (expected 'model' and 'config')")
    successor = "successor_contract" in checkpoint
    if successor != (env_schema == ENV_SCHEMA_SUCCESSOR) or (successor and "obs_schema" in checkpoint):
        raise SystemExit("successor requires its receipt and --env-schema barlo-env-successor-v1 only")
    if isinstance(checkpoint.get("obs_schema"), dict) and checkpoint["obs_schema"].get("MAX_TOKENS"):
        _export_entity_checkpoint(
            checkpoint,
            model_pt,
            out_dir,
            model_id,
            source_name,
            min_client_version,
            provenance,
            source_metadata,
        )
        return
    state = checkpoint["model"]
    raw_config = dict(checkpoint["config"])
    arch_version = 2 if successor else _policy_arch_version(raw_config)
    config = raw_config if successor else _normalize_policy_config(raw_config, arch_version)
    shapes = {
        name: list(t.shape)
        for name, t in state.items()
        if isinstance(t, torch.Tensor)
    }
    if successor and not min_client_version:
        raise SystemExit("specify a future --min-client-version or 1.4.1+successor.1 for local qualification")
    if min_client_version is None:
        if arch_version == 2:
            min_client_version = "1.2.0"
        elif shapes.get("sel_verb.weight", [None])[0] == 33 or env_schema == ENV_SCHEMA_V2:
            min_client_version = "1.3.0"
        else:
            min_client_version = "0.1.0"
    try:
        validate_policy_config(config, arch_version=arch_version)
        if successor:
            model_format = FORMAT_V5
            validate_successor_receipt(checkpoint["successor_contract"])
            validate_successor_tensors(config, {
                k: {"shape": shape, "dtype": str(state[k].dtype).removeprefix("torch.")}
                for k, shape in shapes.items()
            })
        elif arch_version == 2:
            if env_schema != ENV_SCHEMA_V1:
                raise ContractError("policy v2 export requires env schema barlo-env-v1")
            model_format = FORMAT_V2
            sel_verb = shapes.get("sel_verb.weight", [])
            d_model = int(config["d_model"])
            if len(sel_verb) != 2 or sel_verb != [32, d_model]:
                raise ContractError(
                    f"policy v2 sel_verb.weight shape {sel_verb} must be [32, {d_model}]"
                )
            glob_head = shapes.get("glob_head.weight", [])
            if glob_head and glob_head != [21, d_model]:
                raise ContractError(
                    f"policy v2 glob_head.weight shape {glob_head} must be [21, {d_model}]"
                )
        else:
            model_format = validate_export_action_schema(shapes, env_schema, min_client_version)
    except ContractError as exc:
        raise SystemExit(f"{model_pt}: {exc}") from exc
    contract = copy.deepcopy(FORMAT_CONTRACTS[model_format])
    format = model_format

    tensors = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise SystemExit(f"non-tensor state entry: {name}")
        t = tensor.detach().cpu().to(torch.float32).contiguous()
        tensors[name] = t
    expected_v_out = max(1, int(config["value_bins"]))
    expected_v_w = [expected_v_out, int(config["d_model"])]
    if "v.2.weight" not in tensors or list(tensors["v.2.weight"].shape) != expected_v_w:
        got = list(tensors["v.2.weight"].shape) if "v.2.weight" in tensors else None
        raise SystemExit(
            f"{model_pt}: value head v.2.weight shape {got} does not match config {expected_v_w}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = out_dir / "model.safetensors"
    save_file(tensors, str(safetensors_path))

    manifest = {
        "format": format,
        "min_client_version": min_client_version,
        "contract": contract,
        "arch": config.get("arch", "policy"),
        "config": config,
        "source": {
            "file": source_name or model_pt.name,
            "sha256": sha256_file(model_pt),
            "bytes": model_pt.stat().st_size,
        },
        "safetensors": {
            "file": "model.safetensors",
            "sha256": sha256_file(safetensors_path),
            "bytes": safetensors_path.stat().st_size,
        },
        "tensors": {
            name: {"shape": list(t.shape), "dtype": "float32"}
            for name, t in tensors.items()
        },
    }
    if successor:
        manifest["arch"] = "successor"
        manifest["successor_contract"] = checkpoint["successor_contract"]
    if model_format == FORMAT_V3:
        manifest["source"]["env_schema"] = env_schema
        manifest["source"]["env_patch_sha256"] = HAND_REORDER_PATCH_SHA256
    if model_id:
        manifest["model_id"] = model_id
    if provenance:
        manifest["provenance"] = {k: v for k, v in provenance.items() if v}
    try:
        validate_manifest(manifest)
        validate_safetensors_manifest(safetensors_path, manifest["tensors"])
    except ContractError as exc:
        safetensors_path.unlink(missing_ok=True)
        raise SystemExit(f"{model_pt}: exported manifest failed validation: {exc}") from exc
    (out_dir / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {safetensors_path} ({manifest['safetensors']['bytes']} bytes, sha256 {manifest['safetensors']['sha256']})")
    print(f"wrote {out_dir / 'model.json'} ({len(tensors)} tensors)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_pt", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--source-name", default=None, help="override source .pt path/name recorded in model.json")
    ap.add_argument(
        "--min-client-version",
        default=None,
        help="minimum released barlo-client version supporting this contract (CONTRACTS.md)",
    )
    ap.add_argument(
        "--env-schema",
        choices=(ENV_SCHEMA_V1, ENV_SCHEMA_V2, ENV_SCHEMA_SUCCESSOR),
        default=ENV_SCHEMA_V1,
        help="training environment contract; explicitly attest v2 for hand-reorder exports",
    )
    ap.add_argument("--author", default="", help="original model author (stored in model.json provenance)")
    ap.add_argument("--author-url", default="", help="URL for the author's work/model page")
    ap.add_argument("--source-url", default="", help="original source URL for the checkpoint")
    ap.add_argument("--license", default="", help="license/provenance note for the original weights")
    ap.add_argument("--attribution", default="", help="free-text attribution/credit note")
    ap.add_argument("--release-url", default="", help="upstream release URL (stored in source metadata)")
    ap.add_argument("--release-tag", default="", help="upstream release tag")
    ap.add_argument("--release-asset", default="", help="upstream release asset filename")
    ap.add_argument("--upstream-commit", default="", help="upstream source commit")
    args = ap.parse_args()
    out = args.out if args.out else args.model_pt.parent
    provenance = {
        "author": args.author,
        "author_url": args.author_url,
        "source_url": args.source_url,
        "license": args.license,
        "attribution": args.attribution,
    }
    export(
        args.model_pt,
        out,
        args.model_id,
        args.source_name,
        args.min_client_version,
        env_schema=args.env_schema,
        provenance=provenance,
        source_metadata={
            "release_url": args.release_url,
            "release_tag": args.release_tag,
            "release_asset": args.release_asset,
            "upstream_commit": args.upstream_commit,
        },
    )


if __name__ == "__main__":
    main()
