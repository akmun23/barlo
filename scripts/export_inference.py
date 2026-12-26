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
    ENV_SCHEMA_V1,
    ENV_SCHEMA_V2,
    FORMAT_CONTRACTS,
    FORMAT_V2,
    HAND_REORDER_PATCH_SHA256,
    ContractError,
    validate_export_action_schema,
    validate_manifest,
    validate_policy_config,
    validate_safetensors_manifest,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(
    model_pt: Path,
    out_dir: Path,
    model_id: str | None = None,
    source_name: str | None = None,
    min_client_version: str = "0.1.0",
    env_schema: str = ENV_SCHEMA_V1,
) -> None:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(model_pt, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "config" not in checkpoint:
        raise SystemExit(f"{model_pt}: not a Barlo model checkpoint (expected 'model' and 'config')")
    state = checkpoint["model"]
    config = dict(checkpoint["config"])
    config["value_range"] = list(config.get("value_range", (-2.0, 78.0)))
    try:
        validate_policy_config(config)
        shapes = {name: list(t.shape) for name, t in state.items() if isinstance(t, torch.Tensor)}
        model_format = validate_export_action_schema(shapes, env_schema, min_client_version)
    except ContractError as exc:
        raise SystemExit(f"{model_pt}: {exc}") from exc

    tensors = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise SystemExit(f"non-tensor state entry: {name}")
        t = tensor.detach().cpu().to(torch.float32).contiguous()
        tensors[name] = t

    out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = out_dir / "model.safetensors"
    save_file(tensors, str(safetensors_path))

    manifest = {
        "format": model_format,
        "min_client_version": min_client_version,
        "contract": copy.deepcopy(FORMAT_CONTRACTS[model_format]),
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
    if model_format == FORMAT_V2:
        manifest["source"]["env_schema"] = env_schema
        manifest["source"]["env_patch_sha256"] = HAND_REORDER_PATCH_SHA256
    if model_id:
        manifest["model_id"] = model_id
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
        default="0.1.0",
        help="minimum released barlo-client version supporting this contract (CONTRACTS.md)",
    )
    ap.add_argument(
        "--env-schema", choices=(ENV_SCHEMA_V1, ENV_SCHEMA_V2), default=ENV_SCHEMA_V1,
        help="training environment contract; explicitly attest v2 for unreleased local exports",
    )
    args = ap.parse_args()
    out = args.out if args.out else args.model_pt.parent
    export(args.model_pt, out, args.model_id, args.source_name, args.min_client_version, args.env_schema)


if __name__ == "__main__":
    main()
