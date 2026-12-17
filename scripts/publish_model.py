#!/usr/bin/env python3
"""Publish exported model artifacts to Hugging Face and update the signed registry.

Usage:
    uv run --no-sync python scripts/publish_model.py \
        --model-id barlo-green \
        --export-dir build/model \
        --pt-file checkpoint.pt

Requires ``HF_TOKEN`` and ``BARLO_REGISTRY_SIGNING_KEY`` in the environment.
Uploads ``model.safetensors`` and ``model.json`` in one Hugging Face commit,
verifies the uploaded tree against the locally computed hashes/bytes, updates
``models/registry.json``, and writes ``models/registry.json.minisig``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from barlo.models.publishing import (
    DEFAULT_MIN_CLIENT_VERSION,
    PublishError,
    publish_exported_model,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    ap.add_argument("--pt-file", type=Path, default=None)
    ap.add_argument("--min-client-version", default=DEFAULT_MIN_CLIENT_VERSION)
    ap.add_argument("--result-file", type=Path, default=None)
    args = ap.parse_args()

    try:
        result = publish_exported_model(
            args.registry,
            args.model_id,
            args.export_dir,
            pt_file=args.pt_file,
            min_client_version=args.min_client_version,
        )
    except PublishError as exc:
        raise SystemExit(f"publish failed: {exc}") from exc
    if args.result_file is not None:
        args.result_file.parent.mkdir(parents=True, exist_ok=True)
        args.result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"published {result['model_id']} @ {result['revision']}")
    print(f"  safetensors: {result['safetensors']['file']} sha256={result['safetensors']['sha256']} bytes={result['safetensors']['bytes']}")
    print(f"  model.json:  {result['model_json']['file']} sha256={result['model_json']['sha256']} bytes={result['model_json']['bytes']}")
    print("next: open a PR with models/registry.json and models/registry.json.minisig")


if __name__ == "__main__":
    main()
