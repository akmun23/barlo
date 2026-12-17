#!/usr/bin/env python3
"""Sign models/registry.json with the registry Ed25519 key.

Reads the private key from ``--key-file`` or the
``BARLO_REGISTRY_SIGNING_KEY`` environment variable and writes
``models/registry.json.minisig``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from barlo.models.signing import sign_registry_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("registry", type=Path, nargs="?", default=Path("models/registry.json"))
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--trusted-comment", default=None)
    args = ap.parse_args()

    if args.key_file is not None:
        private_key = args.key_file.read_text(encoding="utf-8").strip()
    else:
        private_key = os.environ.get("BARLO_REGISTRY_SIGNING_KEY", "").strip()
    if not private_key:
        raise SystemExit("set BARLO_REGISTRY_SIGNING_KEY or pass --key-file")
    out = sign_registry_file(args.registry, private_key, trusted_comment=args.trusted_comment)
    print(f"signed {args.registry} -> {out}")


if __name__ == "__main__":
    main()
