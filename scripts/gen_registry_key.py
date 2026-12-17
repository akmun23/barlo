#!/usr/bin/env python3
"""Generate the model-registry signing key pair (Ed25519 / Minisign format).

Writes a public key document (e.g. ``models/registry.json.pub``) and a private
key file. The private key file is for your password manager / GitHub Actions
secret ``BARLO_REGISTRY_SIGNING_KEY`` ONLY — never commit it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from barlo.models.signing import generate_private_key, public_key_document


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public-key-out", type=Path, default=Path("models/registry.json.pub"))
    ap.add_argument(
        "--private-key-out",
        type=Path,
        default=Path.home() / ".config" / "barlo" / "registry-signing-key",
    )
    ap.add_argument("--force", action="store_true", help="overwrite existing key files")
    args = ap.parse_args()

    if not args.force and (args.public_key_out.exists() or args.private_key_out.exists()):
        raise SystemExit("refusing to overwrite an existing key file (use --force to rotate keys)")

    private_key = generate_private_key()
    public_doc = public_key_document(private_key)
    args.public_key_out.parent.mkdir(parents=True, exist_ok=True)
    args.private_key_out.parent.mkdir(parents=True, exist_ok=True)
    args.public_key_out.write_text(public_doc, encoding="utf-8", newline="\n")
    args.private_key_out.write_text(private_key + "\n", encoding="utf-8", newline="\n")
    try:
        args.private_key_out.chmod(0o600)
    except OSError:
        pass
    print(f"wrote public key:  {args.public_key_out}")
    print(f"wrote private key: {args.private_key_out} (keep secret; never commit)")
    print("Public key line:", public_doc.splitlines()[1])
    print("Add the private key file contents to GitHub secret BARLO_REGISTRY_SIGNING_KEY.")


if __name__ == "__main__":
    main()
