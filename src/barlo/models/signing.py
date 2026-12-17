"""Minisign-compatible Ed25519 signing for the Barlo model registry.

Signatures produced here can be verified by ``barlo-client`` (which uses the
``minisign-verify`` crate) and by the upstream ``minisign`` CLI with the public
key file.

The signing private key is a single-line secret in the form
``barlo-registry-ed25519-v1:<base64(8-byte key id || 32-byte seed)>``. It is
stored only in CI secrets (``BARLO_REGISTRY_SIGNING_KEY``) and never committed.
"""

from __future__ import annotations

import base64
import hashlib
import os
import time
from pathlib import Path

PUBLIC_KEY_ALG = b"Ed"
SIGNATURE_ALG_PREHASHED = b"ED"
SIGNATURE_ALG_LEGACY = b"Ed"
PRIVATE_KEY_PREFIX = "barlo-registry-ed25519-v1:"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.strip(), validate=True)


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional env
        raise RuntimeError(
            "registry signing requires the 'cryptography' package "
            "(install with `uv pip install cryptography`)"
        ) from exc
    return serialization, Ed25519PrivateKey, Ed25519PublicKey


def generate_private_key() -> str:
    """Generate a new registry signing private key string."""
    return PRIVATE_KEY_PREFIX + _b64(os.urandom(8) + os.urandom(32))


def _load_private_key(private_key: str):
    private_key = private_key.strip()
    if not private_key.startswith(PRIVATE_KEY_PREFIX):
        raise ValueError("not a Barlo registry signing key (bad prefix)")
    raw = _unb64(private_key[len(PRIVATE_KEY_PREFIX) :])
    if len(raw) != 40:
        raise ValueError("not a Barlo registry signing key (bad length)")
    key_id, seed = raw[:8], raw[8:]
    serialization, Ed25519PrivateKey, _ = _crypto()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return key_id, seed, pub, priv


def public_key_base64(private_key: str) -> str:
    """Return the Minisign public key line (base64 of alg || key id || pubkey)."""
    key_id, _seed, pub, _priv = _load_private_key(private_key)
    return _b64(PUBLIC_KEY_ALG + key_id + pub)


def public_key_document(private_key: str) -> str:
    """Return the contents of a ``registry.json.pub`` Minisign key file."""
    key_id, _seed, _pub, _priv = _load_private_key(private_key)
    return (
        f"untrusted comment: minisign public key {key_id.hex().upper()}\n"
        f"{public_key_base64(private_key)}\n"
    )


def public_key_base64_from_document(document: str) -> str:
    """Extract the base64 public key from a ``minisign.pub`` document."""
    lines = [line.strip() for line in document.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError("public key document is missing its key line")
    return lines[1]


def sign_bytes(message: bytes, private_key: str, trusted_comment: str | None = None) -> str:
    """Produce a Minisign (prehashed Ed25519) signature document for ``message``."""
    key_id, _seed, _pub, priv = _load_private_key(private_key)
    if trusted_comment is None:
        trusted_comment = f"timestamp:{int(time.time())}\tfile:registry.json\tprehashed"
    digest = hashlib.blake2b(message, digest_size=64).digest()
    signature = priv.sign(digest)
    sig_line = _b64(SIGNATURE_ALG_PREHASHED + key_id + signature)
    global_signature = priv.sign(signature + trusted_comment.encode("utf-8"))
    return (
        "untrusted comment: signature from barlo registry key\n"
        f"{sig_line}\n"
        f"trusted comment: {trusted_comment}\n"
        f"{_b64(global_signature)}\n"
    )


def verify_signature(message: bytes, signature_text: str, public_key_b64: str) -> None:
    """Verify a Minisign signature document; raises ``ValueError`` on failure."""
    serialization, _, Ed25519PublicKey = _crypto()
    del serialization
    pub_raw = _unb64(public_key_b64)
    if len(pub_raw) != 42 or pub_raw[:2] not in (PUBLIC_KEY_ALG, SIGNATURE_ALG_PREHASHED):
        raise ValueError("invalid Minisign public key")
    key_id = pub_raw[2:10]
    pub = Ed25519PublicKey.from_public_bytes(pub_raw[10:42])

    lines = signature_text.splitlines()
    if len(lines) < 4:
        raise ValueError("incomplete Minisign signature document")
    sig_raw = _unb64(lines[1])
    if len(sig_raw) != 10 + 64:
        raise ValueError("invalid Minisign signature length")
    alg = sig_raw[:2]
    if sig_raw[2:10] != key_id:
        raise ValueError("signature key id does not match public key")
    if not lines[2].startswith("trusted comment: "):
        raise ValueError("missing trusted comment")
    trusted_comment = lines[2][len("trusted comment: ") :]
    global_sig = _unb64(lines[3])
    if len(global_sig) != 64:
        raise ValueError("invalid Minisign global signature length")
    signature = sig_raw[10:]
    if alg == SIGNATURE_ALG_PREHASHED:
        payload = hashlib.blake2b(message, digest_size=64).digest()
    elif alg == SIGNATURE_ALG_LEGACY:
        payload = message
    else:
        raise ValueError("unsupported Minisign signature algorithm")
    try:
        pub.verify(signature, payload)
        pub.verify(global_sig, signature + trusted_comment.encode("utf-8"))
    except Exception as exc:  # cryptography raises InvalidSignature
        raise ValueError("Minisign signature verification failed") from exc


def sign_registry_file(
    registry_path: Path,
    private_key: str,
    *,
    output_path: Path | None = None,
    trusted_comment: str | None = None,
) -> Path:
    """Sign ``registry_path`` and write ``<registry>.minisig`` atomically."""
    registry_path = Path(registry_path)
    message = registry_path.read_bytes()
    if trusted_comment is None:
        trusted_comment = f"timestamp:{int(time.time())}\tfile:{registry_path.name}\tprehashed"
    signature = sign_bytes(message, private_key, trusted_comment)
    verify_signature(message, signature, public_key_base64(private_key))
    out = Path(output_path) if output_path is not None else registry_path.with_name(registry_path.name + ".minisig")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(signature, encoding="utf-8", newline="\n")
    tmp.replace(out)
    return out
