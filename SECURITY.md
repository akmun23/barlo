# Security policy

Barlo downloads model weights from Hugging Face and verifies every download
against the SHA-256 and byte size pinned in `models/registry.json`. Torch
checkpoints are loaded with `weights_only=True` via the upstream loader.

If you find a vulnerability (for example, a way to make the registry
downloader accept unverified weights, path traversal in the cache, or unsafe
deserialization of a replay/model file), please open a private security
advisory on GitHub rather than a public issue.
