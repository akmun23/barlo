"""Barlo model registry: lookup, download and integrity verification.

Weights are hosted on Hugging Face Hub and pinned by commit revision in
``models/registry.json``. Downloads use only the standard library and are
verified by SHA-256 and byte size.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import ensure_supported_contract, validate_registry_entry


@dataclass(frozen=True)
class ModelEntry:
    id: str
    hf_repo: str
    file: str
    revision: str
    sha256: str
    bytes: int
    display_name: str = ""
    description: str = ""
    decks: Any = "all"
    stakes: list[int] = field(default_factory=lambda: [8])
    role: str = ""
    card: str = ""
    config: str = ""
    metrics: str = ""
    headline: str = ""
    safetensors_file: str = ""
    safetensors_sha256: str = ""
    safetensors_bytes: int = 0
    model_json_file: str = ""
    model_json_sha256: str = ""
    model_json_bytes: int = 0
    format: str = ""
    min_client_version: str = ""
    contract: dict[str, Any] = field(default_factory=dict)
    author: str = ""
    author_url: str = ""
    source_url: str = ""
    license: str = ""
    attribution: str = ""

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/{self.revision}/{self.file}"


def find_repo_root() -> Path | None:
    """Locate the barlo source checkout, if we are running from one."""
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if (parent / "models" / "registry.json").is_file():
            return parent
    return None


def _registry_candidates() -> list[Path]:
    env = os.environ.get("BARLO_REGISTRY")
    out: list[Path] = []
    if env:
        out.append(Path(env))
    root = find_repo_root()
    if root is not None:
        out.append(root / "models" / "registry.json")
    out.append(Path(__file__).with_name("registry.json"))
    return out


def load_registry() -> dict[str, Any]:
    for path in _registry_candidates():
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "models/registry.json not found; run from a barlo checkout or set BARLO_REGISTRY"
    )


def _entries() -> dict[str, ModelEntry]:
    raw = load_registry()
    hf_repo = raw["hf_repo"]
    entries: dict[str, ModelEntry] = {}
    for name, item in raw["models"].items():
        contract = validate_registry_entry(item, model_id=name)
        entries[name] = ModelEntry(
            id=name,
            hf_repo=item.get("hf_repo", hf_repo),
            file=item["file"],
            revision=item["revision"],
            sha256=item["sha256"],
            bytes=int(item["bytes"]),
            display_name=item.get("display_name", name),
            description=item.get("description", ""),
            decks=item.get("decks", "all"),
            stakes=list(item.get("stakes", [8])),
            role=item.get("role", ""),
            card=item.get("card", ""),
            config=item.get("config", ""),
            metrics=item.get("metrics", ""),
            headline=item.get("headline", ""),
            safetensors_file=item.get("safetensors_file", ""),
            safetensors_sha256=item.get("safetensors_sha256", ""),
            safetensors_bytes=int(item.get("safetensors_bytes", 0)),
            model_json_file=item.get("model_json_file", ""),
            model_json_sha256=item.get("model_json_sha256", ""),
            model_json_bytes=int(item.get("model_json_bytes", 0)),
            format=item.get("format", ""),
            min_client_version=item.get("min_client_version", ""),
            contract=contract,
            author=item.get("author", ""),
            author_url=item.get("author_url", ""),
            source_url=item.get("source_url", ""),
            license=item.get("license", ""),
            attribution=item.get("attribution", ""),
        )
    return entries


def resolve_name(name: str) -> str:
    """Resolve an exact id or a friendly alias to a registry id."""
    entries = _entries()
    if name in entries:
        return name
    key = name.strip().lower().replace("_", "-")
    if key.startswith("barlo-") and key in entries:
        return key
    if f"barlo-{key}" in entries:
        return f"barlo-{key}"
    matches = [k for k in entries if key in k]
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(
        f"unknown model {name!r}; available: {', '.join(sorted(entries))}"
    )


def get_entry(name: str) -> ModelEntry:
    return _entries()[resolve_name(name)]


def default_model_for(deck: str, stake: int) -> str:
    """Choose a specialist only for its declared deck and stake."""
    entries = _entries()
    specialists = [
        entry.id for entry in entries.values()
        if entry.role == "specialist"
        and isinstance(entry.decks, list)
        and deck in entry.decks
        and stake in entry.stakes
    ]
    if len(specialists) == 1:
        return specialists[0]
    generalists = [
        entry.id for entry in entries.values()
        if entry.role == "generalist" and entry.decks == "all"
    ]
    if len(generalists) == 1:
        return generalists[0]
    raise SystemExit("No unambiguous default model; specify --model explicitly.")


def validate_entry_supported(entry: ModelEntry) -> None:
    """Fail closed when the local runner cannot execute the entry's contract."""
    ensure_supported_contract(entry.contract)


def cache_dir() -> Path:
    env = os.environ.get("BARLO_CACHE")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "barlo"
    elif sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "barlo"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "barlo"


def resolve_cache_path(entry: ModelEntry) -> Path:
    return cache_dir() / "models" / f"{entry.id}.pt"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, entry: ModelEntry) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != entry.bytes:
        raise ValueError(
            f"{path} is {size} bytes, expected {entry.bytes} for {entry.id}; delete it and retry"
        )
    digest = _sha256(path)
    if digest != entry.sha256:
        raise ValueError(
            f"{path} sha256 {digest} does not match registry {entry.sha256} for {entry.id}"
        )


def _confirm_download(entry: ModelEntry) -> bool:
    """Ask for confirmation on an interactive terminal (non-interactive: proceed)."""
    if not sys.stdin.isatty():
        return True
    while True:
        try:
            answer = input(f"Download {entry.id} ({entry.bytes / 1e6:.1f} MB)? [Y/n] ").strip().lower()
        except EOFError:
            return False
        if answer in ("", "y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def download_model(name: str, *, quiet: bool = False, assume_yes: bool = False) -> Path:
    """Download (if needed) and verify a registered model; returns its path."""
    entry = get_entry(name)
    ensure_supported_contract(entry.contract)
    path = resolve_cache_path(entry)
    if path.is_file():
        try:
            verify_file(path, entry)
            if not quiet:
                print(f"{entry.id}: cached at {path}")
            return path
        except ValueError as exc:
            if not quiet:
                print(f"{exc}; downloading fresh copy", file=sys.stderr)
            path.unlink()
    if not quiet:
        print(f"About to download {entry.id}: {entry.bytes / 1e6:.1f} MB")
        print(f"  file: {entry.file}")
        print(f"  revision: {entry.revision}")
        print(f"  source: {entry.url}")
        if not assume_yes and not _confirm_download(entry):
            raise SystemExit("download cancelled")
        print(f"Downloading {entry.id}...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.part")
    req = urllib.request.Request(entry.url, headers={"User-Agent": "barlo"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:  # noqa: S310
        total = int(resp.headers.get("Content-Length") or entry.bytes)
        done = 0
        last = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            pct = int(done * 100 / max(total, 1))
            if not quiet and pct // 10 != last:
                last = pct // 10
                print(f"  {pct:3d}%", flush=True)
    try:
        verify_file(tmp, entry)
    except ValueError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    if not quiet:
        print(f"{entry.id}: saved to {path}")
    return path


def read_card_path(name: str, kind: str = "card") -> Path | None:
    """Path to a small provenance file (card/config/metrics) in a checkout or wheel."""
    entry = get_entry(name)
    rel = getattr(entry, kind, "")
    if not rel:
        return None
    root = find_repo_root()
    if root is not None:
        p = root / rel
        if p.is_file():
            return p
    # Wheel installs bundle only each model's config.json under barlo/models/configs/.
    if kind == "config":
        bundled = Path(__file__).with_name("configs") / f"{entry.id}.json"
        if bundled.is_file():
            return bundled
    return None
