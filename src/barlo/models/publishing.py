"""Publish exported Barlo safetensors artifacts and update the signed registry.

The publish flow (PLAN.md §5.4.2):
1. Export ``model.pt`` with ``scripts/export_inference.py`` to
   ``model.safetensors`` + ``model.json``.
2. Upload both files to Hugging Face in a single commit and capture the commit
   revision (SHA).
3. Query the Hugging Face tree API at that commit and verify each uploaded
   file's size and content hash (``lfs.oid`` for LFS files, git blob oid for
   small text files).
4. Generate the registry entry from computed hashes/bytes (never hand-typed)
   and sign ``models/registry.json``.
5. Open a registry PR from CI with the updated registry + ``.minisig``.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import (
    FORMAT_V1,
    ContractError,
    normalize_contract,
    validate_for_release,
    validate_manifest,
    validate_safetensors_manifest,
)
from .signing import public_key_base64, sign_bytes, verify_signature

SAFETENSORS_FORMAT = FORMAT_V1
DEFAULT_MIN_CLIENT_VERSION = "0.1.0"
HF_API_ROOT = "https://huggingface.co/api/models"


class PublishError(RuntimeError):
    """Raised when publishing or verification fails."""


@dataclass(frozen=True)
class Artifact:
    local_path: Path
    repo_path: str
    sha256: str
    size: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_oid(path: Path) -> str:
    """Git blob SHA-1 for a regular (non-LFS) file in a Hugging Face repo tree."""
    path = Path(path)
    h = hashlib.sha1()
    h.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_for(local_path: Path, repo_path: str) -> Artifact:
    local_path = Path(local_path)
    if not local_path.is_file():
        raise PublishError(f"artifact not found: {local_path}")
    return Artifact(
        local_path=local_path,
        repo_path=repo_path.lstrip("/"),
        sha256=sha256_file(local_path),
        size=local_path.stat().st_size,
    )


def fetch_hf_tree(repo_id: str, revision: str) -> list[dict[str, Any]]:
    url = f"{HF_API_ROOT}/{repo_id}/tree/{revision}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "barlo-publish"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https URL
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise PublishError(f"unexpected HF tree response for {repo_id}@{revision}")
    return data


def verify_hf_tree(
    repo_id: str,
    revision: str,
    artifacts: Sequence[Artifact],
    *,
    tree: Sequence[dict[str, Any]] | None = None,
    fetch_json: Callable[[str], list[dict[str, Any]]] | None = None,
) -> None:
    """Assert every uploaded artifact is present in the pinned HF tree at
    ``revision`` with the exact computed size and content hash.

    Large files are stored as LFS pointers (``lfs.oid`` = sha256); small files
    such as ``model.json`` are regular git blobs (``oid`` = git blob SHA-1).
    Either way the tree entry is checked against the bytes computed locally.
    """
    if tree is None:
        if fetch_json is not None:
            url = f"{HF_API_ROOT}/{repo_id}/tree/{revision}?recursive=true"
            tree = fetch_json(url)
        else:
            tree = fetch_hf_tree(repo_id, revision)
    entries: dict[str, dict[str, Any]] = {}
    for item in tree:
        if item.get("type") == "file" and isinstance(item.get("path"), str):
            entries[item["path"]] = item
    for artifact in artifacts:
        item = entries.get(artifact.repo_path)
        if item is None:
            raise PublishError(f"HF tree is missing {artifact.repo_path} at {revision}")
        try:
            size = int(item.get("size", -1))
        except (TypeError, ValueError):
            size = -1
        if size != artifact.size:
            raise PublishError(
                f"HF tree size mismatch for {artifact.repo_path}: {size} != {artifact.size}"
            )
        lfs = item.get("lfs")
        if isinstance(lfs, dict):
            oid = str(lfs.get("oid", "")).lower()
            if oid != artifact.sha256.lower():
                raise PublishError(
                    f"HF LFS oid mismatch for {artifact.repo_path}: {oid} != {artifact.sha256}"
                )
            if lfs.get("size") is not None and int(lfs["size"]) != artifact.size:
                raise PublishError(f"HF LFS size mismatch for {artifact.repo_path}")
        else:
            oid = str(item.get("oid", "")).lower()
            expected = git_blob_oid(artifact.local_path).lower()
            if oid != expected:
                raise PublishError(
                    f"HF blob oid mismatch for {artifact.repo_path}: {oid} != {expected}"
                )


def upload_artifacts(
    repo_id: str,
    artifacts: Sequence[Artifact],
    *,
    commit_message: str,
    token: str,
    api: Any | None = None,
) -> str:
    """Upload all artifacts in one HF commit and return the new commit SHA."""
    if api is None:
        try:
            from huggingface_hub import CommitOperationAdd, HfApi
        except ImportError as exc:  # pragma: no cover - CI installs huggingface_hub
            raise PublishError(
                "publishing requires huggingface_hub (`uv pip install huggingface-hub`)"
            ) from exc
        api = HfApi(token=token)
        operations = [
            CommitOperationAdd(path_in_repo=a.repo_path, path_or_fileobj=str(a.local_path))
            for a in artifacts
        ]
        info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_message,
        )
    else:
        operations = [
            {"path_in_repo": a.repo_path, "path_or_fileobj": str(a.local_path)}
            for a in artifacts
        ]
        info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_message,
        )
    revision = None
    if isinstance(info, str):
        revision = info
    else:
        for attr in ("oid", "commit_oid", "sha"):
            value = getattr(info, attr, None)
            if value:
                revision = value
                break
    if not revision and hasattr(api, "repo_info"):
        repo_info = api.repo_info(repo_id=repo_id, repo_type="model")
        revision = getattr(repo_info, "sha", None)
    if not revision:
        raise PublishError("HF commit did not return a revision SHA")
    return str(revision)


def build_registry_entry(
    existing: dict[str, Any],
    *,
    revision: str,
    safetensors: Artifact,
    model_json: Artifact,
    pt_artifact: Artifact | None = None,
    min_client_version: str = DEFAULT_MIN_CLIENT_VERSION,
    format: str = SAFETENSORS_FORMAT,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a registry entry using only computed artifact and manifest metadata."""
    for name, artifact in (("safetensors", safetensors), ("model_json", model_json)):
        if len(artifact.sha256) != 64 or any(c not in "0123456789abcdef" for c in artifact.sha256.lower()):
            raise PublishError(f"{name} artifact has an invalid sha256")
        if artifact.size <= 0:
            raise PublishError(f"{name} artifact has no bytes")
    try:
        normalized_contract = normalize_contract(contract, format=format)
        validate_for_release(normalized_contract, format=format, min_client_version=min_client_version)
    except ContractError as exc:
        raise PublishError(f"compatibility gate: {exc}") from exc
    entry = dict(existing)
    entry["revision"] = revision
    if pt_artifact is not None:
        if len(pt_artifact.sha256) != 64 or pt_artifact.size <= 0:
            raise PublishError("torch checkpoint artifact has invalid hash/bytes")
        entry["sha256"] = pt_artifact.sha256
        entry["bytes"] = pt_artifact.size
    if not entry.get("file") or len(str(entry.get("sha256", ""))) != 64 or int(entry.get("bytes", 0)) <= 0:
        raise PublishError("registry entry needs .pt file/sha256/bytes metadata")
    entry["safetensors_file"] = safetensors.repo_path
    entry["safetensors_sha256"] = safetensors.sha256
    entry["safetensors_bytes"] = safetensors.size
    entry["model_json_file"] = model_json.repo_path
    entry["model_json_sha256"] = model_json.sha256
    entry["model_json_bytes"] = model_json.size
    entry["format"] = format
    entry["min_client_version"] = min_client_version
    entry["contract"] = normalized_contract
    return entry


def update_registry_file(registry_path: Path, model_id: str, entry: dict[str, Any]) -> None:
    registry_path = Path(registry_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    models = registry.get("models")
    if not isinstance(models, dict) or model_id not in models:
        raise PublishError(f"model {model_id!r} is not in {registry_path}")
    models[model_id] = entry
    tmp = registry_path.with_name(registry_path.name + ".tmp")
    tmp.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(registry_path)


def validate_export(
    export_dir: Path,
    existing: dict[str, Any],
    pt_file: Path | None = None,
) -> tuple[Artifact, Artifact, Artifact | None, dict[str, Any], dict[str, Any]]:
    """Validate exported files and return artifacts, manifest and normalized contract."""
    export_dir = Path(export_dir)
    model_dir = posixpath.dirname(str(existing.get("file", "")).replace("\\", "/"))
    if not model_dir:
        raise PublishError("existing registry entry has no model directory in 'file'")
    safetensors_path = export_dir / "model.safetensors"
    model_json_path = export_dir / "model.json"
    safetensors = artifact_for(safetensors_path, posixpath.join(model_dir, "model.safetensors"))
    model_json = artifact_for(model_json_path, posixpath.join(model_dir, "model.json"))
    try:
        manifest = json.loads(model_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublishError(f"cannot parse exported model.json: {exc}") from exc
    try:
        contract = validate_manifest(manifest)
        validate_safetensors_manifest(safetensors_path, manifest.get("tensors"))
    except ContractError as exc:
        raise PublishError(f"invalid exported manifest: {exc}") from exc
    st = manifest.get("safetensors") or {}
    if st.get("sha256") != safetensors.sha256 or int(st.get("bytes", -1)) != safetensors.size:
        raise PublishError("model.json safetensors metadata does not match model.safetensors")
    pt_artifact = None
    if pt_file is not None:
        pt_file = Path(pt_file)
        pt_name = str(existing.get("file", "")).replace("\\", "/")
        pt_artifact = artifact_for(pt_file, pt_name)
        source = manifest.get("source") or {}
        if source.get("sha256") != pt_artifact.sha256 or int(source.get("bytes", -1)) != pt_artifact.size:
            raise PublishError("model.json source metadata does not match the .pt checkpoint")
    return safetensors, model_json, pt_artifact, manifest, contract


def publish_exported_model(
    registry_path: Path,
    model_id: str,
    export_dir: Path,
    *,
    pt_file: Path | None = None,
    min_client_version: str = DEFAULT_MIN_CLIENT_VERSION,
    token: str | None = None,
    signing_key: str | None = None,
    api: Any | None = None,
    tree: Sequence[dict[str, Any]] | None = None,
    fetch_json: Callable[[str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Full publish flow: upload both artifacts, verify HF tree, update + sign registry."""
    registry_path = Path(registry_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    models = registry.get("models")
    if not isinstance(models, dict) or model_id not in models:
        raise PublishError(f"model {model_id!r} is not in {registry_path}")
    existing = models[model_id]
    hf_repo = existing.get("hf_repo") or registry.get("hf_repo")
    if not hf_repo:
        raise PublishError("registry has no hf_repo")
    safetensors, model_json, pt_artifact, manifest, contract = validate_export(export_dir, existing, pt_file)
    manifest_min = manifest.get("min_client_version")
    if manifest_min is not None and manifest_min != min_client_version:
        raise PublishError(
            f"model.json min_client_version {manifest_min!r} does not match publish request "
            f"{min_client_version!r}"
        )
    try:
        validate_for_release(contract, format=manifest["format"], min_client_version=min_client_version)
    except ContractError as exc:
        raise PublishError(f"compatibility gate: {exc}") from exc
    if token is None:
        import os

        token = os.environ.get("HF_TOKEN")
    if not token and api is None:
        raise PublishError("HF_TOKEN is required to publish")
    if signing_key is None:
        import os

        signing_key = os.environ.get("BARLO_REGISTRY_SIGNING_KEY")
    if not signing_key:
        raise PublishError("BARLO_REGISTRY_SIGNING_KEY is required to sign the registry")
    commit_message = f"Publish {model_id} safetensors export"
    revision = upload_artifacts(
        str(hf_repo), [safetensors, model_json], commit_message=commit_message, token=token or "", api=api
    )
    verify_hf_tree(str(hf_repo), revision, [safetensors, model_json], tree=tree, fetch_json=fetch_json)
    entry = build_registry_entry(
        existing,
        revision=revision,
        safetensors=safetensors,
        model_json=model_json,
        pt_artifact=pt_artifact,
        min_client_version=min_client_version,
        format=manifest["format"],
        contract=contract,
    )
    provenance = manifest.get("provenance")
    if isinstance(provenance, dict):
        for key in ("author", "author_url", "source_url", "license", "attribution"):
            if key not in entry and provenance.get(key):
                entry[key] = provenance[key]
    update_registry_file(registry_path, model_id, entry)
    registry_bytes = registry_path.read_bytes()
    trusted_comment = f"timestamp:{time.time():.0f}\tfile:{registry_path.name}\tprehashed"
    signature = sign_bytes(registry_bytes, signing_key, trusted_comment)
    verify_signature(registry_bytes, signature, public_key_base64(signing_key))
    sig_path = registry_path.with_name(registry_path.name + ".minisig")
    tmp = sig_path.with_name(sig_path.name + ".tmp")
    tmp.write_text(signature, encoding="utf-8", newline="\n")
    tmp.replace(sig_path)
    return {
        "model_id": model_id,
        "revision": revision,
        "hf_repo": hf_repo,
        "safetensors": {
            "file": safetensors.repo_path,
            "sha256": safetensors.sha256,
            "bytes": safetensors.size,
        },
        "model_json": {
            "file": model_json.repo_path,
            "sha256": model_json.sha256,
            "bytes": model_json.size,
        },
        "registry_signature": str(sig_path),
    }
