"""One exact, immutable frozen-teacher score cache for repeated puzzle fits.

The cache is research-only and cannot carry data across changed model, inputs,
seed split, device, model implementation or precision settings.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import torch
from antezero_agent.models import hand_select, layers, policy


def digest_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(model, files, model_path, rows, source_files):
    """Everything the scores depend on."""
    dev = next(model.parameters()).device
    code = (*source_files, __file__, hand_select.__file__, layers.__file__, policy.__file__)
    return {
        "data": [digest_file(p) for p in files],
        "model": digest_file(model_path),
        "rows": {k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k, v in rows.items()},
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type,
        "torch": str(torch.__version__),
        "source": {Path(p).name: digest_file(p) for p in code},
        "float32_precision": torch.get_float32_matmul_precision(),
    }


def get_or_compute(path, key, rows, width, compute):
    """Keep one bounded cache beside the output directory, or score normally."""
    if path is not None and Path(path).exists():
        try:
            record = torch.load(path, weights_only=True, map_location="cpu")
            cached = record.get("scores", {})
            if record.get("signature") == key and all(
                k in cached
                and cached[k].shape == (len(r), width)
                and cached[k].dtype == torch.float32
                and torch.isfinite(cached[k]).all()
                for k, r in rows.items()
            ):
                return cached, True
        except (OSError, RuntimeError, EOFError, ValueError, TypeError, AttributeError, pickle.UnpicklingError):
            # Corrupt stale cache is never used; exact teacher scores are recomputed.
            pass
    scores = {k: compute(v).detach().cpu() for k, v in rows.items()}
    if path is not None:
        path = Path(path)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=".teacher-score-", suffix=".pt", delete=False
            ) as f:
                tmp = f.name
            torch.save({"signature": key, "scores": scores}, tmp)
            os.replace(tmp, path)
            tmp = None
        except OSError:
            # Cache is optional for correctness; do not make a fit depend on disk cache.
            pass
        finally:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
    return scores, False
