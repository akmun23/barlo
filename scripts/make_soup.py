"""Average Barlo / master Policy checkpoints into a model-only soup.

Handles checkpoints whose glob_ctx weight has 78 columns (the original
base checkpoint) by zero-padding to the current 79-column layout.

Writes a model.pt-style file {"model": state_dict, "config": model_config}
that barlo eval / the upstream models.load can load directly.

Usage:
  .venv-azm/bin/python scripts/make_soup.py --out avg.pt \
    runs/green_ft/ckpts/ckpt_u00600.pt runs/green_ft/ckpts/ckpt_u00700.pt ...

"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def load_model_state(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["model"] if "model" in ck else ck
    mc = ck.get("config", {})
    return sd, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()
    items = [load_model_state(p) for p in args.inputs]
    ws = args.weights or [1.0] * len(items)
    if len(ws) != len(items) or not all(w >= 0 and w < float("inf") for w in ws) or sum(ws) <= 0:
        raise SystemExit("weights must be finite, non-negative and sum to a positive value")
    tot = sum(ws)
    base_sd = items[0][0]
    keys = list(base_sd.keys())
    max_ctx = max((sd["glob_ctx.weight"].shape[1] for sd, _ in items if "glob_ctx.weight" in sd), default=0)
    if any(set(sd) != set(keys) for sd, _ in items):
        raise SystemExit("checkpoint tensor names differ")
    avg = {}
    for k in keys:
        shapes = []
        for sd, _ in items:
            v = sd[k]
            if k == "glob_ctx.weight" and v.shape[1] < max_ctx:
                v = F.pad(v, (0, max_ctx - v.shape[1]))
            shapes.append(tuple(v.shape))
        if len(set(shapes)) != 1:
            raise SystemExit(f"shape mismatch for {k}: {shapes}")
        v0 = base_sd[k]
        if v0.is_floating_point():
            vs = []
            for sd, _ in items:
                v = sd[k]
                if k == "glob_ctx.weight" and v.shape[1] < max_ctx:
                    v = F.pad(v, (0, max_ctx - v.shape[1]))
                vs.append(v)
            acc = torch.zeros_like(vs[0], dtype=torch.float32)
            for v, w in zip(vs, ws):
                acc += v.float() * (w / tot)
            avg[k] = acc.to(v0.dtype)
        else:
            avg[k] = v0.clone()
    mc = items[0][1] if items[0][1] else {}
    if "arch" not in mc:
        mc = {"arch": "policy", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": True,
              "value_bins": 0, "value_range": [-2.0, 78.0]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": avg, "config": mc}, out)
    print("wrote", out, "from", len(items), "checkpoints; max_ctx", max_ctx)


if __name__ == "__main__":
    main()
