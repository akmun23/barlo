"""Construct and load the maintained policy network.

A model takes the env's flattened observation (+ selection features) and implements
`act(x, mask, spec_t, hctx_t, hctx_np, amp, pick_fn) -> (action, logp, value, picks, specs, pick masks)`,
`evaluate_actions(x, mask, a, specs, picks, pick masks, amp, pick_fn) -> (logp, value output, entropy sum)`,
`forward(x) -> (logits, value output)`, `value(value output) -> values`, `value_loss(value output, returns) ->
per-row loss` and `pick_cards` (the card picker).
"""
from pathlib import Path

import torch

from .policy import Policy

MODELS = {"policy": Policy}


def value_spec(mc):
    """A model config's value head: (bins, range of the bins or None). Models saved before value_bins have a
    scalar value."""
    bins = mc.get("value_bins", 0)
    return bins, tuple(mc["value_range"]) if bins else None


def _make(mc, groups):
    bins, rng = value_spec(mc)
    return MODELS[mc.get("arch", "policy")](groups, mc["d_model"], mc["layers"], mc["heads"], deck_emb=mc["deck_emb"],
                                            value_bins=bins, value_range=rng)


def load(path, groups, dev="cpu"):
    """A model from a model file ({"model": state dict, "config": model_config}) or a run directory."""
    p = Path(path)
    if p.is_dir():
        p = p / "model.pt" if (p / "model.pt").exists() else p / "ckpt.pt"
    ck = torch.load(p, map_location=dev, weights_only=True)
    mc = ck["config"]
    model = _make(mc, groups).to(dev)
    model.load_state_dict(ck["model"])
    return model, mc
