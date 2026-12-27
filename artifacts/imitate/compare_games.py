"""Matched win, ante and redundant-order behavior for two own-game panels."""

import json
import sys
from pathlib import Path

import numpy as np
from antezero_agent.env import ACTIONS, DECKS

ORDER = [ACTIONS.index(name) for name in ("REORDER_JOKERS", "REORDER_HAND")]


def behavior(moves, lengths):
    """Count physical identity order macros, not score-equivalent rearrangements.

    An identity macro can unlock automatic progress in the native environment;
    it is a behavior metric, not permission to delete the recorded transition.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    if np.any(lengths <= 0) or lengths.sum() != len(moves):
        raise ValueError("recorded trajectory lengths do not match actions")
    rows = np.flatnonzero(np.isin(moves[:, 0], ORDER))
    picks = moves[rows, 1:]
    identity = np.all((picks == -1) | (picks == np.arange(picks.shape[1])), axis=1) & (picks[:, 0] == 0)
    owner = np.searchsorted(np.cumsum(lengths), rows, side="right")
    return np.bincount(owner[identity], minlength=len(lengths)), np.bincount(owner, minlength=len(lengths))


def load(folder):
    out = {}
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as z:
            first = int(json.loads(str(z["head"]))["first"])
            moves = z["moves"] if "moves" in z else z["acts"]
            identity, order = behavior(moves, z["n"])
            for i, w, a, n, ident, reorder in zip(z["index"], z["won"], z["ante"], z["n"], identity, order, strict=True):
                key = (first + int(i), (first + int(i)) % len(DECKS))
                if key in out:
                    raise ValueError(f"duplicate game key {key}")
                out[key] = (bool(w), int(a), int(n), int(ident), int(reorder))
    return out


def compare(base, new):
    both = sorted(base.keys() & new.keys())
    if not both:
        raise ValueError("no matched games")
    a, b = (np.array([g[k] for k in both], float) for g in (base, new))
    d = b[:, 0] - a[:, 0]
    print(f"{len(both)} games ({len(base)} baseline, {len(new)} candidate): {100*a[:, 0].mean():.1f}% -> {100*b[:, 0].mean():.1f}%, {100*d.mean():+.1f} ± {100*d.std()/len(d)**.5:.1f} pp; gained {int((d>0).sum())}, lost {int((d<0).sum())}")
    for k, deck in enumerate(DECKS):
        on = np.array([key[1] == k for key in both])
        if on.any():
            print(f"  {deck:12} {100*a[on,0].mean():5.1f} -> {100*b[on,0].mean():5.1f} ({on.sum()} matched)")
    for ante in range(1, 9):
        print(f"  past ante {ante}: {100*np.mean((a[:,1]>ante)|(a[:,0]>0)):5.1f} -> {100*np.mean((b[:,1]>ante)|(b[:,0]>0)):5.1f}")
    for name, mask in (("all matched", np.ones(len(a), bool)), ("same outcome and ante", np.all(a[:,:2] == b[:,:2], axis=1))):
        if not mask.any():
            continue
        x, y = a[mask], b[mask]
        print(f"  behavior ({name}, {len(x)} games): decisions/game {x[:,2].mean():.1f} -> {y[:,2].mean():.1f}")
        print(f"    identity reorder macros/100 decisions {100*x[:,3].sum()/x[:,2].sum():.3f} -> {100*y[:,3].sum()/y[:,2].sum():.3f}")
        print(f"    nonidentity reorder macros/100 decisions {100*(x[:,4]-x[:,3]).sum()/x[:,2].sum():.3f} -> {100*(y[:,4]-y[:,3]).sum()/y[:,2].sum():.3f}")


if __name__ == "__main__":
    compare(*map(load, sys.argv[1:3]))
