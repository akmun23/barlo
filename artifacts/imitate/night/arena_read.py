"""Matched arena qualification, including clustered uncertainty and missing outcomes.

Usage: arena_read.py OLD NEW (both files must cover the same complete panel).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DECKS = (
    "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic".split()
)


def read(path):
    head, *lines = Path(path).read_text().splitlines()
    head = json.loads(head)
    if head.get("training_tapes"):
        raise ValueError("training trajectories are not a paired evaluation panel")
    rows = {}
    for r in map(json.loads, lines):
        k = tuple(r[:2])
        if k in rows or len(r) != 6 or not 0 <= k[1] < len(DECKS):
            raise ValueError("duplicate or malformed arena row")
        rows[k] = r[2:]
    return head, rows


def compare(old, new):
    h, a = read(old)
    g, b = read(new)
    if any(h.get(k) != g.get(k) for k in ("native", "base", "execution")):
        raise ValueError("native, panel base or execution mode differs")
    if not a or a.keys() != b.keys() or any(n != 15 for n in Counter(s for s, _ in a).values()):
        raise ValueError("the two arenas must have the same complete all-deck seed panel")
    missing = sum(a[k][0] is None or b[k][0] is None for k in a)
    k = [x for x in a if a[x][0] is not None and b[x][0] is not None]
    if not k:
        raise ValueError("no matched supported outcomes")
    A, B = (np.array([z[x] for x in k], float) for z in (a, b))
    d = B[:, 0] - A[:, 0]
    dk, seeds = np.array(k).T[::-1]
    groups = np.unique(seeds)
    residual = np.array([(d[seeds == seed] - d.mean()).sum() for seed in groups])
    se = float(np.sqrt((residual**2).sum() * len(groups) / (len(groups) - 1)) / len(d)) if len(groups) > 1 else None
    print(f"{len(k)}/{len(a)} matched supported games; {missing} unsupported pairs; {len(groups)} seed lineages")
    print(
        f"wins {100 * A[:, 0].mean():.1f}% -> {100 * B[:, 0].mean():.1f}% ({100 * d.mean():+.2f} pp; gained {int((d > 0).sum())}, lost {int((d < 0).sum())})"
    )
    if se is not None:
        print(
            f"approximate seed-clustered 95% CI: [{100 * (d.mean() - 1.96 * se):+.2f}, {100 * (d.mean() + 1.96 * se):+.2f}] pp"
        )
    if missing:
        print(
            "all scheduled games: confirmed wins",
            sum(r[0] == 1 for r in a.values()),
            "->",
            sum(r[0] == 1 for r in b.values()),
            "of",
            len(a),
        )
    print(
        f"moves/game {A[:, 2].mean():.0f} -> {B[:, 2].mean():.0f}; identity orders {A[:, 3].mean():.2f} -> {B[:, 3].mean():.2f}"
    )
    print("deck (matched count): cumulative clear % ante 1..8 (old -> new)")
    for i, deck in enumerate(DECKS):
        idx = dk == i
        if idx.any():
            per = [((Y[idx, 1, None] > np.arange(1, 9)) | (Y[idx, 0, None] == 1)).mean(0) * 100 for Y in (A, B)]
            print(deck, int(idx.sum()), *[" ".join(f"{x:.1f}" for x in v) for v in per], sep=" | ")


if __name__ == "__main__":
    compare(*sys.argv[1:3])
