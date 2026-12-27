"""Two models on the same games: wins per deck and ante, and how sure the difference is. usage: compare_games.py base/ candidate/"""

import sys
from pathlib import Path

import numpy as np
from antezero_agent.env import DECKS


def load(folder):
    out = {}
    for path in sorted(Path(folder).glob("*.npz")):
        z = np.load(path)
        first = int(str(z["head"]).split('"first": ')[1].split(",")[0])
        out |= {(first + int(i), (first + int(i)) % len(DECKS)): (bool(w), int(a)) for i, w, a in zip(z["index"], z["won"], z["ante"], strict=True)}
    return out


if __name__ == "__main__":
    base, new = map(load, sys.argv[1:3])
    both = sorted(base.keys() & new.keys())
    a, b = (np.array([g[k][0] for k in both], float) for g in (base, new))
    d = b - a
    print(f"{len(both)} games: {100 * a.mean():.1f}% -> {100 * b.mean():.1f}%, {100 * d.mean():+.1f} ± {100 * d.std() / len(d) ** .5:.1f}")
    for k, deck in enumerate(DECKS):
        on = np.array([key[1] == k for key in both])
        print(f"  {deck:12} {100 * a[on].mean():5.1f} -> {100 * b[on].mean():5.1f}")
    for ante in range(1, 9):
        print(f"  past ante {ante}: {100 * np.mean([g > ante or w for w, g in (base[k] for k in both)]):5.1f} -> {100 * np.mean([g > ante or w for w, g in (new[k] for k in both)]):5.1f}")
