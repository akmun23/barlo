"""Two models on the same games. usage: arena_read.py OLD NEW"""

import json
import sys

import numpy as np

DECKS = (
    "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic".split()
)
a, b = ({tuple(r[:2]): r[2:] for r in map(json.loads, open(f).read().splitlines()[1:])} for f in sys.argv[1:3])
k = [x for x in a if x in b and a[x][0] is not None and b[x][0] is not None]
A, B = (np.array([z[x] for x in k], float) for z in (a, b))
d = B[:, 0] - A[:, 0]
dk = np.array([x[1] for x in k])
seeds = np.array([x[0] for x in k])
m = np.array([d[seeds == s].mean() for s in np.unique(seeds)])
print(
    f"{len(k)} games: old {100 * A[:, 0].mean():.1f}%, new {100 * B[:, 0].mean():.1f}%, difference {100 * d.mean():+.1f} +- {100 * d.std(ddof=1) / len(d) ** 0.5:.1f} points (won {int((d > 0).sum())} more, {int((d < 0).sum())} less)"
)
print(
    f"moves a game {A[:, 2].mean():.0f} -> {B[:, 2].mean():.0f}, moves that did nothing {A[:, 3].mean():.2f} -> {B[:, 3].mean():.2f}"
)
print(
    "by deck",
    {
        DECKS[i]: (round(100 * A[dk == i, 0].mean()), round(100 * B[dk == i, 0].mean()))
        for i in range(15)
        if (dk == i).any()
    },
)
print(
    "lost in ante 1..8",
    [(int(((A[:, 0] == 0) & (A[:, 1] == q)).sum()), int(((B[:, 0] == 0) & (B[:, 1] == q)).sum())) for q in range(1, 9)],
)
