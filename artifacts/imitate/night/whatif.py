"""What the table of scored hands would say right after a sale, a card used or a new order. Everything the player cannot see is drawn anew first, so nothing hidden leaks."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import scout as S

L, exact = S.L, S.exact
BLIND = ("SELL_JOKER", "SELL_CONS", "USE_CONS", "REORDER_JOKERS", "REORDER_HAND")


def best_after(a, roots, tasks):
    """a: Scout that has taken the roots; tasks: (root, (action, picks)). For each (share of the points still needed, chance to beat the blind) of the best hand, None where that cannot be said."""
    out = []
    for s in range(0, len(tasks), a.n):
        job = tasks[s : s + a.n]
        bad = a.redraw([(i, L.world(roots[i], 0)) for i, _ in job], list(range(len(job))))
        live = np.zeros(a.n, np.uint8)
        live[: len(job)] = 1
        live[list(bad)] = 0
        act, picks = np.full(a.n, -1, np.int32), np.full((a.n, exact.WIDTH), -1, np.int32)
        for k in np.flatnonzero(live):
            m = job[k][1]
            act[k], picks[k] = m[0], exact.pad_macro(m[0], m[1])
        info = a.core.step_active(act, picks, live, *a.buf)
        live[(info["illegal"] > 0) | (info["terminated"] > 0) | (info["truncated"] > 0)] = 0
        live[a.buf[0][:, 1] == 0] = 0
        got = [None] * len(job)
        while live.any():
            try:
                on, _, packet = a.input_rows(live, snapshot=False)
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                live[[int(x[0]) for x in e.details]] = 0
                continue
            for k, m, v in zip(on, packet.plays, packet.values):
                got[k] = [round(float(x), 4) for x in (v[m > 0].max(0) if (m > 0).any() else (0, 0))]
            break
        out += got
    return out
