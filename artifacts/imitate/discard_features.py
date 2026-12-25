"""Public draw probability features for discard candidates.

Exact hypergeometric marginals when the visible unordered draw pool is known.
A maximum over individual ranks/suits/straight patterns is NOT the probability
of their union. This avoids summing correlated draw events or promising a flush
that depends on a hidden card's identity.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np

BIT_COUNT = np.array([i.bit_count() for i in range(8192)], np.int8)


@lru_cache(maxsize=131072)
def hypergeom_tail(n, hits, draw, need):
    if need <= 0:
        return 1.0
    if draw > n or need > min(hits, draw) or n < 0 or hits > n:
        return 0.0
    den = comb(n, draw)
    return (
        sum(comb(hits, k) * comb(n - hits, draw - k) for k in range(max(need, draw - (n - hits)), min(hits, draw) + 1))
        / den
    )


def all_ranks(n, counts, draw, missing):
    """Exact probability each missing rank appears at least once in the draw."""
    if not missing:
        return 1.0
    if len(missing) > draw or draw > n or any(counts[r] == 0 for r in missing):
        return 0.0
    den = comb(n, draw)
    total = 0
    for m in range(1 << len(missing)):
        excluded = sum(counts[r] for j, r in enumerate(missing) if m & (1 << j))
        if n - excluded >= draw:
            total += (-1) ** m.bit_count() * comb(n - excluded, draw)
    return min(1.0, max(0.0, total / den))


@lru_cache(maxsize=4)
def straight_patterns(four_fingers, shortcut):
    import antezero_sim

    lut = np.asarray(antezero_sim.balatro_straight_lut())[2 * int(four_fingers) + int(shortcut)]
    need = 4 if four_fingers else 5
    return np.asarray([i for i in range(8192) if i.bit_count() == need and lut[i]], np.int32)


def probability_features(obs, picks, four_fingers=False, shortcut=False):
    """One visible 8282-float state, many candidate pick rows (N,5)."""
    hand = obs[108:1044].reshape(24, 39)
    deck = obs[3150:7830].reshape(120, 39)
    valid = hand[:, 0] > 0
    visible = valid & (hand[:, 7] == 0)
    pool = deck[:, 0] > 0
    n = int(pool.sum())
    exact = bool(np.array_equal(visible, valid) and n == round(float(obs[28])))
    select = np.any(np.asarray(picks)[:, :, None] == np.arange(24), axis=1)
    keep = visible[None, :] & ~select
    draw = np.minimum(select.sum(1), n)
    rc = (hand[:, 2, None] == np.arange(2, 15)) & (hand[:, 29, None] > 0)
    dc = ((deck[:, 2, None] == np.arange(2, 15)) & (deck[:, 29, None] > 0) & pool[:, None]).sum(0)
    kr = keep.astype(np.int16) @ rc.astype(np.int16)
    ks = keep.astype(np.int16) @ (hand[:, 25:29] > 0).astype(np.int16)
    ds = ((deck[:, 25:29] > 0) & pool[:, None]).sum(0)
    count = keep.sum(1)
    chips = keep @ hand[:, 16]
    enhanced = keep @ (hand[:, 14] + (hand[:, 15] - 1) * 10)
    rbits = ((kr > 0) * (1 << np.arange(13))).sum(1).astype(np.int32)
    patterns = straight_patterns(bool(four_fingers), bool(shortcut))
    missing = patterns[None, :] & ~rbits[:, None]
    missing_count = BIT_COUNT[missing]
    out = [
        draw / 5,
        count / 10,
        kr.max(1) / 5,
        ks.max(1) / 5,
        (kr >= 2).sum(1) / 3,
        (kr >= 3).sum(1) / 2,
        chips / 100,
        enhanced / 50,
        missing_count.min(1) / 5,
        np.full(len(draw), float(exact)),
    ]
    if exact:
        # Six draw counts and only six needed-card counts. Precompute
        # exact marginal tails per pool rather than recomputing each subset.
        rt = np.asarray([[[hypergeom_tail(n, int(h), d, k) for k in range(6)] for h in dc] for d in range(6)])
        st = np.asarray([[[hypergeom_tail(n, int(h), d, k) for k in range(6)] for h in ds] for d in range(6)])
        for need in (2, 3, 4, 5):
            out.append(rt[draw[:, None], np.arange(13), np.maximum(need - kr, 0)].max(1))
        flush_need = 4 if four_fingers else 5
        out.append(st[draw[:, None], np.arange(4), np.maximum(flush_need - ks, 0)].max(1))
        prob = np.zeros(len(draw))
        for d in np.unique(draw):
            ix = np.flatnonzero(draw == d)
            masks, inv = np.unique(missing[ix], return_inverse=True)
            probs = np.asarray(
                [all_ranks(n, dc, int(d), tuple(r for r in range(13) if int(m) & (1 << r))) for m in masks]
            )
            prob[ix] = probs[inv].reshape(len(ix), -1).max(1)
        out.append(prob)
    else:
        out.extend([np.zeros(len(draw))] * 6)
    return np.column_stack(out).astype(np.float32)


def _selftest():
    from itertools import combinations
    from time import perf_counter

    n = 8
    counts = [2, 2, 1, 3] + [0] * 9
    pool = [r for r, nr in enumerate(counts) for _ in range(nr)]
    for draw in range(1, 6):
        choices = list(combinations(range(n), draw))
        for missing in ((0,), (1, 3), (0, 1, 2), (4,)):
            truth = sum(set(missing) <= {pool[k] for k in q} for q in choices) / len(choices)
            assert abs(all_ranks(n, counts, draw, missing) - truth) < 1e-12
        for need in range(1, 4):
            truth = sum(sum(pool[k] == 0 for k in q) >= need for q in choices) / len(choices)
            assert abs(hypergeom_tail(n, 2, draw, need) - truth) < 1e-12
    obs = np.zeros(8282, np.float32)
    h = obs[108:1044].reshape(24, 39)
    d = obs[3150:7830].reshape(120, 39)
    for i, c in enumerate(h[:8]):
        c[0] = c[29] = 1
        c[2] = i + 2
        c[25 + i % 4] = 1
    for i, c in enumerate(d[:44]):
        c[0] = c[29] = 1
        c[2] = i % 13 + 2
        c[25 + i % 4] = 1
    obs[28] = 44
    sets = [q for k in range(1, 6) for q in combinations(range(8), k)]
    picks = np.full((len(sets), 5), -1)
    for i, q in enumerate(sets):
        picks[i, : len(q)] = q
    a = probability_features(obs, picks)
    assert a.shape == (218, 16) and np.isfinite(a).all() and (a[:, 10:] >= 0).all() and (a[:, 10:] <= 1).all()
    assert probability_features(obs, picks[::-1])[::-1].tobytes() == a.tobytes()
    h[0, 7] = 1
    b = probability_features(obs, picks)
    assert not b[:, 9:].any()
    h[0, 7] = 0
    t = perf_counter()
    for _ in range(20):
        probability_features(obs, picks)
    print("exact enumeration tests passed; all 218 sets", round((perf_counter() - t) * 50, 2), "ms")


if __name__ == "__main__":
    _selftest()
