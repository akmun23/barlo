"""Cheap score-budget distribution from a small sample of possible first draws.

A convolution is an approximation (not exact native outcomes): draws are
modeled as independent and the benefit of discards is represented by selecting
one stronger draw. Native sequential rollout remains the validation teacher.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import estimate, public_key, round_rollout


def clearing_probability(scores, hands, discards=0, bins=128, discard_power=1.0):
    """Probability mass at sum >= 1 in fixed-point, capped score coordinates."""
    if hands <= 0 or not len(scores):
        return 0.0
    v = np.clip(np.asarray(scores, float), 0, 1.0)
    # Conservative round-bin floor: a high score never wraps around.
    k = np.minimum(bins, np.floor(v * bins + 1e-10).astype(int))
    pmf = np.bincount(k, minlength=bins + 1).astype(float)
    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    exponent = 1 + max(0.0, discard_power) * max(0, discards)
    best = np.diff(np.r_[0.0, cdf**exponent])
    out = best
    for _ in range(hands - 1):
        c = np.convolve(out, pmf)
        out = c[: bins + 1]
        out[-1] += c[bins + 1 :].sum()
    return float(np.clip(out[-1], 0, 1))


def tests():
    assert clearing_probability([0.6], 1) == 0
    assert clearing_probability([0.6], 2) == 1
    assert abs(clearing_probability([0, 1], 2) - 0.75) < 1e-12
    assert abs(clearing_probability([0, 1], 1, 1) - 0.75) < 1e-12
    assert abs(clearing_probability([0, 1], 2, 1) - 0.875) < 1e-12


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--held", type=int, default=24)
    args = p.parse_args()
    tests()
    root = Path(__file__).resolve().parent / "own_start_pool"
    if not root.exists():
        root = root.parent / "independent_prep" / "own_start_pool"
    index = [json.loads(s) for s in (root / "index.jsonl").read_text().splitlines()]
    buckets = collections.defaultdict(list)
    for r in index:
        t = r["tags"]
        if t["state"] == "BLIND_SELECT":
            buckets[t["deck_name"], t["ante"]].append(r)
    rng = np.random.default_rng(2029)
    keys = list(buckets)
    rng.shuffle(keys)
    selected = []
    seen = set()
    for _ in range(10):
        for k in keys:
            bank = buckets[k]
            while bank:
                r = bank.pop(int(rng.integers(len(bank))))
                rid = (r["rec"], r["k"])
                if rid not in seen:
                    seen.add(rid)
                    selected.append(r)
                    break
            if len(selected) >= args.roots:
                break
        if len(selected) >= args.roots:
            break
    pool = sim.StartPool()
    rows = []
    for i, r in enumerate(selected):
        sid = pool.add((root / "recordings" / r["rec"]).read_text(), [r["k"]])[0]
        t = r["tags"]
        g = sim.Game("BUDGET", t["deck_name"], 8)
        g.load_state(pool.state_json(sid))
        v = g.clone()
        v.resample_hidden("capacity-replay-check")
        if public_key(v) != public_key(g):
            continue
        w = [f"FAST{i:04}D{k:03}" for k in range(8)]
        h = [f"FAST{i:04}H{k:03}" for k in range(args.held)]
        a = [round_rollout(g, ww, lookahead=0) for ww in w]
        b, _ = estimate(g, h, lookahead=3)
        if b is None or any(x is None for x in a):
            continue
        s = [x["first_peak"] for x in a]
        hands = a[0]["hands"]
        ds = a[0]["discards"]
        out = dict(deck=t["deck_name"], ante=t["ante"], source=r["rec"], held=b["clear"])
        for size in (4, 8):
            v = s[:size]
            out[f"repeat{size}"] = float(np.mean(np.asarray(v) * hands >= 1))
            for k in (0.0, 0.5, 1.0, 2.0):
                out[f"conv{size}-{k}"] = clearing_probability(v, hands, ds, discard_power=k)
        rows.append(out)
    Path("capacity_fast_result.json").write_text(json.dumps(rows))
    import hashlib

    truth = np.array([r["held"] for r in rows])
    held = np.array([int(hashlib.sha256(r["source"].encode()).hexdigest(), 16) % 3 == 0 for r in rows])
    keys = [k for k in rows[0] if k.startswith(("repeat", "conv"))]
    for size in (4, 8):
        options = [k for k in keys if k.startswith(f"conv{size}-")]
        winner = min(options, key=lambda k: float(np.mean((np.array([r[k] for r in rows])[~held] - truth[~held]) ** 2)))
        for k in (f"repeat{size}", winner):
            v = np.array([r[k] for r in rows])
            print(
                k,
                "dev Brier",
                round(float(((v[~held] - truth[~held]) ** 2).mean()), 4),
                "held MAE",
                round(float(np.abs(v[held] - truth[held]).mean()), 4),
                "held Brier",
                round(float(((v[held] - truth[held]) ** 2).mean()), 4),
            )
    print(
        "roots",
        len(rows),
        "dev",
        int((~held).sum()),
        "held",
        int(held.sum()),
        "source games",
        len({r["source"] for r in rows}),
    )


if __name__ == "__main__":
    main()
