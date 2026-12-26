"""Validate the budget estimator on replayed own native states, including later builds."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import estimate, public_key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--worlds", type=int, default=24)
    args = p.parse_args()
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
    reject = 0
    for i, r in enumerate(selected):
        sid = pool.add((root / "recordings" / r["rec"]).read_text(), [r["k"]])[0]
        t = r["tags"]
        g = sim.Game("BUDGET", t["deck_name"], 8)
        g.load_state(pool.state_json(sid))
        v = g.clone()
        v.resample_hidden("capacity-replay-check")
        if public_key(v) != public_key(g):
            reject += 1
            continue
        worlds = [f"RBC{i:04}D{w:03}" for w in range(args.worlds)]
        held = [f"RBC{i:04}H{w:03}" for w in range(args.worlds)]
        before = public_key(g)
        a, _ = estimate(g, worlds, lookahead=3)
        b, _ = estimate(g, held, lookahead=3)
        assert public_key(g) == before
        if a is None or b is None:
            reject += 1
            continue
        rows.append(dict(deck=t["deck_name"], ante=t["ante"], jokers=t["n_jokers"], pred=a, held=b))
        if len(rows) % 20 == 0:
            print("roots", len(rows), "rejected", reject, flush=True)
    Path("capacity_validation.json").write_text(json.dumps(rows))
    pred = np.asarray([r["pred"]["clear"] for r in rows])
    repeat = np.asarray([r["pred"]["repeat_clear"] for r in rows])
    actual = np.asarray([r["held"]["clear"] for r in rows])
    print(
        dict(
            roots=len(rows),
            rejected=reject,
            ante=collections.Counter(r["ante"] for r in rows),
            new_mae=float(np.abs(pred - actual).mean()),
            old_mae=float(np.abs(repeat - actual).mean()),
            new_brier=float(((pred - actual) ** 2).mean()),
            old_brier=float(((repeat - actual) ** 2).mean()),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
