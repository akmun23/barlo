"""Can this build clear the remaining ante without needing another purchase?

Evaluate the native sequence of blinds, not repeated first-hand scores. This
is a conditional capacity estimate under the public reference policy. It is
not a claim about optimal gameplay or an LLM making decisions.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import enter_round, public_key, step_public
from death_capacity import finish
from shop_capacity import actions


def rollout(root, action, world):
    g = root.clone()
    g.resample_hidden(world)
    ante = g.ante
    if action not in set(g.legal_codes()):
        return None
    step_public(g, action)
    results = []
    while g.ante == ante and not g.is_terminal():
        if g.phase == "round_eval" and "cash_out" in g.legal_codes():
            step_public(g, "cash_out")
        if g.ante != ante:
            break
        if not enter_round(g):
            return None
        r = finish(g)
        if r is None:
            return None
        results.append(r)
        if not r[0]:
            break
        if len(results) > 3:
            return None  # non-terminating or mismatched phase, not failure
    if not results:
        return None
    complete = int(g.ante > ante or g.run_won)
    # Some builds advance the ante only on cash-out. Apply this last action
    # if required to observe the real transition rather than infer a win.
    if not complete and results[-1][0] and g.phase == "round_eval" and "cash_out" in g.legal_codes():
        step_public(g, "cash_out")
        complete = int(g.ante > ante or g.run_won)
    return [results[0][0], complete, sum(r[0] for r in results), min(r[1] for r in results), max(r[2] for r in results)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=80)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--held", type=int, default=32)
    args = p.parse_args()
    root = Path(__file__).resolve().parent / "own_start_pool"
    if not root.exists():
        root = root.parent / "independent_prep" / "own_start_pool"
    index = [json.loads(s) for s in (root / "index.jsonl").read_text().splitlines()]
    buckets = collections.defaultdict(list)
    for r in index:
        t = r["tags"]
        if t["state"] == "SHOP":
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
    paired = {k: [0, 0] for k in ("next", "ante")}
    for i, r in enumerate(selected):
        sid = pool.add((root / "recordings" / r["rec"]).read_text(), [r["k"]])[0]
        t = r["tags"]
        g = sim.Game("BUDGET", t["deck_name"], 8)
        g.load_state(pool.state_json(sid))
        before = public_key(g)
        v = g.clone()
        v.resample_hidden("capacity-replay-check")
        if public_key(v) != before:
            reject += 1
            continue
        cs = actions(g)
        if len(cs) < 2:
            continue
        d = [[rollout(g, a, f"AC{i:04}D{k:03}") for k in range(args.worlds)] for a in cs]
        valid = [j for j, x in enumerate(d) if all(y is not None for y in x)]
        if 0 not in valid or len(valid) < 2:
            reject += 1
            continue
        next_choice = max(valid, key=lambda j: (sum(x[0] for x in d[j]), -j))
        ante_choice = max(valid, key=lambda j: (sum(x[1] for x in d[j]), sum(x[2] for x in d[j]), -j))
        chosen = list(dict.fromkeys([0, next_choice, ante_choice]))
        h = {j: [rollout(g, cs[j], f"AC{i:04}H{k:03}") for k in range(args.held)] for j in chosen}
        if any(x is None for z in h.values() for x in z):
            reject += 1
            continue
        assert before == public_key(g)
        for mode, j in (("next", next_choice), ("ante", ante_choice)):
            for x, y in zip(h[0], h[j]):
                paired[mode][0] += y[1] > x[1]
                paired[mode][1] += y[1] < x[1]
        rows.append(
            dict(
                deck=t["deck_name"],
                ante=t["ante"],
                actions=cs,
                discovery=d,
                next_choice=next_choice,
                ante_choice=ante_choice,
                held=h,
            )
        )
        if len(rows) % 10 == 0:
            print("roots", len(rows), "paired", paired, "rejected", reject, flush=True)
    Path("ante_capacity_result.json").write_text(json.dumps(rows))
    print(dict(roots=len(rows), rejected=reject, paired=paired), flush=True)


if __name__ == "__main__":
    main()
