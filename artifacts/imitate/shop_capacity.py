"""Compare available item actions by native per-blind hand-budget capacity."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import estimate, public_key


def actions(g):
    legal = g.legal_codes()
    out = ["end_shop"] if "end_shop" in legal else []
    for a in legal:
        if a.startswith(("buy ", "buy_use ", "redeem ", "sell_joker ", "sell_consumable ")):
            out.append(a)
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=60)
    p.add_argument("--worlds", type=int, default=24)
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
    paired = {k: [0, 0] for k in ("old", "new")}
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
        w = [f"SCB{i:04}D{k:03}" for k in range(args.worlds)]
        h = [f"SCB{i:04}H{k:03}" for k in range(args.worlds)]
        disc = [estimate(g, w, a, lookahead=3)[0] for a in cs]
        valid = [j for j, x in enumerate(disc) if x is not None and x["invalid"] == 0]
        if not valid or 0 not in valid:
            reject += 1
            continue
        # First-pass rankings: original repeated-best proxy vs actual budgeted
        # clear fraction, same worlds and same baseline item.
        old = max(valid, key=lambda j: (disc[j]["repeat_clear"], -j))
        new = max(valid, key=lambda j: (disc[j]["clear"], -j))
        chosen = list(dict.fromkeys([0, old, new]))
        held = {j: estimate(g, h, cs[j], lookahead=3) for j in chosen}
        if any(held[j][0] is None or held[j][0]["invalid"] for j in chosen):
            reject += 1
            continue
        assert before == public_key(g)
        for k, j in (("old", old), ("new", new)):
            for a, b in zip(held[0][1], held[j][1]):
                paired[k][0] += b["clear"] and not a["clear"]
                paired[k][1] += a["clear"] and not b["clear"]
        rows.append(
            dict(
                deck=t["deck_name"],
                ante=t["ante"],
                actions=cs,
                discovery=disc,
                old=old,
                new=new,
                held={j: held[j][0] for j in held},
            )
        )
        if len(rows) % 10 == 0:
            print("roots", len(rows), "paired", paired, "rejected", reject, flush=True)
    Path("shop_capacity_result.json").write_text(json.dumps(rows))
    print(dict(roots=len(rows), rejected=reject, paired=paired), flush=True)


if __name__ == "__main__":
    main()
