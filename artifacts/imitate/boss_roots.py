"""Replayed own-policy starts at the experimentally hardest boss blinds."""

from __future__ import annotations

import argparse
import collections
import gzip
import json

import antezero_sim as sim
import numpy as np
import torch
from computed import greedy, load_policy
from imitate import cool, gpu
from own_terminal_teacher import BASE, MODEL, Native

HARD = ("Violet Vessel", "The Eye", "The Needle", "The Wall", "The House", "Crimson Heart")


def gather(n, seed):
    buckets = collections.defaultdict(list)
    for line in gzip.open(BASE / "own_risk_harvest_extended.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or not ep["roots"]:
            continue
        r = max(ep["roots"], key=lambda x: len(x["script"]))
        ops = [s.split("#")[0].strip() for s in r["script"].splitlines() if s.split("#")[0].strip()]
        points = [i for i, s in enumerate(ops) if s == "select"]
        if not points:
            continue
        pool = sim.StartPool()
        ids = pool.add(r["script"], points)
        for j, (count, i) in enumerate(zip(points, ids, strict=True)):
            state = json.loads(pool.state_json(i))
            boss = state["blind"]["name"]
            if boss not in HARD:
                continue
            row = dict(
                deck=ep["deck"],
                seed=ep["seed"],
                ante=state["ante"],
                round=state["round"],
                boss=boss,
                script="\n".join(ops[: count + 1]) + "\n",
                family="boss_start",
                outcome=ep["outcome"],
                blind_cleared=j < len(ids) - 1 or ep["outcome"]["won"],
            )
            buckets[boss, ep["deck"]].append(row)
    rng = np.random.default_rng(seed)
    keys = list(buckets)
    rng.shuffle(keys)
    chosen = []
    used = set()
    for _ in range(10):
        for k in keys:
            for j in rng.permutation(len(buckets[k])):
                r = buckets[k][j]
                g = (r["deck"], r["seed"])
                if g not in used:
                    chosen.append(r)
                    used.add(g)
                    break
            if len(chosen) == n:
                return chosen
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=300)
    p.add_argument("--seed", type=int, default=982)
    p.add_argument("--out", default=str(BASE / "own_boss_roots.jsonl.gz"))
    args = p.parse_args()
    roots = gather(args.roots, args.seed)
    native = Native(roots, 384)
    torch.set_num_threads(2)
    cool()
    dev = torch.device("cuda")
    out = []
    with gpu(), torch.no_grad():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        for start in range(0, len(roots), native.n):
            inds = [i for i in range(start, min(start + native.n, len(roots))) if native.ids[i] >= 0]
            active = native.reset([(i, 73_999_000_000) for i in inds], False)
            on, b, c = native.input_rows(active)
            a, pick = greedy([model], dev, *b, c)
            fps = native.core.policy_fingerprints(on.astype(np.int64), *native.buf)
            for j, i in enumerate(inds):
                r = roots[i]
                if b[0][j, 1] != 1 or int(b[0][j, 10]) != int(r["ante"]):
                    continue
                r["action"] = int(a[j])
                r["picks"] = [int(q) for q in pick[j] if q >= 0]
                r["fingerprint"] = [int(q) for q in fps[j]]
                out.append(r)
    native.close()
    with gzip.open(args.out, "wt") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(
        json.dumps(
            dict(
                roots=len(out),
                by_boss=dict(collections.Counter(r["boss"] for r in out)),
                by_deck=dict(collections.Counter(r["deck"] for r in out)),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
