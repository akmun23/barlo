"""Validate the public capacity estimator on actual local-policy build states."""

from __future__ import annotations

import collections
import gzip
import json
import os
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import estimate, public_key
from label_journal import sha
from own_terminal_teacher import BASE, Native


def sample(n, seed):
    rng = np.random.default_rng(seed)
    b = collections.defaultdict(list)
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            if r["family"] in ("shop", "blind"):
                b[r["deck"], r["ante"], r["family"], ep["outcome"]["won"]].append(r)
    keys = list(b)
    rng.shuffle(keys)
    out = []
    seen = set()
    for _ in range(10):
        for k in keys:
            bank = b[k]
            while bank:
                r = bank.pop(int(rng.integers(len(bank))))
                g = r["deck"], r["seed"]
                if g not in seen:
                    seen.add(g)
                    out.append(r)
                    break
            if len(out) == n:
                return out
    return out


def main():
    rows = sample(240, 2092)
    native = Native(rows, 64)
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    version = sha(wheel)
    path = BASE / "capacity_actual_v5.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["native"] != version:
                raise ValueError("native wheel changed")
            done[r["root"]] = r
    rejected = 0
    with path.open("a") as out:
        for i, r in enumerate(rows):
            if i in done:
                continue
            if native.ids[i] < 0:
                rejected += 1
                continue
            active = native.reset([(i, 0)], False)
            on, b, c = native.input_rows(active)
            if not native.verify(on, [i])[0]:
                rejected += 1
                continue
            g = sim.Game("CAPACT", r["deck"], 8)
            g.load_state(native.pool._p.state_json(int(native.ids[i])))
            v = g.clone()
            v.resample_hidden("cap-actor-check")
            if public_key(g) != public_key(v):
                rejected += 1
                continue
            before = public_key(g)
            w = [f"CAPA{i:04}D{k:03}" for k in range(24)]
            h = [f"CAPA{i:04}H{k:03}" for k in range(24)]
            a, _ = estimate(g, w, lookahead=3)
            b, _ = estimate(g, h, lookahead=3)
            assert before == public_key(g)
            if a is None or b is None:
                rejected += 1
                continue
            res = dict(
                root=i,
                deck=r["deck"],
                seed=r["seed"],
                ante=r["ante"],
                family=r["family"],
                native=version,
                pred=a,
                held=b,
            )
            done[i] = res
            out.write(json.dumps(res) + "\n")
            out.flush()
            os.fsync(out.fileno())
            if len(done) % 20 == 0:
                print(json.dumps(dict(completed=len(done), rejected=rejected)), flush=True)
    native.close()
    r = list(done.values())
    p = np.array([v["pred"]["clear"] for v in r])
    q = np.array([v["pred"]["repeat_clear"] for v in r])
    y = np.array([v["held"]["clear"] for v in r])
    print(
        json.dumps(
            dict(
                roots=len(r),
                rejected=rejected,
                new_mae=float(np.abs(p - y).mean()),
                old_mae=float(np.abs(q - y).mean()),
                new_brier=float(((p - y) ** 2).mean()),
                old_brier=float(((q - y) ** 2).mean()),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
