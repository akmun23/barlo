"""Collect actual own-policy consumable opportunities, not injected puzzles."""

import argparse
import collections
import json
import random
import sqlite3
import zlib
from pathlib import Path

import antezero_sim as sim
from capacity_budget import public_key
from consumable_teacher import rollout, state, wheel_theory
from puzzle_snapshots import checkpoint_plan


def roots(db, seed):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        rows = [
            r
            for (payload,) in conn.execute("select payload from games order by deck,seed")
            for r in json.loads(zlib.decompress(payload))["roots"]
            if {"USE_CONS", "SELL_CONS"}.intersection(r["opportunities"])
        ]
    random.Random(seed).shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path(__file__).with_name("overnight_coverage.sqlite3"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("consumable_actual.jsonl"))
    p.add_argument("--roots", type=int, default=36)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026122602)
    a = p.parse_args()
    rows = roots(a.db, a.seed)
    existing = set()
    counts = collections.Counter()
    if a.out.exists():
        for ln in a.out.read_text().splitlines():
            r = json.loads(ln)
            existing.add(tuple(r["fingerprint"]))
            counts[r["card"]] += 1
    selected = []
    used = set()
    # Limit replay work while sampling diverse, independently generated games.
    for r in rows:
        ident = (r["deck"], r["seed"])
        if ident in used or tuple(r["fingerprint"]) in existing:
            continue
        if r["family"] not in ("shop", "blind", "hand"):
            continue
        used.add(ident)
        selected.append(r)
        if len(selected) >= a.roots * 8:
            break
    pool = sim.StartPool()
    print("screening", len(selected), "independent own game scripts", flush=True)
    for script, req in checkpoint_plan(selected):
        i, k = req[0]
        r = selected[i]
        try:
            sid = pool.add(script, [k])[0]
        except ValueError:
            continue
        g = sim.Game("CONSUMABLE", r["deck"], 8)
        g.load_state(pool.state_json(sid))
        raw = state(g)
        for j, c in enumerate(raw["consumables"]):
            if counts[c["key"]] >= 6:
                continue
            legal = set(g.legal_codes())
            use, sell = f"use {j} 0", f"sell_consumable {j}"
            if use not in legal or sell not in legal:
                continue  # only no-target consumable actions; targeted teaching separate
            key = public_key(g)
            other = g.clone()
            other.resample_hidden(f"ACTUAL-PUBLIC-{r['seed']}")
            if public_key(other) != key:
                continue
            row = {
                **r,
                "source": "actual_own_coverage",
                "slot": j,
                "card": c["key"],
                "sell_cost": c["sell_cost"],
                "wallet": raw["dollars"],
                "cash": raw["dollars"],
                "public_key": key,
                "wheel_theory": wheel_theory(raw) if c["key"] == "c_wheel_of_fortune" else None,
                "action_codes": {"hold": None, "use": use, "sell": sell},
                "hand_history": {k: x["played"] for k, x in raw["hands"].items()},
                "worlds": [],
            }
            for w in range(a.worlds):
                common = f"CONSUMABLE-ACTUAL-{a.seed}-{r['seed']}-{w}"
                ys = {name: rollout(g, cmd, common) for name, cmd in row["action_codes"].items()}
                if any(v is None for v in ys.values()):
                    continue
                row["worlds"].append(ys)
            if len(row["worlds"]) != a.worlds:
                continue
            with a.out.open("a") as out:
                out.write(json.dumps(row) + "\n")
            counts[c["key"]] += 1
            existing.add(tuple(r["fingerprint"]))
            print("actual", len(existing), r["deck"], r["ante"], c["key"], len(row["worlds"]), flush=True)
            break
        if len(existing) >= a.roots:
            break
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
