"""Targeted Tarot decisions as complete legal mask actions on actual own games.

Discovery compares all native-legal use masks with sell/hold; confirmation
evaluates the best distinct alternatives on independent common random worlds.
This excludes ordered Death (handled by death_capacity.py), and evaluates
through two real blinds with the common reference continuation.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
from capacity_budget import public_key
from consumable_actual import roots
from consumable_teacher import rollout, state
from puzzle_snapshots import checkpoint_plan


def best(values):
    # Different objectives deliberately nominate different actions; no hidden
    # scalar tradeoff between money and survival is used to collapse labels.
    keys = (
        lambda ys: (sum(y["clear"] for y in ys), sum(sum(y["ratios"]) for y in ys)),
        lambda ys: (sum(y["clear"] for y in ys), sum(y["cash"] for y in ys)),
        lambda ys: (sum(y["cash"] for y in ys), sum(y["clear"] for y in ys)),
    )
    return list(dict.fromkeys(max(values, key=lambda a: k(values[a])) for k in keys))


def evaluate(g, actions, prefix, worlds):
    return {label: [rollout(g, cmd, f"{prefix}-{k}") for k in range(worlds)] for label, cmd in actions.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path(__file__).with_name("overnight_coverage.sqlite3"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("consumable_targeted.jsonl"))
    p.add_argument("--roots", type=int, default=12)
    p.add_argument("--discover", type=int, default=3)
    p.add_argument("--confirm", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026122603)
    a = p.parse_args()
    selected, used = [], set()
    existing = set()
    counts = collections.Counter()
    if a.out.exists():
        for ln in a.out.read_text().splitlines():
            r = json.loads(ln)
            existing.add(tuple(r["fingerprint"]))
            counts[r["card"]] += 1
    for r in roots(a.db, a.seed):
        ident = (r["deck"], r["seed"])
        if r["family"] != "hand" or "USE_CONS" not in r["opportunities"] or ident in used:
            continue
        if tuple(r["fingerprint"]) in existing:
            continue
        selected.append(r)
        used.add(ident)
        if len(selected) >= 150:
            break
    pool = sim.StartPool()
    print("screening", len(selected), "independent own hand states", flush=True)
    for script, req in checkpoint_plan(selected):
        i, k = req[0]
        r = selected[i]
        try:
            sid = pool.add(script, [k])[0]
        except ValueError:
            continue
        g = sim.Game("TARGETED", r["deck"], 8)
        g.load_state(pool.state_json(sid))
        snap = state(g)
        for j, c in enumerate(snap["consumables"]):
            if counts[c["key"]] >= 2 or c["key"] == "c_death":
                continue
            legal = set(g.legal_codes())
            masks = sorted(int(cmd.split()[-1]) for cmd in legal if cmd.startswith(f"use {j} "))
            masks = [m for m in masks if m]
            sell = f"sell_consumable {j}"
            if not masks or sell not in legal:
                continue
            key = public_key(g)
            other = g.clone()
            other.resample_hidden(f"TARGETED-PUBLIC-{r['seed']}")
            if public_key(other) != key:
                continue
            actions = {"hold": None, "sell": sell, **{f"use:{m}": f"use {j} {m}" for m in masks}}
            discovery = evaluate(g, actions, f"TARGET-D-{a.seed}-{r['seed']}", a.discover)
            discovery = {x: y for x, y in discovery.items() if all(v is not None for v in y)}
            if not {"hold", "sell"} <= discovery.keys():
                continue
            chosen = (
                list(
                    dict.fromkeys(
                        ["hold", "sell"]
                        + best(discovery)
                        + best({x: y for x, y in discovery.items() if x.startswith("use:")})
                    )
                )
                if any(x.startswith("use:") for x in discovery)
                else []
            )
            if not chosen:
                continue
            confirm = evaluate(g, {x: actions[x] for x in chosen}, f"TARGET-C-{a.seed}-{r['seed']}", a.confirm)
            if any(v is None for ys in confirm.values() for v in ys):
                continue
            row = {
                **r,
                "source": "actual_own_targeted",
                "slot": j,
                "card": c["key"],
                "public_key": key,
                "action_codes": actions,
                "discovery": discovery,
                "confirmation": confirm,
            }
            with a.out.open("a") as out:
                out.write(json.dumps(row) + "\n")
            counts[c["key"]] += 1
            existing.add(tuple(r["fingerprint"]))
            print("actual_targeted", len(existing), r["deck"], r["ante"], c["key"], len(masks), chosen, flush=True)
            break
        if len(existing) >= a.roots:
            break
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
