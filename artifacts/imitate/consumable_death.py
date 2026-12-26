"""Genuine Death target/source puzzles with order-preserving actor arms."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import antezero_sim as sim
from capacity_budget import public_key, step_public
from consumable_actual import roots
from consumable_targeted import best
from consumable_teacher import rollout, state
from puzzle_snapshots import checkpoint_plan


def death_codes(slot, source, target):
    """Match BalEnv::apply_death_reorder exactly: picks[0] is preserved source."""
    if source < target:
        return [f"move_hand {k} {k + 1}" for k in reversed(range(source, target))] + [
            f"use {slot} {(1 << source) | (1 << (source + 1))}"
        ]
    return [f"use {slot} {(1 << source) | (1 << target)}"]


def test_order():
    n = 8
    for source, target in itertools.permutations(range(n), 2):
        g = sim.Game("ORDERED-DEATH", "b_red", 8)
        step_public(g, "select")
        g.inject("inject_cons 0 13 0")
        before = state(g)["hand"]

        def sig(c):
            return (c["rank"], c["suit"], c["key"], c["edition"], c["seal"], c["perma_bonus"])

        for code in death_codes(0, source, target):
            step_public(g, code)
        after = {c["sort_id"]: c for c in state(g)["hand"]}
        assert sig(after[before[target]["sort_id"]]) == sig(before[source])
        assert sig(after[before[source]["sort_id"]]) == sig(before[source])
    print("verified exact actor ordering on all", n * (n - 1), "directed Death pairs", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path(__file__).with_name("overnight_coverage.sqlite3"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("consumable_death.jsonl"))
    p.add_argument("--roots", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026122604)
    p.add_argument("--discover", type=int, default=3)
    p.add_argument("--confirm", type=int, default=12)
    a = p.parse_args()
    test_order()
    selected, used = [], set()
    existing = set()
    if a.out.exists():
        for ln in a.out.read_text().splitlines():
            existing.add(tuple(json.loads(ln)["fingerprint"]))
    for r in roots(a.db, a.seed):
        ident = (r["deck"], r["seed"])
        if r["family"] != "hand" or "USE_CONS" not in r["opportunities"] or ident in used:
            continue
        if tuple(r["fingerprint"]) in existing:
            continue
        used.add(ident)
        selected.append(r)
        if len(selected) >= 300:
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
        g = sim.Game("ORDERED-DEATH", r["deck"], 8)
        g.load_state(pool.state_json(sid))
        snap = state(g)
        for j, c in enumerate(snap["consumables"]):
            if c["key"] != "c_death":
                continue
            legal = set(g.legal_codes())
            sell = f"sell_consumable {j}"
            if sell not in legal:
                continue
            key = public_key(g)
            other = g.clone()
            other.resample_hidden(f"DEATH-PUBLIC-{r['seed']}")
            if public_key(other) != key:
                continue
            named = {"hold": None, "sell": sell}
            ordered = {}
            for s, t in itertools.permutations(range(min(len(snap["hand"]), 24)), 2):
                if f"use {j} {(1 << s) | (1 << t)}" not in legal:
                    continue
                label = f"death:{s}:{t}"
                named[label] = death_codes(j, s, t)
                ordered[label] = [s, t]
            if not ordered:
                continue
            discover = {
                x: [rollout(g, cmd, f"DEATH-D-{a.seed}-{r['seed']}-{w}") for w in range(a.discover)]
                for x, cmd in named.items()
            }
            discover = {x: y for x, y in discover.items() if all(z is not None for z in y)}
            if not {"hold", "sell"} <= discover.keys():
                continue
            viable = {x: y for x, y in discover.items() if x.startswith("death:")}
            if not viable:
                continue
            # Include the reversed directions of every shortlisted pair:
            # do not confuse source and target or let candidate generation
            # collapse distinct directional actions.
            finalists = list(dict.fromkeys(["hold", "sell"] + best(viable)))
            for x in finalists.copy():
                if x.startswith("death:"):
                    s, t = ordered[x]
                    rev = f"death:{t}:{s}"
                    if rev in viable and rev not in finalists:
                        finalists.append(rev)
            confirm = {
                x: [rollout(g, named[x], f"DEATH-C-{a.seed}-{r['seed']}-{w}") for w in range(a.confirm)]
                for x in finalists
            }
            if any(z is None for ys in confirm.values() for z in ys):
                continue
            row = {
                **r,
                "source": "actual_own_death",
                "slot": j,
                "card": "c_death",
                "public_key": key,
                "action_codes": named,
                "ordered_picks": ordered,
                "discovery": discover,
                "confirmation": confirm,
            }
            with a.out.open("a") as out:
                out.write(json.dumps(row) + "\n")
            existing.add(tuple(r["fingerprint"]))
            print("actual_death", len(existing), r["deck"], r["ante"], len(ordered), finalists, flush=True)
            break
        if len(existing) >= a.roots:
            break


if __name__ == "__main__":
    main()
