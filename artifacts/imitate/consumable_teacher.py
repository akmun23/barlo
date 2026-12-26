"""Native consumable use/sell/hold teacher, independent public redeals.

Derived roots inject one item into a replayed own-game build to deliberately
cover rare legal opportunities. This is a research teacher, not a policy or
production schema change. It reports objective vectors, NOT full-game win
labels: future shopping and replacement consumable opportunities are omitted.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from capacity_budget import budget_policy, enter_round, public_key, step_public

PLANET_HANDS = (
    "Pair",
    "Three of a Kind",
    "Full House",
    "Four of a Kind",
    "Flush",
    "Straight",
    "Two Pair",
    "Straight Flush",
    "High Card",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
)


def state(g):
    return json.loads(g.state_json())


def wheel_theory(raw):
    eligible = sum(j["edition"] is None for j in raw["jokers"])
    p = min(1.0, raw["probabilities"] / 4) if eligible else 0.0
    return {"none": 1 - p, "foil": p * 0.5, "holo": p * 0.35, "polychrome": p * 0.15}


def rollout(root, action, seed, horizon=2):
    g = root.clone()
    g.resample_hidden(seed)
    before = state(g)
    if action is not None:
        for command in action if isinstance(action, list) else [action]:
            if not command.startswith("move_hand ") and command not in g.legal_codes():
                return None
            try:
                step_public(g, command)
            except ValueError:
                return None
    after = state(g)
    prior_editions = {j["sort_id"]: j["edition"] for j in before["jokers"]}
    edition_changes = [
        j["edition"]
        for j in after["jokers"]
        if j["sort_id"] in prior_editions and j["edition"] != prior_editions[j["sort_id"]]
    ]
    n = 0
    score_ratio = []
    for _ in range(horizon):
        if g.phase == "round_eval" and "cash_out" in g.legal_codes():
            step_public(g, "cash_out")
        if g.is_terminal() or not enter_round(g):
            break
        old = g.blinds_cleared
        target = max(1.0, g.blind_chips)
        highest = g.chips
        steps = 0
        while g.phase == "round" and not g.is_terminal() and g.blinds_cleared == old:
            action_code = budget_policy(g)
            if action_code is None:
                return None
            step_public(g, action_code)
            highest = max(highest, g.chips)
            steps += 1
            if steps > 40:
                return None
        won = g.blinds_cleared > old or g.run_won
        score_ratio.append(max(highest / target, float(won)))
        n += int(won)
        if not won:
            break
    if g.phase == "round_eval" and "cash_out" in g.legal_codes():
        step_public(g, "cash_out")
    end = state(g)
    return {
        "clear": n,
        "ratios": score_ratio,
        "cash": end["dollars"],
        "immediate_cash": after["dollars"] - before["dollars"],
        "hold": len(end["consumables"]),
        "edition_changes": edition_changes,
        "levels": {h: v["level"] - before["hands"][h]["level"] for h, v in after["hands"].items()},
    }


def panel(n, worlds, seed):
    pooldir = Path(__file__).parent / "independent_prep/own_start_pool"
    index = [json.loads(s) for s in (pooldir / "index.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(seed)
    valid = [r for r in index if r["tags"]["state"] == "SHOP" and not r["tags"]["cons"] and r["tags"]["n_jokers"] >= 2]
    selected = []
    used = set()
    for i in rng.permutation(len(valid)):
        r = valid[i]
        t = r["tags"]
        key = (t["deck_name"], t["ante"])
        if key in used:
            continue
        selected.append(r)
        used.add(key)
        if len(selected) >= n:
            break
    p = sim.StartPool()
    for i, r in enumerate(selected):
        t = r["tags"]
        g = sim.Game("CONSUMABLE", t["deck_name"], 8)
        ident = p.add((pooldir / "recordings" / r["rec"]).read_text(), [r["k"]])[0]
        g.load_state(p.state_json(ident))
        raw = state(g)
        levels = raw["hands"]
        visible = [j for j, h in enumerate(PLANET_HANDS) if levels[h]["visible"]]
        ordered = sorted(visible, key=lambda j: levels[PLANET_HANDS[j]]["played"], reverse=True)
        items = [(1, ordered[0]), (1, ordered[-1]), (0, 10), (0, 9), (0, 14)]
        for kind, idx in dict.fromkeys(items):
            v = g.clone()
            v.inject(f"inject_cons {kind} {idx} 0")
            snap = state(v)
            c = snap["consumables"][0]
            key = public_key(v)
            other = v.clone()
            other.resample_hidden(f"CONS-PUBLIC-{seed}-{i}")
            if public_key(other) != key:
                raise RuntimeError("root public state changed under redeal")
            actions = {"hold": None, "sell": "sell_consumable 0", "use": "use 0 0"}
            if actions["use"] not in v.legal_codes():
                continue
            if actions["sell"] not in v.legal_codes():
                continue
            row = {
                "deck": t["deck_name"],
                "ante": t["ante"],
                "root": r["rec"],
                "k": r["k"],
                "source": "derived_public_build",
                "card": c["key"],
                "sell_cost": c["sell_cost"],
                "hand": PLANET_HANDS[idx] if kind == 1 else None,
                "hand_history": {k: x["played"] for k, x in levels.items()},
                "cash": snap["dollars"],
                "wheel_theory": wheel_theory(snap) if kind == 0 and idx == 10 else None,
                "public_key": key,
                "worlds": [],
            }
            for w in range(worlds):
                common = f"CONSUMABLE-{seed}-{i}-{w}"
                ys = {a: rollout(v, cmd, common) for a, cmd in actions.items()}
                if any(y is None for y in ys.values()):
                    continue
                row["worlds"].append(ys)
            yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=8)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026122601)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("consumable_panel.jsonl"))
    a = p.parse_args()
    # Append only completed paired roots so interrupted CPU experiments are resumable.
    existing = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            existing.add((r["root"], r["k"], r["card"]))
    with a.out.open("a") as out:
        for r in panel(a.roots, a.worlds, a.seed):
            ident = (r["root"], r["k"], r["card"])
            if ident in existing:
                continue
            out.write(json.dumps(r) + "\n")
            out.flush()
            counts = collections.Counter()
            for w in r["worlds"]:
                counts["use_more"] += w["use"]["clear"] > w["sell"]["clear"]
                counts["sell_more"] += w["sell"]["clear"] > w["use"]["clear"]
                counts["use_cash"] += w["use"]["cash"] > w["sell"]["cash"]
            print(ident, len(r["worlds"]), dict(counts), flush=True)


if __name__ == "__main__":
    main()
