"""Ordered Death targets evaluated by native current and subsequent blind capacity.

Every ordered pair is a distinct legal compound action. The reversed direction
moves the source card to the right of the target before using Death. No hidden
card identity is read to choose a target; synthetic fixture truth is only used
for the copy regression test.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import antezero_sim as sim
from capacity_budget import budget_policy, enter_round, public_key, step_public, visible_plays


def death_actions(n, slot=0):
    out = []
    for source, target in itertools.permutations(range(n), 2):
        if source > target:
            cmds = [f"use {slot} {(1 << source) | (1 << target)}"]
        else:
            # Removing source shifts target left by one; insert at its old
            # position, directly to its right. Highlighted pair then copies right→left.
            cmds = [f"move_hand {source} {target}", f"use {slot} {(1 << (target - 1)) | (1 << target)}"]
        out.append((source, target, cmds))
    return out


def apply(g, commands):
    for code in commands:
        if not code.startswith("move_hand ") and code not in g.legal_codes():
            return False
        try:
            step_public(g, code)
        except ValueError:
            return False
    return True


def finish(g):
    old = g.blinds_cleared
    target = max(1.0, g.blind_chips)
    peak = 0.0
    steps = 0
    total = g.chips
    o, _ = visible_plays(g)
    budget = int(round(float(o["glob_f"][5]) * 5))
    d = int(round(float(o["glob_f"][6]) * 5))
    while g.phase == "round" and not g.is_terminal():
        _, ps = visible_plays(g)
        if ps:
            peak = max(peak, max(x[1] for x in ps))
        cmd = budget_policy(g, 2)
        if cmd is None:
            return None
        g.step(cmd)
        steps += 1
        total = max(total, g.chips)
        if steps > budget + d + 8:
            return None
    won = g.blinds_cleared > old or g.run_won
    return int(won), max(total, target if won else 0) / target, peak / target


def rollout(root, commands, world):
    g = root.clone()
    g.resample_hidden(world)
    if not apply(g, commands):
        return None
    first = finish(g)
    if first is None:
        return None
    if not first[0] or g.is_terminal():
        return [first[0], 0, first[1], 0.0, first[2], 0.0]
    if g.phase == "round_eval" and "cash_out" in g.legal_codes():
        step_public(g, "cash_out")
    if not enter_round(g):
        return None
    second = finish(g)
    if second is None:
        return None
    return [first[0], second[0], first[1], second[1], first[2], second[2]]


def fixture(deck="b_black", seed="DEATH"):
    g = sim.Game(seed, deck, 8)
    step_public(g, "select")
    g.inject("inject_cons 0 13 0")
    return g


def signatures(c):
    return c["rank"], c["suit"], c["key"], c["edition"], c["seal"], c["perma_bonus"]


def test_copy():
    g = fixture()
    # Add a native enhanced card with edition/seal, put it in a *visible* hand
    # position. This is a synthetic regression, never real-game hidden input.
    g.inject("inject_card 0 14 4 1 1")
    raw = json.loads(g.state_json())
    raw["hand"][0], raw["deck"][0] = raw["deck"][0], raw["hand"][0]
    raw["hand"][0]["facing"] = "front"
    raw["deck"][0]["facing"] = "back"
    g.load_state(json.dumps(raw))
    raw = json.loads(g.state_json())
    hand = raw["hand"]
    ids = [c["sort_id"] for c in hand]
    assert hand[0]["key"] != "c_base" or hand[0]["edition"] is not None
    for source, target, cmds in death_actions(len(hand)):
        v = g.clone()
        assert apply(v, cmds), (source, target, cmds)
        after = {c["sort_id"]: c for c in json.loads(v.state_json())["hand"]}
        # Simulator preserves target identity but copies the source properties.
        assert signatures(after[ids[target]]) == signatures(hand[source]), (
            source,
            target,
            cmds,
            signatures(after[ids[target]]),
            signatures(hand[source]),
        )
        assert signatures(after[ids[source]]) == signatures(hand[source])
    print("all ordered Death pairs copy exact source properties", len(hand) * (len(hand) - 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=8)
    p.add_argument("--worlds", type=int, default=6)
    p.add_argument("--confirm", type=int, default=24)
    args = p.parse_args()
    test_copy()
    rows = []
    for k in range(args.roots):
        deck = ("b_black", "b_checkered", "b_nebula", "b_plasma")[k % 4]
        g = fixture(deck, f"DC{k:03}")
        o = g.encode()
        n = o["n_hand"]
        before = public_key(g)
        alts = [(-1, -1, [])] + death_actions(n)
        trial = []
        for source, target, cmds in alts:
            v = [rollout(g, cmds, f"DCD{k:03}{w:03}") for w in range(args.worlds)]
            trial.append(v)
        valid = [j for j, v in enumerate(trial) if all(x is not None for x in v)]
        if not valid or 0 not in valid:
            continue

        def value(j):
            return (
                sum(x[0] + x[1] for x in trial[j]),
                sum(x[1] for x in trial[j]),
                sum(min(x[2], 1) + min(x[3], 1) for x in trial[j]),
            )

        best = max(valid, key=value)
        source, target, _ = alts[best]
        reverse = next((i for i, (s, t, c) in enumerate(alts) if s == target and t == source), 0)
        choices = list(dict.fromkeys([0, best, reverse]))
        held = []
        for j in choices:
            held.append([rollout(g, alts[j][2], f"DCH{k:03}{w:03}") for w in range(args.confirm)])
        assert public_key(g) == before
        summary = [sum(x[0] + x[1] for x in v if x is not None) for v in held]
        rows.append(dict(deck=deck, root=k, arms=alts, discovery=trial, chosen=best, held_choices=choices, held=held))
        print(deck, k, alts[best], summary, flush=True)
    Path("death_capacity_result.json").write_text(json.dumps(rows))
    gains = harms = 0
    for r in rows:
        if r["chosen"] == 0:
            continue
        for x, y in zip(r["held"][0], r["held"][1]):
            if x is None or y is None:
                continue
            gains += sum(y[:2]) > sum(x[:2])
            harms += sum(y[:2]) < sum(x[:2])
    print(dict(roots=len(rows), improved_two_blind_outcomes=gains, worsened_two_blind_outcomes=harms), flush=True)


if __name__ == "__main__":
    main()
