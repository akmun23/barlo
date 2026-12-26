"""Experimental public-information scoring capacity with real hand budgets.

The shipped simulator's build preview estimates a round by the best sampled
hand times the number of hands. Here each complete negative/positive outcome
comes from the native game: cards are used once, Jokers change, discards cost
resources and bosses apply. `sampled_best_hand` is a feasible optimistic
sample maximum, NOT a proof of the global perfect-draw maximum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import antezero_sim as sim
import numpy as np


def observe(game):
    return game.encode(play_candidates=sim.MAX_CANDIDATES, build_previews=False, order_gain=False)


def top_plays(obs):
    # Native candidates are sorted by clear probability, expected score, fewer cards.
    return [
        (int(op[4]), float(f[0]), float(f[2]))
        for op, f in zip(obs["ops"][: obs["n_ops"]], obs["ops_f"][: obs["n_ops"]], strict=True)
        if op[0] == sim.OP_PLAY_TOP
    ]


def candidates(game, obs):
    top = top_plays(obs)
    if not top:
        return []
    legal = set(game.legal_codes())
    # Keep several differently sized alternatives so same-score kickers don't monopolize candidates.
    plays = []
    for mask, _, _ in top:
        if len(plays) >= 5:
            break
        if len(plays) < 2 or all(abs(mask.bit_count() - int(x.split()[1]).bit_count()) > 0 for x in plays):
            plays.append(f"play {mask}")
    for mask, _, _ in top:
        if len(plays) >= 5:
            break
        if f"play {mask}" not in plays:
            plays.append(f"play {mask}")
    # Draw alternatives preserve good visible card groups and discard unneeded cards.
    hand = (1 << obs["n_hand"]) - 1
    discards = []
    for mask, _, _ in top[:16]:
        remaining = hand & ~mask
        if remaining.bit_count() > 5:
            remaining = sum(1 << i for i in [i for i in range(obs["n_hand"]) if remaining & (1 << i)][:5])
        code = f"discard {remaining}"
        if remaining and code in legal and code not in discards:
            discards.append(code)
        if len(discards) >= 4:
            break
    return [c for c in plays + discards if c in legal]


def step_public(g, code):
    """Use observed native action support when available (v5+)."""
    getattr(g, "step_observed", g.step)(code)


def public_key(g):
    o = g.encode(play_candidates=0, deck_tokens=True, build_previews=False, order_gain=False)
    h = hashlib.sha256()
    for key in ("tok_i", "tok_f", "glob_i", "glob_f", "ops", "ops_f"):
        h.update(np.asarray(o[key]).tobytes())
    return h.hexdigest()


def visible_plays(g):
    o = observe(g)
    legal = set(g.legal_codes())
    plays = [(f"play {m}", max(0.0, math.expm1(min(log, 80))), p) for m, log, p in top_plays(o) if f"play {m}" in legal]
    return o, plays


def enter_round(g):
    # No guessing pack actions. A comparison needing them must supply the
    # compound action explicitly. Select the next real blind, not hidden RNG.
    if g.phase == "shop":
        if "end_shop" not in g.legal_codes():
            return False
        step_public(g, "end_shop")
    if g.phase == "blind_select":
        if "select" not in g.legal_codes():
            return False
        step_public(g, "select")
    return g.phase == "round" and not g.is_terminal()


def play_action(g):
    _, plays = visible_plays(g)
    if not plays:
        return None
    return max(plays, key=lambda x: (x[2], x[1], -int(x[0].split()[1]).bit_count()))[0]


def budget_policy(g, lookahead=0):
    o, plays = visible_plays(g)
    if not plays:
        return None
    best = max(plays, key=lambda x: (x[2], x[1], -int(x[0].split()[1]).bit_count()))
    hands = max(1, int(round(float(o["glob_f"][5]) * 5)))
    discards = int(round(float(o["glob_f"][6]) * 5))
    remaining = max(0.0, g.blind_chips - g.chips)
    if not lookahead or discards <= 0 or best[2] >= 1 or best[1] * hands >= remaining:
        return best[0]
    # Compare discard candidates under independent, common public futures.
    # This is only the reference used to estimate capacity, not the deployed agent.
    ds = [c for c in candidates(g, o) if c.startswith("discard ")]
    if not ds:
        return best[0]
    key = public_key(g)
    expected = []
    for a in ds:
        gains = []
        for w in range(lookahead):
            v = g.clone()
            v.resample_hidden(f"CAPD{key[:20]}{w}")
            step_public(v, a)
            if v.phase != "round" or v.is_terminal():
                continue
            _, ps = visible_plays(v)
            if ps:
                gains.append(max(x[1] for x in ps))
        if gains:
            expected.append((float(np.mean(gains)), a))
    if expected:
        value, action = max(expected)
        if value > best[1]:
            return action
    return best[0]


def round_rollout(root, world, action=None, lookahead=0):
    g = root.clone()
    g.resample_hidden(world)
    if action is not None:
        if action not in set(g.legal_codes()):
            return None
        step_public(g, action)
    if not enter_round(g):
        return None
    target = max(1.0, g.blind_chips)
    initial = g.chips
    old = g.blinds_cleared
    o, plays = visible_plays(g)
    if not plays:
        return None
    budget = int(round(float(o["glob_f"][5]) * 5))
    d_budget = int(round(float(o["glob_f"][6]) * 5))
    peak = max(x[1] for x in plays)
    first_peak = peak
    total = initial
    steps = 0
    hands_used = discards_used = 0
    while g.phase == "round" and not g.is_terminal() and g.blinds_cleared == old:
        o, ps = visible_plays(g)
        if ps:
            peak = max(peak, max(x[1] for x in ps))
        move = budget_policy(g, lookahead)
        if move is None:
            return None
        hands_used += move.startswith("play ")
        discards_used += move.startswith("discard ")
        step_public(g, move)
        steps += 1
        total = max(total, g.chips)
        if steps > budget + d_budget + 8:
            return None  # unresolved, never labeled a loss
    clear = bool(g.blinds_cleared > old or g.run_won)
    # Round end resets score in some paths; clear still proves at least the target.
    if clear:
        total = max(total, target)
    return dict(
        clear=clear,
        ratio=total / target,
        first_peak=first_peak / target,
        peak=peak / target,
        repeat_ratio=(initial + first_peak * budget) / target,
        hands=budget,
        discards=d_budget,
        used_hands=hands_used,
        used_discards=discards_used,
    )


def estimate(root, worlds, action=None, lookahead=0):
    data = [round_rollout(root, w, action, lookahead) for w in worlds]
    valid = [r for r in data if r is not None]
    if not valid:
        return None, data
    p = float(np.mean([r["clear"] for r in valid]))
    ratios = np.asarray([r["ratio"] for r in valid])
    peak = np.asarray([r["peak"] for r in valid])
    # Wilson interval only on valid native trials; report rejected worlds separately.
    n = len(valid)
    z = 1.96
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(
        n=n,
        invalid=len(data) - n,
        clear=p,
        ci=[max(0.0, mid - rad), min(1.0, mid + rad)],
        ratio_mean=float(ratios.mean()),
        ratio_q10=float(np.quantile(ratios, 0.1)),
        ratio_q50=float(np.quantile(ratios, 0.5)),
        ratio_q90=float(np.quantile(ratios, 0.9)),
        sampled_best_hand=float(peak.max()),
        repeat_clear=float(np.mean([r["repeat_ratio"] >= 1 for r in valid])),
        hands=valid[0]["hands"],
        discards=valid[0]["discards"],
    ), data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=5)
    p.add_argument("--worlds", type=int, default=24)
    p.add_argument("--out", default="capacity_budget_result.json")
    args = p.parse_args()
    start = time.monotonic()
    rows = []
    # Matched literal seeds: all decks, own native games, no weights.
    for k in range(args.roots):
        for deck in sim.backs():
            g = sim.Game(f"CAPACITY{k:04}", deck, 8)
            before = public_key(g)
            # Current visible phase and legal observations must not change when re-dealt.
            v = g.clone()
            v.resample_hidden("capacity-invariance")
            if public_key(v) != before:
                raise RuntimeError("hidden resample changed actor state")
            worlds = [f"CB{k:04}D{w:03}" for w in range(args.worlds)]
            held = [f"CB{k:04}H{w:03}" for w in range(args.worlds)]
            base, _ = estimate(g, worlds, lookahead=0)
            adaptive, _ = estimate(g, worlds, lookahead=3)
            independent, _ = estimate(g, held, lookahead=3)
            if base is None or adaptive is None or independent is None:
                continue
            rows.append(dict(deck=deck, seed=k, play_only=base, discard_aware=adaptive, held=independent))
        print(json.dumps(dict(roots=len(rows), seconds=round(time.monotonic() - start, 1))), flush=True)
    Path(args.out).write_text(json.dumps(rows))
    for name in ("play_only", "discard_aware"):
        pred = np.asarray([r[name]["clear"] for r in rows])
        repeat = np.asarray([r[name]["repeat_clear"] for r in rows])
        actual = np.asarray([r["held"]["clear"] for r in rows])
        print(
            name,
            "mean p",
            pred.mean(),
            "held",
            actual.mean(),
            "actual multi-round MAE",
            np.abs(pred - actual).mean(),
            "repeat MAE",
            np.abs(repeat - actual).mean(),
        )
    for d in ("b_black", "b_red", "b_plasma", "b_nebula"):
        q = [r for r in rows if r["deck"] == d]
        print(
            d,
            {
                k: round(float(np.mean([r["discard_aware"][k] for r in q])), 3)
                for k in ("clear", "repeat_clear", "ratio_mean", "sampled_best_hand", "hands")
            },
        )


if __name__ == "__main__":
    main()
