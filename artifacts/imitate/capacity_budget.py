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
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import antezero_sim as sim
import numpy as np

# Structural hand availability: exact public multivariate hypergeometric
# probabilities. These describe attainable ingredients, not hand score or
# win probability. The native budget evaluator below accounts for actual
# hands/discards, restrictions, modifiers and scoring.
HAND_CHANCES = (
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Four of a Kind",
    "Five of a Kind",
    "Full House",
    "Straight",
    "Flush",
)


def _straight_chance(pop, draws, length, shortcut):
    # Fix the Ace count once, let it enter both ends of rank traversal.
    def advance(run, gap, found, present):
        if present:
            run += 1
            return min(length, run), False, found or run >= length
        if shortcut and not gap:
            return run, True, found
        return 0, False, found

    stone = pop[13] if len(pop) > 13 else 0
    success = 0
    for ace in range(min(pop[12], draws) + 1):
        states = {(ace, int(ace > 0), False, False): math.comb(pop[12], ace)}
        for count in pop[:12]:
            next_states = defaultdict(int)
            weights = [math.comb(count, k) for k in range(min(count, draws) + 1)]
            for (n, run, gap, found), mass in states.items():
                for k, w in enumerate(weights[: draws - n + 1]):
                    new = advance(run, gap, found, k > 0)
                    next_states[(n + k, *new)] += mass * w
            states = next_states
        for (n, run, gap, found), mass in states.items():
            missing = draws - n
            if 0 <= missing <= stone and advance(run, gap, found, ace > 0)[2]:
                success += mass * math.comb(stone, missing)
    return success / math.comb(sum(pop), draws)


@lru_cache(maxsize=1024)
def _rank_chances(population, draws, four_fingers=False, shortcut=False):
    denom = math.comb(sum(population), draws)
    # Count ways by total draws, number of distinct pairs (capped at two)
    # and largest multiplicity (capped at five).
    states = {(0, 0, 0): 1}
    for i, count in enumerate(population):
        next_states = defaultdict(int)
        weights = [math.comb(count, k) for k in range(min(count, draws) + 1)]
        for (n, pairs, largest), mass in states.items():
            for k, w in enumerate(weights[: draws - n + 1]):
                p = min(2, pairs + int(k >= 2)) if i < 13 else pairs
                m = max(largest, min(5, k)) if i < 13 else largest
                next_states[(n + k, p, m)] += mass * w
        states = next_states
    out = [0] * 6
    for (n, p, m), mass in states.items():
        if n != draws:
            continue
        for i, ok in enumerate((p >= 1, p >= 2, m >= 3, m >= 4, m >= 5, m >= 3 and p >= 2)):
            if ok:
                out[i] += mass
    return (*[x / denom for x in out], _straight_chance(population, draws, 4 if four_fingers else 5, shortcut))


@lru_cache(maxsize=1024)
def _flush_chance(population, draws, length=5):
    # Count complement: no suit reaches the required threshold. Membership
    # masks allow Wild and Smeared overlaps without double-counting.
    states = {(0, 0, 0, 0, 0): 1}
    for mask, count in enumerate(population):
        if not count:
            continue
        next_states = defaultdict(int)
        weights = [math.comb(count, k) for k in range(min(count, draws) + 1)]
        for (n, *suits), mass in states.items():
            for k, w in enumerate(weights[: draws - n + 1]):
                new = tuple(s + k if mask & (1 << i) else s for i, s in enumerate(suits))
                if max(new) < length:
                    next_states[(n + k, *new)] += mass * w
        states = next_states
    denom = math.comb(sum(population), draws)
    no_flush = sum(m for state, m in states.items() if state[0] == draws)
    return (denom - no_flush) / denom


@lru_cache(maxsize=4)
def _straight_patterns(length, shortcut):
    from itertools import combinations

    patterns = set()
    for seq in combinations(range(14), length):
        if seq[0] == 0 and seq[-1] == 13:
            continue  # never count Ace twice
        if any(b - a > (2 if shortcut else 1) for a, b in zip(seq, seq[1:])):
            continue
        patterns.add(tuple(12 if p == 0 else p - 1 for p in seq))
    return tuple(patterns)


def _joint_perfect(ranks, suited, draws, four, shortcut):
    """Whether a perfect nominal draw could contain each joint hand pattern."""
    length = 4 if four else 5
    flush_five = flush_house = straight_flush = False
    for suit in suited:
        if draws >= 5:
            flush_five |= any(ranks[r] >= 5 and suit[r] >= length for r in range(13))
            flush_house |= any(
                r != p and ranks[r] >= 3 and ranks[p] >= 2 and min(3, suit[r]) + min(2, suit[p]) >= length
                for r in range(13)
                for p in range(13)
            )
        if draws >= length:
            for seq in _straight_patterns(length, shortcut):
                if not all(ranks[r] for r in seq):
                    continue
                matches = sum(suit[r] > 0 for r in seq)
                if matches == length or (four and draws >= 5 and matches >= 3 and sum(suit) >= 4):
                    straight_flush = True
                    break
    return {"Flush Five": bool(flush_five), "Flush House": bool(flush_house), "Straight Flush": bool(straight_flush)}


def structural_chances(game):
    """Nominal full-deck draw opportunities using only public inventory.

    The deck view already aggregates hidden hand/discard identities; count
    only visible hand tokens separately. This models a nominal draw from the
    complete deck at the current hand size, not actual immediate availability.
    Refuse incomplete inventory or concealed Jokers. The native budget
    preview handles actual remaining resources and pending tag/boss effects.
    """
    if game.is_terminal():
        return None
    o = game.encode(deck_tokens=True, play_candidates=0, build_previews=False, order_gain=False)
    ints, floats = o["tok_i"], o["tok_f"]
    public_cards = np.isin(ints[:, 0], (11, 12)) | ((ints[:, 0] == 1) & (floats[:, 1] == 0))
    cards = ints[public_cards]
    card_feats = floats[public_cards]
    if len(cards) != round(float(o["glob_f"][20]) * 52):
        return None
    jokers = ints[ints[:, 0] == 2, 1]
    jf = floats[ints[:, 0] == 2]
    if jf[:, 1].any():
        return None
    # Factored native center ids = 2 + static Joker enum indices from the
    # pinned simulator. Active/un-debuffed flags match Areas::eval_flags.
    active = set(jokers[jf[:, 0] == 0])
    four, shortcut, smeared = (i in active for i in (19, 70, 114))
    ranks = [0] * 14
    suits = [0] * 16
    suited = [[0] * 13 for _ in range(4)]
    for card, feat in zip(cards, card_feats, strict=True):
        suit, rank, enhancement = map(int, card[2:5])
        ranks[rank - 2 if 2 <= rank <= 14 else 13] += 1
        if not suit or enhancement == 6:
            membership = 0
        elif enhancement == 3 and not feat[0]:
            membership = 15
        elif smeared:
            membership = 5 if suit in (1, 3) else 10
        else:
            membership = 1 << (suit - 1)
        suits[membership] += 1
        if 2 <= rank <= 14:
            for i in range(4):
                suited[i][rank - 2] += int(bool(membership & (1 << i)))
    draws = min(len(cards), max(0, int(float(o["glob_f"][9]) * 10 + 1e-5)))
    pr = _rank_chances(tuple(ranks), draws, four, shortcut)
    pf = _flush_chance(tuple(suits), draws, 4 if four else 5)
    marginal = dict(zip(HAND_CHANCES, (*pr, pf), strict=True))
    possible = {k: v > 0 for k, v in marginal.items()}
    possible.update(_joint_perfect(ranks, suited, draws, four, shortcut))
    possible["High Card"] = draws > 0
    hand_names = (
        "Flush Five",
        "Flush House",
        "Five of a Kind",
        "Straight Flush",
        "Four of a Kind",
        "Full House",
        "Flush",
        "Straight",
        "Three of a Kind",
        "Two Pair",
        "Pair",
        "High Card",
    )
    hand_rows = np.flatnonzero(ints[:, 0] == 10)
    if len(hand_rows) != len(hand_names):
        return None
    # Native hand-level tokens expose log1p(base chips/mult); not Joker power.
    base_log = {}
    for i in hand_rows:
        name = hand_names[int(ints[i, 7])]
        chips, mult = np.expm1(np.maximum(floats[i, 1:3], 0))
        base_log[name] = float(np.log1p(chips * mult))
    return {"marginal": marginal, "perfect_draw_possible": possible, "base_log_score": base_log}


STRUCTURE_NAMES = (
    tuple("hand availability " + h for h in HAND_CHANCES)
    + tuple("hand level potential " + h for h in HAND_CHANCES)
    + tuple("perfect draw potential " + h for h in ("Flush Five", "Flush House", "Straight Flush", "High Card"))
)


def structure_vector(game):
    x = structural_chances(game)
    if x is None:
        return None
    m, p, b = x["marginal"], x["perfect_draw_possible"], x["base_log_score"]
    return np.array(
        [m[h] for h in HAND_CHANCES]
        + [m[h] * b[h] / 10 for h in HAND_CHANCES]
        + [p[h] * b[h] / 10 for h in ("Flush Five", "Flush House", "Straight Flush", "High Card")],
        dtype=np.float32,
    )


def expected_structure_delta(game, commands, worlds=4):
    """Public long-term action effects, averaged over common sampled futures.

    Incomplete or unexecutable worlds are reported through valid fraction, not
    fake zero-valued outcomes. This is complementary to native blind capacity.
    Commands preserve order (e.g., move source card before Death).
    """
    base = structure_vector(game)
    if base is None or commands is None or worlds < 1:
        return np.zeros(len(STRUCTURE_NAMES) + 1, np.float32)
    values = []
    for i in range(worlds):
        v = game.clone()
        v.resample_hidden(f"STRUCTURE-WORLD-{i}")
        visible = structure_vector(v)
        if visible is None or not np.array_equal(base, visible):
            raise RuntimeError("public structural features changed under hidden resampling")
        legal = True
        for action in commands:
            if action not in set(v.legal_codes()):
                legal = False
                break
            step_public(v, action)
        if legal:
            after = structure_vector(v)
            if after is not None:
                values.append(after - base)
    if not values:
        return np.zeros(len(STRUCTURE_NAMES) + 1, np.float32)
    return np.concatenate(([len(values) / worlds], np.mean(values, axis=0))).astype(np.float32)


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
