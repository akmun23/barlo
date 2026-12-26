"""Native exact batched score outcomes for Joker/card-order puzzles.

Input move sequences are chosen by the caller using visible state and legality.
Preserve the caller's independent hidden-world reseed and candidate ordering.
"""

from itertools import permutations

import numpy as np


def discover_ordered(world, joker_moves, hand_plans):
    """Return chip gain, blind clear, cash gain and immediate loss arrays [J,H]."""
    a = world.exact_ordered_play_outcomes(joker_moves, hand_plans)
    return a[:, :, 0], a[:, :, 1].astype(bool), a[:, :, 2], a[:, :, 3].astype(bool)


def hand_plan(cards):
    """(hand moves, card mask) that play these hand slots in exactly this order."""
    full, moves = list(range(24)), []
    want = full.copy()
    for slot, card in zip(sorted(cards), cards, strict=True):
        want[slot] = card
    for to, card in enumerate(want):
        at = full.index(card)
        if at != to:
            moves.append((at, to))
            full.insert(to, full.pop(at))
    return moves, sum(1 << c for c in cards)


def actor_hand_plan(picks, forced=()):
    """The exact V19 BalEnv hs_order_play moves, not just equivalent played order.

    Locked positions enter the actor first, in physical slot order. Successor
    explicit-forced PLAY passes the whole selected order as picks and no forced
    argument. This helper validates the move/mask only; the native declared-hand
    rules still decide legality.
    """
    order = (*sorted(forced), *picks)
    if not 1 <= len(order) <= 5 or len(set(order)) != len(order) or any(not 0 <= p < 24 for p in order):
        raise ValueError("invalid ordered hand selection")
    current, moves = list(range(24)), []
    for left, right in zip(order, order[1:], strict=False):
        src, dst = current.index(right), current.index(left)
        if src < dst:
            moves.append((src, dst))
            current.insert(dst, current.pop(src))
    return moves, sum(1 << current.index(p) for p in order)


def actor_death_plan(picks, forced=()):
    """Native Death reorder, preserving source and converting target.

    Pass forced separately only for the historical implicit-lock contract;
    successor picks contain the locked slot in the requested direction.
    """
    order = (*sorted(forced), *picks)
    if len(order) != 2 or len(set(order)) != 2 or any(not 0 <= p < 24 for p in order):
        raise ValueError("invalid directed Death targets")
    src, dst = order
    if src < dst:
        return [(k, k + 1) for k in reversed(range(src, dst))], (1 << src) | (1 << (src + 1))
    return [], (1 << src) | (1 << dst)


def atomic_reorder_plan(n, picks, width):
    """Front-prefix permutation contract shared with BalEnv::reorder_jokers.

    Width is the *explicit native contract*, never inferred from old examples.
    The remaining original slots keep their order. Full-width n permits all n!.
    """
    if not 2 <= n <= 24 or not 1 <= width <= 24 or len(picks) != min(n, width):
        raise ValueError("invalid actor row or pointer length")
    if len(set(picks)) != len(picks) or any(not 0 <= p < n for p in picks):
        raise ValueError("invalid Joker slot or duplicate")
    current, moves = list(range(n)), []
    for to, slot in enumerate(picks):
        src = current.index(slot)
        if src != to:
            moves.append((src, to))
            current.insert(to, current.pop(src))
    return moves, tuple(current)


def successor_selection_limits(native):
    """Future isolated native schema must declare both widths; fail closed on V19."""
    if not hasattr(native, "balatro_selection_limits"):
        raise ValueError("native full-order selection contract missing")
    hand, joker_order, hand_order = native.balatro_selection_limits()
    if (hand, joker_order, hand_order) != (5, 20, 24):
        raise ValueError("unqualified full-order selection contract")
    return hand, joker_order, hand_order


def required_pick_rule(eligible, required, chosen, lo, hi):
    """Ordered-target prefix invariant: reserve slots for mandatory cards.

    This is the non-declared native Death rule. For PLAY, apply the equivalent
    required-slot inclusion to the declared-hand core evaluated on chosen|required.
    """
    if required & ~eligible or chosen & ~eligible or not 0 <= lo <= hi:
        raise ValueError("bad selection contract")
    remaining = hi - chosen.bit_count()
    missing = required & ~chosen
    n = missing.bit_count()
    if remaining <= 0 or n > remaining:
        cards = 0
    elif n == remaining:
        cards = missing
    else:
        cards = eligible & ~chosen
    return cards, remaining >= 0 and chosen.bit_count() >= lo and missing == 0


def play_orders(worlds, orders, forced=()):
    """[world, order, (chips, clears, cash, loss)] of the same cards played in different orders.

    A boss can force cards: they are played first and are not listed in the picks.
    """
    plans = [hand_plan((*forced, *c)) for c in orders]
    return np.stack([g.exact_ordered_play_outcomes([[]], plans, False)[0] for g in worlds])


def better_order(worlds, cards, need, forced=()):
    """The order of these cards that beats the given one in every world, or the given one if there is none."""
    if len(cards) < 2:
        return tuple(cards)
    orders = [tuple(cards), *(c for c in permutations(sorted(cards)) if c != tuple(cards))]
    got = play_orders(worlds, orders, forced)
    value = np.where(got[:, :, 1] > 0, need, np.minimum(got[:, :, 0], need))
    sure = (value > value[:, :1]).all(0)
    return orders[int(np.argmax(np.where(sure, value.mean(0), -np.inf)))] if sure.any() else orders[0]
