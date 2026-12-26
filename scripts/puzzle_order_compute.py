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
