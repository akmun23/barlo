"""The card-pick masks of declared hands (models/hand_select.py) against the rule they stand for: a card may be
picked while the picks can still be completed to the declared hand within five cards."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from antezero_agent.env import ACTIONS, SEL_VERBS, BalatroEnv
from antezero_agent.models import hand_select as HS

REORDER_JOKERS = ACTIONS.index("REORDER_JOKERS")
SINGLE_CHOICES = [ACTIONS.index("CASH_OUT"), ACTIONS.index("SELECT_BLIND")]


def step_recorded(env, action, picks):
    """One step of a recording made when the environment itself took a cash-out or
    a boss blind that was the only way on; both are the player's own steps now.
    It named at most five jokers of an order, the others staying behind them."""
    for only in SINGLE_CHOICES:
        masks = env.action_masks()
        if not masks[action] and masks[only]:
            env.step((only, []))
    if action == REORDER_JOKERS:
        owned = int(env.sel_specs()[SEL_VERBS.index("REORDER_JOKERS")][1])
        picks = [*picks, *(i for i in range(owned) if i not in picks)]
    return env.step((action, picks))


STRAIGHT_FLUSH = 3


def _has_straight_flush(cards, need, sets):
    ranks = sum(1 << (r - 2) for r in {r for r, _ in cards if r})
    return (any(sum(s >> q & 1 for _, s in cards) >= need for q in range(4))
            and any(m & ranks == m for m in sets))


def _completes(picked, rest, need, sets):
    return any(_has_straight_flush(picked + list(more), need, sets)
               for k in range(6 - len(picked)) for more in combinations(rest, k))


def test_straight_flush_picks_match_the_game_rule():
    """With Four Fingers the straight and the flush take four cards each and need not be the same four, so a play
    such as A K Q J of which three are spades, with a fourth spade, is a straight flush."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(400):
        n = int(rng.integers(6, 10))
        ff, sc = int(rng.integers(2)), int(rng.random() < 0.25)
        lo_rank = int(rng.integers(2, 9))
        cards = []
        for _ in range(n):
            kind = rng.random()
            rank = 0 if kind < 0.05 else int(rng.integers(lo_rank, min(14, lo_rank + 5) + 1))
            suit = 0 if kind < 0.05 else 15 if kind < 0.1 else 1 << int(rng.choice(4, p=[0.75, 0.15, 0.05, 0.05]))
            cards.append((rank, suit))
        picked = [int(i) for i in rng.choice(n, int(rng.integers(0, 5)), replace=False)]
        cases.append((cards, ff, sc, picked))
    ctx = np.zeros((len(cases), 32), np.int64)
    chosen = torch.zeros(len(cases), HS.MAX_HAND, dtype=torch.bool)
    for b, (cards, ff, sc, picked) in enumerate(cases):
        ctx[b, :len(cards)] = [r | s << 4 | 1 << 10 for r, s in cards]
        ctx[b, 24], ctx[b, 25], ctx[b, 28], ctx[b, 29] = len(cards), ff | sc << 1, 1, 5
        chosen[b, picked] = True
    masker = HS.HandMasker(torch.from_numpy(ctx), torch.full((len(cases),), STRAIGHT_FLUSH), boss=True, ctx_host=ctx)
    card_ok, stop_ok = masker.card_stop(chosen)
    reached = 0
    for b, (cards, ff, sc, picked) in enumerate(cases):
        need, sets = 5 - ff, HS.straight_mins()[ff * 2 + sc]
        have = [cards[i] for i in picked]
        want = [i not in picked and len(picked) < 5 and _completes(
            have + [cards[i]], [c for j, c in enumerate(cards) if j != i and j not in picked], need, sets)
            for i in range(len(cards))]
        assert card_ok[b, :len(cards)].tolist() == want, (cards, ff, sc, picked)
        assert not card_ok[b, len(cards):].any()
        assert bool(stop_ok[b]) == (len(picked) >= 1 and _has_straight_flush(have, need, sets)), (cards, ff, sc, picked)
        reached += any(want)
    assert reached > 50   # (the cases do reach hands that hold a straight flush)


def test_a_four_fingers_straight_flush_the_env_offers_can_be_picked():
    """A recorded Gold-stake game: with Four Fingers the env offers PLAY_STRAIGHT_FLUSH for a hand whose straight
    and flush share only three cards. The masks must lead to a play the env takes."""
    game = json.loads((Path(__file__).parent / "data" / "four_fingers_straight_flush.json").read_text())
    env = BalatroEnv(deck=game["deck"], stake=8, max_steps=3000, endless_ante=8, disable_softlocks=True,
                     obs_hide_face_down=True, reward_win_log=True, reward_skip_deferred=True)
    env.reset(seed=game["seed"])
    for a, *picks in game["steps"]:
        _, _, term, trunc, info = step_recorded(env, a, picks)
        assert not (info["illegal"] or term or trunc)
    play = ACTIONS.index("PLAY_STRAIGHT_FLUSH")
    assert env.action_masks()[play]
    ctx = env.hand_ctx()[None].astype(np.int64)
    masker = HS.HandMasker(torch.from_numpy(ctx), torch.tensor([STRAIGHT_FLUSH]), boss=True, ctx_host=ctx)
    chosen = torch.zeros(1, HS.MAX_HAND, dtype=torch.bool)
    picks = []
    for _ in range(5):
        card_ok, stop_ok = masker.card_stop(chosen)
        if stop_ok[0]:
            break
        assert card_ok.any()
        picks.append(int(card_ok[0].nonzero()[0]))
        chosen[0, picks[-1]] = True
    _, _, _, _, info = env.step((play, picks))
    assert not info["illegal"] and info["hs_declared"] == STRAIGHT_FLUSH


def test_the_replayed_game_reaches_ante_15_with_a_finite_observation():
    GAME = json.loads((Path(__file__).parent / "data" / "az_0101b_inf_game.json").read_text())
    env = BalatroEnv(deck=GAME["deck"], stake=GAME["stake"], max_steps=GAME["env"]["max_steps"],
                     max_free_actions=GAME["env"]["max_free_actions"], endless_ante=GAME["env"]["endless_ante"],
                     disable_softlocks=GAME["env"]["disable_softlocks"],
                     obs_hide_face_down=GAME["env"]["obs_hide_face_down"], reward_win_log=GAME["env"]["win_log"],
                     reward_skip_deferred=GAME["env"]["reward_skip_deferred"],
                     reward_best_score=GAME["env"]["reward_mode"] == "best_score")
    env.reset(seed=GAME["seed"])
    for a, picks in zip(GAME["acts"], GAME["picks"]):
        o, _, term, trunc, info = step_recorded(env, a, picks)
        assert not info["illegal"] and not term and not trunc
    assert info["ante"] == 15
    assert np.isfinite(env.obs_buffer).all()
    share = float(o["round_ctx"].reshape(-1)[3])
    assert 90 < share < 97, share   # ln(6.1e54) - ln(~1.2e14) = 93.8
