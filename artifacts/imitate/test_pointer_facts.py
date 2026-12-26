"""The engine's facts for the pointer network are the ones worked out on tensors: legal picks, hand, plays, orders."""
import numpy as np
import pytest
import successor_actor as s
import torch
from antezero_agent.models import hand_select as hs
from computed import step_features


def random_rows(rng, n):
    """Hands that make every declared hand reachable: few ranks and suits, wild and rankless cards, forced cards."""
    hctx = np.zeros((n, 32), np.int32)
    size = rng.integers(1, 13, n)
    for i in range(n):
        lo = rng.integers(2, 12)
        rank = rng.integers(lo, min(15, lo + rng.integers(2, 8)), size[i])
        suit = 16 << rng.integers(0, rng.integers(1, 5), size[i])
        kind = rng.random(size[i])
        word = np.where(kind < 0.08, 256, np.where(kind < 0.16, rank | 15 << 4, rank | suit))
        hctx[i, :size[i]] = word | 1 << 10
        for j in rng.permutation(size[i])[: rng.choice([0, 0, 1, 2])]:
            hctx[i, j] |= 1 << 9
    hctx[:, 24], hctx[:, 25], hctx[:, 28], hctx[:, 29] = size, rng.integers(0, 4, n), 1, 5
    verb = rng.choice([0, 1, 2, 20, 32, *range(21, 32)], n).astype(np.int32)
    whole = np.isin(verb, (20, 32)) & (size >= 2)
    verb[np.isin(verb, (20, 32)) & ~whole] = 1
    bits = (1 << size) - 1
    spec = np.stack([np.where(whole, size, 1), np.where(whole, size, rng.integers(1, 6, n)), bits], 1).astype(np.int32)
    spec[(verb == 0) | ((verb >= 21) & (verb < 32)), 1] = 5
    plays = np.where(rng.random((n, s.PLAYS)) < 0.8, rng.integers(1, bits[:, None] + 1, (n, s.PLAYS)), -1).astype(np.int32)
    values = rng.integers(0, 9, (n, s.PLAYS, 2)).astype(np.float32) / 8 * (plays >= 0)[..., None]
    picks = np.full((n, s.PROPOSALS, s.WIDTH), -1, np.int32)
    valid, selector = np.zeros((n, s.PROPOSALS), bool), np.full((n, s.PROPOSALS), -1, np.int32)
    for i in np.flatnonzero(whole):
        first = rng.permutation(size[i])
        for j in range(rng.integers(0, s.PROPOSALS + 1)):
            keep = rng.integers(0, size[i] + 1)
            picks[i, j, :size[i]] = np.r_[first[:keep], rng.permutation(first[keep:])]
            valid[i, j], selector[i, j] = True, rng.choice([20, 32])
    features = rng.integers(-3, 4, (n, s.PROPOSALS, s.ORDER_FEATURES)).astype(np.float32) * valid[..., None]
    return verb, spec, hctx, plays, values, picks, features, valid, selector


@pytest.mark.parametrize("seed", range(6))
def test_native_facts_match_the_tensor_rules(seed):
    rng, n = np.random.default_rng(seed), 1500
    rows = random_rows(rng, n)
    verb, spec, hctx, plays, values, order_picks, order_features, order_valid, order_selector = rows
    vi, (lo, hi, bits), ctx = torch.from_numpy(verb).long(), torch.from_numpy(spec).long().unbind(1), torch.from_numpy(hctx).long()
    target = torch.where(vi == 0, 12, torch.where((vi >= 21) & (vi < 32), vi - 21, -1))
    declared = torch.where(target >= 0)[0]
    masker = hs.HandMasker(ctx[declared], target[declared], boss=True, ctx_host=hctx)
    eligible = ((bits[:, None] >> torch.arange(s.WIDTH)) & 1).bool()
    reorder = (vi == s.JOKER_SELECTOR) | (vi == s.HAND_SELECTOR)
    required = ((ctx[:, :s.WIDTH] >> 9) & 1).bool() & eligible & ~reorder[:, None]
    forced = torch.from_numpy((((hctx[:, :s.WIDTH] >> 9) & 1) << np.arange(s.WIDTH)).sum(1).astype(np.int32))
    play, toss = (target >= 0).float(), (vi == 1).float()
    prep = s.public_hand_info(ctx)
    picks, done = np.full((n, s.WIDTH), -1, np.int32), np.zeros(n, bool)
    chosen, seen = torch.zeros(n, s.WIDTH, dtype=torch.bool), 0
    for k in range(13):
        allow, leads, orders, hand = s.pointer_facts(k, *rows, picks, done)
        want = s.allowed(chosen, torch.from_numpy(done), lo, hi, eligible, required, masker, declared)
        assert np.array_equal(allow, want.numpy())
        table = step_features(chosen[:, None], forced, torch.from_numpy(plays), *torch.from_numpy(values).unbind(2), play, toss)
        assert np.array_equal(leads, table[:, 0].numpy())
        shown = s.public_hand_type(chosen, prep).numpy()
        assert np.array_equal(hand, np.where((play + toss).numpy() > 0, shown, -1))
        match = torch.from_numpy(order_valid) & (torch.from_numpy(order_selector) == vi[:, None])
        best = s.prefix_features(torch.from_numpy(order_picks).long(), torch.from_numpy(order_features), match,
                                 torch.from_numpy(picks[:, :k]).long())
        assert np.array_equal(orders, best.numpy() * reorder.numpy()[:, None, None])
        seen += int(allow.any(1).sum())
        # Any legal next pick; a row with none left stays as it is.
        weight = rng.random(allow.shape) * allow
        p = np.where(allow.any(1), weight.argmax(1), s.WIDTH)
        card = ~done & (p < s.WIDTH)
        picks[:, k] = np.where(card, p, -1)
        chosen[np.flatnonzero(card), p[card]] = True
        done |= p == s.WIDTH
    assert seen > 5 * n


def test_native_facts_refuse_bad_input():
    rows = random_rows(np.random.default_rng(0), 3)
    picks, done = np.full((3, s.WIDTH), -1, np.int32), np.zeros(3, bool)
    with pytest.raises(ValueError, match="more picks"):
        s.pointer_facts(s.WIDTH + 1, *rows, picks, done)
    with pytest.raises(ValueError, match="selection verb"):
        s.pointer_facts(0, rows[0] + 40, *rows[1:], picks, done)
    picks[0, 0] = s.WIDTH
    with pytest.raises(ValueError, match="past the last card"):
        s.pointer_facts(1, *rows, picks, done)
