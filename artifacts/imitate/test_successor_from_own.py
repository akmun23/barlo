"""The model carried onto the engine decides exactly like its source, in real games."""
import copy

import experiment_multihorizon as mh
import numpy as np
import pytest
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from antezero_agent.models import _make
from computed import Computed, greedy
from puzzle_rollout_compute import host_token_lengths
from successor_from_own import GROWN, convert

CONFIG = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])


@pytest.fixture(scope="module")
def games():
    env = BalatroVecEnv(15, threads=2, **exact.exact_options(mh.options()))
    yield env
    env.close()


def source_model(env):
    """A model of the trained layout with random weights everywhere, so nothing agrees by being zero."""
    torch.manual_seed(3)
    model = _make(CONFIG, env.groups)
    model.computed = Computed(model.d)
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=.02)
    state = {k: v[:-1].clone() if k in GROWN else v.clone() for k, v in model.state_dict().items()}
    return model.float().eval(), state


def test_same_moves_as_source(games):
    env = games
    old, state = source_model(env)
    # The old layout has no REORDER_HAND: hide it from the source by its mask.
    new = convert(state, CONFIG, env.groups).float().eval()
    core, seen = env._core, exact.Buffers(env._core, env.n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    for i, deck in enumerate(DECKS):
        env.set_deck(i, deck, 8)
    compared = picked = 0
    for batch in range(4):
        live = np.ones(env.n, np.uint8)
        core.reset_active(np.arange(env.n, dtype=np.uint64) + 91_000_000_000 + 100 * batch, live, *buf)
        for _ in range(60):
            on = np.flatnonzero(live)
            if not len(on):
                break
            b = [z[on] for z in buf]
            try:
                packet = seen.rows(live, on)
            except exact.UnsupportedPublicEvidence as e:
                live[[i for i, _ in e.details]] = 0
                continue
            a, p, *_ = exact.actor(new, "cpu", *b, packet)
            a, p = a.numpy().astype(np.int32), p.numpy().astype(np.int32)
            mask = b[2].copy()
            mask[:, exact.HAND_ACTION] = 0
            few = b[3][:, exact.JOKER_SELECTOR, 1] <= 5  # the old layout ordered at most five Jokers
            with torch.no_grad():
                wa, wp = greedy([old], "cpu", b[0][few], b[1][few], mask[few], b[3][few], b[4][few], [z[few] for z in packet.arrays()[:4]])
            np.testing.assert_array_equal(a[few], wa)
            np.testing.assert_array_equal(p[few, :5], wp)
            compared += few.sum()
            picked += (wp[:, 0] >= 0).sum()
            act, picks = np.full(env.n, -1, np.int32), np.full_like(env._cards, -1)
            act[on], picks[on] = a, p
            info = core.step_active(act, picks, live, *buf)
            assert not info["illegal"][on].any()
            live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
    assert compared > 200 and picked > 50


def test_refuses_other_layouts(games):
    _, state = source_model(games)
    for change in ("glob_head.bias", "center.weight"):
        bad = copy.copy(state)
        bad[change] = bad[change][:-1]
        with pytest.raises(ValueError):
            convert(bad, CONFIG, games.groups)
    with pytest.raises(ValueError, match="lacks"):
        convert({**state, "extra": torch.zeros(1)}, CONFIG, games.groups)


def test_decision_does_not_depend_on_the_batch(games):
    """Bonus-chip cards (Hiker) are tokens of their own; none may be cut off."""
    env = games
    _, state = source_model(env)
    model = convert(state, CONFIG, env.groups).float().eval()
    for i, deck in enumerate(DECKS):
        env.set_deck(i, deck, 8)
    live = np.ones(env.n, np.uint8)
    env._core.reset_active(np.arange(env.n, dtype=np.uint64) + 91_500_000_000, live, env._obs, env._sel, env._masks, env._specs, env._hctx)
    obs = env._obs.copy()
    off, rows, cols = model.g["deck"]
    deck = obs[:, off:off + rows * cols].reshape(env.n, rows, cols)
    for i in range(env.n):  # more raised cards in each next row, so the last is the longest
        held = np.flatnonzero(deck[i, :, 0] > 0)[: 2 * i]
        deck[i, held, 16] += 5
    lens = host_token_lengths(model, obs)
    assert lens[-1] > lens[0] + 20
    x = torch.from_numpy(np.concatenate([obs, env._sel], 1))
    packet = exact.Buffers(env._core, env.n).rows(live, np.arange(env.n))

    def logits(rows):
        part = exact.Packet(*(z[rows] for z in packet.arrays()))
        with torch.no_grad():
            out = exact.successor_forward(model, x[rows], obs[rows], part.device("cpu", env._hctx[rows]))[0]
        return out.masked_fill(~torch.from_numpy(env._masks[rows]).bool(), 0)  # illegal actions are never read

    together = logits(np.arange(env.n))
    alone = torch.cat([logits(np.array([i])) for i in range(env.n)])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)
