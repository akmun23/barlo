"""Run with `. artifacts/computed/env.sh` first; uses the CPU only."""

import itertools

import experiment_multihorizon as mh
import numpy as np
import pytest
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv
from computed import Buffers, Computed, choose, forward, load_policy, on_device
from imitate import FAMILY
from puzzle_rollout_compute import action_logp
from selfplay import evaluate, spec_rows

DEV = torch.device("cpu")


@pytest.fixture(scope="module")
def world():
    """96 lanes some way into random games, with the General policy and an untrained computed part."""
    env = BalatroVecEnv(96, threads=2, **mh.options())
    seen, live = Buffers(env._core, 96), np.ones(96, np.uint8)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    for i in range(96):
        env.set_deck(i, DECKS[i % 15], 8)
    env._core.reset_active(np.arange(96, dtype=np.uint64) + 61_900_000_000, live, *buf)
    m, _ = load_policy(mh.MODEL, env.groups)
    m.eval()
    torch.manual_seed(0)
    now = lambda: [np.concatenate(buf[:2], 1), *map(np.copy, buf[2:]), *seen.rows(live, slice(None))]  # noqa: E731
    for _ in range(25):
        z = now()
        a, pk, _ = draw(m, z)
        info = env._core.step_active(a.numpy().astype(np.int32), pk.numpy().astype(np.int32), live, *buf)
        assert not info["illegal"].any()
        over = (info["terminated"] | info["truncated"]).astype(np.uint8)
        if over.any():
            env._core.reset_active(np.arange(96, dtype=np.uint64) + 61_900_001_000, over, *buf)
    return m, now()


@torch.no_grad()
def draw(m, z):
    x = torch.from_numpy(z[0])
    c = on_device(DEV, z[4:], z[3])
    o = forward(m, x, z[0], c, False)
    la = action_logp(m, o[0], o[3].float(), torch.from_numpy(z[1]).bool())
    a = torch.distributions.Categorical(logits=la).sample()
    logp = la.gather(1, a[:, None])[:, 0]
    pk = torch.full((len(a), 5), -1)
    r, vi, lo, hi, el = spec_rows(m, a, torch.from_numpy(z[2]))
    if not len(r):
        return a, pk, logp
    pk[r], e = choose(
        [m], [1.0], [o], c, r, a[r], vi[r], lo[r], hi[r], el[r], torch.from_numpy(z[3]).long()[r], z[3], sample=True
    )
    return a, pk, logp.index_add(0, r, e)


def test_critic_split_does_not_correlate_with_sequential_deck_order():
    from own_value_pretrain import partition

    for deck in range(15):
        assert {partition(77_000_000_000 + i) for i in range(deck, 3600, 15)} == set(range(5))


def test_terminal_advantages_preserve_long_horizon_and_reset_boundary():
    from selfplay_own import terminal_advantages

    values = np.full((65, 3), 0.5, np.float32)
    won = np.zeros((64, 3), np.float32)
    end = np.zeros((64, 3), bool)
    won[63, 0] = 1
    end[63, 0] = end[31, 1] = True
    values[-1, 2] = 0.8
    advantage = terminal_advantages(values, won, end)
    assert np.allclose(advantage[:, 0], 0.5)
    assert np.allclose(advantage[:32, 1], -0.5)
    assert np.allclose(advantage[32:, 1], 0.0)
    assert np.allclose(advantage[:, 2], 0.3)


def test_cpu_computed_does_not_mutate_public_fool_feature():
    from computed import COLS, FOOL, GLOB, PLAYS, ROWS

    comp = [
        np.zeros((2, GLOB), np.float32),
        np.zeros((2, ROWS, COLS), np.float32),
        np.zeros((2, PLAYS), np.int32),
        np.zeros((2, PLAYS, 2), np.float32),
    ]
    comp[0][:, FOOL] = [4, 7]
    result = on_device(DEV, comp, np.zeros((2, 24), np.int32))
    assert result["fool"].tolist() == [4, 7]
    assert result["glob"][:, FOOL].tolist() == [0, 0]
    assert comp[0][:, FOOL].tolist() == [4, 7]


def test_untrained_layers_change_nothing(world):
    m, z = world
    x, c = torch.from_numpy(z[0]), on_device(DEV, z[4:], z[3])
    with torch.no_grad():
        a = forward(m, x, z[0], c, False)
        m.computed = Computed(m.d)
        b = forward(m, x, z[0], c, False)
        del m.computed
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_stored_moves_keep_their_probability(world, monkeypatch):
    m, z = world
    a, pk, lp = draw(m, z)
    monkeypatch.setattr("selfplay.forward", lambda m, x, obs, c: forward(m, x, obs, c, False))
    with torch.no_grad():
        new, ent, _ = evaluate(m, DEV, z, a.numpy(), pk.numpy())
    assert (pk[:, 1] >= 0).sum() > 10 and torch.allclose(new, lp, atol=1e-3) and (ent >= -1e-4).all()


@torch.no_grad()
def test_a_set_of_cards_counts_every_order(world):
    m, z = world
    toss = ACTIONS.index("DISCARD")
    i = np.flatnonzero(z[1][:, toss])[:1]
    assert len(i)
    z, orders = [np.repeat(q[i], 6, 0) for q in z], np.array([[*p, -1, -1] for p in itertools.permutations((0, 2, 3))])
    c, a = on_device(DEV, z[4:], z[3]), torch.full((6,), toss)
    o = forward(m, torch.from_numpy(z[0]), z[0], c, False)
    r, vi, lo, hi, el = spec_rows(m, a, torch.from_numpy(z[2]))

    def pick(free):
        return choose(
            [m],
            [1.0],
            [o],
            c,
            r,
            a,
            vi,
            lo,
            hi,
            el,
            torch.from_numpy(z[3]).long(),
            z[3],
            order=torch.from_numpy(orders),
            free=free,
        )[0]

    each, whole = pick(None), pick(torch.ones(6, dtype=torch.bool))
    # The set loss counts, step by step, every card of the set: more than the order it follows, and the same for all orders.
    assert (
        (whole >= each.min() - 1e-4).all()
        and torch.allclose(whole, whole[:1].expand(6), atol=1e-4)
        and (whole <= 1e-4).all()
    )


def test_computed_values_are_finite_and_scores_are_shown_in_hands(world):
    _, z = world
    glob, items, _, values = z[4:]
    assert all(np.isfinite(q).all() for q in (glob, items, values))
    assert values[z[1][:, FAMILY == 0].any(1)].any((1, 2)).all()


def test_direct_scoring_adapter_zero_preserves_existing_tokens():
    from computed import DIRECT_SIZE, GLOB, ROWS, DirectScoring

    m = Computed(16)
    with torch.no_grad():
        m.glob[-1].weight.fill_(0.07)
        m.item[-1].weight.fill_(0.03)
    seq = torch.zeros(2, ROWS + 4, 16)
    present = torch.ones(2, ROWS, dtype=torch.bool)
    ctx = dict(glob=torch.ones(2, GLOB), items=torch.ones(2, ROWS, 4), fool=torch.zeros(2, dtype=torch.long))
    before = m.tokens(seq, present, ctx).detach()
    m.direct = DirectScoring(16)
    ctx["direct"] = torch.ones(2, DIRECT_SIZE)
    after = m.tokens(seq, present, ctx)
    assert torch.equal(before, after)
    after.sum().backward()
    assert m.direct.glob.weight.grad.abs().sum() > 0 and m.direct.item.weight.grad.abs().sum() > 0


def test_action_residual_zero_and_masks():
    from types import SimpleNamespace

    from computed import GLOB, ActionResidual

    model = SimpleNamespace(actions=["PLAY", "PLAY_PAIR", "DISCARD", "BUY_0"], part=lambda x, _: x[:, None])
    residual = ActionResidual()
    obs = torch.ones(2, 20)
    ctx = {"glob": torch.ones(2, GLOB)}
    ctx["glob"][1, 0] = 0  # no valid round preview
    assert torch.equal(residual.action_logits(model, obs, ctx), torch.zeros(2, 4))
    with torch.no_grad():
        residual.play.weight.fill_(1.0)
    logits = residual.action_logits(model, obs, ctx)
    assert logits[0, 0] == logits[0, 1] == -logits[0, 2] > 0
    assert logits[0, 3] == 0 and not logits[1].any()
    logits[0, 0].backward()
    assert residual.play.weight.grad.abs().sum() > 0
