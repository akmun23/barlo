"""Run with `. artifacts/computed/env.sh` first; uses the CPU only."""

import itertools
from types import SimpleNamespace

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
    if len(ACTIONS) != 152:
        pytest.skip("General plays the published 152 actions; this engine has more")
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


def test_public_history_adapter_zero_parity_and_each_public_field():
    from computed import GLOB, PUBLIC_HISTORY_SIZE, ROWS, PublicHistoryAdapter, on_device, public_history_inputs

    class Core:
        def tag_contexts(self, lanes):
            return np.stack([np.arange(96, dtype=np.float32) + lane for lane in lanes])

        def public_history_contexts_v1(self, lanes):
            assert lanes == [3]  # unknown dump history is never read
            return np.stack([np.arange(48, dtype=np.float32) + lane for lane in lanes])

        def public_discard_contexts_v1(self, lanes):
            return np.stack([np.arange(53, dtype=np.float32) + lane for lane in lanes])

    core = Core()
    data = public_history_inputs(core, [3, 5], [True, False])
    assert data.shape == (2, PUBLIC_HISTORY_SIZE)
    assert np.array_equal(data[:, -3:], [[1, 1, 1], [1, 0, 1]])
    assert not data[1, 96:144].any()
    assert data[1, 144:197].any()  # seen discards are current public facts
    assert data[1, :96].any()  # offered tags are still independently visible

    m = Computed(16)
    with torch.no_grad():
        m.glob[-1].weight.fill_(0.07)
        m.item[-1].weight.fill_(0.03)
    seq = torch.zeros(2, ROWS + 4, 16)
    present = torch.ones(2, ROWS, dtype=torch.bool)
    raw = [
        np.ones((2, GLOB), np.float32),
        np.ones((2, ROWS, 4), np.float32),
        np.zeros((2, 64), np.int32),
        np.zeros((2, 64, 2), np.float32),
    ]
    hctx = np.zeros((2, 32), np.int32)
    before = m.tokens(seq, present, on_device("cpu", raw, hctx)).detach()
    m.history = PublicHistoryAdapter(16)
    ctx = on_device("cpu", raw + [data], hctx)
    after = m.tokens(seq, present, ctx)
    assert torch.equal(before, after)
    after.sum().backward()
    assert m.history.proj.weight.grad.abs().sum() > 0
    with torch.no_grad():
        m.history.proj.weight.fill_(1)
        for col in range(PUBLIC_HISTORY_SIZE):
            changed = data.copy()
            changed[0, col] += 1
            q = m.tokens(seq, present, on_device("cpu", raw + [changed], hctx))
            baseline = m.tokens(seq, present, ctx)
            assert torch.allclose(q[0, 1] - baseline[0, 1], torch.ones(16))
            assert torch.equal(q[:, 2:], baseline[:, 2:])
            assert torch.equal(q[1], baseline[1])


def test_order_proposal_ordered_prefix_unknown_stop_and_zero_adapter():
    import order_proposal_features as op

    proposals = torch.tensor([[[0, 1, 2, -1, -1], [1, 0, 2, -1, -1], [0, 2, 1, -1, -1]]])
    f = torch.tensor([[[.3, .1, 0., 0., 0., 0.], [.7, .2, 0., 0., 0., 0.], [.1, 0., 0., 0., 0., 0.]]])
    valid = torch.tensor([[True, True, False]])
    p = op.prefix_features(proposals, f, valid, torch.tensor([[0, 1]]))
    q = op.prefix_features(proposals, f, valid, torch.tensor([[1, 0]]))
    assert p[0, 2, 0] == f[0, 0, 0] and q[0, 2, 0] == f[0, 1, 0]
    assert p[0, 2, -1] == q[0, 2, -1] == 1 and not p[0, 4].any()
    stop = op.prefix_features(proposals, f, valid, torch.tensor([[0, 1, 2]]))
    assert stop[0, op.MAX_HAND, -1] == 1
    assert not op.prefix_features(proposals, f, valid, torch.tensor([[0, 2]])).any()
    assert not op.prefix_features(proposals, f, valid, torch.tensor([[0, -1]])).any()
    assert not op.gate_features(f[:, :0], valid[:, :0]).any()
    adapter = op.OrderProposalResidual()
    baseline = torch.randn(1, op.MAX_HAND + 1)
    assert torch.equal(baseline, baseline + adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]])))
    gate = torch.randn(1)
    assert torch.equal(gate, gate + adapter.gate_delta(f, valid))
    with torch.no_grad():
        adapter.pick.weight[0, 0] = 1.
    a = adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]]))
    b = adapter.pick_delta(proposals, f, valid, torch.tensor([[1, 0]]))
    assert a[0, 2] != b[0, 2] and a[0, 4] == b[0, 4] == 0


def test_order_adapter_shared_macro_routes_and_legal_masks(monkeypatch):
    import computed as comp
    import numpy as np
    import order_proposal_features as op
    from puzzle_rollout_compute import action_logp
    from torch import nn

    n = 2
    data = op.pack_table([
        [([1, 0, -1, -1, -1], 1, [1., 0., 0., 0., 0., 0.]),
         ([4, 0, -1, -1, -1], 1, [2., 0., 0., 0., 0., 0.])],
        [([1, 0, -1, -1, -1], 1, [1., 0., 0., 0., 0., 0.])],
    ])
    c = {"order": tuple(torch.from_numpy(a) for a in data)}
    with pytest.raises(ValueError, match="invalid order proposal"):
        op.pack_table([[([1, 1, -1, -1, -1], 1, [0.] * op.ORDER_FEATURES)]])
    state = SimpleNamespace(step=lambda *a: torch.zeros(n, 1, op.MAX_HAND + 1))
    m = SimpleNamespace(
        actions=["REORDER_JOKERS", "PLAY_HIGH_CARD", "JOKER_FRONT_0"], computed=state,
        jmove_mask=torch.tensor([False, False, True]), jmove_gate=lambda r: torch.zeros(n, 1),
        d=1, sel_verb_reorder_jokers=0, sel_ht=torch.full((2,), -1),
        sel_q=lambda q: q[:, :1] * 0, sel_verb=nn.Embedding(2, 1), hand_emb=nn.Embedding(13, 1),
        sel_k=nn.Identity(), sel_cond=nn.Identity(), sel_he=torch.zeros(2), sel_stop=torch.zeros(1),
        _prep_hand_info=lambda info: None, _eval_hand=lambda chosen, prep: torch.full((n,), 12),
        enc=nn.Identity(), card_off=0, card_rows=1, cf=1,
    )
    ro = torch.zeros(n, 1)
    outputs = (torch.zeros(n, 3), None, torch.zeros(n, op.MAX_HAND, 1), ro,
               (torch.zeros(n, 1), torch.zeros(n, 1)), torch.zeros(n, 20, 1))
    m._rows = lambda *a: outputs
    monkeypatch.setattr(comp, "host_token_lengths", lambda *a: np.ones(n, int))
    monkeypatch.setattr(comp, "WithTokens", lambda *a: SimpleNamespace(configure=lambda *a: None))
    monkeypatch.setattr(comp.hs, "HandMasker", lambda *a, **k: SimpleNamespace(
        active=torch.zeros(n, dtype=torch.bool),
        card_stop=lambda chosen: (torch.zeros_like(chosen), torch.zeros(n, dtype=torch.bool)),
    ))
    legal = torch.tensor([[True, True, False], [False, True, True]])
    def actions():
        out = comp.forward(m, ro, ro.numpy(), c, amp=False)
        return action_logp(m, out[0], out[3], legal)

    args = ([m], [1.], [outputs], c, torch.arange(n), torch.tensor([0, 1]), torch.tensor([0, 1]),
            torch.full((n,), 2), torch.full((n,), 2), torch.full((n,), 7), torch.zeros(n, 1), None)
    def routes():
        greedy = comp.choose(*args)
        torch.manual_seed(234)
        sample, lp = comp.choose(*args, sample=True)
        forced, ent = comp.choose(*args, order=sample)
        return greedy, sample, lp, forced, ent

    base_actions, base = actions(), routes()
    m.computed.order_proposal = op.OrderProposalResidual()
    assert torch.equal(actions(), base_actions)
    assert all(torch.equal(a, b) for a, b in zip(base, routes(), strict=True))
    with torch.no_grad():
        m.computed.order_proposal.gate.weight[0, 0] = 3.
        m.computed.order_proposal.pick.weight[0, 0] = 10.
    a = actions()
    assert a[0, 0] > base_actions[0, 0] and torch.equal(a[1], base_actions[1])
    assert torch.equal(a[~legal], base_actions[~legal])
    greedy, sample, lp, forced, _ = routes()
    assert greedy[0, :2].tolist() == [1, 0] and torch.equal(greedy[1], base[0][1])
    assert ((greedy == -1) | (greedy < 3)).all() and ((sample == -1) | (sample < 3)).all()
    assert torch.allclose(lp, forced, atol=1e-6, rtol=0.)
    unknown = torch.tensor([[2, 0, -1, -1, -1], [0, 1, -1, -1, -1]])
    assert torch.isfinite(comp.choose(*args, order=unknown)[0]).all()

def test_terminal_replay_keeps_exact_cross_rollout_inputs_and_drops_timeout():
    import numpy as np
    from selfplay_own import TerminalReplay

    replay = TerminalReplay(2, 17, limit=3)
    continuous = TerminalReplay(2, 17, limit=3)
    for t in range(12):
        rows = np.array([[t], [100 + t]], dtype=np.float32)
        replay.observe([rows])
        continuous.observe([rows])
        rows.fill(-999)  # stored inputs must survive native buffer reuse
        if t == 5:
            replay.begin()  # current rollout resets, unfinished episode does not
    replay.finish(0, True)
    continuous.finish(0, True)
    replay.finish(1, None)
    assert replay.completed_count == 1 and len(replay.completed) == 1
    assert replay.completed[0][1] is True
    got = [int(x[0][0]) for x in replay.completed[0][0]]
    expected = [int(x[0][0]) for x in continuous.completed[0][0]]
    assert got == expected and len(set(got)) == 3 and all(0 <= i < 12 for i in got)
    assert replay.completed[0][2] == sum(i < 6 for i in got)
    assert replay.pending == [[], []] and not replay.seen.any()
    replay.begin()
    for i in range(9):
        replay.observe([np.array([[i], [i]], dtype=np.float32)])
        replay.finish(0, bool(i % 2))
        replay.finish(1, None)
    assert replay.completed_count == 9 and len(replay.completed) == 2
    assert all(len(episode) == 1 and prior == 0 for episode, _, prior in replay.completed)


def test_terminal_replay_reencodes_current_actor_and_updates_only_head(monkeypatch):
    import numpy as np
    import selfplay_own as ppo
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1, 1, bias=False)
            self.terminal_win = nn.Linear(1, 1)

    torch.manual_seed(7)
    model = Tiny()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # Existing actor momentum must not move any policy tensor during replay.
    model.encoder(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    actor_before = model.encoder.weight.detach().clone()
    head_before = model.terminal_win.weight.detach().clone()
    encoded = []

    def forward_current(m, x, _obs, _c):
        assert not torch.is_grad_enabled()
        ro = m.encoder(x)
        assert torch.equal(ro, x @ actor_before.T)
        encoded.extend(x[:, 0].tolist())
        return None, None, ro

    monkeypatch.setattr(ppo, "on_device", lambda *_: None)
    monkeypatch.setattr(ppo, "forward_dual", forward_current)

    def row(x):
        return (np.array([x], dtype=np.float32), *[np.zeros(1, np.float32)] * 3)

    complete = [([row(1), row(2), row(3)], True, 2), ([row(10)], False, 0)]
    count = ppo.replay_terminal_head(model, torch.device("cpu"), complete, optimizer, np.random.default_rng(42), 2)
    assert count == 4 and sorted(encoded) == [1, 2, 3, 10]
    assert torch.equal(model.encoder.weight, actor_before)
    assert not torch.equal(model.terminal_win.weight, head_before)
    assert all(p.grad is None for p in model.parameters())
