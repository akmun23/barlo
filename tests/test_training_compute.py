"""Parity checks for shared puzzle encodings and immutable teacher targets."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("antezero_agent")

import puzzle_train as pt  # noqa: E402
from antezero_agent.env import ACTIONS  # noqa: E402
from antezero_agent.models.policy import Policy  # noqa: E402
from puzzle_views import first_views  # noqa: E402


def test_prepare_candidates_share_the_encoder_without_changing_picks_or_masks():
    torch.manual_seed(19)
    groups, views = first_views(["b_red"])
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    with torch.no_grad():  # exercise nontrivial card order, not only ties
        model.sel_q[2].weight.normal_(std=0.1)
    select, play, discard = (ACTIONS.index(a) for a in ("SELECT_BLIND", "PLAY", "DISCARD"))
    assert views[0][2][select] and views[1][2][play] and views[1][2][discard]
    jobs = [(1, play, [0, 2, 3]), (0, select, []), (1, discard, [1, 3]),
            (1, play, [1, 4]), (0, select, []), (1, play, [0, 2, 3])]
    net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    calls = []
    rows = model._rows

    def track(x, *args, **kwargs):
        calls.append(len(x))
        return rows(x, *args, **kwargs)

    model._rows = track
    try:
        # Reference: give each candidate an independent copy of its root, as before.
        ref_views = [views[v] for v, _, _ in jobs]
        ref_jobs = [(i, a, c) for i, (_, a, c) in enumerate(jobs)]
        ref = pt.order_picks(net, ref_views, ref_jobs, pt.encode_pick_views(net, ref_views), [True] * len(jobs))
        assert calls == [len(jobs)]
        calls.clear()
        encoded = pt.encode_pick_views(net, views)
        halves = [pt.order_picks(net, views, jobs[:3], encoded, [True] * 3),
                  pt.order_picks(net, views, jobs[3:], encoded, [True] * 3)]
        got = tuple(torch.cat(z) for z in zip(*halves, strict=True))
        assert calls == [len(views)]
        x = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views]))
        stock = model(x, extra=True)
        reference = pt.order_picks(net, views, jobs, (stock[2], stock[3], stock[4], stock[5]), [True] * len(jobs))
        for a, b in zip(reference[:3], got[:3], strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(reference[3], got[3], atol=2e-5, rtol=2e-5)
        for a, b in zip(ref[:3], got[:3], strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(got[3], ref[3], atol=2e-5, rtol=2e-5)
        for p, (_, a, cards) in zip(got[0], jobs, strict=True):
            if a in (play, discard):
                assert sorted(p[p >= 0].tolist()) == sorted(cards)
    finally:
        model._rows = rows


def test_mixed_prepare_routing_preserves_declared_and_inactive_masks():
    groups, views = first_views(["b_red"])
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    with torch.no_grad():
        model.sel_q[2].weight.normal_(std=0.1)
    net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    select, play, pair = (ACTIONS.index(s) for s in ("SELECT_BLIND", "PLAY", "PLAY_PAIR"))
    assert views[1][2][pair]
    jobs = [(1, pair, [0, 1]), (0, select, []), (1, play, [0, 1, 2]), (1, pair, [2, 3])]
    enc = pt.encode_pick_views(net, views)
    # Independent reference: native policy handles the full mixed batch,
    # including inactive rows. The optimized helper only receives active rows.
    ix = torch.tensor([v for v, _, _ in jobs])
    act = torch.tensor([a for _, a, _ in jobs])
    hand, readout, info, joker = enc
    hand, readout, joker = hand[ix], readout[ix], joker[ix]
    info = tuple(z[ix] for z in info)
    spec = torch.from_numpy(np.stack([views[v][3] for v, _, _ in jobs])).long()
    hctx = np.stack([views[v][4] for v, _, _ in jobs])
    vi = model.sel_vmap[act]
    lo, hi, elig = spec[torch.arange(len(jobs)), vi.clamp(min=0)].unbind(1)
    hi = torch.where(vi >= 0, hi, -1)
    tgt = torch.where((vi >= 0) & (hi >= 0), model.sel_ht[vi.clamp(min=0)], -1)
    want = torch.tensor([[*cards, *[-1] * (5 - len(cards))] for _, _, cards in jobs])
    mask = pt.Within(pt.hs.HandMasker(torch.from_numpy(hctx).long(), tgt, boss=True, ctx_host=hctx),
                     want, torch.ones(len(jobs), dtype=torch.bool), lo, hi, elig)
    pk, _, _ = model.pick_cards(hand, readout, vi, lo, hi, elig, hand_info=info,
                                masker=mask, greedy=True, joker_h=joker)
    pm = torch.stack(mask.seen, 1)
    _, lp, _ = model.pick_cards(hand, readout, vi, lo, hi, elig, picks=pk.long(),
                                hand_info=info, pmask=pm, joker_h=joker)
    expected = (pk, torch.stack((vi, lo, hi, elig), 1), pm, torch.where(hi >= 0, lp, 0.0))
    got = pt.order_picks(net, views, jobs, enc, [True] * len(jobs))
    for x, y in zip(expected[:3], got[:3], strict=True):
        assert torch.equal(x, y)
    torch.testing.assert_close(expected[3], got[3], atol=2e-5, rtol=2e-5)
    assert got[0][1].tolist() == [-1] * 5
    assert got[2][1].tolist() == [1 << pt.hs.MAX_HAND] * 5


def test_native_declared_names_grouping_and_mask_fallback():
    _, views = first_views(["b_red"])
    pair = ACTIONS.index("PLAY_PAIR")

    class Pool:
        def exact_play_names(self, jobs):
            assert jobs == [(31, [3, 5]), (32, [6])]
            return [["Pair", "Flush Five"], [None]]

    rows = [
        {"actions": [{"action": "PLAY", "picks": [0]},
                     {"action": "PLAY", "picks": [0, 1]},
                     {"action": "PLAY", "picks": [0, 2]}]},
        {"actions": [{"action": "PLAY", "picks": [0]},
                     {"action": "PLAY", "picks": [1, 2]}]},
    ]
    got = pt.declared_play_actions(Pool(), [31, 32], rows, [views[1], views[1]])
    assert got == {(0, 1): pair, (0, 2): pt.pl.PLAY, (1, 1): pt.pl.PLAY}


def test_compact_observation_columns_are_bit_exact_across_shards_and_batches():
    from puzzle_train_compute import compact_observations, join_observations, observation_rows

    a = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    b = a + 32
    a[0, 1], a[1, 2] = 0.123456, 100000.0
    b[1, 3], b[2, 4] = 0.654321, -0.0
    x = torch.cat([a, b])
    d = join_observations([compact_observations(a), compact_observations(b)])
    rows = torch.tensor([7, 0, 2, 0, 5, 6])
    assert torch.equal(observation_rows(d, rows).view(torch.int32), x[rows].view(torch.int32))
    assert d["x"].dtype == torch.float16
    assert d["x_cols"].tolist() == [1, 2, 3]
    assert torch.equal(observation_rows(join_observations([{"x":a},{"x":b}]),rows).view(torch.int32),
                       x[rows].view(torch.int32))

def test_prepared_bank_drops_illegal_labels_and_bad_references():
    d = {"act": torch.tensor([[0, 1], [1, 0]]), "mask": torch.tensor([[True, False], [True, False]]),
         "picks": torch.zeros(2, 2, 5, dtype=torch.long), "sp": torch.zeros(2, 2, 4, dtype=torch.long),
         "pm": torch.zeros(2, 2, 5, dtype=torch.long), "gain": torch.ones(2, 2),
         "se": torch.ones(2, 2), "value": torch.ones(2, 2), "test": torch.ones(2, 2),
         "seed": torch.tensor([1, 2]), "x_cols": torch.tensor([3])}
    got, bad, lost = pt.validate_prepared(d)
    assert (bad, lost) == (2, 1)
    assert got["seed"].tolist() == [1] and got["x_cols"].tolist() == [3]
    assert got["act"].tolist() == [[0, -1]] and got["gain"].tolist() == [[1., 0.]]
    assert torch.isnan(got["test"][0, 1])

def test_lessons_include_partial_batches_and_small_curricula():
    rows = torch.arange(5)
    clear = torch.tensor([True, False, False, False, False])
    plain = list(pt.lessons(rows, clear, 8, 0))
    assert len(plain) == 1 and sorted(plain[0].tolist()) == list(range(5))
    mixed = list(pt.lessons(rows, clear, 4, .75))
    assert [len(x) for x in mixed] == [4, 1]
    assert (mixed[0] == 0).sum() == 3 and mixed[1].item() == 0
    all_lessons = list(pt.lessons(rows, clear, 4, 1))
    assert torch.cat(all_lessons).tolist() == [0] * 5
    for flags in (torch.zeros(5, dtype=torch.bool), torch.ones(5, dtype=torch.bool)):
        assert sorted(torch.cat(list(pt.lessons(rows, flags, 4, .5))).tolist()) == list(range(5))

def test_greedy_diagnostic_uses_full_action_then_each_ordered_pick():
    groups, views = first_views(["b_red", "b_blue"])
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    x = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views]))
    mask = torch.from_numpy(np.stack([v[2] for v in views])).bool()
    spec = torch.from_numpy(np.stack([v[3] for v in views])).long()
    hctx = np.stack([v[4] for v in views])
    with torch.no_grad():
        a, _, _, picks, sp, pm = model.act(x, mask, spec, torch.from_numpy(hctx).long(), hctx, greedy=True)
    data = {"x": x, "mask": mask, "act": a[:, None], "picks": picks[:, None].long(),
            "sp": sp[:, None], "pm": pm[:, None].long(), "gain": torch.zeros(len(a), 1),
            "test": torch.full((len(a), 1), float("nan"))}
    rows = torch.arange(len(a))
    source = pt.BatchSource(data, model)
    with torch.no_grad():
        plain = pt.joint(model, source.batch(rows), source.route(rows), source.lens)
        got = pt.joint(model, source.batch(rows), source.route(rows), source.lens, return_greedy=True)
    assert torch.equal(plain[0], got[0]) and torch.equal(plain[1], got[1])
    assert got[2].all()
    # Withhold the actual action; the unlabelled move must never be scored as an alternative.
    data["act"][0, 0] = -1
    _, _, _, report = pt.score(model, data, rows, source, greedy_stats=True)
    assert report["covered"] == len(a) - 1 and report["total"] == len(a)

def test_no_independent_tests_and_one_seed_are_not_reported_as_certainty():
    d = {"seed": torch.tensor([1, 1]), "family": torch.tensor([3, 3]),
         "test": torch.full((2, 1), float("nan")), "gain": torch.zeros(2, 1)}
    r = torch.arange(2)
    assert pt.ceiling_report(d, r) == {"all": [None, None], "tested_rows": 0, "total_rows": 2}
    assert pt.summary(torch.tensor([0., .1]), d, r)["all"] == [5., None]
