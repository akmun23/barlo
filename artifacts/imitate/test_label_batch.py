"""Labels must agree with positions whose answer is known beforehand."""
from pathlib import Path
from types import SimpleNamespace

import antezero_sim
import experiment_multihorizon as mh
import label_batch as lb
import numpy as np
import pytest
import successor_actor as exact
import torch
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import _make
from computed import sha

CONFIG = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])
PLAY = lb.NAMES.index("PLAY")


def decided(packet, row):
    """A play that surely clears the blind and one that surely does not."""
    sure = [m for m, (_, clear) in zip(packet.plays[row], packet.values[row], strict=True) if m > 0 and clear == 1]
    miss = [m for m, (share, clear) in zip(packet.plays[row], packet.values[row], strict=True) if m > 0 and clear == 0 and share < .9]
    return (sure[0], miss[-1]) if sure and miss else None


def last_hand(obs, packet, row):
    return obs[13] == 1 and decided(packet, row) is not None


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(5)
    env = BalatroVecEnv(1, threads=1, **mh.options())
    model = exact.initialize_model(_make(CONFIG, env.groups)).float().eval()
    env.close()
    path = tmp_path_factory.mktemp("model") / "tiny.pt"
    path.write_bytes(b"unused: the labeller is handed the model itself")
    receipt = exact.native_receipt_fields(sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lb, "HARVEST_THREADS", 2)
        yield model, receipt, path


def test_last_hand_labels_match_the_known_answer(setup):
    model, receipt, path = setup
    roots = [r for r in lb.harvest(model, "cpu", 400, 93_000_000_000, (1, 2), last_hand) if r["kind"] == "play"][:6]
    assert len(roots) >= 3
    native = lb.Labeller(roots, 32, receipt=receipt, model_path=path, threads=2)
    try:
        tasks, sure = [], {}
        for i in range(len(roots)):
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            arms = [(PLAY, tuple(k for k in range(exact.WIDTH) if int(m) >> k & 1)) for m in decided(packet, 0)]
            sure[i] = arms[0]
            tasks += [(i, arm, 1000 + w) for w in range(8) for arm in arms]
        done = native.play_out(model, "cpu", tasks)
        assert set(done) == set(tasks)
        for (i, arm, _), result in done.items():
            if result is None:
                continue
            assert (result[2] >= 1) == (arm == sure[i]), (roots[i]["deck"], roots[i]["seed"], arm, result)
        assert native.play_out(model, "cpu", tasks[::-3]) == {t: done[t] for t in tasks[::-3]}
    finally:
        native.close()


def test_short_puzzles_end_after_their_blinds(setup, monkeypatch):
    model, receipt, path = setup
    # The tiny model rarely gets past an ante, so other decisions are judged by one blind here.
    monkeypatch.setattr(lb, "SHORT", {"play": 1, "shop": 1, "pack": 1, "blind": 2})
    roots = lb.harvest(model, "cpu", 60, 93_300_000_000, (1, 2))
    native = lb.Labeller(roots, 32, receipt=receipt, model_path=path, threads=2)
    try:
        assert not any(v == "the next blinds are already safe" for v in native.arms(model, "cpu", 2).values())
        tasks = [(i, (r["action"], tuple(r["picks"])), 1000 + w) for i, r in enumerate(roots) for w in range(8)]
        whole = native.play_out(model, "cpu", tasks)
        native.short = True
        short = native.play_out(model, "cpu", tasks)
        # Same worlds: the short game must say exactly whether the whole one got past these blinds.
        known = [t for t in tasks if whole[t] is not None]
        assert [short[t][0] for t in known] == [int(whole[t][2] >= lb.SHORT[roots[t[0]]["kind"]]) for t in known]
        assert {short[t][0] for t in known} == {0, 1} and {roots[t[0]]["kind"] for t in known} > {"play"}
        safe = {i for i, v in native.arms(model, "cpu", 2).items() if v == "the next blinds are already safe"}
        assert all(short[t] is None or short[t][0] for t in tasks if t[0] in safe)
    finally:
        native.close()


def test_same_plan_in_another_order_is_dropped(setup):
    model, receipt, path = setup
    roots = lb.harvest(model, "cpu", 24, 93_100_000_000, (1, 1))
    native = lb.Labeller(roots, 24, receipt=receipt, model_path=path, threads=2)
    try:
        found = 0
        for i, root in enumerate(roots):
            own = root["action"], tuple(root["picks"])
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            # The model's own move against itself is the plainest same plan. It can
            # only go unseen when that move ends the game and no decision follows.
            found += native.rejoining(model, "cpu", i, [own, own], steps=3) == {own}
        assert found >= len(roots) / 2
        chosen = native.arms(model, "cpu", 4)
        lists = [v for v in chosen.values() if isinstance(v, list)]
        assert lists and all(v[0] == (roots[i]["action"], tuple(roots[i]["picks"])) for i, v in chosen.items() if isinstance(v, list))
        assert all(len(set(v)) == len(v) for v in lists)
    finally:
        native.close()


def test_a_new_world_hides_nothing_new_and_refusals_are_withheld(setup, monkeypatch):
    model, receipt, path = setup
    roots = lb.harvest(model, "cpu", 24, 93_200_000_000, (1, 2))
    native = lb.Labeller(roots, 8, receipt=receipt, model_path=path, threads=2)
    try:
        for i in range(len(roots)):
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            assert not native.redraw([(i, 700 + w) for w in range(8)], range(8))
            # Raises if any model input tells the worlds apart.
            native.verify_packet(np.ones(8, np.uint8), [i] * 8)
        own = roots[0]["action"], tuple(roots[0]["picks"])
        tasks = [(0, own, 1000 + w) for w in range(12)]
        whole, reset = native.play_out(model, "cpu", tasks), native.reset

        def picky(requests, fresh_world, **more):
            if fresh_world and any(w % 3 == 0 for _, w in requests):
                raise ValueError("public hidden sort tie")
            return reset(requests, fresh_world, **more)

        monkeypatch.setattr(native, "reset", picky)
        assert native.play_out(model, "cpu", tasks) == {t: None if t[2] % 3 == 0 else whole[t] for t in tasks}
        monkeypatch.setattr(native, "reset", lambda *a, **k: (_ for _ in ()).throw(ValueError("something else")))
        with pytest.raises(ValueError, match="something else"):
            native.redraw(tasks[:1], [0])
    finally:
        native.close()


def test_compare_leaves_withheld_worlds_out():
    x, y = [[1, 9, 24, 0], None, [0, 3, 6, 0]], [[0, 5, 12, 0], [1, 9, 24, 0], [0, 4, 9, 0]]
    row = lb.compare(x, y)
    assert row["worlds"] == 2 and (row["win"]["better"], row["win"]["worse"]) == (0, 1)
    assert (row["blinds"]["better"], row["blinds"]["worse"]) == (1, 1)
    assert lb.one_sided(6, 0) == 1 / 64 and lb.one_sided(0, 0) == 1 and lb.one_sided(0, 6) == 1


def test_every_legal_action_is_tested():
    shop = [(lb.NAMES.index(n), ()) for n in ("BUY_0", "BUY_1", "REROLL", "END_SHOP", "SELL_JOKER_0", "OPEN_1")]
    target = lb.NAMES.index("USE_CONS_0")
    every = [*shop, *((target, (k,)) for k in range(8)), (exact.JOKER_ACTION, (1, 0))]
    packet = SimpleNamespace(plays=np.zeros((1, 4), int), values=np.zeros((1, 4, 2)), order_valid=np.array([[False]]),
                             order_selector=np.array([[-1]]), order_features=np.zeros((1, 1, 6)), order_picks=np.full((1, 1, 24), -1))
    out = lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))
    assert {a for a, _ in out} == {a for a, _ in [*shop, (target, ())]} - {shop[3][0]}
    assert sum(a == target for a, _ in out) == 3
    # An order the engine finds better is tested, one that gains nothing is not.
    packet.order_valid[:], packet.order_selector[:], packet.order_picks[0, 0, :2] = True, exact.JOKER_SELECTOR, (1, 0)
    assert (exact.JOKER_ACTION, (1, 0)) not in lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))
    packet.order_features[0, 0, 0] = .5
    assert (exact.JOKER_ACTION, (1, 0)) in lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))


def test_race_finds_the_best_move_and_skips_dead_ones():
    rng = np.random.default_rng(1)
    strength = {"own": .3, "weak": .1, "best": .8, "poor": .2, "bad": 0.}

    def play(tasks):
        return {t: [0, 1, 0, 0] if t[0] == 1 else [int(rng.random() < strength[t[1]]), 5, 10, 0] for t in tasks}

    left, seen, dull = lb.race({0: list(strength), 1: ["a", "b"]}, (8, 16, 32), play)
    assert left[0][0] == "best" and len(left[0]) == 2 and dull == {1}
    assert len(seen[0, "best"]) == 56 and len(seen[1, "a"]) == 8


def test_labeller_rejects_unqualified_actor(setup, monkeypatch):
    import successor_native_canary as canary

    _, receipt, path = setup
    monkeypatch.setattr(canary, "ACTOR_QUALIFICATION", (canary.ACTOR_QUALIFICATION[0], "0" * 64))
    with pytest.raises(ValueError, match="qualified actor/native receipt differs"):
        lb.Labeller([], 1, receipt=receipt, model_path=path)
