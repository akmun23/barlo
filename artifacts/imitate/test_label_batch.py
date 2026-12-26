"""Labels must agree with positions whose answer is known beforehand."""
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import label_batch as lb
import numpy as np
import pytest
import successor_actor as exact
import torch
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import _make
from label_journal import sha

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
    return model, receipt, path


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
        assert all(len({a for a, _ in v}) == len(v) <= 4 for v in lists)
    finally:
        native.close()


def test_compare_leaves_withheld_worlds_out():
    x, y = [[1, 9, 24, 0], None, [0, 3, 6, 0]], [[0, 5, 12, 0], [1, 9, 24, 0], [0, 4, 9, 0]]
    row = lb.compare(x, y)
    assert row["worlds"] == 2 and (row["win"]["better"], row["win"]["worse"]) == (0, 1)
    assert (row["blinds"]["better"], row["blinds"]["worse"]) == (1, 1)
    assert lb.sign_p(6, 0) == 2 / 64 and lb.sign_p(0, 0) == 1 and np.isclose(lb.sign_p(5, 5), 1)
