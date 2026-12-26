from __future__ import annotations

import pytest

from barlo.eval import _episode_record, _panel_stats, main, wilson
from barlo.play.runner import normalize_deck, normalize_stake


def test_wilson():
    lo, hi = wilson(181, 500)
    assert 0.32 < lo < 181 / 500 < hi < 0.41
    assert wilson(0, 0) == (0.0, 0.0)
    assert abs(wilson(10, 10)[1] - 1.0) < 1e-9
    mid = 0.5
    lo, hi = wilson(500, 1000)
    assert abs((lo + hi) / 2 - mid) < 0.01


def test_normalize_deck_stake():
    assert normalize_deck("green") == "b_green"
    assert normalize_deck("b_blue") == "b_blue"
    assert normalize_stake("gold") == 8
    assert normalize_stake(3) == 3
    assert normalize_stake("1") == 1

def test_panel_accounts_for_every_seed():
    rows = [
        _episode_record(99, {"won": True, "ante": 8, "steps": 17}, True, False, 20),
        _episode_record(100, {"ante": 2}, True, False, 8),
        _episode_record(101, {"won": True, "ante": 3}, False, True, 20),
        _episode_record(102, {"dead_end": True, "ante": 3}, True, False, 10),
        _episode_record(103, {"ante": 5}, False, False, 20),
    ]
    stats = _panel_stats(rows, 5, 99)
    assert rows[0]["steps"] == 17
    assert stats["episodes"] == 5
    assert stats["wins"] == 1
    assert stats["win_rate"] == 0.2
    assert stats["win_ci95"] == list(wilson(1, 5))
    assert stats["outcomes"] == {"won": 1, "lost": 1, "truncated": 1, "dead_end": 1, "unfinished": 1}
    with pytest.raises(RuntimeError, match="one result per requested seed"):
        _panel_stats(rows[:-1], 5, 99)
    with pytest.raises(RuntimeError, match="one result per requested seed"):
        _panel_stats(rows[:-1] + rows[:1], 5, 99)


@pytest.mark.parametrize("args", [["--episodes", "0"], ["--batch", "-1"],
                                 ["--seed-mode", "canonical", "--seed-base", "-1"]])
def test_invalid_panel_rejected_before_backend_load(args):
    with pytest.raises(SystemExit) as exc:
        main(["--model", "unused", *args])
    assert exc.value.code == 2

def test_canonical_refill_fixed_seed_queues(monkeypatch):
    """Uneven game lengths and final partial slot queues cannot drop seeds."""
    import sys
    import types

    import numpy as np
    torch = pytest.importorskip("torch")
    from barlo.eval import _canonical_panel

    class VecEnv:
        def __init__(self, n, **kwargs):
            self.n = n
            self.obs_buffer = np.zeros((n, 2), dtype=np.float32)
            self.obs = {"selection": np.zeros((n, 1), dtype=np.float32)}
            self.info = {
                "action_mask": np.ones((n, 1), dtype=bool),
                "sel_spec": np.zeros((n, 1, 3), dtype=np.int32),
                "hand_ctx": np.zeros((n, 1), dtype=np.int32),
            }

        def set_deck(self, *_):
            pass

        def reset(self, *, seeds):
            self.seeds = [int(s) for s in seeds]
            self.steps = np.zeros(self.n, dtype=np.int64)
            return self.obs, self.info

        def step(self, actions, picks, *, reset_seeds):
            self.steps += 1
            term = np.array([steps >= seed % 4 + 1 for seed, steps in zip(self.seeds, self.steps)])
            info = {**self.info,
                    "won": np.array([s % 2 == 0 for s in self.seeds]) & term,
                    "ante": np.array([8 if s % 2 == 0 else 3 for s in self.seeds]),
                    "steps": self.steps.copy(), "dead_end": np.zeros(self.n, dtype=bool),
                    "illegal": np.zeros(self.n, dtype=bool),
                    "softlocks_avoided": np.ones(self.n, dtype=np.int64)}
            for i in np.flatnonzero(term):
                self.seeds[i] = int(reset_seeds[i])
                self.steps[i] = 0
            return self.obs, None, term, np.zeros(self.n, dtype=bool), info

        def close(self):
            pass

    class Model:
        pick_cards = None
        def act(self, x, *_args, **_kwargs):
            return torch.zeros(len(x), dtype=torch.long), None, None, torch.full((len(x), 5), -1), None, None

    monkeypatch.setitem(sys.modules, "antezero_agent.env", types.SimpleNamespace(BalatroVecEnv=VecEnv))
    seed_base = 2**64 - 9
    rows, computed, useful = _canonical_panel(Model(), torch.device("cpu"), {}, 1, "b_black", 8,
                                              seed_base, 9, 4, 4)
    assert [r["seed"] for r in rows] == [str(seed_base + i) for i in range(9)]
    assert [r["steps"] for r in rows] == [(seed_base + i) % 4 + 1 for i in range(9)]
    assert [r["won"] for r in rows] == [(seed_base + i) % 2 == 0 for i in range(9)]
    assert all(r["steps"] == r["softlocks_avoided"] for r in rows)
    assert useful == sum(r["steps"] for r in rows)
    assert computed >= useful


def test_literal_panel_closes_every_env_on_reset_failure(monkeypatch):
    import sys
    import types

    torch = pytest.importorskip("torch")
    from barlo.eval import _literal_panel

    instances = []

    class Env:
        def __init__(self, **_):
            self.closed = False
            instances.append(self)

        def set_deck(self, *_):
            pass

        def reset(self, **_):
            if len(instances) == 2:
                raise RuntimeError("reset failed")
            return {}, {}

        def close(self):
            assert not self.closed
            self.closed = True

    monkeypatch.setitem(sys.modules, "antezero_agent.env", types.SimpleNamespace(BalatroEnv=Env))
    with pytest.raises(RuntimeError, match="reset failed"):
        _literal_panel(None, torch.device("cpu"), {}, "b_red", 8, 32000000, 3, 3, 3)
    assert len(instances) == 2 and all(e.closed for e in instances)


def test_literal_panel_closes_active_envs_if_policy_raises(monkeypatch):
    import sys
    import types

    import numpy as np
    torch = pytest.importorskip("torch")
    from barlo.eval import _literal_panel

    instances = []

    class Env:
        obs_buffer = np.zeros(2, dtype=np.float32)

        def __init__(self, **_):
            self.closed = False
            instances.append(self)

        def set_deck(self, *_):
            pass

        def reset(self, **_):
            return {"selection": np.zeros(1, dtype=np.float32)}, {"action_mask": np.ones(1, dtype=bool)}

        def sel_specs(self):
            return np.zeros((1, 3), dtype=np.int32)

        def hand_ctx(self):
            return np.zeros(1, dtype=np.int32)

        def close(self):
            assert not self.closed
            self.closed = True

    class Model:
        pick_cards = None

        def act(self, *_args, **_kwargs):
            raise RuntimeError("policy failed")

    monkeypatch.setitem(sys.modules, "antezero_agent.env", types.SimpleNamespace(BalatroEnv=Env))
    with pytest.raises(RuntimeError, match="policy failed"):
        _literal_panel(Model(), torch.device("cpu"), {}, "b_red", 8, 32000000, 3, 3, 3)
    assert len(instances) == 3 and all(e.closed for e in instances)
