from __future__ import annotations

import sys
import types

import pytest

from barlo.play import runner


def test_local_run_directory_uses_its_config(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text("{}", encoding="utf-8")
    (tmp_path / "model.pt").touch()
    path, _, config, _ = runner.resolve_model_path(str(tmp_path))
    assert path == tmp_path
    assert config == cfg


@pytest.mark.parametrize("fail_at", ["load", "callback"])
def test_run_game_closes_env_on_failure(monkeypatch, tmp_path, fail_at):
    model_path = tmp_path / "model.pt"
    model_path.touch()
    instances = []

    class Copyable:
        def copy(self):
            return self

    class Env:
        def __init__(self, **_):
            self.closed = False
            self.obs_buffer = Copyable()
            self.groups = []
            instances.append(self)

        def set_deck(self, *_):
            pass

        def reset(self, **_):
            return {}, {}

        def close(self):
            self.closed = True

    def load(*_):
        if fail_at == "load":
            raise RuntimeError("load")
        return object(), {}, types.SimpleNamespace(type="cuda")

    def callback(_):
        raise RuntimeError("callback")

    monkeypatch.setattr(runner, "_require_sim", lambda: None)
    monkeypatch.setattr(runner, "env_options", lambda _: {})
    monkeypatch.setattr(runner, "load_policy_for_env", load)
    monkeypatch.setattr(runner, "split_obs", lambda *_: {})
    monkeypatch.setattr(runner, "decode_state", lambda *_: {})
    monkeypatch.setattr(runner, "_policy_step", lambda *_, **__: (0, [], 0.0))
    monkeypatch.setattr(runner, "decode_action", lambda *_: {})
    monkeypatch.setitem(sys.modules, "antezero_agent.env", types.SimpleNamespace(ACTIONS=["A"], BalatroEnv=Env))

    with pytest.raises(RuntimeError, match=fail_at):
        runner.run_game(str(model_path), on_step=callback)
    assert instances[0].closed


def test_truncated_game_is_not_reported_as_win(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.touch()

    class Copyable:
        def copy(self):
            return self

    class Env:
        groups = []
        obs_buffer = Copyable()

        def __init__(self, **_):
            pass

        def set_deck(self, *_):
            pass

        def reset(self, **_):
            return {}, {}

        def step(self, _):
            return {}, 0, False, True, {"won": True}

        def close(self):
            pass

    monkeypatch.setattr(runner, "_require_sim", lambda: None)
    monkeypatch.setattr(runner, "env_options", lambda _: {})
    monkeypatch.setattr(runner, "load_policy_for_env", lambda *_: (object(), {}, types.SimpleNamespace(type="cuda")))
    monkeypatch.setattr(runner, "split_obs", lambda *_: {})
    monkeypatch.setattr(runner, "decode_state", lambda *_: {"ante": 8, "round": 24})
    monkeypatch.setattr(runner, "_policy_step", lambda *_, **__: (0, [], 0.0))
    monkeypatch.setattr(runner, "decode_action", lambda *_: {})
    monkeypatch.setitem(sys.modules, "antezero_agent.env", types.SimpleNamespace(ACTIONS=["A"], BalatroEnv=Env))

    result = runner.run_game(str(model_path))["result"]
    assert result["truncated"] and not result["won"] and not result["terminated"]
