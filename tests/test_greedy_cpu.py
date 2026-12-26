"""Replay parity with a deterministic synthetic checkpoint; no downloads."""

from __future__ import annotations

import pytest

from barlo.play import runner


def test_cpu_greedy_full_replay_parity(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("antezero_agent")
    native = pytest.importorskip("antezero_sim")
    if hasattr(native, "balatro_selection_limits"):
        pytest.skip("published-layout backend required")
    from antezero_agent.env import BalatroEnv
    from antezero_agent.models import _make

    config = dict(arch="policy", d_model=32, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])
    env = BalatroEnv()
    try:
        torch.manual_seed(8)
        model = _make(config, env.groups).eval()
    finally:
        env.close()
    path = tmp_path / "model.pt"
    torch.save(dict(model=model.state_dict(), config=config), path)

    def baseline(model, x, mask, spec, hctx_t, hctx_np):
        a, _, value, pk, *_ = model.act(x, mask, spec, hctx_t, hctx_np, amp=False, greedy=True)
        return int(a[0]), [int(c) for c in pk[0].tolist() if c >= 0], float(value[0])

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        kwargs = dict(deck="b_blue", stake=8, seed=14000000000, seed_mode="canonical", device="cpu", max_decisions=64)
        candidate = runner.run_game(str(path), **kwargs)
        with monkeypatch.context() as m:
            m.setattr(runner, "_greedy_cpu_step", baseline)
            reference = runner.run_game(str(path), **kwargs)
        assert candidate["result"]["terminated"] or candidate["result"]["truncated"] or candidate["result"]["stopped_early"]
        assert candidate["result"]["decisions"] > 1
        assert candidate["steps"] == reference["steps"]
        assert candidate["final_state"] == reference["final_state"]
        assert {k: v for k, v in candidate["result"].items() if k != "seconds"} == {
            k: v for k, v in reference["result"].items() if k != "seconds"
        }

        def forbidden(*args):
            raise AssertionError("sampled path must not use the greedy-only optimization")

        with monkeypatch.context() as m:
            m.setattr(runner, "_greedy_cpu_step", forbidden)
            sampled = runner.run_game(str(path), greedy=False, **{**kwargs, "max_decisions": 1})
            assert sampled["result"]["decisions"] == 1
    finally:
        torch.set_num_threads(threads)
