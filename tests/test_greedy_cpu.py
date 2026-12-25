"""Optional full replay parity; never download weights as part of tests."""

from __future__ import annotations

import hashlib

import pytest

from barlo.models.registry import get_entry, resolve_cache_path
from barlo.play import runner


def test_cpu_greedy_full_replay_parity(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("antezero_agent")
    pytest.importorskip("antezero_sim")
    entry = get_entry("barlo-general")
    path = resolve_cache_path(entry)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry.sha256:
        pytest.skip("verified general model not present in the local cache")

    def baseline(model, x, mask, spec, hctx_t, hctx_np):
        a, _, value, pk, *_ = model.act(x, mask, spec, hctx_t, hctx_np, amp=False, greedy=True)
        return int(a[0]), [int(c) for c in pk[0].tolist() if c >= 0], float(value[0])

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        kwargs = dict(deck="b_blue", stake=8, seed=14000000000, seed_mode="canonical", device="cpu")
        candidate = runner.run_game("barlo-general", **kwargs)
        with monkeypatch.context() as m:
            m.setattr(runner, "_greedy_cpu_step", baseline)
            reference = runner.run_game("barlo-general", **kwargs)
        assert candidate["result"]["terminated"]
        assert candidate["result"]["decisions"] > 100
        assert candidate["steps"] == reference["steps"]
        assert candidate["final_state"] == reference["final_state"]
        assert {k: v for k, v in candidate["result"].items() if k != "seconds"} == {
            k: v for k, v in reference["result"].items() if k != "seconds"
        }

        def forbidden(*args):
            raise AssertionError("sampled path must not use the greedy-only optimization")

        with monkeypatch.context() as m:
            m.setattr(runner, "_greedy_cpu_step", forbidden)
            sampled = runner.run_game("barlo-general", max_decisions=1, greedy=False, **kwargs)
            assert sampled["result"]["decisions"] == 1
    finally:
        torch.set_num_threads(threads)
