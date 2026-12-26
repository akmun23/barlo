"""Checkpoint grouping must preserve complete actions and native replay."""
import pytest

from puzzle_rollout_compute import _count, checkpoint_plan


def test_divergence_and_full_line_boundary():
    src = "seed ABC deck b_red stake 8\n"
    records = [{"script": src + s} for s in ("play 1", "play 10\n", "select\n", "select\ndiscard 1\n", "select\n")]
    plan = list(checkpoint_plan(records))
    assert len(plan) == 3
    assert sorted(i for _, req in plan for i, _ in req) == list(range(len(records)))
    for script, req in plan:
        for i, count in req:
            assert script.startswith(records[i]["script"])
            assert count == _count(records[i]["script"])


def test_native_shared_prefix_replay():
    native = pytest.importorskip("antezero_sim")
    if not hasattr(native, "StartPool"):
        pytest.skip("native checkpoint pool not installed")
    src = "seed PUZZLE deck b_red stake 8\n"
    records = [{"script": src + s} for s in ("", "select\n", "select\n")]
    direct, shared = native.StartPool(), native.StartPool()
    for script, req in checkpoint_plan(records):
        counts = sorted({count for _, count in req})
        ids = dict(zip(counts, shared.add(script, counts), strict=True))
        for i, count in req:
            expected, = direct.add(records[i]["script"], [count])
            assert expected >= 0 and ids[count] >= 0
            assert direct.state_json(expected) == shared.state_json(ids[count])
