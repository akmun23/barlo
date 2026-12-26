"""Exact simulator-only regression tests for isolated typed-current targets."""

import json

import antezero_sim as sim
import numpy as np
import pytest
from antezero_agent.env import ACTIONS
from capacity_budget import step_public
from consumable_death import death_codes
from typed_pack_continuation import aggregate_current


def core_fixture(states):
    n = len(states)
    core, pool = sim.BalatroCoreVecEnv(n, 1, obs_hide_face_down=True), sim.StartPool()
    for i, g in enumerate(states):
        core.set_start(i, pool, pool.add_state(g.state_json()), False)
    live = np.ones(n, np.uint8)
    out = [
        np.zeros((n, 8282), np.float32),
        np.zeros((n, 44), np.float32),
        np.zeros((n, 152), np.uint8),
        np.zeros((n, 32, 3), np.int32),
        np.zeros((n, 32), np.int32),
    ]
    core.reset_active(np.arange(n, dtype=np.uint64), live, *out)
    return core, out


def test_aggregation_invalid_and_unavailable():
    a = np.array([[1, 3, 2, *([2] * 12)], [1, 4, 3, *([-1] * 12)], [0] * 15])
    x = aggregate_current(a)
    np.testing.assert_allclose(x[:3], [2 / 3, 3.5, 2.5])
    np.testing.assert_allclose(x[3:8], [0.5, 2, 1, 0, 0.5])
    assert np.array_equal(aggregate_current(np.zeros((2, 15))), np.zeros(63))
    with pytest.raises(ValueError):
        aggregate_current([[1, 3, 2, *([-2] * 12)]])


def test_seeded_direct_v13_parity():
    g = sim.Game("TYPED1", "b_black", 8)
    post = []
    for i in range(24):
        w = g.clone()
        w.resample_hidden(f"TYPED-WORLD-{i}")
        step_public(w, "select")
        post.append(w)
    core, _ = core_fixture([g, *post])
    old = np.array(core.typed_previews([0], [[["select"]]], 24)[0][0], np.float32)
    now = aggregate_current(core.typed_current(list(range(1, 25))))
    np.testing.assert_array_equal(
        now[[0, 1, 2, *range(3, 63, 5), *range(7, 63, 5)]], old[[0, 1, 2, *range(3, 63, 5), *range(7, 63, 5)]]
    )
    np.testing.assert_allclose(now, old, rtol=2e-6, atol=1e-7)


def test_death_direction_real_actor():
    states, actions = [], []
    for source, target in [(0, 3), (3, 0)]:
        g = sim.Game("ORDERED-DEATH", "b_red", 8)
        step_public(g, "select")
        g.inject("inject_cons 0 13 0")
        g.inject("inject_card 0 14 4 1 1")
        data = json.loads(g.state_json())  # synthetic fixture only
        data["hand"][source], data["deck"][0] = data["deck"][0], data["hand"][source]
        data["hand"][source]["facing"], data["deck"][0]["facing"] = "front", "back"
        g.load_state(json.dumps(data))
        h = g.clone()
        for code in death_codes(0, source, target):
            step_public(h, code)
        after = {c["sort_id"]: c for c in json.loads(h.state_json())["hand"]}
        cols = ("rank", "suit", "key", "edition", "seal", "perma_bonus")
        original = data["hand"][source]
        copied = after[data["hand"][target]["sort_id"]]
        assert all(copied[k] == original[k] for k in cols)
        assert original["key"] != "c_base" or original["edition"] is not None or original["seal"] is not None
        states.extend((g, h))
        actions.append((source, target))
    core, out = core_fixture(states)
    live = np.array([1, 0, 1, 0], np.uint8)
    a = np.full(4, ACTIONS.index("USE_CONS_0"), np.int32)
    p = np.full((4, 5), -1, np.int32)
    p[::2, :2] = actions
    info = core.step_active(a, p, live, *out)
    assert not info["illegal"][::2].any()
    np.testing.assert_array_equal(out[0][::2], out[0][1::2])
    np.testing.assert_array_equal(core.typed_current([0, 2]), core.typed_current([1, 3]))


@pytest.mark.parametrize("before_shop", [False, True])
def test_native_redeal_preserves_public_history(before_shop):
    pool = sim.StartPool()
    if before_shop:
        script, count = "seed TYPED1 deck b_black stake 8\nselect\nplay 0\n", 2
    else:
        script, count = "seed TYPED0 deck b_red stake 8\nselect\nplay 3 4\nplay 0 1 3 5 6\ncash_out\n", 4
    root = pool.add(script, [count])[0]
    alt = pool.with_hidden_redeal(root, "ALT-ROOT")
    core = sim.BalatroCoreVecEnv(2, 1, obs_hide_face_down=True)
    for i, p in enumerate((root, alt)):
        core.set_start(i, pool, p, True)
    out = [
        np.zeros((2, 8282), np.float32),
        np.zeros((2, 44), np.float32),
        np.zeros((2, 152), np.uint8),
        np.zeros((2, 32, 3), np.int32),
        np.zeros((2, 32), np.int32),
    ]
    core.reset_active(np.full(2, 7, np.uint64), np.ones(2, np.uint8), *out)
    assert np.any(out[0][0, 8203:8207] > 0)  # real post-play public history
    if before_shop:
        assert np.all(out[0][:, 43] == 0)  # unseen future voucher is not observed
    else:
        assert np.all(out[0][:, 43] > 0)
    for a in out:
        np.testing.assert_array_equal(a[0], a[1])
    np.testing.assert_array_equal(core.typed_current([0]), core.typed_current([1]))


def test_checkpoint_interrupt_resume_identity(tmp_path):
    from typed_pack_continuation import checkpoint

    path = tmp_path / "isolated.sqlite3"
    identity = {"plan_sha": "fixture", "target_native": "corrected", "worlds": 24}
    j = checkpoint(path, identity)
    j.write([7], {7: {"valid": 24}})
    j.close()  # interruption exactly after one durable root
    j = checkpoint(path, identity)
    try:
        assert j.load([7, 9]) == {7: {"valid": 24}}
        j.write([9], {9: {"valid": 24}})
        assert j.load([7, 9]) == {7: {"valid": 24}, 9: {"valid": 24}}
    finally:
        j.close()
    with pytest.raises(ValueError, match="manifest mismatch"):
        checkpoint(path, {**identity, "target_native": "different"})


def test_record_resume_binds_worlds_and_raw_evidence():
    from typed_pack_continuation import STAGE, WORLD_COUNT, validate_record, worlds

    root = {"deck": "b_red", "seed": 7, "fingerprint": [1, 2]}
    entry = dict(root=root, actions=[[0, [1]]], evidence=dict(source_group="G", split="test"))
    old = [{"values": [0]}]
    raw = [[1, 4, 3, *([2] * 12)]] * WORLD_COUNT
    row = dict(
        root_index=9,
        **root,
        action=[0, [1]],
        source_group="G",
        split="test",
        world_ids=worlds(9, STAGE, WORLD_COUNT),
        old_valid_fraction=0,
        source_hidden_parity=True,
        values=aggregate_current(raw).tolist(),
        status="valid",
        samples=raw,
        sample_status=["valid"] * WORLD_COUNT,
        public_trace=[[[[1, 2], 0, [1]]]] * WORLD_COUNT,
    )
    validate_record(9, [row], entry, old)
    with pytest.raises(ValueError, match="identity changed"):
        validate_record(9, [{**row, "split": "train"}], entry, old)
    with pytest.raises(ValueError, match="aggregate differs"):
        validate_record(9, [{**row, "values": [0] * 63}], entry, old)


def test_retired_source_rejected_before_historical_labels(tmp_path, monkeypatch):
    import typed_pack_continuation as typed

    plan = tmp_path / "retired.json"
    plan.write_text(json.dumps({"wheel_sha": "9f66efff043f38844f8f8c009b3bce8c9e888c8df2abdd65be89510eeaa3ebfe"}))
    monkeypatch.setattr(typed, "PLAN", plan)
    monkeypatch.setattr(typed.os, "sched_getaffinity", lambda _: {0})
    monkeypatch.setattr(typed, "original_tasks", lambda: pytest.fail("must not read retired labels"))
    with pytest.raises(RuntimeError, match="Historical typed source retired"):
        typed.run_targets("corrected-wheel")


def test_raw_common_world_covariance_and_partial_mask():
    from typed_pack_continuation import paired_effects

    ids = list(range(24))
    a = [[1, 4, 3, *([2] * 12)]] * 24
    b = [[1, 4, 3, *([2 + k] * 12)] for k in range(24)]
    base = dict(world_ids=ids, source_hidden_parity=True, samples=a)
    alternative = dict(world_ids=ids, source_hidden_parity=True, samples=b)
    out = paired_effects(base, alternative)
    assert out["complete"] and not out["exact_equal"] and out["common_valid"] == 24
    np.testing.assert_allclose(out["mean_delta"][12:24], 11.5)
    cov = np.zeros((36, 36))
    cov[np.triu_indices(36)] = out["covariance_upper"]
    assert cov[12, 12] == pytest.approx(np.var(np.arange(24), ddof=1))
    assert out["conditional_counts"] == [24] * 12
    assert paired_effects(base, base)["exact_equal"]
    partial = dict(alternative, samples=[[0] * 15, *b[1:]])
    assert paired_effects(base, partial) == {"complete": False, "common_valid": 23}
    with pytest.raises(ValueError, match="world IDs"):
        paired_effects(base, dict(alternative, world_ids=ids[::-1]))
