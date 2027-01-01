"""`BalatroCoreVecEnv.acquire_sort_evidence` through a built wheel.

    PYTHONPATH=SITE python -m pytest test_sort_evidence.py
"""

import json

import antezero_sim as sim
import numpy as np
import pytest

N = 8


def boss_round(seed, boss):
    """The state dump of a round against `boss`, dealt by the simulator."""
    g = sim.Game(seed, "b_red", 8)
    d = json.loads(g.state_json())
    d["blind_choices"]["Boss"] = boss
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(d))
    g.step("select")
    return g.state_json()


@pytest.fixture
def lanes():
    pool = sim.StartPool()
    # The House hides the whole hand; the last env's boss hides nothing.
    bosses = ["bl_house"] * (N - 1) + ["bl_hook"]
    env = sim.BalatroCoreVecEnv(N, 2, obs_hide_face_down=True, record=True)
    for i, boss in enumerate(bosses):
        env.set_start(i, pool, pool.add_state(boss_round(f"EV{i}", boss), allow_history_loss=True), False)
    out = [
        np.zeros((N, 8282), np.float32),
        np.zeros((N, 44), np.float32),
        np.zeros((N, 153), np.uint8),
        np.zeros((N, 33, 3), np.int32),
        np.zeros((N, 32), np.int32),
    ]
    seeds, rows = np.arange(N, dtype=np.uint64), np.arange(N, dtype=np.int64)
    env.reset_all(seeds, *out)
    return env, out, seeds, rows


def test_posteriors_come_lane_by_lane(lanes):
    env = lanes[0]
    posteriors = env.public_hidden_hand_posterior_v1(list(range(N)))
    assert len(posteriors) == N
    assert env.public_hidden_hand_posterior_v1([1, 0, 1]) == [posteriors[1], posteriors[0], posteriors[1]]
    for available, conditioned, slots, probs in posteriors:
        assert len(slots) == len(probs)
        assert all(len(p) == 53 for p in probs)
        if available:
            assert all(abs(sum(p) - 1) < 1e-8 for p in probs)
    with pytest.raises(ValueError):  # invalid lane
        env.public_hidden_hand_posterior_v1([N])


def test_acquiring_sort_evidence_changes_only_the_record(lanes):
    env, out, seeds, rows = lanes
    before = env.policy_fingerprints(rows, *out)
    before_scripts = env.recorded_scripts(list(range(N)))
    assert env.recorded_script_sizes(list(range(N))) == [len(s.encode()) for s in before_scripts]

    active = np.ones(N, np.uint8)
    active[0] = 0
    assert env.acquire_sort_evidence(active) == [False] + [True] * (N - 2) + [False]
    assert env.acquire_sort_evidence(active) == [False] * N, "both orders are known already"
    scripts = env.recorded_scripts(list(range(N)))
    assert env.recorded_script_sizes(list(range(N))) == [len(s.encode()) for s in scripts]
    assert scripts[0] == scripts[-1] == "", scripts
    assert all(s.splitlines()[:2] == ["sort_suit", "sort_rank"] for s in scripts[1:-1]), scripts

    # An illegal action writes the arrays again from the game as it is.
    env.step_all(np.full(N, -1, np.int32), np.full((N, max(sim.balatro_selection_limits())), -1, np.int32), seeds, *out)
    assert env.policy_fingerprints(rows, *out) == before
    with pytest.raises(ValueError):  # a mask of the wrong length
        env.acquire_sort_evidence(active[1:])
