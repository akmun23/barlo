"""Exact public label contract: selected hidden faces and future RNG are unavailable."""
import json

import antezero_sim as sim
import numpy as np


def test_order_equivalence_never_uses_hidden_rng():
    g = sim.Game("ORDERCHANCE", "b_red", 8)
    g.step("select")
    d = json.loads(g.state_json())
    for i, key in enumerate(("m_lucky", "m_glass")):
        d["hand"][i].update(key=key, card=("S_K", "H_K")[i], rank=13, suit=("Spades", "Hearts")[i],
                            suit_nominal_original=(.004, .003)[i])
        d["hand"][i]["ability"]["set"] = "Enhanced"
    n = 16
    pool = sim.StartPool()
    at = pool.add_state(json.dumps(d), allow_history_loss=True)
    core = sim.BalatroCoreVecEnv(n, 1, obs_hide_face_down=True)
    for i in range(n):
        core.set_start(i, pool, at, True)
    active = np.ones(n, np.uint8)
    out = [np.zeros((n, 8282), np.float32), np.zeros((n, 44), np.float32),
           np.zeros((n, 153), np.uint8), np.zeros((n, 33, 3), np.int32), np.zeros((n, 32), np.int32)]
    core.reset_active(np.arange(n, dtype=np.uint64), active, *out)
    assert all((a == a[:1]).all() for a in out)
    assert len(set(core.policy_fingerprints(np.arange(n, dtype=np.int64), *out))) == 1
    comp = [np.zeros((n, 34), np.float32), np.zeros((n, 78, 4), np.float32),
            np.zeros((n, 64), np.int32), np.zeros((n, 64, 2), np.float32)]
    core.computed(active, *comp)
    assert all((a == a[:1]).all() for a in comp)
    picks = np.full((n, 24), -1, np.int32)
    picks[:, :2] = [0, 1]
    assert not any(core.any_order(picks, active))
    picks[:, 1] = -1
    assert all(core.any_order(picks, active))
    # A trailing extra card is malformed, not a singleton.
    picks[:, 2] = 1
    assert not any(core.any_order(picks, active))


def test_unresolved_selected_face_is_generic_play():
    g = sim.Game("NAMECHANCE", "b_red", 8)
    g.step("select")
    d = json.loads(g.state_json())
    for i in range(2):
        d["hand"][i].update(card=("S_K", "H_K")[i], rank=13, suit=("Spades", "Hearts")[i])
    pool = sim.StartPool()
    visible = pool.add_state(json.dumps(d), allow_history_loss=True)
    d["hand"][0]["facing"] = d["hand"][1]["facing"] = "back"
    hidden = pool.add_state(json.dumps(d), allow_history_loss=True)
    assert pool.exact_play_names([(visible, [3, 1]), (hidden, [3, 1])]) == [["Pair", "High Card"], [None, None]]
