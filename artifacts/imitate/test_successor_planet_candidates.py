"""Actual native Celestial pick/skip nomination; no model, labels or outcomes bank.

Five recorded legal fresh starts cover all nine ordinary Planets and a naturally
offered Black Hole. Three staged, history-incomplete Ante2 Meteor fixtures
cover the legitimately unlocked secret-hand Planets. The latter must never
qualify as clean training roots.
"""

import json

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from harvest_coverage import coverage_v3_legal, v3_public_items
from mechanic_terminal_teacher import v3_nominate
from own_terminal_teacher import successor_terminal_status
from successor_mechanic_candidates import VMAP, candidate_evidence, successor_candidate_arms

# Exact legal action scripts (hand positions in StartPool's replay syntax).
SCRIPTS = (
    "seed PC00004 deck b_checkered stake 1\nselect\nplay 2 3 5 6\nplay 0 2 3 4 6\ncash_out\nopen 1\n",
    "seed PC00006 deck b_checkered stake 1\nselect\nplay 1 2 4 5 7\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00008 deck b_checkered stake 1\nselect\nplay 0 1 5 6 7\nplay 0 1 2 3 7\ncash_out\nopen 1\n",
    "seed PC00017 deck b_checkered stake 1\nselect\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00028 deck b_checkered stake 1\nselect\nplay 0 1 2 3 4\nplay 0 3 5 6 7\ncash_out\nopen 1\n",
)
NORMAL = frozenset(
    "c_mercury c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_pluto c_black_hole".split()
)
SECRET = (
    ("c_planet_x", "Five of a Kind"),
    ("c_ceres", "Flush House"),
    ("c_eris", "Flush Five"),
)
SKIP = exact.CANONICAL_ACTIONS.index("SKIP_PACK")
PICK = exact.CANONICAL_ACTIONS.index("PICK_0")


def setup_root(pool, sid):
    assert tuple(sim.balatro_action_names()) == exact.CANONICAL_ACTIONS
    assert tuple(map(tuple, sim.balatro_action_selection_map())) == exact.NATIVE_SELECTOR_MAP
    core = sim.BalatroCoreVecEnv(1, 1, obs_hide_face_down=True)
    core.set_start(0, pool, sid, False)
    active = np.ones(1, np.uint8)
    buffers = (
        np.zeros((1, sim.balatro_obs_layout()[1]), np.float32),
        np.zeros((1, 44), np.float32),
        np.zeros((1, exact.N_ACTIONS), np.uint8),
        np.zeros((1, exact.N_SELECTORS, 3), np.int32),
        np.zeros((1, 32), np.int32),
    )
    core.reset_active(np.ones(1, np.uint64), active, *buffers)
    return core, active, buffers


def qualify_choices(pool, sid, *, clean):
    state = json.loads(pool.state_json(sid))
    offered = [c["key"] for c in state["pack_cards"]]
    core, active, buf = setup_root(pool, sid)
    obs, _, mask, spec, ctx = [b[0].copy() for b in buf]
    zone_counts = core.actor_zone_counts([0])[0]
    legal = coverage_v3_legal(mask, spec)
    root = dict(
        family="planet_pack", ante=state["ante"], hctx=ctx.tolist(),
        zone_counts=zone_counts, action=SKIP, picks=(), legal=legal,
        public_items=v3_public_items(obs, legal),
    )
    inputs = exact.Buffers(core, 1)
    if clean:
        assert core.public_history_complete([0]) == [True]
        packet = inputs.rows(active, [0])
        entry = v3_nominate(root, obs, mask, spec, packet, 0)
        arms = entry["actions"]
        assert not entry["evidence"]["unrepresented_legal"]
    else:
        # Never pass this staged diagnostic through the clean packet guard.
        assert core.public_history_complete([0]) == [False]
        with pytest.raises(exact.UnsupportedPublicEvidence):
            inputs.rows(active, [0])
        core.computed(active, *inputs.base)
        arms = successor_candidate_arms(
            root, obs, inputs.base[2][0], inputs.base[3][0], mask, spec, VMAP
        )
    expected = {(SKIP, ()), *((PICK + i, ()) for i in range(len(offered)))}
    assert arms[0] == (SKIP, ())
    assert len(arms) == len(set(arms)) and set(arms) == expected
    for i, key in enumerate(offered):
        assert candidate_evidence(obs, (PICK + i, ()))["item"] == key
    # This is the same exact pointer/ordered macro validation and native
    # checked-step status used by SuccessorNative.preflight_arms, without
    # instantiating a model or a frozen/qualified terminal registry.
    for a, picks in arms:
        core.reset_active(np.ones(1, np.uint64), active, *buf)
        for actual, original in zip((buf[0][0], buf[2][0], buf[3][0], buf[4][0]),
                                    (obs, mask, spec, ctx), strict=True):
            np.testing.assert_array_equal(actual, original)
        act = np.array([a], np.int32)
        chosen = exact.pad_macro(a, picks)[None]
        assert exact.decision_disposition(
            buf[2], buf[3], buf[4], np.asarray([zone_counts]), act, chosen
        ) == ["action-choice"]
        info = core.step_active(act, chosen, active, *buf)
        assert successor_terminal_status(info, active) == []
    return set(offered), len(arms)


def test_all_ordinary_planets_and_black_hole_natural_public_candidates():
    pool = sim.StartPool()
    seen = set()
    arms = 0
    for script in SCRIPTS:
        sid = pool.add(script, [len(script.splitlines()) - 1])[0]
        assert sid >= 0
        items, count = qualify_choices(pool, sid, clean=True)
        seen.update(items)
        arms += count
    assert seen == NORMAL
    assert arms == 26


@pytest.mark.parametrize("item, hand", SECRET)
def test_secret_planet_public_candidate_in_staged_ante2_meteor(item, hand):
    # Meteor cannot be offered in Ante1; stage an Ante2 publicly visible
    # tag and an actually possible secret-hand unlock, not a clean episode.
    g = sim.Game("PLANETS", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["hands"][hand]["played"] = 1
    state["hands"][hand]["visible"] = True
    state["blind_tags"]["Small"] = "tag_meteor"
    g.load_state(json.dumps(state))
    assert "skip" in g.legal_codes()
    g.step_observed("skip")
    state = json.loads(g.state_json())
    offered = state["pack_cards"]
    assert state["pack_choices"] == 2 and len(offered) == 5
    i = next((i for i, c in enumerate(offered) if c["key"] == item), None)
    if i is not None:
        offered[0], offered[i] = offered[i], offered[0]
    else:
        offered[0]["key"] = item  # same Planet set/cost, legally unlocked
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(state), allow_history_loss=True)
    seen, arms = qualify_choices(pool, sid, clean=False)
    assert item in seen and arms == 6
