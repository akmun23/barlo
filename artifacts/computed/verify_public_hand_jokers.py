"""Explicit V18-only actor regression; run with the isolated research wheel."""

import json

import antezero_sim as sim
import numpy as np
from antezero_agent.env import ACTIONS


def setup(jokers, post_select=False, seed="LEAKACRN"):
    game = sim.Game(seed, "b_red", 8, True)
    state = json.loads(game.state_json())
    state["ante"] = 8
    state["blind_on_deck"] = "Boss"
    state["blind_choices"]["Boss"] = "bl_final_acorn"
    state["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    game.load_state(json.dumps(state))
    keys = [x[0] for x in sim.centers()]
    for key in jokers:
        game.inject(f"inject_joker {keys.index(key)} 0 0")
    if post_select:
        game.step_observed("select")

    n = 12
    core = sim.BalatroCoreVecEnv(n, 1, obs_hide_face_down=True)
    pool = sim.StartPool()
    point = pool.add_state(game.state_json())
    buffers = [
        np.zeros((n, 8282), np.float32),
        np.zeros((n, 44), np.float32),
        np.zeros((n, 152), np.uint8),
        np.zeros((n, 32, 3), np.int32),
        np.zeros((n, 32), np.int32),
    ]
    live = np.ones(n, np.uint8)
    for i in range(n):
        core.set_start(i, pool, point, True)
    core.reset_active(np.arange(n, dtype=np.uint64), live, *buffers)
    return core, buffers, live


def step(core, buffers, live, action, cards=()):
    picks = np.full((len(live), 5), -1, np.int32)
    picks[:, : len(cards)] = cards
    info = core.step_active(np.full(len(live), ACTIONS.index(action), np.int32), picks, live, *buffers)
    assert not info["illegal"].any()


def computed(core, live):
    n = len(live)
    buffers = [
        np.zeros((n, 34), np.float32),
        np.zeros((n, 78, 4), np.float32),
        np.zeros((n, 64), np.int32),
        np.zeros((n, 64, 2), np.float32),
        np.zeros((n, 373), np.float32),
    ]
    core.computed(live, *buffers)
    return buffers


def verify():
    core, buf, live = setup(("j_four_fingers", "j_shortcut"), post_select=True)
    assert np.all(buf[-1][:, 25] == 3)
    step(core, buf, live, "SELL_JOKER_0")
    comp = computed(core, live)
    assert all(np.array_equal(a, np.broadcast_to(a[0], a.shape)) for a in [*buf, *comp])
    assert np.all(buf[-1][:, 25] == 0)
    assert np.all(comp[0][:, 30:32] == 0)
    assert np.all(buf[2][:, ACTIONS.index("PLAY")])
    step(core, buf, live, "PLAY", (0,))
    print("same-price sale: all ten input arrays exact, generic play legal")

    core, buf, live = setup(("j_four_fingers", "j_joker"))
    assert np.all(buf[-1][:, 25] == 1)
    step(core, buf, live, "SELL_JOKER_0")
    assert set(buf[0][:, 12]) == {5, 7}
    assert np.array_equal(buf[-1][:, 25], (buf[0][:, 12] == 5).astype(np.int32))
    print("observably distinct-price sale: exact revealed survivor")

    core, buf, live = setup(("j_four_fingers", "j_misprint", "j_joker"), seed="CHANCEAC")
    assert np.all(buf[-1][:, 25] == 1)
    step(core, buf, live, "PLAY", (0,))
    assert np.all(buf[-1][:, 25] == 1)
    step(core, buf, live, "SELL_JOKER_0")
    assert np.all(buf[-1][:, 25] == 0)
    assert np.all(buf[2][:, ACTIONS.index("PLAY")])
    print("sampled score then concealed sale: no false certainty")


if __name__ == "__main__":
    verify()
