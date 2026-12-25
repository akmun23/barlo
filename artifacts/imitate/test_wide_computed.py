"""Research vector preview must only expose positions the actor can address."""

import json

import antezero_sim as sim
import numpy as np


def main():
    g = sim.Game("WIDEHAND", "b_red", 8)
    g.step("select")
    s = json.loads(g.state_json())
    while len(s["hand"]) < 32:
        s["hand"].append(s["deck"].pop())
    s["hand_limit"] = s["hand_real_limit"] = 32
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(s))
    env = sim.BalatroCoreVecEnv(1, 1, obs_hide_face_down=True)
    env.set_start(0, pool, sid, False)
    o = [
        np.zeros((1, 8282), np.float32),
        np.zeros((1, 44), np.float32),
        np.zeros((1, 152), np.uint8),
        np.zeros((1, 32, 3), np.int32),
        np.zeros((1, 32), np.int32),
    ]
    env.reset_all(np.array([123], np.uint64), *o)
    c = [
        np.zeros((1, 34), np.float32),
        np.zeros((1, 78, 4), np.float32),
        np.zeros((1, 64), np.int32),
        np.zeros((1, 64, 2), np.float32),
    ]
    env.computed(np.ones(1, np.uint8), *c)
    assert np.any(c[2] > 0)
    assert np.all((c[2] == -1) | ((c[2] > 0) & (c[2] < (1 << 24))))
    print("ok: 32-card hand, all computed masks fit 24 actor-visible positions")


if __name__ == "__main__":
    main()
