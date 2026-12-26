"""Research vector preview must only expose positions the actor can address."""

import json

import antezero_sim as sim
import numpy as np
import pytest
from successor_actor import Buffers
from test_successor_planet_candidates import setup_root


@pytest.mark.parametrize("size", [24, 32])
def test_wide_computed(size):
    g = sim.Game("WIDEHAND", "b_red", 8)
    g.step("select")
    s = json.loads(g.state_json())
    while len(s["hand"]) < size:
        s["hand"].append(s["deck"].pop())
    s["hand_limit"] = s["hand_real_limit"] = size
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(s), allow_history_loss=True)
    if size > 24:
        with pytest.raises(ValueError, match="capacity overflow"):
            setup_root(pool, sid)
        return
    env, active, _ = setup_root(pool, sid)
    c = Buffers(env, 1).base
    env.computed(active, *c)
    assert np.any(c[2] > 0)
    assert np.all((c[2] == -1) | ((c[2] > 0) & (c[2] < (1 << 24))))
