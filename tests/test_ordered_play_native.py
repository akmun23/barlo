"""Exact native batch order outcomes and source state integrity."""

import antezero_sim
import numpy as np
import pytest
from puzzle_order_compute import discover_ordered


def test_exact_ordered_play_batch_with_jokers_and_hand_orders():
    g = antezero_sim.Game("ORDTEST", "b_red", 8, False)
    # Two distinct injected Jokers, then native blind selection and real hands.
    g.inject("inject_joker 0 0 0")
    g.inject("inject_joker 1 0 0")
    g.step("select")
    for seed in ("ORDW0", "ORDW1", "ORDW2"):
        g.resample_hidden(seed)
        before = g.state_json()
        js = [[], [(0, 1)]]
        hs = [([], 1), ([], 3), ([(1, 0)], 1), ([(1, 0)], 3)]
        actual = discover_ordered(g, js, hs)
        expected = np.zeros((len(js), len(hs), 4))
        for j, jm in enumerate(js):
            for i, (hm, mask) in enumerate(hs):
                x = g.clone()
                for f, t in jm:
                    x.step(f"move_joker {f} {t}")
                for f, t in hm:
                    x.step(f"move_hand {f} {t}")
                x.step(f"play {mask}")
                expected[j, i] = (
                    x.chips - g.chips,
                    x.blinds_cleared > g.blinds_cleared,
                    x.dollars - g.dollars,
                    x.is_terminal() and not x.run_won,
                )
        np.testing.assert_array_equal(np.stack(actual, axis=-1), expected)
        assert g.state_json() == before
        with pytest.raises(RuntimeError):
            g.exact_ordered_play_outcomes([[(0, 0)]], hs)
        with pytest.raises(RuntimeError):
            g.exact_ordered_play_outcomes(js, [([], 0)])
        assert g.state_json() == before
