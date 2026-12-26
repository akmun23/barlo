"""Exact native semantics regressions for independent consumable research."""

import collections
import math

import antezero_sim as sim
from capacity_budget import public_key, step_public
from consumable_teacher import PLANET_HANDS, state, wheel_theory


def fixture(jokers=(), cons=(1, 4, 0)):
    g = sim.Game("CONSUMABLE-REGRESSION", "b_red", 8)
    step_public(g, "select")
    for j in jokers:
        g.inject(f"inject_joker {j[0]} {j[1]} 0")
    g.inject(f"inject_cons {cons[0]} {cons[1]} {cons[2]}")
    return g


def test_planet_exact():
    for idx, hand in enumerate(PLANET_HANDS):
        g = fixture(((54, 0), (104, 0)), (1, idx, 0))
        before = state(g)
        u, s = g.clone(), g.clone()
        step_public(u, "use 0 0")
        step_public(s, "sell_consumable 0")
        after, sold = state(u), state(s)
        assert all(v["level"] == before["hands"][k]["level"] + int(k == hand) for k, v in after["hands"].items())
        assert sold["hands"] == before["hands"]
        assert math.isclose(after["jokers"][0]["ability"]["x_mult"], 1.1)
        assert math.isclose(sold["jokers"][0]["ability"]["x_mult"], 1.0)
        assert math.isclose(sold["jokers"][1]["ability"]["x_mult"], 1.25)
        assert math.isclose(after["jokers"][1]["ability"]["x_mult"], 1.0)
        assert sold["dollars"] == before["dollars"] + before["consumables"][0]["sell_cost"]
        assert after["dollars"] == before["dollars"]


def test_wheel_no_eligible():
    g = fixture(((54, 1),), (0, 10, 0))
    before = state(g)
    assert wheel_theory(before) == {"none": 1.0, "foil": 0.0, "holo": 0.0, "polychrome": 0.0}
    assert "use 0 0" not in g.legal_codes()
    assert "sell_consumable 0" in g.legal_codes()


def test_wheel_exists_and_probability():
    for obs in (1, 2):
        jokers = ((54, 1), (104, 0)) + (((125, 0),) if obs == 2 else ())
        root = fixture(jokers, (0, 10, 0))
        before = state(root)
        key = public_key(root)
        theory = wheel_theory(before)
        n = 4096
        counts = collections.Counter()
        for k in range(n):
            g = root.clone()
            g.resample_hidden(f"WHEEL-{obs}-{k}")
            if k < 10:
                assert public_key(g) == key
            step_public(g, "use 0 0")
            after = state(g)
            changed = [
                j["edition"]
                for j, b in zip(after["jokers"], before["jokers"], strict=True)
                if j["edition"] != b["edition"]
            ]
            assert len(changed) <= 1
            assert after["jokers"][0]["edition"] == "foil"
            assert after["dollars"] == before["dollars"]
            assert not after["consumables"]
            counts[changed[0] if changed else "none"] += 1
        for label, p in theory.items():
            # 5-sigma tolerance on deterministic seed panel; chance mechanics
            # checked statistically, not brittle exact expected sample counts.
            assert abs(counts[label] / n - p) <= 5 * math.sqrt(p * (1 - p) / n) + 0.002, (label, counts, theory)
        assert not counts["negative"]
        print("wheel distribution, probabilities =", obs, n, dict(counts), theory)


if __name__ == "__main__":
    test_planet_exact()
    test_wheel_no_eligible()
    test_wheel_exists_and_probability()
    print("all consumable mechanics regressions passed")
