"""The native face-down joker posterior against the Python proof (artifacts/imitate/joker_belief.py).

    python check_joker_belief.py SITE [--rounds N] [--cohort K]

SITE holds the unpacked wheel. Both follow the same rounds against Amber Acorn and see the same. Printed per number of
hands seen: how often the likeliest joker is the true one, the surprise (NLL) per slot, the error of the next hand's
log score, and what an update costs. The true order is read only to score a prediction already made.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

WORLDS = 128  # native worlds per score estimate; the proof takes up to 64 rows in 8 worlds
COHORTS = (("any jokers", 5, 0.3), ("order-sensitive", 5, 0.0), ("order-sensitive, some eternal", 5, 0.3), ("order-sensitive, 8 slots", 8, 0.0))


def acorn(sim, seed, jokers):
    """The games before and after the Acorn is selected, in an ante whose blind no hand here beats: loading a state
    during the round would drop the native history."""
    keys = [c[0] for c in sim.centers()]
    g = sim.Game(seed, "b_red", 1, True)
    d = json.loads(g.state_json())
    d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 16, "Boss", "bl_final_acorn"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    d["joker_limit"] = d["joker_real_limit"] = max(5, len(jokers))
    g.load_state(json.dumps(d))
    for key, eternal in jokers:
        g.inject(f"inject_joker {keys.index(key)} 0 {int(eternal)}")
    before = g.clone()
    g.step_observed("select")
    return before, g


def native_score(g, mask):
    """Expected gain of a play over worlds drawn from the native posterior."""
    total = 0.0
    for k in range(WORLDS):
        w = g.clone()
        w.resample_hidden(f"N{k}")
        w.step(f"play {mask}")
        total += w.chips - g.chips
    return total / WORLDS


def measure(slots, row):
    """Top-1 (a tie counts as the chance of picking right) and NLL per slot; whether the truth was ruled out."""
    got = np.array([s.get(k, 0.0) for s, k in zip(slots, row, strict=True)])
    top = [(p >= max(s.values()) - 1e-9) / sum(v >= max(s.values()) - 1e-9 for v in s.values()) for s, p in zip(slots, got, strict=True)]
    return np.mean(top), -np.log(np.maximum(got, 1e-9)).mean(), float((got <= 0).any())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("site")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--cohort", type=int, default=1, choices=range(len(COHORTS)))
    o = p.parse_args()
    sys.path[:0] = [o.site, str(Path(__file__).resolve().parents[5] / "imitate")]
    import antezero_sim as sim
    import joker_belief as proof
    from test_joker_belief import SPECIAL  # the proof's own test, found before this file

    assert o.site in sim.__file__, sim.__file__
    title, size, eternal = COHORTS[o.cohort]
    pool = [c[0] for c in sim.centers() if c[0].startswith("j_")] if o.cohort == 0 else SPECIAL
    rng = np.random.default_rng(6)
    records, cost, apart, left_out, lost = {}, {"native": [], "proof": []}, [], 0, {}
    for t in range(o.rounds):
        jokers = [(str(k), bool(rng.random() < eternal)) for k in rng.choice(pool, size, False)]
        before, g = acorn(sim, f"NP{o.cohort}x{t}", jokers)
        if g.phase != "round" or g.joker_posterior()[0] == "shown":
            left_out += 1  # Chicot
            continue
        try:
            belief = proof.JokerBelief.start(sim, proof.View(before), proof.View(g))
        except ValueError:
            left_out += 1  # which jokers lie face down was decided by chance
            continue
        for hand in range(4):
            source, slots = g.joker_posterior()
            if source not in ("prior", "evidence"):
                lost[source] = lost.get(source, 0) + 1
                break
            row = [c["key"] for c in json.loads(g.state_json())["jokers"]]
            native, proven = [dict(s) for s in slots], belief.names()
            apart.append(max(abs(a.get(k, 0) - b.get(k, 0)) for a, b in zip(native, proven, strict=True) for k in a.keys() | b.keys()))
            record = [*measure(native, row), *measure(proven, row)]
            if hand == 3:
                records.setdefault(hand, []).append([*record, np.nan, np.nan])
                break
            held = len(json.loads(g.state_json())["hand"])
            mask = sum(1 << int(i) for i in rng.choice(held, min(held, int(rng.integers(3, 6))), False))
            view, chips = proof.View(g), g.chips
            guesses = native_score(g, mask), belief.values(view, [mask])[0, 0]
            plain = g.clone()
            plain.step(f"play {mask}")
            start = time.perf_counter()
            g.step_observed(f"play {mask}")
            cost["native"].append(time.perf_counter() - start)
            assert plain.canonical() == g.canonical(), "observing changed the game"
            records.setdefault(hand, []).append([*record, *(abs(np.log1p(x) - np.log1p(g.chips - chips)) for x in guesses)])
            if g.phase != "round":
                break
            start = time.perf_counter()
            belief.observe(view, f"play {mask}", proof.View(g))
            cost["proof"].append(time.perf_counter() - start)

    print(f"{title}: {o.rounds - left_out} rounds, {left_out} left out, native fallbacks {lost}")
    for hand, rows in records.items():
        r = np.array(rows)
        for who, i, j in (("native", 0, 6), ("proof ", 3, 7)):
            print(f"  after {hand} hands, {who}: top1 {r[:, i].mean():.3f}  NLL {r[:, i + 1].mean():.3f}  truth ruled out {int(r[:, i + 2].sum())}"
                  f"  log error of the next score {r[:, j].mean():.3f}  (n={len(r)})")
    for who, times in cost.items():
        print(f"  {who} update: median {np.median(times) * 1e3:.1f} ms, 95% {np.quantile(times, 0.95) * 1e3:.1f} ms, max {max(times) * 1e3:.1f} ms")
    print(f"  largest difference of a probability per state: median {np.median(apart):.3f}, 95% {np.quantile(apart, 0.95):.3f}")
    r = np.concatenate([np.array(rows) for rows in records.values()])
    assert r[:, 2].sum() == 0 or size > 5, "the native posterior ruled out the truth"
    assert r[:, 1].mean() < r[:, 4].mean() + 0.05, "the native posterior is clearly worse than the proof"
    print("ok")


if __name__ == "__main__":
    main()
