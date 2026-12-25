"""Checks of `joker_belief.py` on the real simulator, and what it gains.

    python3 test_joker_belief.py SITE [--only NAME ...] [--report ROUNDS --cohort K]

SITE holds the unpacked wheel (used read-only). The true order is read only to score a prediction already made,
or to build another game that looks the same to the player.
"""

import argparse
import itertools
import json
import sys
import time
from collections import Counter

import numpy as np
from joker_belief import JokerBelief, View, moves, n_orders, orders, text

sim = None
SPECIAL = [
    "j_joker",
    "j_cavendish",
    "j_blueprint",
    "j_brainstorm",
    "j_abstract",
    "j_photograph",
    "j_misprint",
    "j_scholar",
    "j_smiley",
    "j_baron",
    "j_ride_the_bus",
    "j_green_joker",
    "j_acrobat",
    "j_half",
    "j_duo",
    "j_bloodstone",
    "j_hologram",
    "j_card_sharp",
    "j_blackboard",
    "j_ice_cream",
    "j_triboulet",
    "j_gros_michel",
    "j_even_steven",
    "j_fibonacci",
]


def state(g):
    return json.loads(g.state_json())


def acorn(seed, jokers, chips=1e12, strict=False):
    """(game before, game after) the Acorn is selected; `jokers`: (key, edition, eternal)."""
    keys = [c[0] for c in sim.centers()]
    g = sim.Game(seed, "b_red", 8)
    d = state(g)
    d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 8, "Boss", "bl_final_acorn"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    d["joker_limit"] = d["joker_real_limit"] = max(5, len(jokers))
    g.load_state(json.dumps(d))
    for key, edition, eternal in jokers:
        g.inject(f"inject_joker {keys.index(key)} {edition} {int(eternal)}")
    assert all(
        c["ability"]["eternal"] or not strict or not e for c, (_, _, e) in zip(state(g)["jokers"], jokers, strict=True)
    )
    before = g.clone()
    g.step("select")
    if chips and g.phase == "round":  # so that a strong hand does not end the round
        d = state(g)
        d["blind"]["chips"] = chips
        g.load_state(json.dumps(d))
    return before, g


def plain(*keys, eternal=()):
    return [(k, 0, k in eternal) for k in keys]


def begin(seed, jokers, **kw):
    before, g = acorn(seed, jokers)
    return g, JokerBelief.start(sim, View(before), View(g), **kw)


def act(g, belief, action):
    v = View(g)
    g.step(action)
    return belief.observe(v, action, View(g))


def disguise(g, rng, other_rng=True):
    """Another game the player cannot tell from `g`: its face-down Jokers in another order that can be sold in
    the same slots, other ids, another deck order and other randomness."""
    d = state(g)
    for eternal in (False, True):
        at = [i for i, c in enumerate(d["jokers"]) if c["facing"] == "back" and c["ability"]["eternal"] == eternal]
        cards = [d["jokers"][i] for i in at]
        for i, k in zip(at, rng.permutation(len(at)), strict=True):
            d["jokers"][i] = cards[k]
    if other_rng:
        d["rng"] = state(sim.Game(f"OTHER{rng.integers(10**6)}", "b_red", 8))["rng"]
        rng.shuffle(d["deck"])
    w = g.clone()
    w.load_state(json.dumps(d))
    return w


def truth(g):
    return tuple(text(c) for c in state(g)["jokers"])


def some_play(g, rng):
    n = len(state(g)["hand"])
    return f"play {sum(1 << int(i) for i in rng.choice(n, min(n, int(rng.integers(3, 6))), False))}"


def test_orders_and_prior():
    for cards in (["a"], ["a", "a"], list("abc"), list("aabbc"), list("abcde")):
        got = list(orders(cards))
        assert len(got) == len(set(got)) == n_orders(cards) and set(got) == set(itertools.permutations(cards))
        for t in got:
            row = list(cards)
            for a, b in moves(cards, t):
                row.insert(b, row.pop(a))
            assert tuple(row) == t
    _, b = begin(
        "PRIOR", plain("j_joker", "j_joker", "j_cavendish", "j_half", "j_banner", eternal=("j_half", "j_banner"))
    )
    assert len(b.rows) == 3 * 2
    listed = [Counter() for _ in b.rows[0]]
    for r in b.rows:
        for s, c in zip(listed, r, strict=True):
            s[c] += 1 / len(b.rows)
    for x, y in zip(listed, b.marginal(), strict=True):
        assert x.keys() == y.keys() and all(np.isclose(x[k], y[k]) for k in x)
    return "listed orders are the distinct permutations; the closed form is their share"


def test_hidden_truth_never_enters():
    """Games that look the same give the same View, and the same belief after the same sights."""
    rng, n = np.random.default_rng(1), 0
    for t in range(40):
        js = [(str(k), int(rng.integers(5)), bool(rng.random() < 0.3)) for k in rng.choice(SPECIAL, 5, False)]
        g, b = begin(f"LEAK{t}", js)
        a, w = View(g), View(disguise(g, rng))
        assert vars(a) == vars(w)
        assert not {"rng", "jokers"} & a.state.keys() and None in a.jokers
        if g.phase != "round":
            continue
        # The same action seen to do the same: the belief is a function of what was seen alone.
        p = some_play(g, rng)
        c = JokerBelief(sim, w, [x for x in truth(g) if x], seed=0)
        g.step(p)
        after = View(g)
        assert vars(after) == vars(View(disguise(g, rng)))
        b.observe(a, p, after)
        c.observe(w, p, after)
        assert dict(zip(b.rows, b.weights, strict=True)) == dict(zip(c.rows, c.weights, strict=True))
        n += 1
    return f"{n} rounds"


def test_deterministic_posterior_is_exact():
    """Rows kept are just those that score what was seen when the whole game is replayed with them."""
    rng, sizes = np.random.default_rng(2), []
    sure = [k for k in SPECIAL if k not in ("j_misprint", "j_bloodstone", "j_gros_michel")]
    for t in range(30):
        g, b = begin(f"DET{t}", plain(*map(str, rng.choice(sure, 5, False))))
        alive = [g.clone()]
        first = state(g)
        alive = []
        for order in itertools.permutations(first["jokers"]):
            w = g.clone()
            w.load_state(json.dumps({**first, "jokers": list(order)}))
            alive.append(w)
        for _ in range(3):
            p, chips = some_play(g, rng), g.chips
            act(g, b, p)
            for w in alive:
                w.step(p)
            alive = [w for w in alive if w.chips - chips == g.chips - chips and w.dollars == g.dollars]
            assert not b.last["chance"] and set(b.rows) == {truth(w) for w in alive}
            assert truth(g) in b.rows and np.allclose(b.weights, 1 / len(b.rows))
        sizes.append(len(b.rows))
    return f"30 rounds of 3 hands; of 120 orders {np.median(sizes):.0f} are left (median), {min(sizes)} to {max(sizes)}"


def test_misprint_matches_the_formula():
    """A chance Joker: the posterior against one worked out by hand, for (4 + 0..23 Mult) and X3."""
    worst, ambiguous = 0.0, 0
    for t in range(40):
        g, b = begin(f"MIS{t}", plain("j_misprint", "j_cavendish"))
        d = state(g)
        # One card: High Card, 5 chips and 1 Mult at level 1.
        chips = 5 + min(d["hand"][0]["rank"], 10) + (d["hand"][0]["rank"] == 14)
        act(g, b, "play 1")
        assert b.last["chance"]
        like = (
            np.array(
                [
                    sum(chips * (1 + m) * 3 == g.chips for m in range(24)),  # Misprint first
                    sum(chips * (3 + m) == g.chips for m in range(24)),
                ]
            )
            / 24
        )
        assert like.any(), (g.chips, chips)
        want = like[0] / like.sum()
        got = sum(w for r, w in zip(b.rows, b.weights, strict=True) if "j_misprint" in r[0])
        worst, ambiguous = max(worst, abs(got - want)), ambiguous + (0 < want < 1)
    assert worst < 0.12 and ambiguous > 3, (worst, ambiguous)
    return f"largest error {worst:.3f} over 40 hands, {ambiguous} that both orders explain"


def test_calibrated_in_random_worlds():
    """Truth drawn by the simulator: a slot said to be X with probability p is X that often."""
    rng, said, was = np.random.default_rng(3), [], []
    for t in range(60):
        g, b = begin(f"CAL{t}", plain(*map(str, rng.choice(SPECIAL, 4, False))))
        for _ in range(3):
            act(g, b, some_play(g, rng))
            row = [json.loads(c)["key"] for c in truth(g)]
            for slot, key in zip(b.names(), row, strict=True):
                assert slot.get(key, 0) > 0, "the true Joker was called impossible"
                said += slot.values()
                was += [k == key for k in slot]
    said, was = np.array(said), np.array(was, float)
    out = []
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.95), (0.95, 1.01)):
        m = (said >= lo) & (said < hi)
        if m.sum():
            # Slots and hands of a round go together: at most 60 independent rounds.
            sd = np.sqrt(max(said[m].mean() * (1 - said[m].mean()), 0.002) / min(m.sum(), 60))
            assert abs(said[m].mean() - was[m].mean()) < 4 * sd, (lo, said[m].mean(), was[m].mean())
            out.append(f"{said[m].mean():.2f}/{was[m].mean():.2f} ({m.sum()})")
    return "said/was: " + ", ".join(out)


def test_what_cannot_matter_is_not_learnt():
    g, b = begin("SAME", plain("j_joker", "j_half", "j_banner", "j_misprint"))
    for p in ("play 1", "play 7", "play 31"):
        act(g, b, p)
        assert len(b.rows) == 24 and np.allclose(b.weights, 1 / 24)
    return "adding Jokers leave all 24 orders equal"


def test_eternals_moves_and_sales():
    rng, n = np.random.default_rng(4), 0
    for t in range(25):
        js = [
            ("j_joker", 0, False),
            ("j_cavendish", 0, False),
            ("j_blueprint", 0, True),
            ("j_half", 1, False),
            ("j_acrobat", 0, True),
        ]
        g, b = begin(f"SELL{t}", js)
        assert len(b.rows) == 12
        size = len(b.rows)
        for a in ("move_joker 0 3", "move_joker 4 1"):
            act(g, b, a)
            assert len(b.rows) == size and truth(g) in b.rows
        slot = next(i for i, s in enumerate(View(g).sellable) if s)
        gone, cash = json.loads(truth(g)[slot]), g.dollars
        old = b.marginal()[slot]
        act(g, b, f"sell_joker {slot}")
        assert truth(g) in b.rows and len(b.rows[0]) == 4
        # What was paid tells which Jokers it can have been.
        fits = {c for c in old if json.loads(c)["sell_cost"] == g.dollars - cash}
        assert text(gone) in fits and {len(r) for r in b.rows} == {4}
        left = {tuple(sorted(r)) for r in b.rows}
        assert len(left) == len(fits)
        act(g, b, some_play(g, rng))
        assert truth(g) in b.rows
        n += 1
    return f"{n} rounds"


def test_new_face_up_joker_stays():
    """Judgement during the round adds a Joker that lies face up: its slot is known."""
    g, b = begin("JUDGE", plain("j_joker", "j_cavendish", "j_half"))
    g.inject("inject_cons 0 20 0")
    use = [c for c in g.legal_codes() if c.startswith("use")]
    assert state(g)["consumables"][0]["key"] == "c_judgement" and use, (state(g)["consumables"], use)
    act(g, b, use[0])
    v = View(g)
    assert v.jokers[:3] == (None,) * 3 and v.jokers[3] is not None, v.jokers
    assert (
        list(b.marginal()[3]) == [v.jokers[3]]
        and np.isclose(b.marginal()[3][v.jokers[3]], 1)
        and truth(g) in b.rows
        and len(b.rows) == 6
    )
    return json.loads(v.jokers[3])["key"]


def test_sampled_agrees_with_listed():
    rng, worst = np.random.default_rng(5), 0.0
    for t in range(6):
        js = plain(*map(str, rng.choice(SPECIAL, 6, False)))
        g, b = begin(f"PART{t}", js)
        g2, s = begin(f"PART{t}", js, exact_rows=10)
        assert b.exact and not s.exact
        for _ in range(2):
            p = some_play(g, rng)
            act(g, b, p)
            act(g2, s, p)
            for x, y in zip(b.names(), s.names(), strict=True):
                worst = max(worst, *(abs(x.get(k, 0) - y.get(k, 0)) for k in x))
    assert worst < 0.12, worst
    return f"largest difference of a probability {worst:.3f}"


def test_reveal():
    before, g = acorn("REVEAL", plain("j_joker", "j_cavendish"), chips=1)
    b = JokerBelief.start(sim, View(before), View(g))
    act(g, b, "play 31")
    assert g.phase != "round" and b.revealed and b.rows == [truth(g)]
    return "ok"


def test_audit_candidate_previews():
    """`shuffled_jokers` (src/obs/candidates.rs): do scored plays keep to orders the player knows are possible?

    In each case only one order is possible, so the plays must score as with every Joker face up. In the
    control the order does not matter. Reports the state of the wheel, does not fail on it."""
    cases = {
        "Eternal": (plain("j_joker", "j_blueprint", eternal=("j_blueprint",)), None),
        "one face up": (plain("j_joker", "j_blueprint"), "j_blueprint"),
        "control": (plain("j_joker", "j_banner", eternal=("j_banner",)), None),
    }
    out = {}
    for title, (js, shown) in cases.items():
        wrong = 0
        for t in range(20):
            _, g = acorn(f"AUDIT{t}", js, strict=True)
            d = state(g)
            for c in d["jokers"]:
                c["facing"] = "front" if c["key"] == shown else "back"
            g.load_state(json.dumps(d))
            for c in d["jokers"]:
                c["facing"] = "front"
            up = g.clone()
            up.load_state(json.dumps(d))
            for k in range(8):  # the worlds of `resample_hidden` already keep to them
                w = g.clone()
                w.resample_hidden(f"{k}")
                assert truth(w) == truth(g)
            # Scored plays, matched by their cards.
            a, b = (
                {tuple(o): f for o, f in zip(x["ops"][: x["n_ops"]].tolist(), x["ops_f"][: x["n_ops"]], strict=True)}
                for x in (y.encode(8, False, False, False) for y in (g, up))
            )
            both = a.keys() & b.keys()
            assert both
            diff = np.max([np.abs(a[o] - b[o]) for o in both], 0)
            wrong += bool((diff > 1e-3).sum() > 1)  # one column tells that chance is involved
        out[title] = wrong
    assert out["control"] == 0, out
    bug = out["Eternal"] + out["one face up"]
    return f"decisions of 20 that score impossible orders: {out}" + (" (BUG PRESENT)" if bug else " (fixed)")


def report(rounds, cohort):
    """Top-1 accuracy, NLL and next-score error per number of hands seen, over fresh random rounds."""
    keys = [c[0] for c in sim.centers() if c[0].startswith("j_")]
    for title, pool, size, eternal in (
        ("any Jokers", keys, 5, 0.3),
        ("order-sensitive", SPECIAL, 5, 0.0),
        ("order-sensitive, some Eternal", SPECIAL, 5, 0.3),
        ("order-sensitive, 8 slots", SPECIAL, 8, 0.0),
    )[cohort : cohort + 1]:
        rng, rows, cost, skipped, flags = np.random.default_rng(6), {}, [], 0, Counter()
        n = rounds
        for t in range(n):
            js = [(str(k), 0, bool(rng.random() < eternal)) for k in rng.choice(pool, size, False)]
            try:
                g, b = begin(f"REP{title[:3]}{size}{t}", js)
            except ValueError:
                skipped += 1
                continue
            if g.phase != "round" or b.revealed:
                skipped += 1  # Chicot
                continue
            for hand in range(4):
                p = some_play(g, rng)
                guess, v, mask = b.names(), View(g), [int(p.split()[1])]
                row = [json.loads(c)["key"] for c in truth(g)]
                got = np.array([s.get(k, 0) for s, k in zip(guess, row, strict=True)])
                best = [max(s.values()) for s in guess]
                # A tie for the top counts as the chance of picking right.
                top = [
                    (s.get(k, 0) >= m - 1e-9) / sum(v >= m - 1e-9 for v in s.values())
                    for s, k, m in zip(guess, row, best, strict=True)
                ]
                flat = Counter(row)
                full = [flat[k] / len(row) for k in row]
                rec = rows.setdefault(hand, [])
                if hand == 3:
                    rec.append(
                        (
                            np.mean(top),
                            -np.log(np.maximum(got, 1e-9)).mean(),
                            -np.log(full).mean(),
                            float((got == 0).any()),
                            np.nan,
                            np.nan,
                            np.nan,
                        )
                    )
                    break
                # The same hand scored by the belief, by the order-free prior, and with every slot shuffled.
                down = [c for c, up in zip(truth(g), v.jokers, strict=True) if up is None]
                prior = JokerBelief(sim, v, down)
                every = JokerBelief(sim, v, down)
                every.rows = (
                    list(orders(truth(g)))
                    if size == 5
                    else [tuple(truth(g)[i] for i in rng.permutation(size)) for _ in range(256)]
                )
                every.weights = np.ones(len(every.rows))
                value = [x.values(v, mask)[0, 0] for x in (every, prior, b)]
                old, start = g.chips, time.perf_counter()
                g.step(p)
                rec.append(
                    (
                        np.mean(top),
                        -np.log(np.maximum(got, 1e-9)).mean(),
                        -np.log(full).mean(),
                        float((got == 0).any()),
                        *(abs(np.log1p(x) - np.log1p(g.chips - old)) for x in value),
                    )
                )
                b.observe(v, p, View(g))
                cost.append(time.perf_counter() - start)
                flags.update([k for k in ("chance", "unexplained") if b.last.get(k)])
                if b.revealed or g.phase != "round":
                    break
        print(f"\n{title}: {size} Jokers, {n - skipped} rounds ({skipped} left out)", flush=True)
        for hand, rec in rows.items():
            r = np.array(rec)
            se = r[:, 1].std() / len(r) ** 0.5
            print(
                f"  after {hand} hands: top1 {r[:, 0].mean():.3f}  NLL {r[:, 1].mean():.3f} +- {se:.3f}  (every slot alike: {r[:, 2].mean():.3f})  "
                f"truth ruled out {int(r[:, 3].sum())}  n={len(r)}  log error of the next score: "
                f"every slot shuffled {r[:, 4].mean():.3f}, prior {r[:, 5].mean():.3f}, belief {r[:, 6].mean():.3f}"
            )
        print(
            f"  update: median {np.median(cost) * 1e3:.0f} ms, 95% {np.quantile(cost, 0.95) * 1e3:.0f} ms, max {max(cost) * 1e3:.0f} ms; {dict(flags)} of {len(cost)}",
            flush=True,
        )


def main():
    global sim
    p = argparse.ArgumentParser()
    p.add_argument("site")
    p.add_argument("--only", nargs="*")
    p.add_argument("--report", type=int, default=0)
    p.add_argument("--cohort", type=int, default=0, help="0 to 3, see `report`")
    o = p.parse_args()
    sys.path.insert(0, o.site)
    import antezero_sim

    assert o.site in antezero_sim.__file__, antezero_sim.__file__
    sim = antezero_sim
    if o.report:
        return report(o.report, o.cohort)
    failed = 0
    for key, test in list(globals().items()):
        if key.startswith("test_") and (not o.only or key in o.only):
            start = time.perf_counter()
            try:
                result = test()
            except Exception as e:  # noqa: BLE001 - report every test
                import traceback

                traceback.print_exc()
                failed, result = failed + 1, f"FAILED {type(e).__name__}"
            print(f"{key}: {result} ({time.perf_counter() - start:.1f}s)", flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
