"""Staged, history-incomplete pack diagnostics only. Never clean corpus roots.

Board uses setup_root, rejects clean packet admission, and computes native
public inputs for successor_candidate_arms and checked ordered steps.
"""

import json

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from harvest_coverage import PHASES
from mechanic_coverage_audit import INV, group
from mechanic_requirements import RULES
from successor_mechanic_candidates import candidate_evidence
from test_successor_final_boss_candidates import Board, idx

PICK, SKIP = idx("PICK_0"), idx("SKIP_PACK")
PASS = (SKIP, ())
TAROTS = ("c_justice", "c_chariot", "c_lovers", "c_devil", "c_tower")
ENHANCEMENTS = dict(zip(TAROTS, ("m_glass", "m_steel", "m_wild", "m_gold", "m_stone"), strict=True))
SEALS = ("c_medium", "c_talisman", "c_trance", "c_deja_vu")


def open_pack(kind, size, *, full=False):
    # Recorded Checkered start. Leave the guaranteed first Buffoon to native.
    g = sim.Game("PC00017", "b_checkered", 1)
    g.step_observed("select")
    g.step_observed("play 47")
    state = json.loads(g.state_json())
    key = f"p_{kind}_{size}_1"
    state["used_packs"] = [None, key]
    g.load_state(json.dumps(state))
    if full and kind == "arcana":
        for planet in (0, 1):
            g.inject(f"inject_cons 1 {planet} 0")
    if full and kind == "buffoon":
        for joker in range(5):  # Joker and the four ordinary suit Jokers
            g.inject(f"inject_joker {joker} 0 0")
    g.step_observed("cash_out")
    shop = json.loads(g.state_json())
    assert shop["shop_booster"][1]["key"] == key
    assert "open 1" in g.legal_codes()
    g.step_observed("open 1")
    state = json.loads(g.state_json())
    assert state["used_packs"][1] == "USED" and state["pack_interrupt"] == "SHOP"
    cards = state["pack_cards"]
    assert state["pack_size"] == len(cards)
    assert all(c["facing"] == "front" for c in cards)
    if kind in ("arcana", "spectral"):
        # Stage distinct ordinary same-set, same-price consumables. Keep
        # native card IDs, hand draw and the duplicate-exclusion pool intact.
        tarot = kind == "arcana"
        pool = TAROTS + ("c_hermit", "c_temperance") if tarot else SEALS
        if full:
            pool = ("c_emperor", "c_high_priestess") + pool
        used = set(state["used_jokers"]) - {c["key"] for c in cards}
        offers = [k for k in pool if k not in used][: len(cards)]
        for c, item in zip(cards, offers, strict=True):
            assert c["ability"]["set"] == ("Tarot" if tarot else "Spectral")
            assert c["base_cost"] == (3 if tarot else 4)
            c["key"] = item
        state["used_jokers"] = sorted(used.union(offers))
        g.load_state(json.dumps(state))
    return g


def choices(g, remaining, count):
    b = Board(g.state_json())
    assert b.obs[30] == remaining and b.counts[0, 6] == count
    cards = json.loads(g.state_json())["pack_cards"]
    assert len(cards) == count
    codes = g.legal_codes()
    assert "skip_pack" in codes
    expected = {PASS}
    for code in codes:
        if code.startswith("pick "):
            _, slot, bits = code.split()
            targets = tuple(i for i in range(exact.WIDTH) if int(bits) >> i & 1)
            expected.add((PICK + int(slot), targets))
    arms = sorted(arm for arm in b.arms(PASS) if PICK <= arm[0] <= SKIP)
    assert set(arms) == expected
    assert set(np.flatnonzero(b.buf[2][0, PICK : SKIP + 1]) + PICK) == {a for a, _ in arms}
    for arm in arms:
        if arm != PASS:
            assert candidate_evidence(b.obs, arm)["item"] == cards[arm[0] - PICK]["key"]
    # Validate every ordered pointer and STOP, including unstepped alternatives.
    n = len(arms)
    assert (
        exact.decision_disposition(
            *(np.repeat(x, n, axis=0) for x in (*b.buf[2:], b.counts)),
            np.array([a for a, _ in arms], np.int32),
            np.stack([exact.pad_macro(*arm) for arm in arms]),
        )
        == ["action-choice"] * n
    )
    return b, arms


@pytest.mark.parametrize(
    "kind,base",
    [
        ("arcana", 3),
        ("celestial", 3),
        ("standard", 3),
        ("buffoon", 2),
        ("spectral", 2),
    ],
)
@pytest.mark.parametrize("size,extra,initial", [("normal", 0, 1), ("jumbo", 2, 1), ("mega", 2, 2)])
def test_pack_matrix(kind, base, size, extra, initial):
    g = open_pack(kind, size)
    phase = {"arcana": "tarot", "celestial": "planet"}.get(kind, kind) + "_pack"
    total = base + extra
    continued = None
    for remaining in range(initial, 0, -1):
        count = total - initial + remaining
        rule = RULES[f"p_{kind}_{size}:{remaining}"]
        assert rule.pack == (total, initial, remaining)
        assert f"p_{kind}_{size}_1" in rule.items
        b, arms = choices(g, remaining, count)
        assert b.obs[PHASES.index(phase)] == 1
        assert {a for a, _ in arms} == {*range(PICK, PICK + count), SKIP}
        before = b.obs.copy()
        if continued is not None:
            for zone in ("pack", "hand", "jokers", "hand_levels"):
                np.testing.assert_array_equal(group(before, zone), group(continued, zone))
        for a in range(PICK, PICK + count):
            item = INV["center"][group(before, "pack")[a - PICK, 1]]
            targets = [(i,) for i in range(8)] if item in TAROTS + SEALS else [()]
            assert [p for action, p in arms if action == a] == targets

        # Step skip and one representative per slot, plus a contrasting target.
        # Replay the first checked pick last so both native paths can be compared.
        for arm in reversed(arms):
            a, p = arm
            if p and p != (0,) and arm != (PICK, (1,)):
                continue
            b.reset()
            b.step(arm)
            more = a != SKIP and remaining == 2
            expected_phase = phase
            if not more:
                # The native pack returns to SHOP. A checked BalEnv step then
                # auto-advances the sole legal END_SHOP if nothing is affordable.
                direct = g.clone()
                code = "skip_pack" if a == SKIP else f"pick {a - PICK} {sum(1 << i for i in p)}"
                direct.step_observed(code)
                assert direct.phase == "shop"
                expected_phase = "shop"
                if direct.legal_codes() == ["end_shop"]:
                    direct.step_observed("end_shop")
                    assert json.loads(direct.state_json())["state"] == "BLIND_SELECT"
                    expected_phase = "blind"
            assert b.obs[PHASES.index(expected_phase)] == 1
            assert b.core.actor_zone_counts([0])[0][6] == (count - 1 if more else 0)
            if more:
                assert b.obs[30] == 1
                offers = group(before, "pack")[:count, :6]
                np.testing.assert_array_equal(
                    group(b.obs, "pack")[: count - 1, :6], np.delete(offers, a - PICK, axis=0)
                )
                if a == PICK and p:
                    hand = group(b.obs, "hand")
                    changed = np.flatnonzero(np.any(hand[:, :6] != group(before, "hand")[:, :6], axis=1))
                    assert changed.tolist() == list(p)
                    if kind == "arcana":
                        first = INV["center"][offers[0, 1]]
                        assert INV["center"][hand[p[0], 1]] == ENHANCEMENTS[first]
                    else:
                        assert hand[p[0], 5] == 4  # Purple
            if kind == "standard":
                assert b.obs[29] == before[29] + (a != SKIP)
            if kind == "buffoon" and a != SKIP:
                assert group(b.obs, "jokers")[initial - remaining, 1] == group(before, "pack")[a - PICK, 1]
            if kind == "celestial":
                levels = group(b.obs, "hand_levels")[:, 0] - group(before, "hand_levels")[:, 0]
                black_hole = a != SKIP and candidate_evidence(before, arm)["item"] == "c_black_hole"
                assert levels.sum() == (len(levels) if black_hole else int(a != SKIP))
        if remaining == 2:
            # Continue a real pick, never synthesize the second decision.
            action, targets = arms[0]
            g.step_observed(f"pick {action - PICK} {sum(1 << i for i in targets)}")
            continued = b.obs.copy()


def test_full_consumables_block_pack_generators_only():
    g = open_pack("arcana", "normal", full=True)
    b, arms = choices(g, 1, 3)
    assert b.counts[0, 2] == b.obs[22] == 2
    blocked = {
        PICK + i
        for i, row in enumerate(group(b.obs, "pack")[:3])
        if INV["center"][row[1]] in ("c_emperor", "c_high_priestess")
    }
    assert blocked and {a for a, _ in arms} == {SKIP, PICK, PICK + 1, PICK + 2} - blocked
    b.step(PASS)
    assert b.obs[PHASES.index("shop")] == 1


def test_full_jokers_block_nonnegative_buffoon_offers():
    b, arms = choices(open_pack("buffoon", "normal", full=True), 1, 2)
    assert b.counts[0, 1] == b.obs[21] == 5
    negatives = {PICK + i for i, row in enumerate(group(b.obs, "pack")[:2]) if row[4] == 4}
    assert len(negatives) < 2 and {a for a, _ in arms} == {SKIP} | negatives
    b.step(PASS)
    assert b.obs[PHASES.index("shop")] == 1
