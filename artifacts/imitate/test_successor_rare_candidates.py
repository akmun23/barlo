"""Lawful staged rare-game candidate contrasts; raw history never qualifies.

Uses the same diagnostic native Board/actual candidate generator as the final
boss tests. Only contrasted public arms are stepped, no terminal labels or
model inference. Stage preconditions explicitly rather than hunt rare RNG.
"""

import json

import antezero_sim as sim
import pytest
from mechanic_coverage_audit import INV, group
from successor_mechanic_candidates import candidate_evidence
from test_successor_final_boss_candidates import Board, PLAY, SELL, idx

USE = idx("USE_CONS_0")
DISCARD = idx("DISCARD")
END = idx("END_SHOP")
PICK = idx("PICK_0")
SKIP = idx("SKIP_PACK")
LEGENDARIES = {"j_caino", "j_triboulet", "j_yorick", "j_chicot", "j_perkeo"}


def inject_jokers(g, keys):
    centers = [c[0] for c in sim.centers()]
    for key in keys:
        g.inject(f"inject_joker {centers.index(key)} 0 0")


def small(joker, *, ranks=None, consumable=None, ability=None, extra=()):
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, (joker, *extra))
    g.step_observed("select")
    if consumable:
        g.inject(f"inject_cons {consumable} 0")
    state = json.loads(g.state_json())
    if ranks:
        for i, (n, letter) in enumerate(ranks):
            suit, nominal = (("Hearts", .003), ("Diamonds", .002))[i]
            state["hand"][i].update(card=f"{suit[0]}_{letter}", rank=n, suit=suit,
                                    suit_nominal_original=nominal)
    if ability:
        state["jokers"][0]["ability"].update(ability)
    return Board(json.dumps(state))


def keys(b, zone):
    return [INV["center"][int(row[1])] for row in group(b.obs, zone) if row[0]]


def test_caino_face_destruction_candidate_contrast():
    b = small("j_caino", ranks=((11, "J"), (10, "T")), consumable="0 12")
    face, number = (USE, (0,)), (USE, (1,))
    assert {face, number} <= b.arms(face)
    assert candidate_evidence(b.obs, face)["item"] == "c_hanged_man"
    assert group(b.obs, "jokers")[0, 22] == 1
    count = b.obs[29]
    b.step(face)
    assert group(b.obs, "jokers")[0, 22] == 2 and b.obs[29] == count - 1
    assert keys(b, "consumables") == []
    b.reset()
    b.step(number)
    assert group(b.obs, "jokers")[0, 22] == 1 and b.obs[29] == count - 1
    assert keys(b, "consumables") == []


@pytest.mark.parametrize("royal", [(13, "K"), (12, "Q")])
def test_triboulet_royal_vs_jack_candidates(royal):
    b = small("j_triboulet", ranks=(royal, (11, "J")))
    yes, no = (PLAY, (0,)), (PLAY, (1,))
    assert {yes, no} <= b.arms(yes)
    assert b.step(yes)["hand_score"][0] == 30
    b.reset()
    assert b.step(no)["hand_score"][0] == 15


def test_yorick_threshold_discard_candidates():
    b = small("j_yorick", ranks=((11, "J"), (11, "J")), ability={"yorick_discards": 2.0})
    two, one = (DISCARD, (0, 1)), (DISCARD, (0,))
    assert {two, one} <= b.arms(two)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (1, 2)
    b.step(two)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (2, 23)
    b.reset()
    b.step(one)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (1, 1)


def test_perkeo_hold_or_use_planet_candidates():
    g = sim.Game("PC00017", "b_checkered", 1)
    for action in ("select", "play 47", "cash_out"):
        g.step_observed(action)
    inject_jokers(g, ("j_perkeo",))
    g.inject("inject_cons 1 8 0")
    b = Board(g.state_json())
    hold, use = (END, ()), (USE, ())
    assert {hold, use} <= b.arms(hold)
    assert keys(b, "consumables") == ["c_pluto"]
    b.step(hold)
    assert keys(b, "consumables") == ["c_pluto", "c_pluto"]
    assert tuple(group(b.obs, "consumables")[:2, 4]) == (0, 4)
    assert group(b.obs, "hand_levels")[11, 0] == 1
    b.reset()
    b.step(use)
    assert hold in b.arms(hold)
    b.step(hold)
    assert keys(b, "consumables") == []
    assert group(b.obs, "hand_levels")[11, 0] == 2


def test_soul_pick_or_skip_candidate():
    g = sim.Game("RARERULE", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["blind_tags"]["Small"] = "tag_ethereal"
    g.load_state(json.dumps(state))
    g.step_observed("skip")
    state = json.loads(g.state_json())
    assert state["pack_choices"] == 1
    cards = state["pack_cards"]
    slot = next((i for i, c in enumerate(cards) if c["key"] == "c_soul"), None)
    if slot is None:
        cards[0]["key"] = "c_soul"
    else:
        cards[0], cards[slot] = cards[slot], cards[0]
    b = Board(json.dumps(state))
    use, skip = (PICK, ()), (SKIP, ())
    assert {use, skip} <= b.arms(skip)
    assert candidate_evidence(b.obs, use)["item"] == "c_soul"
    b.step(use)
    jokers = keys(b, "jokers")
    assert len(jokers) == 1 and jokers[0] in LEGENDARIES
    b.reset()
    b.step(skip)
    assert keys(b, "jokers") == []


@pytest.mark.parametrize("mature", [False, True])
def test_invisible_sale_or_retain_candidates(mature):
    b = small("j_invisible", extra=("j_joker",), ability={"invis_rounds": 2.0 if mature else 1.0})
    keep, sell = (PLAY, (0,)), (SELL, ())
    assert {keep, sell} <= b.arms(keep)
    assert candidate_evidence(b.obs, sell)["item"] == "j_invisible"
    b.step(keep)
    assert keys(b, "jokers") == ["j_invisible", "j_joker"]
    b.reset()
    b.step(sell)
    assert keys(b, "jokers") == ["j_joker"] * (2 if mature else 1)
