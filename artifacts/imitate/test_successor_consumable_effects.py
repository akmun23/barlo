"""Distinct native Tarot/Spectral effects on explicitly staged public boards.

No seed search, training rows or model. Existing named actual effects:
  native_event_evidence: Empress, Hanged Man, Death, Medium;
  deck_candidates: observed Mercury -> Fool, one-Joker Hex;
  rare_candidates: Soul; planet_candidates: all 12 Planets and Black Hole.
Pack matrix proves offer/pick/continuation, not each item's effect. This file
covers the remaining distinct effects and the consequential Fool/Hex context.
"""

import json
from collections import Counter

import antezero_sim as sim
import numpy as np
import pytest
from successor_mechanic_candidates import INV, group
from test_successor_final_boss_candidates import PLAY, Board, idx
from test_successor_planet_candidates import NORMAL, SECRET
from test_successor_rare_candidates import inject_jokers, keys

PLANETS = (NORMAL - {"c_black_hole"}) | {key for key, _ in SECRET}

# Native injection families/indices, data_gen.rs ALL_TAROTS/ALL_SPECTRALS.
TAROTS = tuple(
    "c_" + x
    for x in "fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune strength hanged_man death temperance devil tower star moon sun judgement world".split()
)
SPECTRALS = tuple(
    "c_" + x
    for x in "familiar grim incantation talisman aura wraith sigil ouija ectoplasm immolate ankh deja_vu hex trance medium cryptid soul black_hole".split()
)
PRIOR = frozenset("c_empress c_hanged_man c_death c_medium c_fool c_hex c_soul c_black_hole".split())
USE, SELL = idx("USE_CONS_0"), idx("SELL_CONS_0")
PLAY_ONE = (PLAY, (0,))
RARITY = {key: rarity for key, _, rarity in sim.centers()}


def inject(g, item):
    k, i = (0, TAROTS.index(item)) if item in TAROTS else (2, SPECTRALS.index(item))
    g.inject(f"inject_cons {k} {i} 0")


def staged(item, jokers=(), cash=None, *, alter=None):
    g = sim.Game("CONSRULE", "b_red", 1)
    inject_jokers(g, jokers)
    g.step_observed("select")
    inject(g, item)
    state = json.loads(g.state_json())
    if cash is not None:
        state["dollars"] = cash
    if alter:
        alter(state)
    b = Board(json.dumps(state))
    assert keys(b, "consumables") == [item]
    return b


def hand(o):
    rows = group(o, "hand")
    return rows[rows[:, 0] != 0].copy()


def public_card(r):
    return tuple(r[[1, 2, 3, 4, 5, 6, 16]])


def consume(b, p=(), *, other=None):
    arm = (USE, p)
    arms = b.arms(PLAY_ONE)
    assert arm in arms and (SELL, ()) in arms and PLAY_ONE in arms
    if other is not None:
        assert (USE, other) in arms
    b.step(arm)


def check_target(before, after, targets, *, center=None, suit=None, rank=False, seal=None, edition=False):
    assert before.shape == after.shape
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if i not in targets:
            assert public_card(old) == public_card(new)
            continue
        want = old.copy()
        if center:
            want[1] = next(k for k, v in INV["center"].items() if v == center)
            if center == "m_stone":
                want[2:4] = 0
                want[16] = 50
            elif center == "m_bonus":
                want[16] += 30
        if suit is not None:
            want[3] = suit
        if rank:
            want[2] = 2 if old[2] == 14 else old[2] + 1
            want[16] = 11 if want[2] == 14 else min(10, want[2])
        if seal is not None:
            want[5] = seal
        if edition:
            assert new[4] in (1, 2, 3)
            want[4] = new[4]
        assert public_card(new) == public_card(want)


# These are distinct visible transformations, not different random seeds for
# the same mechanic. Empress and Medium have independent prior named proofs.
TARGETED = (
    ("c_magician", "m_lucky", None, None),
    ("c_heirophant", "m_bonus", None, None),
    ("c_lovers", "m_wild", None, None),
    ("c_chariot", "m_steel", None, None),
    ("c_justice", "m_glass", None, None),
    ("c_devil", "m_gold", None, None),
    ("c_tower", "m_stone", None, None),
    ("c_star", None, 4, None),
    ("c_moon", None, 3, None),
    ("c_sun", None, 2, None),
    ("c_world", None, 1, None),
    ("c_talisman", None, None, 1),
    ("c_deja_vu", None, None, 2),
    ("c_trance", None, None, 3),
)


@pytest.mark.parametrize("item,center,suit,seal", TARGETED)
def test_distinct_target_effect(item, center, suit, seal):
    b = staged(item)
    old = hand(b.obs)
    targets = [i for i, r in enumerate(old) if suit is None or r[3] != suit]
    assert len(targets) >= 2 and all(r[7] == 0 for r in old)
    for i, j in (targets[:2], targets[1::-1]):
        b.reset()
        n = b.obs[29]
        consume(b, (i,), other=(j,))
        assert keys(b, "consumables") == [] and b.obs[29] == n
        check_target(old, hand(b.obs), (i,), center=center, suit=suit, seal=seal)


def test_strength_ace_wrap_and_ordinary_rank():
    def alter(s):
        for i, rank, letter in ((0, 14, "A"), (1, 9, "9")):
            s["hand"][i].update(card=f"H_{letter}", rank=rank, suit="Hearts", suit_nominal_original=0.003)

    b = staged("c_strength", alter=alter)
    old = hand(b.obs)
    consume(b, (0, 1), other=(1,))
    check_target(old, hand(b.obs), (0, 1), rank=True)
    assert tuple(hand(b.obs)[:2, 2]) == (2, 10)


def test_aura_actual_editionless_target_support():
    def alter(s):
        s["hand"][2]["edition"] = "foil"

    b = staged("c_aura", alter=alter)
    old = hand(b.obs)
    assert old[2, 4] == 1
    arms = b.arms(PLAY_ONE)
    assert (USE, (0,)) in arms and (USE, (1,)) in arms and (USE, (2,)) not in arms
    consume(b, (0,), other=(1,))
    check_target(old, hand(b.obs), (0,), edition=True)


@pytest.mark.parametrize("item,cash,jokers", [("c_hermit", 25, ()), ("c_temperance", 4, ("j_joker", "j_jolly"))])
def test_cash_effect(item, cash, jokers):
    b = staged(item, jokers, cash)
    gain = min(20, cash) if item == "c_hermit" else min(50, group(b.obs, "jokers")[:, 10].sum())
    assert gain > 0
    consume(b)
    assert b.obs[12] == cash + gain and keys(b, "consumables") == [] and keys(b, "jokers") == list(jokers)


@pytest.mark.parametrize(
    "item,allowed",
    [
        ("c_emperor", frozenset(TAROTS)),
        ("c_high_priestess", frozenset(PLANETS)),
        ("c_judgement", frozenset(k for k, r in RARITY.items() if 1 <= r <= 3)),
    ],
)
def test_generation_type_and_capacity(item, allowed):
    b = staged(item)
    consume(b)
    zone = "jokers" if item == "c_judgement" else "consumables"
    generated = keys(b, zone)
    assert len(generated) == (1 if zone == "jokers" else 2) and set(generated) <= allowed
    assert item not in generated


def test_fool_actual_seen_tarot_planet_not_intervening_spectral():
    # Genuine prior public actions witnessed in this diagnostic, not invented
    # historical values. Raw Board still cannot qualify clean provenance.
    g = sim.Game("CONSRULE", "b_magic", 1)
    g.step_observed("select")
    g.inject("inject_cons 1 0 0")  # actual Mercury
    g.step_observed("use 2 0")
    inject(g, "c_talisman")
    g.step_observed("use 2 1")
    b = Board(g.state_json())
    assert keys(b, "consumables") == ["c_fool", "c_fool"] and hand(b.obs)[0, 5] == 1
    assert (USE, ()) in b.arms(PLAY_ONE)
    # Native computed public compact identity (Planet=31+enum; Mercury0).
    # This explicit staged history witnesses the public prior; arbitrary raw
    # dumps remain untrusted for clean admission even if this scalar is set.
    assert b.inputs.base[0][0, 32] == 31
    consume(b)
    assert keys(b, "consumables") == ["c_fool", "c_mercury"]
    assert (USE, ()) not in b.arms(PLAY_ONE)  # Cannot copy The Fool itself.
    assert b.inputs.base[0][0, 32] == 1


@pytest.mark.parametrize("oops", [0, 2])
def test_wheel_public_chance_support(oops):
    # Same fixed seed; two Oops! All 6s multiply the normal probability to 4.
    # The ordinary case may hit or miss. Do not select seeds or estimate odds.
    jokers = ("j_joker",) + ("j_oops",) * oops
    b = staged("c_wheel_of_fortune", jokers)
    assert b.obs[36] == 2**oops
    consume(b)
    after = group(b.obs, "jokers")[: len(jokers), 4]
    assert keys(b, "jokers") == list(jokers) and keys(b, "consumables") == []
    assert all(v in (0, 1, 2, 3) for v in after) and np.count_nonzero(after) <= 1
    if oops:
        assert np.count_nonzero(after) == 1


@pytest.mark.parametrize("item", ["c_ankh", "c_hex", "c_ectoplasm", "c_wraith"])
def test_joker_risk_distinct_effects(item):
    old = ("j_joker", "j_jolly") if item != "c_wraith" else ()
    b = staged(item, old, 14)
    limit, hand_limit = b.obs[[21, 20]]
    consume(b)
    after = keys(b, "jokers")
    editions = group(b.obs, "jokers")[: len(after), 4]
    assert keys(b, "consumables") == []
    if item == "c_ankh":
        assert len(after) == 2 and after[0] == after[1] and after[0] in old and not editions.any()
    elif item == "c_hex":
        assert len(after) == 1 and after[0] in old and tuple(editions) == (3,)
    elif item == "c_ectoplasm":
        assert (
            after == list(old) and sorted(editions) == [0, 4] and b.obs[21] == limit + 1 and b.obs[20] == hand_limit - 1
        )
    else:
        assert len(after) == 1 and RARITY[after[0]] == 3 and b.obs[12] == 0


@pytest.mark.parametrize(
    "item,added,ranks", [("c_familiar", 3, {11, 12, 13}), ("c_grim", 2, {14}), ("c_incantation", 4, set(range(2, 11)))]
)
def test_destroy_one_create_enhanced_cards(item, added, ranks):
    b = staged(item)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b)
    new = hand(b.obs)
    assert len(new) == len(old) - 1 + added and b.obs[29] == count - 1 + added
    survivors, created = new[:-added], new[-added:]
    assert not (Counter(map(public_card, survivors)) - Counter(map(public_card, old)))
    assert len(survivors) == len(old) - 1 and {r[2] for r in created} <= ranks
    assert all(INV["center"].get(r[1], "").startswith("m_") and INV["center"][r[1]] != "m_stone" for r in created)


@pytest.mark.parametrize("item,col", [("c_sigil", 3), ("c_ouija", 2)])
def test_whole_hand_concentration(item, col):
    b = staged(item)
    old = hand(b.obs)
    count, limit = b.obs[[29, 20]]
    consume(b)
    new = hand(b.obs)
    assert (
        len(new) == len(old)
        and len(set(new[:, col])) == 1
        and new[0, col] in (range(1, 5) if col == 3 else range(2, 15))
    )
    assert np.array_equal(new[:, 5 - col], old[:, 5 - col]) and b.obs[29] == count
    assert b.obs[20] == limit - int(item == "c_ouija")


def test_immolate_destroy_five_cash_and_cryptid_physical_copies():
    b = staged("c_immolate", cash=4)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b)
    new = hand(b.obs)
    assert len(new) == len(old) - 5 and b.obs[29] == count - 5 and b.obs[12] == 24
    assert not (Counter(map(public_card, new)) - Counter(map(public_card, old)))

    def alter(s):
        r = s["hand"][0]
        r.update(edition="foil", seal="Red", perma_bonus=7)
        r["ability"]["perma_bonus"] = 7

    b = staged("c_cryptid", alter=alter)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b, (0,), other=(1,))
    new = hand(b.obs)
    assert b.obs[29] == count + 2 and len(new) == len(old) + 2
    assert Counter(map(public_card, new)) - Counter(map(public_card, old)) == Counter({public_card(old[0]): 2})


def test_consumable_inventory_no_unreviewed_native_items():
    # Distinct effects listed in this file plus the linked prior actual proofs.
    native = {key for key, _, _ in sim.centers() if key.startswith("c_")} - {"c_base"}
    assert native == set(TAROTS) | set(SPECTRALS) | set(PLANETS)
    covered = (
        PRIOR
        | {x[0] for x in TARGETED}
        | set(
            "c_strength c_aura c_hermit c_temperance c_emperor c_high_priestess c_judgement c_wheel_of_fortune c_ankh c_ectoplasm c_wraith c_familiar c_grim c_incantation c_sigil c_ouija c_immolate c_cryptid".split()
        )
    )
    assert covered == set(TAROTS) | set(SPECTRALS)
