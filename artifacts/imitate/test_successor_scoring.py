"""Native Tarot, Spectral and Joker physical effect checks."""

import json
from collections import Counter

import antezero_sim as sim
import numpy as np
import pytest
from successor_mechanic_candidates import INV, group
from test_successor_gameplay import Board, PLAY, idx, inject_jokers, keys
from test_successor_economy import NORMAL, SECRET


# Distinct native Tarot/Spectral effects on explicitly staged public boards.
#
# No seed search, training rows or model. Existing named actual effects:
#   native_event_evidence: Empress, Hanged Man, Death, Medium;
#   deck_candidates: observed Mercury -> Fool, one-Joker Hex;
#   rare_candidates: Soul; planet_candidates: all 12 Planets and Black Hole.
# Pack matrix proves offer/pick/continuation, not each item's effect. This file
# covers the remaining distinct effects and the consequential Fool/Hex context.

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


# Distinct Joker effects not covered by prior named actual diagnostics.
#
# No model, seed search or training roots. Existing native independent_rule_arithmetic
# covers flat/XMult order, Photograph/Chad/Red Seal, copy chain/cycle, Baron/Mime.
# Native event/economy/rare/boss suites cover conditional hands, lifecycle, scaling,
# stickers, cash, rare effects, hidden visibility. This file closes selected distinct
# high-impact *physical effect* gaps, not 150 independent optimal-policy claims.

DISCARD, REORDER = map(idx, ("DISCARD", "REORDER_JOKERS"))
SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")
PAIR = (
    (2, "Spades"),
    (2, "Hearts"),
    (14, "Clubs"),
    (4, "Spades"),
    (6, "Clubs"),
    (8, "Spades"),
    (10, "Clubs"),
    (12, "Spades"),
)
FACE = ((2, "Spades"), (12, "Hearts"), *PAIR[2:7], (13, "Spades"))


def state(jokers=(), *, item=None):
    g = sim.Game("JOKERRULE", "b_red", 1)
    inject_jokers(g, jokers)
    g.step_observed("select")
    if item:
        inject(g, item)
    return json.loads(g.state_json())


def arrange(s, faces):
    """Move actual distinct standard-deck cards; no new copies or hidden IDs."""
    pool = s["hand"] + s["deck"]
    chosen = []
    for face in faces:
        i = next(i for i, c in enumerate(pool) if (c["rank"], c["suit"]) == face)
        chosen.append(pool.pop(i))
    n = len(s["hand"]) - len(chosen)
    assert n >= 0
    s["hand"], s["deck"] = chosen + pool[:n], pool[n:]
    for c in s["hand"]:
        c["facing"] = "front"
    for c in s["deck"]:
        c["facing"] = "back"


def staged_jokers(jokers, faces=FACE, *, clear=False, item=None, ability=None, alter=None):
    s = state(jokers, item=item)
    arrange(s, faces)
    s["blind"]["chips"] = 1 if clear else 100_000
    if ability:
        s["jokers"][0]["ability"].update(ability)
    if alter:
        alter(s)
    b = Board(json.dumps(s))
    assert tuple(map(tuple, hand(b.obs)[: len(faces), 2:4])) == tuple((r, SUITS.index(suit) + 1) for r, suit in faces)
    return b


def pair(b, first, second):
    arms = b.arms(first)
    assert {first, second} <= arms
    out = []
    for arm in (first, second):
        b.reset()
        info = b.step(arm)
        out.append((b.obs.copy(), info["hand_score"][0]))
    return out


def owned_public_card(obs, face):
    # After an actual winning hand, the whole deck is visible again.
    rows = np.concatenate((hand(obs), group(obs, "deck")[group(obs, "deck")[:, 0] != 0]))
    assert len(rows) == obs[29]
    r, s = face
    matches = rows[(rows[:, 2] == r) & (rows[:, 3] == SUITS.index(s) + 1)]
    assert len(matches) == 1
    return matches[0]


def test_hiker_persists_on_actual_scored_physical_card_only():
    b = staged_jokers(("j_hiker",), clear=True)
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    for (out, _), selected in ((x, 0), (y, 1)):
        for i, face in enumerate(FACE[:2]):
            c = owned_public_card(out, face)
            assert c[16] == min(10, face[0]) + 5 * (i == selected)


def test_midas_vampire_actual_order_transform_and_scaling():
    b = staged_jokers(("j_midas_mask", "j_vampire"), clear=True)
    orders = ((REORDER, (0, 1)), (REORDER, (1, 0)))
    assert set(orders) <= b.arms(orders[0])
    for order, enh, growth in zip(orders, ("c_base", "m_gold"), (1.1, 1.0), strict=True):
        b.reset()
        b.step(order)
        play = (PLAY, (1,))
        assert play in b.arms(play)
        b.step(play)
        assert INV["center"][owned_public_card(b.obs, FACE[1])[1]] == enh
        j = keys(b, "jokers").index("j_vampire")
        assert group(b.obs, "jokers")[j, 15] == pytest.approx(growth)


def test_pareidolia_public_faces_and_midas_number_cards():
    for jokers, face in ((("j_midas_mask",), False), (("j_midas_mask", "j_pareidolia"), True)):
        b = staged_jokers(jokers, clear=True)
        assert hand(b.obs)[0, 24] == face
        x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
        assert INV["center"][owned_public_card(x[0], FACE[0])[1]] == ("m_gold" if face else "c_base")
        assert INV["center"][owned_public_card(y[0], FACE[1])[1]] == "m_gold"


def test_smeared_public_mixed_suit_flush():
    faces = ((2, "Hearts"), (4, "Diamonds"), (6, "Hearts"), (8, "Diamonds"), (10, "Hearts"), *FACE[5:])
    # Keep eight unique cards (the supplied last three are black).
    p = tuple(range(5))
    flush = (idx("PLAY_FLUSH"), p)
    for jokers, expected in (((), 15), (("j_smeared",), 260)):
        b = staged_jokers(jokers, faces)
        play = (PLAY, p)
        arms = b.arms(play)
        assert (flush in arms) == bool(jokers)
        if jokers:
            assert tuple(hand(b.obs)[0, 25:29]) == (0, 1, 0, 1)
        assert b.step(play)["hand_score"][0] == expected


@pytest.mark.parametrize("joker,first,second", [("j_hack", 9, 15), ("j_sock_and_buskin", 7, 25), ("j_selzer", 9, 25)])
def test_retrigger_scored_card_conditions(joker, first, second):
    # HC base5, Two+2 vs Queen+10; eligible hands receive one retrigger.
    b = staged_jokers((joker,))
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert (x[1], y[1]) == (first, second)
    if joker == "j_selzer":
        assert group(x[0], "jokers")[0, 17] == 9 == group(y[0], "jokers")[0, 17]
        b = staged_jokers((joker,), ability={"extra": 1})
        assert (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == 25 and not keys(b, "jokers")


def test_dusk_last_hand_only():
    for remaining, expected in ((2, 15), (1, 25)):

        def alter(s):
            s["hands_left"], s["hands_played_round"] = remaining, 4 - remaining

        b = staged_jokers(("j_dusk",), alter=alter, clear=True)
        assert b.obs[13] == remaining and (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == expected


@pytest.mark.parametrize(
    "copy,orders,scores",
    [("j_blueprint", ((0, 1, 2), (0, 2, 1)), (432, 208)), ("j_brainstorm", ((1, 0, 2), (2, 0, 1)), (432, 208))],
)
def test_actual_copy_target_orders(copy, orders, scores):
    b = staged_jokers((copy, "j_joker", "j_cavendish"))
    arms = [(REORDER, p) for p in orders]
    assert set(arms) <= b.arms(arms[0])
    for a, want in zip(arms, scores, strict=True):
        b.reset()
        b.step(a)
        assert keys(b, "jokers") == [(copy, "j_joker", "j_cavendish")[i] for i in a[1]]
        ace = (PLAY, (2,))
        assert ace in b.arms(ace)
        assert b.step(ace)["hand_score"][0] == want


@pytest.mark.parametrize(
    "joker,col,verb",
    [("j_idol", 35, PLAY), ("j_ancient", 37, PLAY), ("j_mail", 36, DISCARD), ("j_castle", 38, DISCARD)],
)
def test_actual_visible_round_target_trigger(joker, col, verb):
    s = state((joker,))
    initial = Board(json.dumps(s))
    row = group(initial.obs, "jokers")[0]
    rank = int(row[2]) if joker in ("j_idol", "j_mail") else 10
    suit = int(row[3]) if joker in ("j_idol", "j_ancient", "j_castle") else 1
    alt_rank = 3 if rank == 2 else 2
    alt_suit = suit % 4 + 1
    faces = ((rank, SUITS[suit - 1]), (alt_rank, SUITS[alt_suit - 1]))
    arrange(s, faces)
    s["blind"]["chips"] = 100_000
    b = Board(json.dumps(s))
    assert tuple(hand(b.obs)[:2, col]) == (1, 0)
    old = b.obs.copy()
    x, y = pair(b, (verb, (0,)), (verb, (1,)))
    if verb == PLAY:

        def nominal(r):
            return 11 if r == 14 else min(r, 10)

        factor = 2 if joker == "j_idol" else 1.5
        assert (x[1], y[1]) == (int((5 + nominal(rank)) * factor), 5 + nominal(alt_rank))
    elif joker == "j_mail":
        assert x[0][12] == old[12] + 5 and y[0][12] == old[12]
    else:
        start = group(old, "jokers")[0, 18]
        assert group(x[0], "jokers")[0, 18] == start + 3 and group(y[0], "jokers")[0, 18] == start


def test_todo_list_actual_target_hand_payoff():
    b = staged_jokers(("j_todo_list",), PAIR, ability={"to_do_poker_hand": "Pair"})
    assert group(b.obs, "jokers")[0, 18] == 11
    old = b.obs[12]
    x, y = pair(b, (idx("PLAY_PAIR"), (0, 1)), (PLAY, (2,)))
    assert x[0][12] == old + 4 and y[0][12] == old


@pytest.mark.parametrize(
    "joker,faces,target,control,kind,delta",
    [
        ("j_sixth_sense", FACE, (4,), (0,), SPECTRALS, -1),
        (
            "j_superposition",
            ((14, "Hearts"), (2, "Clubs"), (3, "Spades"), (4, "Diamonds"), (5, "Hearts"), *FACE[5:]),
            tuple(range(5)),
            (0,),
            TAROTS,
            0,
        ),
        (
            "j_seance",
            ((2, "Hearts"), (3, "Hearts"), (4, "Hearts"), (5, "Hearts"), (6, "Hearts"), *FACE[5:]),
            tuple(range(5)),
            (0,),
            SPECTRALS,
            0,
        ),
    ],
)
def test_specific_hand_generation_and_destruction(joker, faces, target, control, kind, delta):
    b = staged_jokers((joker,), faces)
    n = b.obs[29]
    x, y = pair(b, (PLAY, target), (PLAY, control))
    made = [INV["center"][r[1]] for r in group(x[0], "consumables") if r[0]]
    assert len(made) == 1 and made[0] in kind and not group(y[0], "consumables")[:, 0].any()
    assert x[0][29] == n + delta and y[0][29] == n


def test_trading_card_only_first_single_discard_destroys_and_pays():
    b = staged_jokers(("j_trading",))
    money, n = b.obs[[12, 29]]
    # Same primary Two, add the next lowest shown rank (Four). The bounded
    # candidate catalog is not an exhaustive set of all mixed-pip discards.
    x, y = pair(b, (DISCARD, (0,)), (DISCARD, (0, 3)))
    assert (x[0][12], x[0][29]) == (money + 3, n - 1) and (y[0][12], y[0][29]) == (money, n)


@pytest.mark.parametrize(
    "joker,faces,target,control,col,good,bad,initial",
    [
        ("j_square", FACE, (0, 1, 2, 3), (0, 1, 2), 18, 4, 0, None),
        ("j_wee", FACE, (0,), (1,), 18, 8, 0, None),
        (
            "j_trousers",
            ((2, "Spades"), (2, "Hearts"), (4, "Clubs"), (4, "Diamonds"), *FACE[4:]),
            (0, 1, 2, 3),
            (0, 1),
            14,
            2,
            0,
            None,
        ),
        ("j_ride_the_bus", FACE, (0,), (1,), 14, 4, 0, {"mult": 3}),
    ],
)
def test_distinct_scaling_growth_and_reset(joker, faces, target, control, col, good, bad, initial):
    b = staged_jokers((joker,), faces, ability=initial)
    x, y = pair(b, (PLAY, target), (PLAY, control))
    assert group(x[0], "jokers")[0, col] == good and group(y[0], "jokers")[0, col] == bad


def test_obelisk_most_played_reset_vs_other_hand_growth():
    def alter(s):
        s["hands"]["Pair"]["played"] = 4
        s["hands"]["High Card"]["played"] = 1

    b = staged_jokers(("j_obelisk",), PAIR, ability={"x_mult": 2}, alter=alter)
    x, y = pair(b, (PLAY, (2,)), (PLAY, (0, 1)))
    assert group(x[0], "jokers")[0, 15] == pytest.approx(2.2) and group(y[0], "jokers")[0, 15] == 1


@pytest.mark.parametrize(
    "joker,item,p,delta",
    [
        ("j_hologram", "c_cryptid", (0,), 0.5),
        ("j_glass", "c_hanged_man", (0,), 0.75),
    ],
)
def test_consumable_scaling_actual_event(joker, item, p, delta):
    def alter(s):
        if joker == "j_glass":
            s["hand"][0]["key"] = "m_glass"
            s["hand"][0]["ability"]["set"] = "Enhanced"

    b = staged_jokers((joker,), item=item, alter=alter)
    old = group(b.obs, "jokers")[0, 15]
    assert (USE, p) in b.arms((PLAY, (0,)))
    b.step((USE, p))
    assert group(b.obs, "jokers")[0, 15] == pytest.approx(old + delta)


@pytest.mark.parametrize(
    "joker,first,second,expected", [("j_shoot_the_moon", (0,), (1,), (98, 15)), ("j_raised_fist", (2,), (0,), (80, 63))]
)
def test_held_card_activation(joker, first, second, expected):
    faces = (
        (2, "Spades"),
        (12, "Hearts"),
        (14, "Clubs"),
        (4, "Spades"),
        (6, "Clubs"),
        (8, "Spades"),
        (10, "Clubs"),
        (13, "Spades"),
    )
    b = staged_jokers((joker,), faces)
    x, y = pair(b, (PLAY, first), (PLAY, second))
    assert (x[1], y[1]) == expected


@pytest.mark.parametrize("joker", ["j_space", "j_8_ball"])
def test_guaranteed_lawful_oops_generation(joker):
    # Two Oops! All 6s cards are a lawful duplicated Joker board. Probability
    # 4 guarantees base 1/4 effects; no empirical odds or seed shopping.
    b = staged_jokers((joker, "j_oops", "j_oops"))
    assert b.obs[36] == 4
    a = (PLAY, (5,))  # shown Eight
    assert a in b.arms((PLAY, (0,)))
    old = group(b.obs, "hand_levels").copy()
    b.step(a)
    if joker == "j_space":
        assert group(b.obs, "hand_levels")[11, 0] == old[11, 0] + 1
    else:
        assert len(keys(b, "consumables")) == 1 and keys(b, "consumables")[0] in TAROTS


def test_fortune_teller_observed_tarot_use_then_real_score():
    b = staged_jokers(("j_fortune_teller",), item="c_hermit")
    a = (PLAY, (2,))
    use = (USE, ())
    assert {a, use} <= b.arms(a)
    assert b.step(a)["hand_score"][0] == 16
    b.reset()
    b.step(use)
    assert a in b.arms(a)
    assert b.step(a)["hand_score"][0] == 32


def test_lucky_cat_guaranteed_lucky_mult_and_plain_control():
    # Three Oops cards give public probability numerator8; mult triggers at
    # 1/5 base, money at 1/15 still stochastic. Do not select any seed.
    def alter(s):
        c = s["hand"][0]
        c["key"] = "m_lucky"
        c["ability"]["set"] = "Enhanced"

    b = staged_jokers(("j_lucky_cat", "j_oops", "j_oops", "j_oops"), alter=alter)
    assert b.obs[36] == 8
    old = b.obs[12]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert x[1] == 183 and y[1] == 15  # 7 chips ×21 mult ×1.25, floor.
    assert group(x[0], "jokers")[0, 15] == pytest.approx(1.25) and group(y[0], "jokers")[0, 15] == 1
    assert x[0][12] - old in (0, 20) and y[0][12] == old


def test_glass_joker_actual_guaranteed_shatter_not_just_hanged_man():
    def alter(s):
        c = s["hand"][0]
        c["key"] = "m_glass"
        c["ability"]["set"] = "Enhanced"

    b = staged_jokers(("j_glass", "j_oops", "j_oops"), alter=alter)
    assert b.obs[36] == 4
    n = b.obs[29]
    old = group(b.obs, "jokers")[0, 15]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert x[0][29] == n - 1 and y[0][29] == n
    assert group(x[0], "jokers")[0, 15] == pytest.approx(old + 0.75) and group(y[0], "jokers")[0, 15] == old


@pytest.mark.parametrize("joker", ["j_reserved_parking", "j_bloodstone"])
def test_guaranteed_scored_or_held_chance_rule(joker):
    b = staged_jokers((joker, "j_oops"))
    assert b.obs[36] == 2
    old = b.obs[12]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    if joker == "j_reserved_parking":
        assert (x[0][12] - old, y[0][12] - old) == (2, 1)
    else:
        assert (x[1], y[1]) == (7, 22)
