"""Distinct Joker effects not covered by prior named actual diagnostics.

No model, seed search or training roots. Existing native independent_rule_arithmetic
covers flat/XMult order, Photograph/Chad/Red Seal, copy chain/cycle, Baron/Mime.
Native event/economy/rare/boss suites cover conditional hands, lifecycle, scaling,
stickers, cash, rare effects, hidden visibility. This file closes selected distinct
high-impact *physical effect* gaps, not 150 independent optimal-policy claims.
"""

import json

import antezero_sim as sim
import numpy as np
import pytest
from mechanic_coverage_audit import INV, group
from mechanic_requirements import ITEM_EFFECTS
from test_successor_consumable_effects import SPECTRALS, TAROTS, hand, inject
from test_successor_final_boss_candidates import PLAY, Board, idx
from test_successor_rare_candidates import inject_jokers, keys

DISCARD, REORDER, USE = map(idx, ("DISCARD", "REORDER_JOKERS", "USE_CONS_0"))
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


def staged(jokers, faces=FACE, *, clear=False, item=None, ability=None, alter=None):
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
    b = staged(("j_hiker",), clear=True)
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    for (out, _), selected in ((x, 0), (y, 1)):
        for i, face in enumerate(FACE[:2]):
            c = owned_public_card(out, face)
            assert c[16] == min(10, face[0]) + 5 * (i == selected)


def test_midas_vampire_actual_order_transform_and_scaling():
    b = staged(("j_midas_mask", "j_vampire"), clear=True)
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
        b = staged(jokers, clear=True)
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
        b = staged(jokers, faces)
        play = (PLAY, p)
        arms = b.arms(play)
        assert (flush in arms) == bool(jokers)
        if jokers:
            assert tuple(hand(b.obs)[0, 25:29]) == (0, 1, 0, 1)
        assert b.step(play)["hand_score"][0] == expected


@pytest.mark.parametrize("joker,first,second", [("j_hack", 9, 15), ("j_sock_and_buskin", 7, 25), ("j_selzer", 9, 25)])
def test_retrigger_scored_card_conditions(joker, first, second):
    # HC base5, Two+2 vs Queen+10; eligible hands receive one retrigger.
    b = staged((joker,))
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert (x[1], y[1]) == (first, second)
    if joker == "j_selzer":
        assert group(x[0], "jokers")[0, 17] == 9 == group(y[0], "jokers")[0, 17]
        b = staged((joker,), ability={"extra": 1})
        assert (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == 25 and not keys(b, "jokers")


def test_dusk_last_hand_only():
    for remaining, expected in ((2, 15), (1, 25)):

        def alter(s):
            s["hands_left"], s["hands_played_round"] = remaining, 4 - remaining

        b = staged(("j_dusk",), alter=alter, clear=True)
        assert b.obs[13] == remaining and (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == expected


@pytest.mark.parametrize(
    "copy,orders,scores",
    [("j_blueprint", ((0, 1, 2), (0, 2, 1)), (432, 208)), ("j_brainstorm", ((1, 0, 2), (2, 0, 1)), (432, 208))],
)
def test_actual_copy_target_orders(copy, orders, scores):
    b = staged((copy, "j_joker", "j_cavendish"))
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
    b = staged(("j_todo_list",), PAIR, ability={"to_do_poker_hand": "Pair"})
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
    b = staged((joker,), faces)
    n = b.obs[29]
    x, y = pair(b, (PLAY, target), (PLAY, control))
    made = [INV["center"][r[1]] for r in group(x[0], "consumables") if r[0]]
    assert len(made) == 1 and made[0] in kind and not group(y[0], "consumables")[:, 0].any()
    assert x[0][29] == n + delta and y[0][29] == n


def test_trading_card_only_first_single_discard_destroys_and_pays():
    b = staged(("j_trading",))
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
    b = staged((joker,), faces, ability=initial)
    x, y = pair(b, (PLAY, target), (PLAY, control))
    assert group(x[0], "jokers")[0, col] == good and group(y[0], "jokers")[0, col] == bad


def test_obelisk_most_played_reset_vs_other_hand_growth():
    def alter(s):
        s["hands"]["Pair"]["played"] = 4
        s["hands"]["High Card"]["played"] = 1

    b = staged(("j_obelisk",), PAIR, ability={"x_mult": 2}, alter=alter)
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

    b = staged((joker,), item=item, alter=alter)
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
    b = staged((joker,), faces)
    x, y = pair(b, (PLAY, first), (PLAY, second))
    assert (x[1], y[1]) == expected


@pytest.mark.parametrize("joker", ["j_space", "j_8_ball"])
def test_guaranteed_lawful_oops_generation(joker):
    # Two Oops! All 6s cards are a lawful duplicated Joker board. Probability
    # 4 guarantees base 1/4 effects; no empirical odds or seed shopping.
    b = staged((joker, "j_oops", "j_oops"))
    assert b.obs[36] == 4
    a = (PLAY, (5,))  # shown Eight
    assert a in b.arms((PLAY, (0,)))
    old = group(b.obs, "hand_levels").copy()
    b.step(a)
    if joker == "j_space":
        assert group(b.obs, "hand_levels")[11, 0] == old[11, 0] + 1
    else:
        assert len(keys(b, "consumables")) == 1 and keys(b, "consumables")[0] in TAROTS


def test_native_joker_inventory_mapped_not_individual_proof_claim():
    native = {key for key, _, rarity in sim.centers() if rarity}
    mapped = {key for key in ITEM_EFFECTS if key.startswith("j_")}
    assert native == mapped and len(native) == 150


def test_fortune_teller_observed_tarot_use_then_real_score():
    b = staged(("j_fortune_teller",), item="c_hermit")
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

    b = staged(("j_lucky_cat", "j_oops", "j_oops", "j_oops"), alter=alter)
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

    b = staged(("j_glass", "j_oops", "j_oops"), alter=alter)
    assert b.obs[36] == 4
    n = b.obs[29]
    old = group(b.obs, "jokers")[0, 15]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert x[0][29] == n - 1 and y[0][29] == n
    assert group(x[0], "jokers")[0, 15] == pytest.approx(old + 0.75) and group(y[0], "jokers")[0, 15] == old


@pytest.mark.parametrize("joker", ["j_reserved_parking", "j_bloodstone"])
def test_guaranteed_scored_or_held_chance_rule(joker):
    b = staged((joker, "j_oops"))
    assert b.obs[36] == 2
    old = b.obs[12]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    if joker == "j_reserved_parking":
        assert (x[0][12] - old, y[0][12] - old) == (2, 1)
    else:
        assert (x[1], y[1]) == (7, 22)
