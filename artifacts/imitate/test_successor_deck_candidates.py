"""Fresh native deck resources and staged deck-specific effects, not winrate labels.

Existing independent Rust budget and scoring tests already prove Black's
three-hand budget and Plasma arithmetic. This file checks the actor-facing
15-deck resources, meaningful candidate routes, and observable deck effects.
All edited Board roots explicitly reject clean public-history admission.
"""

import json
from collections import Counter

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from mechanic_coverage_audit import INV, group
from own_terminal_teacher import successor_terminal_status
from successor_mechanic_candidates import VMAP, candidate_evidence, successor_candidate_arms
from test_successor_final_boss_candidates import Board, idx
from test_successor_planet_candidates import setup_root

SELECT, SKIP, PLAY, REDEEM, PICK = map(idx, ("SELECT_BLIND", "SKIP_BLIND", "PLAY", "REDEEM_0", "PICK_0"))
GO, PASS = (SELECT, ()), (SKIP, ())
# Gold-stake starting values: cash, hands, discards, hand/Joker/consumable limits, cards.
BASE = (4, 4, 2, 8, 5, 2, 52)
DECKS = {
    f"b_{name}": BASE
    for name in (
        "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic"
    ).split()
}
DECKS.update(
    b_red=(4, 4, 3, 8, 5, 2, 52),
    b_blue=(4, 5, 2, 8, 5, 2, 52),
    b_yellow=(14, 4, 2, 8, 5, 2, 52),
    b_black=(4, 3, 2, 8, 6, 2, 52),
    b_magic=(4, 4, 2, 8, 5, 3, 52),
    b_nebula=(4, 4, 2, 8, 5, 1, 52),
    b_abandoned=(4, 4, 2, 8, 5, 2, 40),
    b_painted=(4, 4, 2, 10, 4, 2, 52),
)
OWNED = {
    "b_magic": {"v_crystal_ball"},
    "b_nebula": {"v_telescope"},
    "b_zodiac": {"v_tarot_merchant", "v_planet_merchant", "v_overstock_norm"},
}
START_CONS = {"b_magic": ["c_fool", "c_fool"], "b_ghost": ["c_hex"]}
CENTERS = [row[0] for row in sim.centers()]


def keys(obs, zone):
    return [INV["center"][int(row[1])] for row in group(obs, zone) if row[0]]


def fresh(deck, *, select=False, seed="DECKRULE"):
    script = f"seed {seed} deck {deck} stake 8\n" + ("select\n" if select else "")
    pool = sim.StartPool()
    sid = pool.add(script, [int(select)])[0]
    core, active, buf = setup_root(pool, sid)
    assert core.public_history_complete([0]) == [True]
    packet = exact.Buffers(core, 1).rows(active, [0])
    assert np.array_equal(packet.zone_counts[0], core.actor_zone_counts([0])[0])
    return pool.clone_game(sid), core, active, buf, packet


def clean_arms(buf, packet, base):
    obs, _, mask, spec, ctx = [a[0] for a in buf]
    root = dict(
        action=base[0], picks=base[1], ante=int(obs[10]), hctx=ctx.tolist(), zone_counts=packet.zone_counts[0].tolist()
    )
    arms = successor_candidate_arms(root, obs, packet.plays[0], packet.values[0], mask, spec, VMAP, packet, 0)
    assert base in arms
    return set(arms)


def checked_step(core, active, buf, arm):
    a, p = arm
    act = np.array([a], np.int32)
    picks = exact.pad_macro(a, p)[None]
    exact.decision_disposition(buf[2], buf[3], buf[4], np.asarray(core.actor_zone_counts([0]), np.int32), act, picks)
    info = core.step_active(act, picks, active, *buf)
    assert successor_terminal_status(info, active) == []
    return info


@pytest.mark.parametrize("deck", DECKS)
def test_all_fresh_deck_public_resources_and_first_decisions(deck):
    money, hands, discards, hand_limit, jokers, cons, cards = DECKS[deck]
    g, core, active, buf, packet = fresh(deck)
    obs = buf[0][0]
    assert obs[0] == 1 and obs[37] == 8
    assert obs[38] == sorted([*DECKS, "b_challenge"]).index(deck) + 1
    assert tuple(obs[[12, 20, 21, 22, 29]]) == (money, hand_limit, jokers, cons, cards)
    assert set(keys(obs, "consumables")) == set(START_CONS.get(deck, []))
    assert keys(obs, "consumables") == START_CONS.get(deck, [])
    voucher_flags = group(obs, "round_ctx")[0, 46 : 46 + len(sim.balatro_voucher_keys())]
    assert {v for v, owned in zip(sim.balatro_voucher_keys(), voucher_flags, strict=True) if owned} == OWNED.get(
        deck, set()
    )

    # Compare public deck composition, never hidden draw order. Erratic's
    # actual 52-card random multiset is visible, not assumed standard.
    rows = group(obs, "deck")
    pips = Counter(tuple(map(int, row[2:4])) for row in rows if row[0])
    assert sum(pips.values()) == cards
    ranks = set(range(2, 15))
    if deck == "b_abandoned":
        assert pips == Counter({(r, s): 1 for r in ranks - {11, 12, 13} for s in range(1, 5)})
    elif deck == "b_checkered":
        assert pips == Counter({(r, s): 2 for r in ranks for s in (1, 2)})
    elif deck == "b_erratic":
        assert all(r in ranks and 1 <= s <= 4 for r, s in pips)
        assert len(pips) < 52 and max(pips.values()) > 1
        # The public multiset equals the native deck view; no order is used.
        raw = json.loads(g.state_json())["deck"]
        suits = {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}
        assert pips == Counter((c["rank"], suits[c["suit"]]) for c in raw)
    else:
        assert pips == Counter({(r, s): 1 for r in ranks for s in range(1, 5)})

    # These are actual fresh actor decisions, not a heuristic deck policy.
    arms = clean_arms(buf, packet, GO)
    assert {GO, PASS} <= arms
    for i, item in enumerate(START_CONS.get(deck, [])):
        assert (idx(f"SELL_CONS_{i}"), ()) in arms
        assert (idx(f"USE_CONS_{i}"), ()) not in arms  # Fool has no history; Hex no Joker.
    checked_step(core, active, buf, GO)
    assert buf[0][0, 1] == 1
    assert tuple(buf[0][0, 13:15]) == (hands, discards)
    assert core.actor_zone_counts([0])[0][0] == hand_limit
    assert buf[0][0, 16] == (600 if deck == "b_plasma" else 300)
    # Painted's actual extra slots and full-hand reorder are represented.
    if deck == "b_painted":
        vi = VMAP[exact.HAND_ACTION]
        assert buf[2][0, exact.HAND_ACTION] == 1
        np.testing.assert_array_equal(buf[3][0, vi], [10, 10, 1023])


@pytest.mark.parametrize("deck,reward", [("b_red", 3), ("b_blue", 4), ("b_black", 2), ("b_green", 8)])
def test_staged_deck_cashout_economy(deck, reward):
    # At $4 no interest is paid. One actual winning hand, no discards used.
    g = sim.Game("DECKRULE", deck, 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    assert json.loads(g.state_json())["round_dollars"] == reward
    g.step_observed("cash_out")
    assert g.dollars == 4 + reward


def one_hand_shop(deck):
    g = sim.Game("DECKRULE", deck, 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    g.step_observed("cash_out")
    return g


def test_yellow_extra_cash_changes_actual_voucher_affordability():
    red, yellow = [Board(one_hand_shop(deck).state_json()) for deck in ("b_red", "b_yellow")]
    redeem, advance = (REDEEM, ()), (idx("END_SHOP"), ())
    assert red.obs[12] == 7 and yellow.obs[12] == 19
    assert redeem not in red.arms(advance)
    assert redeem in yellow.arms(advance)
    assert candidate_evidence(yellow.obs, redeem)["item"] in sim.balatro_voucher_keys()
    yellow.step(redeem)
    assert yellow.obs[12] == 9


def test_green_no_interest_even_with_full_bank_and_zodiac_market():
    g = sim.Game("DECKRULE", "b_green", 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"], s["dollars"] = 1, 25
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    assert json.loads(g.state_json())["round_dollars"] == 8  # $6 hands + $2 discards, no interest.
    g.step_observed("cash_out")
    assert g.dollars == 33

    z = one_hand_shop("b_zodiac")
    s = json.loads(z.state_json())
    assert s["shop_joker_max"] == 3 and len(s["shop_jokers"]) == 3
    assert s["tarot_rate"] == pytest.approx(9.6) and s["planet_rate"] == pytest.approx(9.6)
    b = Board(z.state_json())
    assert b.counts[0, 3] == 3 and (idx("END_SHOP"), ()) in b.arms((idx("END_SHOP"), ()))


def test_magic_fool_and_ghost_hex_actual_candidates():
    magic = sim.Game("DECKRULE", "b_magic", 8)
    magic.inject("inject_cons 1 0 0")  # Mercury occupies the Crystal Ball's third slot.
    magic.step_observed("use 2 0")
    m = Board(magic.state_json())
    use = (idx("USE_CONS_0"), ())
    assert use in m.arms(GO)
    assert keys(m.obs, "consumables") == ["c_fool", "c_fool"]
    m.step(use)
    assert keys(m.obs, "consumables") == ["c_fool", "c_mercury"]

    ghost = sim.Game("DECKRULE", "b_ghost", 8)
    assert json.loads(ghost.state_json())["spectral_rate"] == 2
    ghost.inject(f"inject_joker {CENTERS.index('j_joker')} 0 0")
    b = Board(ghost.state_json())
    assert use in b.arms(GO) and keys(b.obs, "consumables") == ["c_hex"]
    b.step(use)
    assert keys(b.obs, "jokers") == ["j_joker"] and group(b.obs, "jokers")[0, 4] == 3


def test_nebula_telescope_forces_most_played_planet_in_actual_pack():
    g = sim.Game("DECKRULE", "b_nebula", 8)
    s = json.loads(g.state_json())
    s["ante"], s["round"] = 2, 3
    s["hands"]["Pair"]["played"] = 2  # Staged prior public hand history.
    s["blind_tags"]["Small"] = "tag_meteor"
    g.load_state(json.dumps(s))
    g.step_observed("skip")
    b = Board(g.state_json())
    assert keys(b.obs, "pack")[0] == "c_mercury"
    pick, skip = (PICK, ()), (idx("SKIP_PACK"), ())
    assert {pick, skip} <= b.arms(skip)
    levels = group(b.obs, "hand_levels")[:, 0].sum()
    b.step(pick)
    assert group(b.obs, "hand_levels")[:, 0].sum() == levels + 1


def test_anaglyph_boss_clear_actually_creates_double_tag():
    g = sim.Game("DECKRULE", "b_anaglyph", 8)
    s = json.loads(g.state_json())
    s["blind_on_deck"], s["blind_choices"]["Boss"] = "Boss", "bl_hook"
    s["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(s))
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    b = Board(g.state_json())
    play = (PLAY, (0,))
    assert play in b.arms(play)
    assert not group(b.obs, "tags")[:, 0].any()
    b.step(play)
    tags = {INV["tag"][int(row[0])] for row in group(b.obs, "tags") if row[0]}
    assert "tag_double" in tags


def chip_value(rank):
    return 11 if rank == 14 else min(rank, 10)


def test_clean_plasma_and_checkered_scoring_candidates():
    # Physical scoring formula is independently checked in the Rust
    # plasma_flint_and_arm_order_of_score_transforms test; here use a fresh
    # clean actor-native candidate on each deck with no hidden score inference.
    _, core, active, buf, packet = fresh("b_plasma", select=True)
    hand = group(buf[0][0], "hand")
    base = (PLAY, (0,))
    assert base in clean_arms(buf, packet, base)
    high_chips = 5 + chip_value(int(hand[0, 2]))
    plasma = ((high_chips + 1) // 2) ** 2
    assert checked_step(core, active, buf, base)["hand_score"][0] == plasma

    _, core, active, buf, packet = fresh("b_checkered", select=True, seed="PC00017")
    hand = group(buf[0][0], "hand")
    arms = clean_arms(buf, packet, base)
    flushes = [p for a, p in arms if a == PLAY and len(p) == 5 and len({hand[i, 3] for i in p}) == 1]
    assert flushes, "known Checkered opening has a public Flush candidate"
    chosen = min(flushes)
    # This recorded opening's same-suit cards are not also a Straight Flush,
    # full house or four/five of a kind. Flush level one is 35 chips, 4 mult.
    ranks = [int(hand[i, 2]) for i in chosen]
    assert len(set(ranks)) >= 3 and not (
        len(set(ranks)) == 5 and (max(ranks) - min(ranks) == 4 or set(ranks) == {14, 2, 3, 4, 5})
    )
    want = (35 + sum(chip_value(rank) for rank in ranks)) * 4
    assert checked_step(core, active, buf, (PLAY, chosen))["hand_score"][0] == want
