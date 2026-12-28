"""Native economy, shops, packs and planet candidate tests."""

import json

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from successor_actor import successor_terminal_status
from successor_mechanic_candidates import INV, VMAP, candidate_evidence, group, successor_candidate_arms
from test_successor_gameplay import PLAY, SELL, Board, idx, inject_jokers, keys, setup_root

# Actual Gold-stake economy and modifier choices, staged diagnostics only.
#
# All Board roots have raw history incomplete. None qualifies for clean training.
# Use native market/round actions and real effect contrasts rather than item lists.

BUY, REDEEM = idx("BUY_0"), idx("REDEEM_0")
END, CASH, REROLL = map(idx, ("END_SHOP", "CASH_OUT", "REROLL"))
SELECT, SKIP = map(idx, ("SELECT_BLIND", "SKIP_BLIND"))
PASS, SINGLE, CASHOUT = (END, ()), (PLAY, (0,)), (CASH, ())
CENTERS = [row[0] for row in sim.centers()]
VOUCHERS = [key for key in CENTERS if key.startswith("v_")]


def state(g):
    return json.loads(g.state_json())


def round_game(*, dollars=30, jokers=(), voucher=None, prereq=None, seed="ECONOMY", deck="b_red", boss=None):
    g = sim.Game(seed, deck, 8)
    if boss:
        d = state(g)
        d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 2, "Boss", boss
        d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
        g.load_state(json.dumps(d))
    inject_jokers(g, jokers)
    if prereq is not None:
        g.inject(f"inject_voucher {VOUCHERS.index(prereq)}")
    g.step_observed("select")
    s = state(g)
    s["blind"]["chips"] = 1  # already winning one hand, compare economics
    s["dollars"] = dollars
    if voucher:
        s["voucher"] = voucher
    g.load_state(json.dumps(s))
    return g


def shop(*, dollars=30, jokers=(), voucher=None, prereq=None, seed="ECONOMY", pack=None):
    g = round_game(dollars=dollars, jokers=jokers, voucher=voucher, prereq=prereq, seed=seed)
    g.step_observed("play 1")
    if pack:
        d = state(g)
        d["used_packs"] = [None, pack]
        g.load_state(json.dumps(d))
    g.step_observed("cash_out")
    assert g.phase == "shop"
    s = state(g)
    s["dollars"] = dollars
    g.load_state(json.dumps(s))
    return g


def play_to_cashout(board, sale=None):
    board.reset()
    if sale:
        board.step(sale)
    score = board.step(SINGLE)["hand_score"][0]
    board.step(CASHOUT)
    return score, board.obs[12]


def test_full_capacity_shop_sticker_buy_sell_choices():
    owned = ("j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker")
    offers = ("j_jolly", "j_zany", "j_mad", "j_crazy")
    g = shop(jokers=owned)
    inject_jokers(g, offers)
    s = state(g)
    # Both Overstock vouchers have been redeemed: four ordinary market slots.
    # Place actual native Joker templates into those slots, not owned inventory.
    s["used_vouchers"] = sorted(set(s["used_vouchers"]) | {"v_overstock_norm", "v_overstock_plus"})
    s["shop_joker_max"] = 4
    s["jokers"], new = s["jokers"][:5], s["jokers"][5:]
    old_keys = {c["key"] for c in s["shop_jokers"]}
    s["used_jokers"] = sorted((set(s["used_jokers"]) - old_keys) | set(owned + offers))
    s["shop_jokers"] = new
    s["jokers"][0]["ability"]["eternal"] = True
    for c in new:
        c["added_to_deck"] = False
        c["facing"] = "front"
    new[0]["ability"]["eternal"] = True
    new[1]["ability"].update(perishable=True, perish_tally=5)
    new[2]["ability"]["rental"] = True
    new[2].update(cost=1, sell_cost=1)
    new[3].update(
        edition="negative", extra_cost=5, cost=new[3]["base_cost"] + 5, sell_cost=(new[3]["base_cost"] + 5) // 2
    )
    b = Board(json.dumps(s))
    assert b.obs[21] == 5 and keys(b, "jokers") == list(owned)
    np_rows = group(b.obs, "shop")[:4]
    assert tuple(np_rows[:, 11]) == (1, 0, 0, 0)
    assert tuple(np_rows[:, 12]) == (0, 6, 0, 0)
    assert tuple(np_rows[:, 13]) == (0, 0, 1, 0)
    assert np_rows[3, 4] == 4  # Negative edition
    arms = b.arms(PASS)
    assert (SELL, ()) not in arms
    assert {(BUY + i, ()) for i in range(3)}.isdisjoint(arms)
    assert (BUY + 3, ()) in arms
    assert candidate_evidence(b.obs, (BUY + 3, ()))["item"] == offers[3]
    b.step((BUY + 3, ()))
    assert b.obs[12] == 30 - new[3]["cost"] and b.obs[21] == 6
    assert keys(b, "jokers")[-1] == offers[3]
    assert (SELL + 5, ()) in b.arms(PASS)
    b.step((SELL + 5, ()))
    assert b.obs[12] == 30 - new[3]["cost"] + new[3]["sell_cost"] and b.obs[21] == 5
    for i, sticker_col in enumerate((11, 12, 13)):
        b.reset()
        b.step((SELL + 4, ()))
        cash = b.obs[12]
        buy = (BUY + i, ())
        assert buy in b.arms(PASS)
        assert candidate_evidence(b.obs, buy)["item"] == offers[i]
        b.step(buy)
        assert b.obs[12] == cash - new[i]["cost"]
        assert keys(b, "jokers")[-1] == offers[i] and group(b.obs, "jokers")[4, sticker_col] > 0
        assert ((SELL + 4, ()) in b.arms(PASS)) == (i != 0)


def test_removing_rental_avoids_round_charge_and_perishable_expires():
    g = round_game(jokers=("j_joker", "j_jolly"))
    s = state(g)
    s["jokers"][0]["ability"].update(rental=True, perishable=True, perish_tally=1)
    s["jokers"][0].update(cost=1, sell_cost=1)
    b = Board(json.dumps(s))
    sale = (SELL, ())
    assert {SINGLE, sale} <= b.arms(SINGLE)
    row = group(b.obs, "jokers")[0]
    assert tuple(row[11:14]) == (0, 2, 1)
    keep_score = b.step(SINGLE)["hand_score"][0]
    assert b.obs[2] == 1 and b.obs[12] == 27
    assert tuple(group(b.obs, "jokers")[0, [6, 12, 13]]) == (1, 1, 1)
    assert CASHOUT in b.arms(CASHOUT)
    b.step(CASHOUT)
    b.reset()
    b.step(sale)
    assert b.obs[12] == 31
    sell_score = b.step(SINGLE)["hand_score"][0]
    assert keep_score > sell_score > 0 and b.obs[12] == 31
    assert keys(b, "jokers") == ["j_jolly"]


@pytest.mark.parametrize("cash,bonus", [(4, 1), (24, 1), (25, 0)])
def test_reserve_interest_sale_vs_hold(cash, bonus):
    g = round_game(dollars=cash, jokers=("j_joker", "j_jolly"))
    b = Board(g.state_json())
    sale = (SELL, ())
    assert b.obs[24] == 25 and {sale, SINGLE} <= b.arms(SINGLE)
    b.step(SINGLE)
    assert b.obs[2] == 1
    b.step(CASHOUT)
    held = b.obs[12]
    b.reset()
    b.step(sale)  # $1 sale either crosses $5 threshold or cap blocks extra interest
    b.step(SINGLE)
    b.step(CASHOUT)
    assert b.obs[12] - held == 1 + bonus


def test_credit_card_debt_and_sale_constrain_paid_reroll():
    g = shop(dollars=0, jokers=("j_credit_card", "j_jolly"))
    b = Board(g.state_json())
    assert b.obs[31] == -20 and b.obs[12] == 0 and b.obs[23] == 5
    reroll, sale = (REROLL, ()), (SELL, ())
    assert {reroll, sale} <= b.arms(PASS)
    b.step(reroll)
    assert b.obs[12] == -5 and b.obs[23] == 6
    proceeds = group(b.obs, "jokers")[0, 10]
    b.step(sale)
    assert b.obs[31] == 0 and b.obs[12] == -5 + proceeds < 0
    assert reroll not in b.arms(PASS)


def test_free_reroll_and_paid_voucher_discount():
    g = shop(jokers=("j_chaos",), voucher="v_reroll_surplus")
    b = Board(g.state_json())
    reroll, redeem = (REROLL, ()), (REDEEM, ())
    assert b.obs[39] == 1 and b.obs[23] == 0
    assert {reroll, redeem, PASS} <= b.arms(PASS)
    assert candidate_evidence(b.obs, redeem)["item"] == "v_reroll_surplus"
    b.step(reroll)
    assert b.obs[12] == 30 and b.obs[23] == 5 and b.obs[39] == 0
    b.step(reroll)
    assert b.obs[12] == 25 and b.obs[23] == 6
    b.reset()
    b.step(redeem)
    assert b.obs[12] == 20 and b.obs[23] == 0
    b.step(reroll)
    assert b.obs[12] == 20 and b.obs[23] == 3 and b.obs[39] == 0
    b.step(reroll)
    assert b.obs[12] == 17 and b.obs[23] == 4


@pytest.mark.parametrize(
    "voucher,prereq,field,before,after",
    [
        ("v_clearance_sale", None, 40, 0, 25),
        ("v_liquidation", "v_clearance_sale", 40, 25, 50),
        ("v_seed_money", None, 24, 25, 50),
        ("v_money_tree", "v_seed_money", 24, 50, 100),
    ],
)
def test_voucher_redeem_or_keep_reserve(voucher, prereq, field, before, after):
    g = shop(voucher=voucher, prereq=prereq)
    s = state(g)
    if prereq:
        assert prereq in s["used_vouchers"]
    b = Board(g.state_json())
    redeem = (REDEEM, ())
    assert b.obs[field] == before and {redeem, PASS} <= b.arms(PASS)
    assert candidate_evidence(b.obs, redeem)["item"] == voucher
    price = group(b.obs, "vouchers")[0, 9]
    b.step(redeem)
    assert b.obs[12] == 30 - price and b.obs[field] == after
    assert voucher not in keys(b, "vouchers")
    if field == 40:
        for i, c in enumerate(s["shop_jokers"]):
            extra = c["extra_cost"]
            cost = max(1, int((c["base_cost"] + extra + 0.5) * (100 - after) / 100))
            if c["ability"].get("rental"):
                cost = 1
            if c["ability"].get("couponed"):
                cost = 0
            assert group(b.obs, "shop")[i, 9] == cost
    b.reset()
    b.step(PASS)
    assert b.obs[12] == 30 and b.obs[field] == before


def test_native_voucher_generation_requires_lower_tier():
    # Clear a legal staged Ante2 boss; native round-end rolls the next
    # ante voucher. Compare matched roots differing only in owned Seed Money.
    def next_shop(seed, prerequisite):
        g = sim.Game(seed, "b_red", 8)
        d = state(g)
        d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 2, "Boss", "bl_hook"
        d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
        g.load_state(json.dumps(d))
        if prerequisite:
            g.inject(f"inject_voucher {VOUCHERS.index('v_seed_money')}")
        g.step_observed("select")
        d = state(g)
        d["blind"]["chips"], d["dollars"] = 1, 30
        g.load_state(json.dumps(d))
        g.step_observed("play 1")
        g.step_observed("cash_out")
        return g

    for n in range(48):
        before, after = [next_shop(f"VOUCHER-PREREQ-{n}", owns) for owns in (False, True)]
        base, upgraded = [state(g)["shop_vouchers"][0]["key"] for g in (before, after)]
        assert base != "v_money_tree"
        if upgraded == "v_money_tree":
            b = Board(after.state_json())
            redeem = (REDEEM, ())
            assert b.obs[24] == 50 and redeem in b.arms(PASS)
            assert candidate_evidence(b.obs, redeem)["item"] == upgraded
            cash = b.obs[12]
            b.step(redeem)
            assert b.obs[24] == 100 and b.obs[12] == cash - 10
            break
    else:
        pytest.fail("no native Money Tree witness in the fixed diagnostic seed panel")


def test_double_tag_then_skip_cash_chain():
    g = sim.Game("DOUBLE-SKIP", "b_red", 8)
    inject_jokers(g, ("j_joker",))
    s = state(g)
    s["ante"], s["dollars"], s["skips"] = 2, 10, 0
    s["blind_tags"]["Small"], s["blind_tags"]["Big"] = "tag_double", "tag_skip"
    b = Board(json.dumps(s))
    select, skip = (SELECT, ()), (SKIP, ())
    assert {select, skip} <= b.arms(skip)
    b.step(skip)
    assert b.obs[12] == 10 and b.obs[33] == 1
    assert group(b.obs, "tags")[0, 0] > 0
    assert {select, skip} <= b.arms(skip)
    b.step(skip)
    assert b.obs[12] == 30 and b.obs[33] == 2  # two Skip Tags at $10 each
    assert not group(b.obs, "tags")[:, 0].any()
    assert skip not in b.arms(select)  # boss cannot be skipped


def test_astronomer_free_planet_and_celestial_pack_then_sale_restore():
    g = shop(dollars=-5, jokers=("j_astronomer", "j_jolly"), pack="p_celestial_normal_1")
    for planet in (1, 2, 0):
        g.inject(f"inject_cons 1 {planet} 0")
    s = state(g)
    offer = s["consumables"].pop()
    assert offer["key"] == "c_mercury" and offer["cost"] == 0
    offer.update(added_to_deck=False, facing="front")
    old = s["shop_jokers"][0]["key"]
    s["shop_jokers"][0] = offer
    s["used_jokers"] = sorted(
        (set(s["used_jokers"]) - {old})
        | {c["key"] for zone in ("jokers", "consumables", "shop_jokers") for c in s[zone]}
    )
    b = Board(json.dumps(s))
    use, open_pack, sale = (idx("BUY_USE_0"), ()), (idx("OPEN_1"), ()), (SELL, ())
    arms = b.arms(PASS)
    assert {use, open_pack, sale} <= arms and (BUY, ()) not in arms  # full consumable row
    assert b.obs[12] == -5 and group(b.obs, "shop")[0, 9] == group(b.obs, "boosters")[1, 9] == 0
    assert candidate_evidence(b.obs, use)["item"] == "c_mercury"
    assert candidate_evidence(b.obs, open_pack)["item"] == "p_celestial_normal_1"
    level = group(b.obs, "hand_levels")[10, 0]
    b.step(use)
    assert b.obs[12] == -5 and group(b.obs, "hand_levels")[10, 0] == level + 1
    assert keys(b, "consumables") == ["c_venus", "c_earth"]
    b.reset()
    b.step(open_pack)
    assert b.obs[5] == 1 and b.obs[12] == -5
    b.reset()
    b.step(sale)
    assert group(b.obs, "shop")[0, 9] > 0 and group(b.obs, "boosters")[1, 9] > 0
    assert b.obs[12] < 0 and {use, open_pack}.isdisjoint(b.arms(PASS))


@pytest.mark.parametrize(
    "key,deck,boss,payout",
    [
        ("j_to_the_moon", "b_red", None, 5),
        ("j_to_the_moon", "b_green", None, 0),
        ("j_cloud_9", "b_red", None, 4),
        ("j_rocket", "b_red", "bl_hook", 3),
        ("j_satellite", "b_red", None, 2),
    ],
)
def test_income_hold_or_sell_identical_clear_cashout(key, deck, boss, payout):
    g = round_game(dollars=25, jokers=(key, "j_jolly"), deck=deck, boss=boss)
    if key == "j_satellite":
        for planet in (0, 1):
            g.inject(f"inject_cons 1 {planet} 0")
            g.step_observed("use 0 0")
        assert set(state(g)["planets_used"]) == {"c_mercury", "c_venus"}
    b = Board(g.state_json())
    sale = (SELL, ())
    assert keys(b, "jokers")[0] == key
    proceeds = group(b.obs, "jokers")[0, 10]
    assert {SINGLE, sale} <= b.arms(SINGLE)
    held, sold = play_to_cashout(b), play_to_cashout(b, sale)
    assert held[0] == sold[0] and held[1] - sold[1] == payout - proceeds


@pytest.mark.parametrize("key,growth", [("j_egg", 3), ("j_gift", 1)])
def test_growth_then_sell_vs_early_sale_same_round(key, growth):
    b = Board(round_game(dollars=0, jokers=(key, "j_jolly")).state_json())
    sale = (SELL, ())
    assert {sale, SINGLE} <= b.arms(SINGLE)
    prices = group(b.obs, "jokers")[:2, 10].copy()
    held_score = b.step(SINGLE)["hand_score"][0]
    assert group(b.obs, "jokers")[0, 10] == prices[0] + growth
    assert group(b.obs, "jokers")[1, 10] == prices[1] + (key == "j_gift")
    assert sale in b.arms(CASHOUT)
    b.step(sale)
    b.step(CASHOUT)
    held_cash = b.obs[12]
    b.reset()
    b.step(sale)
    sold_score = b.step(SINGLE)["hand_score"][0]
    b.step(CASHOUT)
    assert held_score == sold_score and held_cash - b.obs[12] == growth


@pytest.mark.parametrize("eternal", [False, True])
def test_combined_rental_and_expiry_or_eternal_lock(eternal):
    g = round_game(jokers=("j_jolly",))
    g.inject(f"inject_joker {CENTERS.index('j_joker')} {0 if eternal else 4} {int(eternal)}")
    s = state(g)
    card = s["jokers"][1]
    card["ability"]["rental"] = True
    card.update(cost=1, sell_cost=1)
    if not eternal:
        card["ability"].update(perishable=True, perish_tally=1)
    b = Board(json.dumps(s))
    sale = (SELL + 1, ())
    assert b.obs[21] == (5 if eternal else 6)
    assert (sale in b.arms(SINGLE)) != eternal
    if eternal:
        b.step(SINGLE)
        assert b.obs[12] == 27 and sale not in b.arms(CASHOUT)
        assert group(b.obs, "jokers")[1, 11] == 1
    else:
        held_score = b.step(SINGLE)["hand_score"][0]
        assert b.obs[12] == 27 and b.obs[21] == 6 and group(b.obs, "jokers")[1, 6] == 1
        b.step(CASHOUT)
        b.reset()
        b.step(sale)
        assert b.obs[21] == 5
        assert held_score > b.step(SINGLE)["hand_score"][0] > 0
        assert b.obs[12] == 31
        b.step(CASHOUT)


def test_diet_cola_sale_creates_double_then_replicates_skip():
    g = sim.Game("COLA-DOUBLE", "b_red", 8)
    inject_jokers(g, ("j_diet_cola", "j_jolly"))
    s = state(g)
    s["ante"], s["dollars"], s["skips"] = 2, 10, 0
    s["blind_tags"]["Small"] = "tag_skip"
    b = Board(json.dumps(s))
    sale, skip = (SELL, ()), (SKIP, ())
    assert {skip, sale} <= b.arms(skip)
    sale_price = group(b.obs, "jokers")[0, 10]
    b.step(skip)
    assert b.obs[12] == 15
    b.reset()
    b.step(sale)
    b.step(skip)
    assert b.obs[12] == 20 + sale_price


def test_campfire_sale_growth_and_boss_reset():
    b = Board(round_game(jokers=("j_campfire", "j_joker", "j_jolly"), boss="bl_hook").state_json())
    sale = (SELL + 1, ())
    assert {sale, SINGLE} <= b.arms(SINGLE)
    assert group(b.obs, "jokers")[0, 15] == 1
    b.step(sale)
    assert group(b.obs, "jokers")[0, 15] == 1.25
    b.step(SINGLE)
    assert b.obs[2] == 1 and group(b.obs, "jokers")[0, 15] == 1


def test_showman_native_duplicate_offer_and_checked_purchase():
    # Fixed bounded market-only setup panel (not game rollouts or training).
    owned = ("j_joker", "j_jolly", "j_zany")
    for seed in range(4):
        g = shop(dollars=300, jokers=("j_ring_master", *owned), prereq="v_overstock_norm", seed=f"SHOWMAN-DUPE-{seed}")
        control = shop(dollars=300, jokers=owned, prereq="v_overstock_norm", seed=f"SHOWMAN-DUPE-{seed}")
        for _ in range(12):
            offered = state(g)["shop_jokers"]
            assert not ({c["key"] for c in state(control)["shop_jokers"]} & set(owned))
            hit = next((i for i, c in enumerate(offered) if c["key"] in owned), None)
            if hit is not None:
                b = Board(g.state_json())
                buy = (BUY + hit, ())
                key = offered[hit]["key"]
                assert buy in b.arms(PASS) and candidate_evidence(b.obs, buy)["item"] == key
                cash = b.obs[12]
                b.step(buy)
                assert keys(b, "jokers").count(key) == 2 and b.obs[12] == cash - offered[hit]["cost"]
                return
            g.step_observed("reroll")
            control.step_observed("reroll")
    pytest.fail("no native duplicate market witness in bounded fixed setup panel")


# Staged, history-incomplete pack diagnostics only. Never clean corpus roots.
#
# Board uses setup_root, rejects clean packet admission, and computes native
# public inputs for successor_candidate_arms and checked ordered steps.

PHASES = (
    "blind",
    "hand",
    "cashout",
    "shop",
    "tarot_pack",
    "planet_pack",
    "spectral_pack",
    "standard_pack",
    "buffoon_pack",
)
PICK, SKIP_PACK = idx("PICK_0"), idx("SKIP_PACK")
PACK_PASS = (SKIP_PACK, ())
TAROTS = ("c_justice", "c_chariot", "c_lovers", "c_devil", "c_tower")
ENHANCEMENTS = dict(zip(TAROTS, ("m_glass", "m_steel", "m_wild", "m_gold", "m_stone"), strict=True))
SEALS = ("c_medium", "c_talisman", "c_trance", "c_deja_vu")


def open_pack(kind, size, *, full=False, held_jokers=0):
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
    if kind == "buffoon":
        for joker in range(5 if full else held_jokers):  # Joker and the four ordinary suit Jokers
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
    expected = {PACK_PASS}
    for code in codes:
        if code.startswith("pick "):
            _, slot, bits = code.split()
            targets = tuple(i for i in range(exact.WIDTH) if int(bits) >> i & 1)
            slot = int(slot)
            expected.add((PICK + slot, targets))
            if cards[slot]["key"] == "c_death":
                expected.add((PICK + slot, targets[::-1]))
    arms = sorted(arm for arm in b.arms(PACK_PASS) if PICK <= arm[0] <= SKIP_PACK)

    def signature(arm):
        a, picks = arm
        # The native low-level action uses a mask. Ordered Death represents
        # its direction explicitly; other effects have one unordered set.
        return a, picks if a != SKIP_PACK and cards[a - PICK]["key"] == "c_death" else tuple(sorted(picks))

    represented = {signature(arm) for arm in arms}
    assert represented == expected
    assert set(np.flatnonzero(b.buf[2][0, PICK : SKIP_PACK + 1]) + PICK) == {a for a, _ in arms}
    for arm in arms:
        if arm != PACK_PASS:
            assert candidate_evidence(b.obs, arm)["item"] == cards[arm[0] - PICK]["key"]
    # Validate every ordered pointer and STOP, including unstepped alternatives.
    verified = sorted(expected | set(arms))
    n = len(verified)
    assert (
        exact.decision_disposition(
            *(np.repeat(x, n, axis=0) for x in (*b.buf[2:], b.counts)),
            np.array([a for a, _ in verified], np.int32),
            np.stack([exact.pad_macro(*arm) for arm in verified]),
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
        b, arms = choices(g, remaining, count)
        assert b.obs[PHASES.index(phase)] == 1
        assert {a for a, _ in arms} == {*range(PICK, PICK + count), SKIP_PACK}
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
            more = a != SKIP_PACK and remaining == 2
            expected_phase = phase
            if not more:
                # The native pack returns to SHOP. A checked BalEnv step then
                # auto-advances the sole legal END_SHOP if nothing is affordable.
                direct = g.clone()
                code = "skip_pack" if a == SKIP_PACK else f"pick {a - PICK} {sum(1 << i for i in p)}"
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
                assert b.obs[29] == before[29] + (a != SKIP_PACK)
            if kind == "buffoon" and a != SKIP_PACK:
                assert group(b.obs, "jokers")[initial - remaining, 1] == group(before, "pack")[a - PICK, 1]
            if kind == "celestial":
                levels = group(b.obs, "hand_levels")[:, 0] - group(before, "hand_levels")[:, 0]
                black_hole = a != SKIP_PACK and candidate_evidence(before, arm)["item"] == "c_black_hole"
                assert levels.sum() == (len(levels) if black_hole else int(a != SKIP_PACK))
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
    assert blocked and {a for a, _ in arms} == {SKIP_PACK, PICK, PICK + 1, PICK + 2} - blocked
    b.step(PACK_PASS)
    assert b.obs[PHASES.index("shop")] == 1


def test_full_jokers_block_nonnegative_buffoon_offers():
    b, arms = choices(open_pack("buffoon", "normal", full=True), 1, 2)
    assert b.counts[0, 1] == b.obs[21] == 5
    negatives = {PICK + i for i, row in enumerate(group(b.obs, "pack")[:2]) if row[4] == 4}
    assert len(negatives) < 2 and {a for a, _ in arms} == {SKIP_PACK} | negatives
    b.step(PACK_PASS)
    assert b.obs[PHASES.index("shop")] == 1


def test_staged_negative_buffoon_offer_is_allowed_at_full_capacity():
    g = open_pack("buffoon", "normal", full=True)
    state = json.loads(g.state_json())
    offer = state["pack_cards"][0]
    assert all(c["edition"] is None for c in state["pack_cards"])
    # Explicitly stage one visible Negative offer using the real simulator's
    # native edition/pricing template; do not claim a naturally rolled edition.
    keys = [c[0] for c in sim.centers()]
    donor = sim.Game("NEGATIVE", "b_red", 1)
    donor.inject(f"inject_joker {keys.index(offer['key'])} 4 0")
    native = json.loads(donor.state_json())["jokers"][0]
    for field in ("edition", "base_cost", "extra_cost", "cost", "sell_cost"):
        offer[field] = native[field]
    assert offer["edition"] == "negative"
    g.load_state(json.dumps(state))
    b, arms = choices(g, 1, 2)
    assert b.counts[0, 1] == b.obs[21] == 5
    assert arms == [(PICK, ()), PACK_PASS]
    b.step((PICK, ()))
    assert b.core.actor_zone_counts([0])[0][1] == b.obs[21] == 6
    assert group(b.obs, "jokers")[5, 4] == 4
    assert INV["center"][group(b.obs, "jokers")[5, 1]] == offer["key"]


def test_mega_buffoon_capacity_rechecks_second_pick_after_sale():
    g = open_pack("buffoon", "mega", held_jokers=4)
    state = json.loads(g.state_json())
    assert all(c["edition"] is None for c in state["pack_cards"])
    first, arms = choices(g, 2, 4)
    assert first.counts[0, 1] == 4 and first.obs[21] == 5
    assert (PICK, ()) in arms
    first.step((PICK, ()))
    g.step_observed("pick 0 0")
    second, arms = choices(g, 1, 3)
    assert second.counts[0, 1] == second.obs[21] == 5 and arms == [PACK_PASS]
    np.testing.assert_array_equal(group(first.obs, "jokers"), group(second.obs, "jokers"))
    sell = (idx("SELL_JOKER_0"), ())
    assert sell in second.arms(PACK_PASS) and "sell_joker 0" in g.legal_codes()
    second.step(sell)
    g.step_observed("sell_joker 0")
    freed, arms = choices(g, 1, 3)
    assert freed.counts[0, 1] == 4
    assert {a for a, _ in arms} == {*range(PICK, PICK + 3), SKIP_PACK}
    np.testing.assert_array_equal(group(second.obs, "pack"), group(freed.obs, "pack"))
    freed.step((PICK, ()))
    assert freed.core.actor_zone_counts([0])[0][1] == 5
    assert freed.core.actor_zone_counts([0])[0][6] == 0


@pytest.mark.parametrize("name,code", [("USE_CONS_0", "use 0 0"), ("SELL_CONS_0", "sell_consumable 0")])
def test_mega_arcana_capacity_rechecks_second_pick_after_consumable_action(name, code):
    g = open_pack("arcana", "mega", full=True)
    first, arms = choices(g, 2, 5)
    assert first.counts[0, 2] == 2 and (PICK + 2, (0,)) in arms
    first.step((PICK + 2, (0,)))  # Justice, not either blocked generator.
    g.step_observed("pick 2 1")
    second, arms = choices(g, 1, 4)
    assert second.counts[0, 2] == 2
    assert {a for a, _ in arms} == {PICK + 2, PICK + 3, SKIP_PACK}
    np.testing.assert_array_equal(group(first.obs, "hand"), group(second.obs, "hand"))
    arm = (idx(name), ())
    assert arm in second.arms(PACK_PASS) and code in g.legal_codes()
    levels = group(second.obs, "hand_levels").copy()
    money = second.obs[12]
    second.step(arm)
    g.step_observed(code)
    freed, arms = choices(g, 1, 4)
    assert freed.counts[0, 2] == 1
    assert {a for a, _ in arms} == {*range(PICK, PICK + 4), SKIP_PACK}
    np.testing.assert_array_equal(group(second.obs, "pack"), group(freed.obs, "pack"))
    if name.startswith("USE"):
        assert group(freed.obs, "hand_levels")[:, 0].sum() == levels[:, 0].sum() + 1
    else:
        assert freed.obs[12] > money
    freed.step((PICK, ()))  # Emperor spends the newly freed slot.
    assert freed.core.actor_zone_counts([0])[0][2] == 2
    assert freed.core.actor_zone_counts([0])[0][6] == 0


@pytest.mark.parametrize(
    "kind,tag,total,initial",
    [
        ("arcana", "charm", 5, 2),
        ("celestial", "meteor", 5, 2),
        ("standard", "standard", 5, 2),
        ("buffoon", "buffoon", 4, 2),
        ("spectral", "ethereal", 2, 1),
    ],
)
def test_staged_ante2_auto_tag_pack_native_continuation(kind, tag, total, initial):
    # At Ante2 every tag in this matrix is legally available. The visible tag
    # is staged, but generation, opening, picks and interruption are native.
    g = sim.Game("TAGPACK", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["round"] = 3  # three completed earlier blinds; no claim of clean history
    state["blind_tags"]["Small"] = "tag_" + tag
    g.load_state(json.dumps(state))
    before = Board(g.state_json())
    skip_blind = (idx("SKIP_BLIND"), ())
    assert skip_blind in before.arms(skip_blind) and "skip" in g.legal_codes()
    before.step(skip_blind)
    g.step_observed("skip")
    state = json.loads(g.state_json())
    assert state["pack_interrupt"] == "BLIND_SELECT"
    assert state["pack_size"] == total and state["pack_choices"] == initial
    phase = {"arcana": "tarot", "celestial": "planet"}.get(kind, kind) + "_pack"
    b, arms = choices(g, initial, total)
    assert before.obs[PHASES.index(phase)] == 1
    if kind == "arcana":
        # Actual ante-2 Charm offers: these were previously truncated to
        # 12/16 heuristic nominations despite 36/92 legal distinct subsets.
        counts = {card["key"]: sum(a == PICK + i for a, _ in arms) for i, card in enumerate(state["pack_cards"])}
        assert counts["c_hanged_man"] == 36 and counts["c_moon"] == 92
    np.testing.assert_array_equal(group(before.obs, "pack"), group(b.obs, "pack"))
    # Skip closes the pack into the next blind, not a fictional shop.
    b.step(PACK_PASS)
    direct = g.clone()
    direct.step_observed("skip_pack")
    assert json.loads(direct.state_json())["state"] == "BLIND_SELECT"
    assert b.obs[PHASES.index("blind")] == 1 and b.core.actor_zone_counts([0])[0][6] == 0
    b.reset()
    a, picks = arms[0]
    assert a != SKIP_PACK
    b.step((a, picks))
    g.step_observed(f"pick {a - PICK} {sum(1 << i for i in picks)}")
    if initial == 2:
        carried, arms = choices(g, 1, total - 1)
        np.testing.assert_array_equal(group(b.obs, "pack"), group(carried.obs, "pack"))
        carried.step(PACK_PASS)
        assert carried.obs[PHASES.index("blind")] == 1
        assert carried.core.actor_zone_counts([0])[0][6] == 0
    else:
        assert b.obs[PHASES.index("blind")] == 1 and b.core.actor_zone_counts([0])[0][6] == 0


# Actual native Celestial pick/skip nomination; no model, labels or outcomes bank.
#
# Five recorded legal fresh starts cover all nine ordinary Planets and a naturally
# offered Black Hole. Three staged, history-incomplete Ante2 Meteor fixtures
# cover the legitimately unlocked secret-hand Planets. The latter must never
# qualify as clean training roots.

# Exact legal action scripts (hand positions in StartPool's replay syntax).
SCRIPTS = (
    "seed PC00004 deck b_checkered stake 1\nselect\nplay 2 3 5 6\nplay 0 2 3 4 6\ncash_out\nopen 1\n",
    "seed PC00006 deck b_checkered stake 1\nselect\nplay 1 2 4 5 7\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00008 deck b_checkered stake 1\nselect\nplay 0 1 5 6 7\nplay 0 1 2 3 7\ncash_out\nopen 1\n",
    "seed PC00017 deck b_checkered stake 1\nselect\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00028 deck b_checkered stake 1\nselect\nplay 0 1 2 3 4\nplay 0 3 5 6 7\ncash_out\nopen 1\n",
)
NORMAL = frozenset(
    "c_mercury c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_pluto c_black_hole".split()
)
SECRET = (
    ("c_planet_x", "Five of a Kind"),
    ("c_ceres", "Flush House"),
    ("c_eris", "Flush Five"),
)


def qualify_choices(pool, sid, *, clean):
    state = json.loads(pool.state_json(sid))
    offered = [c["key"] for c in state["pack_cards"]]
    core, active, buf = setup_root(pool, sid)
    obs, _, mask, spec, ctx = [b[0].copy() for b in buf]
    zone_counts = core.actor_zone_counts([0])[0]
    root = dict(
        family="planet_pack",
        ante=state["ante"],
        hctx=ctx.tolist(),
        zone_counts=zone_counts,
        action=SKIP_PACK,
        picks=(),
    )
    inputs = exact.Buffers(core, 1)
    if clean:
        assert core.public_history_complete([0]) == [True]
        packet = inputs.rows(active, [0])
        arms = successor_candidate_arms(root, obs, packet.plays[0], packet.values[0], mask, spec, VMAP, packet)
        assert {a for a, _ in arms} == set(np.flatnonzero(mask))
    else:
        # Never pass this staged diagnostic through the clean packet guard.
        assert core.public_history_complete([0]) == [False]
        with pytest.raises(exact.UnsupportedPublicEvidence):
            inputs.rows(active, [0])
        core.computed(active, *inputs.base)
        arms = successor_candidate_arms(root, obs, inputs.base[2][0], inputs.base[3][0], mask, spec, VMAP)
    expected = {(SKIP_PACK, ()), *((PICK + i, ()) for i in range(len(offered)))}
    assert arms[0] == (SKIP_PACK, ())
    assert len(arms) == len(set(arms)) and set(arms) == expected
    for i, key in enumerate(offered):
        assert candidate_evidence(obs, (PICK + i, ()))["item"] == key
    for a, picks in arms:
        core.reset_active(np.ones(1, np.uint64), active, *buf)
        for actual, original in zip((buf[0][0], buf[2][0], buf[3][0], buf[4][0]), (obs, mask, spec, ctx), strict=True):
            np.testing.assert_array_equal(actual, original)
        act = np.array([a], np.int32)
        chosen = exact.pad_macro(a, picks)[None]
        assert exact.decision_disposition(buf[2], buf[3], buf[4], np.asarray([zone_counts]), act, chosen) == [
            "action-choice"
        ]
        info = core.step_active(act, chosen, active, *buf)
        assert successor_terminal_status(info, active) == []
    return set(offered), len(arms)


def test_all_ordinary_planets_and_black_hole_natural_public_candidates():
    pool = sim.StartPool()
    seen = set()
    arms = 0
    for script in SCRIPTS:
        sid = pool.add(script, [len(script.splitlines()) - 1])[0]
        assert sid >= 0
        items, count = qualify_choices(pool, sid, clean=True)
        seen.update(items)
        arms += count
    assert seen == NORMAL
    assert arms == 26


@pytest.mark.parametrize("item, hand", SECRET)
def test_secret_planet_public_candidate_in_staged_ante2_meteor(item, hand):
    # Meteor cannot be offered in Ante1; stage an Ante2 publicly visible
    # tag and an actually possible secret-hand unlock, not a clean episode.
    g = sim.Game("PLANETS", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["hands"][hand]["played"] = 1
    state["hands"][hand]["visible"] = True
    state["blind_tags"]["Small"] = "tag_meteor"
    g.load_state(json.dumps(state))
    assert "skip" in g.legal_codes()
    g.step_observed("skip")
    state = json.loads(g.state_json())
    offered = state["pack_cards"]
    assert state["pack_choices"] == 2 and len(offered) == 5
    i = next((i for i, c in enumerate(offered) if c["key"] == item), None)
    if i is not None:
        offered[0], offered[i] = offered[i], offered[0]
    else:
        offered[0]["key"] = item  # same Planet set/cost, legally unlocked
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(state), allow_history_loss=True)
    seen, arms = qualify_choices(pool, sid, clean=False)
    assert item in seen and arms == 6


@pytest.mark.parametrize(
    "copy,order,move",
    [
        ("j_blueprint", ("j_blueprint", "j_four_fingers", "j_burglar", "j_joker"), "move_joker 2 1"),
        ("j_brainstorm", ("j_four_fingers", "j_burglar", "j_joker", "j_brainstorm"), "move_joker 1 0"),
    ],
)
def test_copy_burglar_before_blind_and_retarget_after(copy, order, move):
    g = sim.Game("COPYBOSS", "b_red", 8)
    inject_jokers(g, order)
    inactive, active = g.clone(), g.clone()
    active.step_observed(move)
    for x in (inactive, active):
        x.step_observed("select")
    assert state(active)["hands_left"] == state(inactive)["hands_left"] + 3
    assert state(active)["discards_left"] == state(inactive)["discards_left"] == 0
    scoring, keeping = active.clone(), active.clone()
    if copy == "j_blueprint":
        scoring.step_observed("move_joker 0 2")
    else:
        scoring.step_observed("move_joker 2 0")
    assert state(scoring)["hands_left"] == state(keeping)["hands_left"]
    for x in (scoring, keeping):
        x.step_observed("play 1")
    assert state(scoring)["last_hand_score"] > state(keeping)["last_hand_score"]


def test_copy_burnt_only_first_discard_and_incompatible_order():
    g = sim.Game("COPYBURNT", "b_red", 8)
    inject_jokers(g, ("j_blueprint", "j_four_fingers", "j_burnt"))
    g.step_observed("select")
    inactive, active = g.clone(), g.clone()
    active.step_observed("move_joker 2 1")
    for x in (inactive, active):
        x.step_observed("discard 1")
    assert state(active)["hands"]["High Card"]["level"] == state(inactive)["hands"]["High Card"]["level"] + 1
    for x in (inactive, active):
        x.step_observed("discard 1")
    assert state(active)["hands"]["High Card"]["level"] == state(inactive)["hands"]["High Card"]["level"] + 1
