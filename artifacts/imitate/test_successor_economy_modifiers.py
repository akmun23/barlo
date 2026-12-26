"""Actual Gold-stake economy and modifier choices, staged diagnostics only.

All Board roots have raw history incomplete. None qualifies for clean training.
Use native market/round actions and real effect contrasts rather than item lists.
"""

import json

import antezero_sim as sim
import pytest
from mechanic_coverage_audit import INV, group
from successor_mechanic_candidates import candidate_evidence
from test_successor_final_boss_candidates import PLAY, SELL, Board, idx

BUY, REDEEM = idx("BUY_0"), idx("REDEEM_0")
END, CASH, REROLL = map(idx, ("END_SHOP", "CASH_OUT", "REROLL"))
SELECT, SKIP = map(idx, ("SELECT_BLIND", "SKIP_BLIND"))
PASS, SINGLE, CASHOUT = (END, ()), (PLAY, (0,)), (CASH, ())
CENTERS = [row[0] for row in sim.centers()]
VOUCHERS = [key for key in CENTERS if key.startswith("v_")]


def inject(g, keys):
    for key in keys:
        g.inject(f"inject_joker {CENTERS.index(key)} 0 0")


def state(g):
    return json.loads(g.state_json())


def round_game(*, dollars=30, jokers=(), voucher=None, prereq=None, seed="ECONOMY", deck="b_red", boss=None):
    g = sim.Game(seed, deck, 8)
    if boss:
        d = state(g)
        d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 2, "Boss", boss
        d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
        g.load_state(json.dumps(d))
    inject(g, jokers)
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


def keys(b, zone):
    return [INV["center"][int(row[1])] for row in group(b.obs, zone) if row[0]]


def test_full_capacity_shop_sticker_buy_sell_choices():
    owned = ("j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker")
    offers = ("j_jolly", "j_zany", "j_mad", "j_crazy")
    g = shop(jokers=owned)
    inject(g, offers)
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
    inject(g, ("j_joker",))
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
    assert {sale, SINGLE} <= b.arms(SINGLE) and keys(b, "jokers")[0] == key
    proceeds = group(b.obs, "jokers")[0, 10]
    held_score = b.step(SINGLE)["hand_score"][0]
    assert b.obs[2] == 1 and CASHOUT in b.arms(CASHOUT)
    b.step(CASHOUT)
    held_cash = b.obs[12]
    b.reset()
    b.step(sale)
    assert keys(b, "jokers") == ["j_jolly"]
    sold_score = b.step(SINGLE)["hand_score"][0]
    b.step(CASHOUT)
    assert held_score == sold_score and held_cash - b.obs[12] == payout - proceeds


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
    b.step(SINGLE)
    assert b.obs[12] == 27 and ((sale in b.arms(CASHOUT)) != eternal)
    if eternal:
        assert group(b.obs, "jokers")[1, 11] == 1
    else:
        assert b.obs[21] == 6 and group(b.obs, "jokers")[1, 6] == 1
        b.step(sale)
        assert b.obs[21] == 5 and b.obs[12] == 28 and keys(b, "jokers") == ["j_jolly"]


def test_diet_cola_sale_creates_double_then_replicates_skip():
    g = sim.Game("COLA-DOUBLE", "b_red", 8)
    inject(g, ("j_diet_cola", "j_jolly"))
    s = state(g)
    s["ante"], s["dollars"], s["skips"] = 2, 10, 0
    s["blind_tags"]["Small"] = "tag_skip"
    b = Board(json.dumps(s))
    sale, skip = (SELL, ()), (SKIP, ())
    assert {sale, skip} <= b.arms(skip)
    proceeds = group(b.obs, "jokers")[0, 10]
    b.step(sale)
    assert b.obs[12] == 10 + proceeds and int(group(b.obs, "tags")[0, 0]) in INV["tag"]
    assert INV["tag"][int(group(b.obs, "tags")[0, 0])] == "tag_double"
    b.step(skip)
    assert b.obs[12] == 20 + proceeds and not group(b.obs, "tags")[:, 0].any()
    b.reset()
    b.step(skip)
    assert b.obs[12] == 15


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
