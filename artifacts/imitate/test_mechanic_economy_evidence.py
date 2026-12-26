"""Pure public event witnesses, not native qualification or terminal labels."""

import mechanic_economy_evidence as e
import numpy as np
import pytest
from mechanic_event_evidence import _PHASES, _validate
from mechanic_requirements import RULES, Evidence, Stage, admit
from test_mechanic_event_evidence import IDS, group, put, state


def phase(obs, name):
    obs[:10] = 0
    obs[_PHASES.index(name)] = 1


def flags(obs, *used):
    group(obs, "round_ctx")[0, 46 : 46 + len(e._VOUCHERS)] = [k in used for k in e._VOUCHERS]


def tags(obs, *keys):
    row = group(obs, "tags")
    row[:] = 0
    row[: len(keys), 0] = [IDS[k] for k in keys]
    group(obs, "counts")[0, 8] = len(keys)


def witness(o, x, y, name, other, item=None, context=None):
    rows = set()
    for t in (o, x, y):
        _validate(t)

    def add(effect, key, *, modifier=""):
        evidence = Evidence(
            "seed economy",
            2,
            _PHASES[o[:10].argmax()],
            effect,
            key,
            RULES[effect].contrast,
            Stage.NOMINATED,
            modifier=modifier,
        )
        admit(evidence)
        rows.add((effect, key))

    e.economy_events(o, x, y, name, other, item, np.zeros(1, np.float32) if context is None else context, add)
    return rows


def acquisition(*, col=11, value=1, full=False, cash=30, cost=5):
    o = state("shop")
    owned = ["j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy"] if full else ["j_joker"]
    put(o, "jokers", *owned)
    offer = put(o, "shop", "j_golden")
    offer[0, [col, 9]] = value, cost
    o[[12, 21, 24, 37, 38, 41]] = cash, 5, 25, 8, e._BACKS.index("b_red") + 1, 1
    x, y = o.copy(), o.copy()
    new = put(x, "jokers", *owned, "j_golden")
    new[-1] = offer[0]
    for t in (x, y):
        put(t, "shop")
    phase(y, "blind")
    x[12] -= cost
    x[21] += int(col == 4 and value == 4)
    return o, x, y


@pytest.mark.parametrize(
    "modifier,col,value,cost",
    [
        ("eternal", 11, 1, 5),
        ("perishable", 12, 6, 5),
        ("rental", 13, 1, 1),
        ("edition", 4, 3, 5),
        ("negative", 4, 4, 5),
    ],
)
def test_actual_acquisition_modifier_and_tamper(modifier, col, value, cost):
    o, x, y = acquisition(col=col, value=value, cost=cost)
    args = o, x, y, "BUY_0", "END_SHOP", "j_golden"
    assert (modifier, "j_golden") in witness(*args)
    assert not witness(o, y, x, *args[3:])
    bad = x.copy()
    group(bad, "jokers")[1, col] = 0
    assert not witness(o, bad, y, *args[3:])
    bad = x.copy()
    bad[12] += 1
    assert not witness(o, bad, y, *args[3:])


def test_full_row_and_interest_crossing():
    o, x, y = acquisition(col=4, value=4, full=True, cash=29)
    args = o, x, y, "BUY_0", "END_SHOP", "j_golden"
    assert witness(*args) == {("negative", "j_golden"), ("full_row", "j_golden"), ("interest", "j_golden")}
    x[21] -= 1
    assert not witness(*args)
    x[21] += 1
    for t in (o, x, y):
        t[38] = e._BACKS.index("b_green") + 1
    assert ("interest", "j_golden") not in witness(*args)


def test_cash_price_and_credit_free_reroll_witnesses():
    for key, cash, cost, free, expected in (("j_credit_card", 0, 5, 0, "debt"), ("j_chaos", 10, 0, 1, "reroll")):
        o = state("shop", key)
        put(o, "shop", "j_joker")
        o[[12, 23, 31, 39]] = cash, cost, -20 if key == "j_credit_card" else 0, free
        x, y = o.copy(), o.copy()
        put(x, "shop", "j_golden")
        put(y, "shop")
        phase(y, "blind")
        x[12] -= cost
        x[39] = 0
        args = o, x, y, "REROLL", "END_SHOP"
        assert witness(*args) == {(expected, key)}
        x[12] += 1
        assert not witness(*args)
        x[12] -= 1
        put(x, "jokers", "j_jolly")
        assert not witness(*args)


@pytest.mark.parametrize(
    "item,prior,col,old,new,effect",
    [
        ("v_clearance_sale", None, 40, 0, 25, "voucher_discount"),
        ("v_liquidation", "v_clearance_sale", 40, 25, 50, "voucher_discount"),
        ("v_seed_money", None, 24, 25, 50, "voucher_interest"),
        ("v_money_tree", "v_seed_money", 24, 50, 100, "voucher_interest"),
        ("v_reroll_glut", "v_reroll_surplus", 23, 3, 1, "voucher_reroll"),
    ],
)
def test_actual_voucher_redemption_and_prerequisite(item, prior, col, old, new, effect):
    o = state("shop")
    put(o, "vouchers", item)[0, 9] = 10
    put(o, "shop", "j_joker")[0, 9] = 5
    used = () if prior is None else (prior,)
    flags(o, *used)
    o[[12, col]] = 30, old
    x, y = o.copy(), o.copy()
    for t in (x, y):
        put(t, "vouchers")
    phase(y, "blind")
    put(y, "shop")
    flags(x, *used, item)
    x[[12, col]] = 20, new
    group(x, "shop")[0, 9] = 3
    args = o, x, y, "REDEEM_0", "END_SHOP", item
    assert witness(*args) == {(effect, item)}
    x[col] = old
    assert not witness(*args)
    x[col] = new
    if prior:
        flags(o)
        flags(y)
        flags(x, item)
        assert not witness(*args)


def test_double_tag_stack_then_exact_replicated_payout():
    o = state("blind")
    o[[12, 26, 33]] = 10, 1, 0
    group(o, "blind_tags")[0, :2] = IDS["tag_double"], IDS["tag_skip"]
    x, y = o.copy(), o.copy()
    x[[26, 33]] = 2, 1
    tags(x, "tag_double")
    phase(y, "hand")
    y[17] = IDS["bl_small"]
    assert witness(o, x, y, "SKIP_BLIND", "SELECT_BLIND") == {("tag_stack", "tag_double")}
    o = x.copy()
    x, y = o.copy(), o.copy()
    x[[12, 26, 33]] = 30, 3, 2
    tags(x)
    phase(y, "hand")
    y[17] = IDS["bl_big"]
    args = o, x, y, "SKIP_BLIND", "SELECT_BLIND"
    assert witness(*args) == {("tag_history_cash", "tag_skip"), ("tag_stack", "tag_double")}
    x[12] = 20  # single payout is not evidence that the Double worked
    assert not witness(*args)


def test_boss_reroll_witness_distinguishes_retcon_from_director():
    o = state("blind")
    o[[12, 26, 27]] = 30, 3, IDS["bl_hook"]
    flags(o, "v_directors_cut")
    x, y = o.copy(), o.copy()
    x[[12, 27]] = 20, IDS["bl_wall"]
    phase(y, "hand")
    y[[17, 18]] = IDS["bl_hook"], 1
    args = o, x, y, "REROLL_BOSS", "SELECT_BLIND"
    assert witness(*args) == {("boss_reroll", "v_directors_cut")}
    for t in (o, x, y):
        flags(t, "v_directors_cut", "v_retcon")
    assert not witness(*args)
    ctx = np.zeros(e.exact.CONTEXT_SIZE, np.float32)
    e.exact.context_view(ctx[None], "run_history")[0, 45] = 1
    assert not witness(*args, context=ctx)  # unavailable prior history
    e.exact.context_view(ctx[None], "source_availability")[0, 1] = 1
    assert witness(*args, context=ctx) == {("boss_reroll", "v_retcon")}


def test_free_reroll_masks_voucher_effect_without_base_cost():
    o = state("shop")
    put(o, "vouchers", "v_reroll_surplus")[0, 9] = 10
    o[[12, 23, 39]] = 30, 0, 1
    x, y = o.copy(), o.copy()
    for t in (x, y):
        put(t, "vouchers")
    phase(y, "blind")
    x[12] = 20
    flags(x, "v_reroll_surplus")
    assert not witness(o, x, y, "REDEEM_0", "END_SHOP", "v_reroll_surplus")
