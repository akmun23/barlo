"""Standalone synthetic public roots. No simulator episodes or weights."""

import numpy as np
import pytest
import successor_mechanic_candidates as c
from mechanic_coverage_audit import GROUPS, INV, group

idx = c.NAMES.index


def fixture(n=7, j=0):
    obs = np.zeros(max(o + r * w for o, r, w in GROUPS.values()), np.float32)
    group(obs, "hand")[:n, 0] = 1
    group(obs, "jokers")[:j, 0] = 1
    mask = np.zeros(len(c.NAMES), np.uint8)
    spec = np.tile(np.array([0, -1, 0], np.int32), (len(c.s.SEL_ACTIONS), 1))
    ctx = np.zeros(32, np.int32)
    ctx[:n] = 1024 | 2
    ctx[24:30] = [n, 0, 0, 0, 1, n]
    root = dict(ante=8, hctx=ctx, zone_counts=[n, j] + [0] * 7)

    def enable(name, bounds=None):
        a = idx(name)
        mask[a] = 1
        if bounds:
            spec[c.VMAP[a]] = bounds
        return a

    def run(a, p=(), plays=(3,)):
        return c.successor_candidate_arms(
            dict(root, action=a, picks=p),
            obs,
            np.array(plays),
            np.arange(2 * len(plays)).reshape(-1, 2),
            mask,
            spec,
            c.VMAP,
        )

    return obs, ctx, enable, run


def center(key):
    return next(i for i, name in INV["center"].items() if name == key)


def test_full_orders_copy_and_mask():
    obs, ctx, enable, run = fixture(j=7)
    ctx[2] |= 512
    row = group(obs, "jokers")
    row[6, 1] = center("j_blueprint")
    row[4, 1] = center("j_brainstorm")
    j = enable("REORDER_JOKERS", (7, 7, 127))
    h = enable("REORDER_HAND", (7, 7, 127))
    arms = run(h, tuple(range(7)))
    assert arms[0] == (h, tuple(range(7)))
    assert all(sorted(p) == list(range(7)) for _, p in arms)
    assert (j, (6, 3, 0, 1, 2, 4, 5)) in arms
    assert (j, (5, 0, 1, 2, 3, 4, 6)) in arms
    assert (h, (5, 0, 1, 2, 3, 4, 6)) in arms
    enable("REORDER_HAND", (5, 5, 31))
    with pytest.raises(ValueError, match="full order"):
        run(h, tuple(range(5)))


def test_visible_death_locked_sale_and_hold():
    obs, ctx, enable, run = fixture()
    row = group(obs, "consumables")[0]
    row[:2] = [1, center("c_death")]
    ctx[3] |= 512
    use = enable("USE_CONS_0", (2, 2, 127))
    sell = enable("SELL_CONS_0")
    cash = enable("CASH_OUT")
    arms = run(cash)
    assert (cash, ()) in arms and (sell, ()) in arms
    for i in set(range(7)) - {3}:
        assert (use, (3, i)) in arms and (use, (i, 3)) in arms
    assert all(3 in p for a, p in arms if a == use)
    assert run(use, (0, 1)) == []
    assert c.candidate_evidence(obs, (use, (3, 1)))["item"] == "c_death"


def test_play_order_declaration_and_discard():
    obs, ctx, enable, run = fixture(3, 2)
    group(obs, "jokers")[:, 1][:2] = [center("j_hanging_chad"), center("j_trading")]
    ctx[2] = 1024 | 4
    pair = enable("PLAY_PAIR", (1, 3, 7))
    discard = enable("DISCARD", (1, 3, 7))
    arms = run(pair, (0, 1))
    assert (pair, (1, 0)) in arms and (pair, (0, 2)) not in arms
    assert all((discard, (i,)) in arms for i in range(3))
    assert run(pair, (0, 2)) == []


@pytest.mark.parametrize(
    "names",
    [
        ("SELECT_BLIND", "SKIP_BLIND", "REROLL_BOSS", "SELL_JOKER_0"),
        ("END_SHOP", "REROLL", "BUY_0", "BUY_USE_0", "OPEN_0", "REDEEM_0"),
        ("SKIP_PACK", "PICK_0", "PICK_1"),
    ],
)
def test_late_choices(names):
    obs, _, enable, run = fixture(j=1)
    actions = [enable(name) for name in names]
    assert set(run(actions[0])) == {(a, ()) for a in actions}


def test_no_hidden_reveal():
    obs, _, enable, run = fixture(j=7)
    a = enable("SELECT_BLIND")
    enable("REORDER_JOKERS", (7, 7, 127))
    enable("USE_CONS_0", (2, 2, 127))
    rows = [group(obs, zone)[0] for zone in ("jokers", "hand", "consumables")]
    for row in rows:
        row[0] = row[7] = 1

    def snapshot():
        return [(arm, c.candidate_evidence(obs, arm)) for arm in run(a)]

    before = snapshot()
    for row, key in zip(rows, ("j_blueprint", "m_steel", "c_death"), strict=True):
        row[1] = center(key)
        row[2:7] = 9
    assert snapshot() == before


def test_pack_targets_and_visible_modifiers():
    obs, _, enable, run = fixture()
    hand = group(obs, "hand")
    hand[3, 1] = center("m_steel")
    pack = group(obs, "pack")
    pack[0, :2] = [1, center("c_death")]
    pack[1, :2] = [1, center("c_strength")]
    skip = enable("SKIP_PACK")
    death = enable("PICK_0", (2, 2, 127))
    strength = enable("PICK_1", (1, 2, 127))
    arms = run(skip)
    assert (death, (3, 4)) in arms and (death, (4, 3)) in arms
    assert (strength, (3,)) in arms and (strength, (5,)) in arms
    assert c.candidate_evidence(obs, (strength, (3,)))["targets"][0][0] == "m_steel"


def test_generic_play_explicit_lock_and_no_duplicate():
    obs, ctx, enable, run = fixture()
    ctx[4] |= 512
    play = enable("PLAY", (1, 5, 127))
    arms = run(play, (2, 4, 0))
    assert arms and len(arms) == len(set(arms))
    assert (play, (0, 4, 2)) in arms
    assert all(4 in p for _, p in arms)


def test_low_preview_and_same_order_declaration():
    _, ctx, enable, run = fixture()
    ctx[3] = 1024 | 4
    play = enable("PLAY", (1, 5, 127))
    pair = enable("PLAY_PAIR", (1, 5, 127))
    arms = run(play, (5, 2), plays=(65, 3, 7, 15))
    assert (play, (0, 6)) in arms
    assert (pair, (5, 2)) in arms and (pair, (2, 5)) in arms
    assert (pair, (3, 6)) not in arms


def test_nonselection_never_aliases_legal_full_hand_reorder():
    obs, _, enable, run = fixture(7, 1)
    group(obs, "jokers")[0, 1] = center("j_golden")
    sale = enable("SELL_JOKER_0")
    exit_ = enable("CASH_OUT")
    order = enable("REORDER_HAND", (7, 7, 127))
    arms = run(sale)
    assert (sale, ()) in arms and (exit_, ()) in arms
    assert (order, tuple(reversed(range(7)))) in arms
    assert (idx("END_SHOP"), ()) not in arms
    assert all(not p for a, p in arms if a in (sale, exit_))
    spec = np.tile(np.array([0, -1, 0], np.int32), (len(c.s.SEL_ACTIONS), 1))
    spec[c.VMAP[order]] = [7, 7, 127]
    assert list(c._pointer_orders(sale, [(), (0,)], spec, np.zeros(32, np.int32))) == [()]


@pytest.mark.parametrize("item,upper,expected", [("c_hanged_man", 2, 36), ("c_moon", 3, 92)])
def test_exact_ordinary_target_sets_without_feature_pruning(item, upper, expected):
    obs, _, enable, run = fixture(8)
    group(obs, "pack")[0, :2] = [1, center(item)]
    skip = enable("SKIP_PACK")
    pick = enable("PICK_0", (1, upper, 255))
    arms = [p for a, p in run(skip) if a == pick]
    assert len(arms) == expected
    assert len(set(arms)) == expected
    assert all(p == tuple(sorted(p)) for p in arms)


def test_all_directed_death_pairs_preserve_order_and_incumbent():
    obs, _, enable, run = fixture(8)
    group(obs, "pack")[0, :2] = [1, center("c_death")]
    enable("SKIP_PACK")
    pick = enable("PICK_0", (2, 2, 255))
    arms = [p for a, p in run(pick, (7, 0)) if a == pick]
    assert arms[0] == (7, 0)
    assert set(arms) == {(i, j) for i in range(8) for j in range(8) if i != j}


def test_oversized_target_catalog_is_explicit_shortage_not_partial_nomination():
    obs, _, enable, run = fixture(24)
    skip = enable("SKIP_PACK")
    for slot, item in enumerate(("c_moon", "c_star", "c_sun", "c_world")):
        group(obs, "pack")[slot, :2] = [1, center(item)]
        enable(f"PICK_{slot}", (1, 3, (1 << 24) - 1))
    with pytest.raises(c.CandidateTargetShortage, match="target catalog shortage") as err:
        run(skip)
    assert err.value.requested == 9296
    assert err.value.limit == c.MAX_EXACT_TARGETS_PER_ROOT
    assert err.value.root["action"] == skip and err.value.root["picks"] == ()
    assert err.value.root["zone_counts"][0] == 24 and err.value.root["ante"] == 8
