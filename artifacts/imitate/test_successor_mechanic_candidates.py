"""Standalone synthetic public roots. No simulator episodes or weights."""

import numpy as np
import pytest
import successor_mechanic_candidates as c
from successor_mechanic_candidates import GROUPS, INV, group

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
    # Visible compatible partners, not unspecified/unknown center IDs.
    row[:7, 1] = center("j_joker")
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


def test_same_pip_physical_substitution_keeps_bonus_edition_seal_order_and_lock():
    from itertools import combinations
    from types import SimpleNamespace

    obs, ctx, enable, run = fixture(7)
    hand = group(obs, "hand")[:7]
    hand[:, 1] = center("c_base")
    hand[:, 2:4] = [[2, 1], [2, 1], [2, 1], [2, 1], [4, 2], [5, 3], [6, 4]]
    hand[:, 16] = [2, 17.5, 2, 2, 4, 5, 6]
    hand[2, 4], hand[3, 5] = 3, 1
    ctx[4:7] = 1024 | np.array([4, 5, 6])
    play = enable("PLAY", (2, 2, 127))
    discard = enable("DISCARD", (2, 2, 127))
    arms = run(play, (0, 1), plays=(3,))
    for i, j in combinations(range(4), 2):
        assert (play, (i, j)) in arms and (play, (j, i)) in arms
        assert sum(a == discard and set(p) == {i, j} for a, p in arms) == 1
    assert c._features(hand[1])[6] == 17.5
    # Public per-copy history is separate from row times_played, which is not
    # observable for indistinguishable copies. Hidden card stays untyped.
    context = np.zeros((1, c.s.CONTEXT_SIZE), np.float32)
    copy = c.s.context_view(context, "copy_history")
    copy[0, [0, 1, c.s.WIDTH, c.s.WIDTH + 1]] = [1, 0, 1, 1]
    packet = SimpleNamespace(history=context)
    hand[1, 16] = hand[0, 16]
    assert c._features(hand[0]) == c._features(hand[1])
    features = c._slot_features(hand, range(7), packet, 0)
    assert features[0][-2:] == (1, 1.0) and features[1][-2:] == (1, 0.0)
    hand[3, 7] = 1
    assert not c._slot_features(hand, range(7), packet, 0)[3]
    before = c._pip_groups(range(7), hand, {0})
    hand[3, 2:4] = 14, 4
    assert c._pip_groups(range(7), hand, {0}) == before and 3 not in before
    ctx[0] |= 512
    arms = run(play, (0, 1), plays=(3,))
    assert (play, (0, 2)) in arms and (play, (2, 0)) in arms
    assert all(0 in p for a, p in arms if a in (play, discard))


def test_burnt_same_rank_all_physical_masks_and_explicit_budget(monkeypatch):
    from itertools import combinations

    obs, _, enable, run = fixture(7)
    hand = group(obs, "hand")[:7]
    hand[:, 1] = center("c_base")
    hand[:, 2] = 2
    hand[:, 3] = [1, 2, 3, 4, 1, 2, 3]
    hand[:, 16] = np.arange(7) + 2
    d = enable("DISCARD", (2, 2, 127))
    arms = run(d, (1, 0), plays=(3,))
    assert arms[0] == (d, (1, 0))
    assert {frozenset(p) for a, p in arms if a == d} == {frozenset(p) for p in combinations(range(7), 2)}
    assert len(arms) == 21
    monkeypatch.setattr(c, "MAX_PHYSICAL_CHOICES_PER_ROOT", 5)
    with pytest.raises(c.CandidatePhysicalSlotShortage, match="at least") as e:
        run(d, (1, 0), plays=(3,))
    assert isinstance(e.value, c.CandidateTargetShortage)
    assert e.value.requested == 6 and e.value.limit == 5 and e.value.lower_bound
    assert e.value.root["picks"] == (1, 0) and e.value.root["ante"] == 8


def test_staged_native_same_pip_bonus_seal_order_and_locked_substitutions():
    """Actual checked Bell/Chad macro effects, staged, never a clean label root."""
    import json

    from test_successor_gameplay import Board, stage

    state = json.loads(stage("bl_final_bell", ["j_hanging_chad"]))
    first = Board(json.dumps(state))
    locked = [i for i, v in enumerate(first.buf[4][0, :24]) if int(v) & 512]
    assert len(locked) == 1
    f = locked[0]
    a, b, hidden = [i for i in range(len(state["hand"])) if i != f][:3]
    for i, bonus in ((f, 0), (a, 10), (b, 20)):
        h = state["hand"][i]
        h.update(card="H_Q", rank=12, suit="Hearts", suit_nominal_original=0.003, perma_bonus=bonus)
        h["ability"]["perma_bonus"] = bonus
        h["seal"] = "Purple" if i == b else None
    state["hand"][hidden]["facing"] = "back"
    board = Board(json.dumps(state))
    hand = group(board.obs, "hand")
    assert all(tuple(hand[i, 2:4]) == (12, 2) for i in (f, a, b))
    assert tuple(hand[[f, a, b], 16]) == (10, 20, 30) and hand[b, 5] == 4
    assert hand[hidden, 7] == 1 and not c._features(hand[hidden])
    assert [i for i, v in enumerate(board.buf[4][0, :24]) if int(v) & 512] == [f]
    play, discard = c.PLAY, c.DISCARD
    base = (play, (f, a))
    arms = board.arms(base)
    expected = {
        (play, (f, a)): 120,
        (play, (a, f)): 160,
        (play, (f, b)): 140,
        (play, (b, f)): 220,
    }
    assert set(expected) <= arms
    for macro, score in expected.items():
        board.reset()
        # Pair L1 = 10 chips ×2 Mult. Chad retriggers first scoring
        # card twice; ordinary Q nominal10 + its displayed permanent chips.
        assert board.step(macro)["hand_score"][0] == score
    board.reset()
    controls = {frozenset(p): (act, p) for act, p in arms if act == discard}
    # Native ordered PLAY includes the lock explicitly; unordered DISCARD
    # removes it from selector eligibility then prepends it inside BalEnv.
    assert not (board.buf[3][0, c.VMAP[discard], 2] & (1 << f))
    assert {frozenset((a,)), frozenset((b,))} <= controls.keys()
    assert all(f in p for act, p in arms if act == play)
    assert all(f not in p for act, p in arms if act == discard)
    before = np.asarray(board.core.public_discard_contexts_v1([0]))
    expected_discard = np.zeros_like(before)
    expected_discard[0, 13 + (12 - 2)] = 2  # Hearts Queen, actual two public discarded copies.
    board.step(controls[frozenset((a,))])
    np.testing.assert_array_equal(np.asarray(board.core.public_discard_contexts_v1([0])) - before, expected_discard)
    assert not group(board.obs, "consumables")[:, 0].any()
    board.reset()
    board.step(controls[frozenset((b,))])
    np.testing.assert_array_equal(np.asarray(board.core.public_discard_contexts_v1([0])) - before, expected_discard)
    assert np.count_nonzero(group(board.obs, "consumables")[:, 0]) == 1  # Purple Seal discard.
    board.reset()
    with pytest.raises(ValueError):
        c.s.decision_disposition(
            board.buf[2],
            board.buf[3],
            board.buf[4],
            board.counts,
            np.array([play], np.int32),
            c.s.pad_macro(play, (a, b))[None],
        )

    # Swap only the hidden public-unknown slot's face fields with an unseen
    # draw card, preserving the public remaining multiset. No raw ID lookup.
    import copy

    alternate = copy.deepcopy(state)
    h = alternate["hand"][hidden]
    d = next(row for row in alternate["deck"] if (row["rank"], row["suit"]) != (h["rank"], h["suit"]))
    for field in ("card", "rank", "suit", "suit_nominal_original", "key", "perma_bonus", "seal", "edition"):
        h[field], d[field] = d[field], h[field]
    for field in ("set", "perma_bonus"):
        h["ability"][field], d["ability"][field] = d["ability"][field], h["ability"][field]
    control = Board(json.dumps(alternate))
    np.testing.assert_array_equal(control.obs, board.obs)
    assert control.arms(base) == arms


def test_successor_material_round_arms():
    import numpy as np
    from antezero_agent.env import ACTIONS
    from successor_mechanic_candidates import GROUPS, INV, PLAY, group, round_arms

    obs = np.zeros(max(off + n * c for off, n, c in GROUPS.values()), np.float32)
    scalars = group(obs, "scalars")[0]
    scalars[17] = next(k for k, v in INV["blind"].items() if v == "bl_psychic")
    scalars[18] = 1
    jokers = group(obs, "jokers")
    j = next(k for k, v in INV["center"].items() if v == "j_luchador")
    jokers[:4, 0] = 1
    jokers[[0, 2, 3], 1] = j
    jokers[1, 7] = 1  # hidden sale candidate, not an inferred identity
    jokers[3, 6] = 1  # visible debuffed Luchador cannot disable
    sell = [ACTIONS.index(f"SELL_JOKER_{i}") for i in range(4)]
    mask = np.zeros(len(ACTIONS), np.uint8)
    mask[[PLAY, sell[0], sell[1], sell[3]]] = 1
    vmap = np.full(len(ACTIONS), -1, np.int32)
    vmap[PLAY] = 0
    spec = np.array([[1, 5, 31]], np.int32)
    root = dict(action=PLAY, picks=[0, 1, 2, 3, 4])

    def arms():
        return round_arms(root, obs, np.array([31]), np.array([[0.9, 0.0]]), mask, spec, vmap)

    a = arms()
    assert a[0] == (PLAY, (0, 1, 2, 3, 4))
    assert (sell[0], ()) in a and (sell[1], ()) in a
    assert (sell[2], ()) not in a and (sell[3], ()) not in a
    assert all((PLAY, (i,)) in a for i in range(5))
    spec[0, 0] = 5  # old native mask cannot produce the new legal short actions
    assert all(len(p) == 5 for k, p in arms() if k == PLAY)
    scalars[19] = 1
    assert all(k not in sell for k, _ in arms())


def test_long_order_and_terminal_status():
    import numpy as np
    from successor_actor import (
        HAND_ACTION,
        HAND_SELECTOR,
        JOKER_ACTION,
        JOKER_SELECTOR,
        N_ACTIONS,
        N_SELECTORS,
        SEL_ACTIONS,
        successor_terminal_status,
    )
    from successor_mechanic_candidates import successor_legal_shape

    m = np.zeros((2, N_ACTIONS), np.uint8)
    sp = np.zeros((2, N_SELECTORS, 3), np.int32)
    sp[:, :, 1] = -1
    m[0, JOKER_ACTION] = m[1, HAND_ACTION] = 1
    sp[0, JOKER_SELECTOR] = [7, 7, 127]
    sp[1, HAND_SELECTOR] = [8, 8, 255]
    vm = np.full(N_ACTIONS, -1, np.int32)
    vm[list(SEL_ACTIONS)] = np.arange(N_SELECTORS)
    for row, a, n in ((0, JOKER_ACTION, 7), (1, HAND_ACTION, 8)):
        arms = c.successor_reorder_arms(m[row], sp[row], vm)
        assert (a, tuple(reversed(range(n)))) in arms
        assert all(len(p) == n and successor_legal_shape(a, p, m[row], sp[row], vm) for a, p in arms)
        assert not successor_legal_shape(a, tuple(range(5)), m[row], sp[row], vm)
    active = np.ones(2, np.uint8)
    info = dict(
        illegal=np.zeros(2, np.uint8),
        capacity_overflow=np.zeros(2, np.uint8),
        unsupported_public_evidence=np.zeros(2, np.uint8),
        truncated=np.zeros(2, np.uint8),
        terminated=np.array([1, 0], np.uint8),
        won=np.array([1, 0], np.uint8),
        ante=np.array([9, 4], np.int32),
    )
    assert successor_terminal_status(info, active) == [(0, [True, 9])]
    assert successor_terminal_status(
        dict(info, won=np.zeros(2, np.uint8), ante=np.array([0, 4], np.int32)), active
    ) == [(0, [False, 0])]
    for flag in ("illegal", "capacity_overflow", "unsupported_public_evidence", "truncated"):
        bad = dict(info, **{flag: np.array([0, 1], np.uint8)})
        with pytest.raises(ValueError, match=flag):
            successor_terminal_status(bad, active)
    with pytest.raises(ValueError, match="unsupported_public_evidence"):
        successor_terminal_status({k: v for k, v in info.items() if k != "unsupported_public_evidence"}, active)
    with pytest.raises(ValueError, match="contradictory"):
        successor_terminal_status(dict(info, won=np.ones(2, np.uint8)), active)


def test_copy_target_chains_incompatible_and_physical_order():
    from successor_mechanic_candidates import copy_orders, copy_targets

    row = ("j_blueprint", "j_four_fingers", "j_brainstorm", "j_joker", "j_blueprint")
    visible = (False,) * len(row)
    assert copy_targets(row, visible) == {0: None, 2: None, 4: None}
    orders = copy_orders(row, visible)
    assert orders and all(sorted(p) == list(range(len(row))) for p in orders)
    assert any(copy_targets(row, visible, p) == {0: 3, 2: 3, 4: 3} for p in orders)
    assert copy_targets(("j_brainstorm", "j_blueprint", "j_joker"), (False, False, False)) == {0: None, 1: 2}
    assert copy_targets(("j_blueprint", "j_brainstorm", "j_joker"), (False, False, False)) == {0: None, 1: None}
    assert copy_targets(("j_blueprint", "j_joker"), (False, True)) == {0: None}
    assert copy_targets(("j_blueprint", None), (False, False)) is None
    assert copy_orders(("j_blueprint", "j_four_fingers"), (False, False)) == ()
    assert (0, 1, 3, 2) in copy_orders(("j_joker", "j_blueprint", "j_four_fingers", "j_burglar"), (False,) * 4)


def test_copy_repair_proposal_only_if_target_is_inactive():
    from night.judge import copy_repairs

    obs, _, _, _ = fixture(j=3)
    row = group(obs, "jokers")
    row[:3, 1] = [center("j_blueprint"), center("j_four_fingers"), center("j_joker")]
    assert copy_repairs(obs)
    assert all(
        c.copy_targets(("j_blueprint", "j_four_fingers", "j_joker"), (False,) * 3, o)[0] == 2 for o in copy_repairs(obs)
    )
    row[:3, 1] = [center("j_blueprint"), center("j_joker"), center("j_four_fingers")]
    assert copy_repairs(obs) == ()
    row[1, 7] = 1
    assert copy_repairs(obs) == ()


def test_copy_effect_review_considers_actual_resource_tradeoff():
    from night.copy_order_review import best_immediate

    plans = ("old", "neutral", "extra_hands", "less_cash")
    old = [0, 0.5, 1, 7, 3, 2, 12, 0, 52, 1]
    more = [0, 0.5, 1, 7, 6, 2, 12, 0, 52, 1]
    less = [0, 0.5, 1, 6, 6, 2, 12, 0, 52, 1]
    result = best_immediate(plans, [[old] * 4, [old] * 4, [more] * 4, [less] * 4])
    assert result[0] == "extra_hands"
    assert best_immediate(plans[:2], [[old] * 4, [old] * 4]) is None


def test_public_order_effect_catalog_and_packet():
    from joker_order_effects import candidate_packet, orders_for, snapshot

    obs, _, _, _ = fixture(j=6)
    js = group(obs, "jokers")
    js[:6, 1] = center("j_joker")
    js[1, 1] = center("j_blueprint")
    js[3, 1] = center("j_brainstorm")
    orders, exact = orders_for(obs)
    assert exact and len(orders) == 720 and len(set(orders)) == 720
    assert orders[0] == tuple(range(6))
    assert all(sorted(v) == list(range(6)) for v in orders)
    js[6, :2] = [1, center("j_joker")]
    larger, exact = orders_for(obs)
    assert not exact and 1 < len(larger) < 5040
    assert all(sorted(v) == list(range(7)) for v in larger)
    js[1, 7] = 1
    assert orders_for(obs) == ((), False)
    js[1, 7] = 0
    before = snapshot(obs)
    old = {"raw_score": 100, "money_earned": 0, "after": before}
    new = {"raw_score": 400, "money_earned": 2, "after": before}
    values = [[0, 0.1, 1, 2, 1, 0, 12, 0, 52, 0]]
    base = {"order": larger[0], "known": True, "outcomes": values, "details": [old]}
    other = {**base, "order": larger[1], "details": [new]}
    packet = candidate_packet({"orders": [base, other], "before": before}, 1)
    assert packet["numeric"].shape == (42,)
    assert packet["numeric"][38] > 0 and packet["numeric"][41] == 2
    assert packet["joker_order"].shape == (20, 39)
    assert packet["after_jokers"].shape == (1, 20, 39)
    assert candidate_packet({"orders": [base, {**other, "known": False}], "before": before}, 1) is None


def test_calculated_resource_effects_do_not_assume_strategy():
    obs, _, _, _ = fixture(j=3)
    obs[12:15] = [8, 2, 1]
    obs[20:25] = [7, 3, 2, 5, 25]
    obs[41] = 1
    js = group(obs, "jokers")
    js[0, 1] = center("j_juggler")
    js[0, 4] = 4
    js[1, 1] = center("j_green_joker")
    js[1, 14] = 3
    js[2, 1] = center("j_ramen")
    js[2, 15] = 1.5
    sale = c.candidate_resource_facts(obs, (idx("SELL_JOKER_0"), ()))
    assert sale["free_joker_slots"] == 0 and sale["direct_free_joker_slots_delta"] == 0
    assert sale["nominal_hand_size_delta"] == -1
    js[0, 4] = 0
    assert c.candidate_resource_facts(obs, (idx("SELL_JOKER_0"), ()))["direct_free_joker_slots_delta"] == 1
    loss = c.candidate_resource_facts(obs, (idx("DISCARD"), (0, 1, 2)))["direct_discard_losses"]
    assert loss[0]["mult_delta"] == -1
    assert loss[1]["xmult_delta"] == pytest.approx(-0.03)
    js[1, 6] = 1
    assert len(c.candidate_resource_facts(obs, (idx("DISCARD"), (0,)))["direct_discard_losses"]) == 1
    packs = group(obs, "boosters")
    packs[0, [0, 1, 9]] = [1, center("p_standard_normal_1"), 4]
    packs[1, [0, 1, 9]] = [1, center("p_buffoon_normal_1"), 6]
    facts = c.candidate_resource_facts(obs, (idx("OPEN_0"), ()))
    assert facts["pack_size"] == 3 and facts["pack_picks"] == 1
    assert facts["remaining_affordable_packs"] == [] and facts["immediate_interest_delta"] == -1
    obs[12] = 10
    assert c.candidate_resource_facts(obs, (idx("OPEN_0"), ()))["remaining_affordable_packs"] == [1]


def test_standard_draw_delta_requires_complete_public_deck():
    obs, _, _, _ = fixture()
    obs[7] = 1
    obs[20] = 5
    obs[29] = 10
    deck = group(obs, "deck")
    deck[:10, 0] = 1
    deck[:10, 29] = 1
    deck[:5, 2] = 14
    deck[5:10, 2] = 2
    deck[:5, 25] = 1
    deck[5:10, 26] = 1
    card = group(obs, "pack")[0]
    card[[0, 1, 2, 25, 29]] = [1, center("c_base"), 14, 1, 1]
    result = c.standard_pick_draw_deltas(obs, card)
    assert result["rank_at_least_2_3_4_5"][-1][0] > 0
    assert result["rank_at_least_2_3_4_5"][0][0] < 0
    assert result["suit_at_least_4_5"][0][0] > 0
    assert result["suit_at_least_4_5"][1][0] < 0
    assert c.candidate_resource_facts(obs, (idx("PICK_0"), ()))["standard_draw_deltas"] == result
    obs[29] = 11
    assert c.standard_pick_draw_deltas(obs, card) is None


def test_vagabond_and_hallucination_preconditions():
    obs, _, _, _ = fixture(j=3)
    obs[12] = 7
    obs[22] = 2
    obs[36] = 1
    js = group(obs, "jokers")
    js[:3, 1] = [center("j_blueprint"), center("j_vagabond"), center("j_hallucination")]
    packs = group(obs, "boosters")
    packs[0, [0, 1, 9]] = [1, center("p_arcana_normal_1"), 4]
    cons = group(obs, "consumables")
    cons[:2, 0] = 1
    facts = c.candidate_resource_facts(obs, (idx("OPEN_0"), ()))
    assert facts["vagabond"]["effects"] == 2
    assert facts["vagabond"]["cash_deficit"] == 3 and facts["vagabond"]["direct_cash_deficit_after"] == 0
    assert facts["hallucination"]["trigger_probability_each"] == 0
    cons[1, 0] = 0
    obs[12] = 4
    facts = c.candidate_resource_facts(obs, (idx("PLAY"), (0,)))
    assert facts["vagabond"]["preplay_eligible_tarots"] == 1
    facts = c.candidate_resource_facts(obs, (idx("OPEN_0"), ()))
    assert facts["hallucination"]["trigger_probability_each"] == 0.5


def test_next_hand_feature_distinguishes_clear_and_terminal():
    from joker_order_effects import next_hand_features

    effects = [[1, 1, 1, 5, 0, 0, 12, 0, 52, 0], [0, 0.2, 0, 5, 0, 0, 12, 0, 52, 0], [0, 0.2, 1, 5, 1, 0, 12, 0, 52, 0]]
    nexts = [
        {"cleared": True, "terminal": True, "next_hand": None},
        {"cleared": False, "terminal": True, "next_hand": None},
        {"cleared": False, "terminal": False, "next_hand": [0.8, 0.5]},
    ]
    facts = next_hand_features({"known": True, "effects": effects, "next": nexts})
    assert facts.shape == (14,)
    assert facts[10] == pytest.approx(0.5) and facts[11] == 0
    assert facts[12] == pytest.approx(0.6) and facts[13] == 0
    assert next_hand_features({"known": False}) is None


def test_fact_ranker_uses_terminal_targets_not_incumbent_identity(tmp_path):
    import json

    from strategic_fact_ranker import SCHEMA, FactRanker, fit, measure

    rows = []
    for seed in range(24):
        x = np.zeros((2, 42))
        # Half of the incumbent actions are better; the same computed
        # feature determines the measured outcome in both directions.
        x[seed % 2, 0] = 1
        y = np.zeros((2, 2))
        y[seed % 2, :] = 1
        rows.append(dict(seed=seed, features=x, targets=y, worlds=4))
    scale, coef = fit(rows[:16], 1.0)
    result = measure(rows[16:], scale, coef, 0.25)
    assert result["terminal_wins"] == [16.0, 32.0]
    out = tmp_path / "ranker.json"
    out.write_text(
        json.dumps(
            dict(
                schema=SCHEMA,
                domain="joker-order",
                model="model",
                native="native",
                scale=scale.tolist(),
                coef=coef.tolist(),
                progress_weight=0.25,
            )
        )
    )
    model = FactRanker(out, "model", "native")
    assert model.choose([rows[1]["features"][0], rows[1]["features"][1]]) == 1
    assert model.choose([None, rows[1]["features"][1]]) == 0
    with pytest.raises(ValueError, match="receipt"):
        FactRanker(out, "different", "native")


def test_debt_and_interest_after_rent_not_just_nominal_cash():
    obs, _, _, _ = fixture(j=2)
    obs[12] = 8
    obs[31] = -20
    obs[24] = 25
    obs[41] = 1
    js = group(obs, "jokers")
    js[:2, 1] = [center("j_joker"), center("j_credit_card")]
    js[0, 13] = 1
    js[0, 6] = 1  # debuffed rental still charges
    shop = group(obs, "shop")
    shop[0, [0, 1, 9, 13]] = [1, center("j_golden"), 4, 1]
    result = c.candidate_resource_facts(obs, (idx("BUY_0"), ()))
    assert result["direct_cash_after"] == 4
    assert result["nominal_rent_due"] == 6
    assert result["cash_after_nominal_rent"] == -2
    assert result["recovery_needed_after_nominal_rent"] == 2
    assert result["immediate_interest_delta"] == -1
    assert result["available_credit_after"] == 24
    js[0, 7] = 1
    assert c.candidate_resource_facts(obs, (idx("BUY_0"), ()))["nominal_rent_due"] is None


def test_terminal_preference_uses_paired_worlds_and_ante(tmp_path):
    import json

    from terminal_preference_train import observations

    root = dict(seed=77, source_step=10, source_actor="base", source_native="native", ante=1)
    # No terminal win, but the rival clears the early ante more often.
    a, b = [(0.0, 0.0, 1)] * 8, [(0.0, 0.0, 2)] * 4 + [(0.0, 0.0, 1)] * 4
    row = dict(
        status="complete", root=root, arms=[[idx("PLAY"), [0]], [idx("PLAY"), [1]]], worlds=list(range(8)), ends=[a, b]
    )
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(row) + "\n")
    result = observations([path], "base", "native")
    assert result[0]["candidates"][0]["terminal_delta"] == 0
    assert result[0]["candidates"][0]["ante_delta"] == 0.5
    assert result[0]["candidates"][0]["target"] > 0.5
    row["ends"] = [b, a]
    path.write_text(json.dumps(row) + "\n")
    assert observations([path], "base", "native")[0]["candidates"][0]["target"] < 0.5
