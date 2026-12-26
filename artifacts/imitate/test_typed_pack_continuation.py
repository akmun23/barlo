"""Exact simulator-only regression tests for isolated typed-current targets."""

import json

import antezero_sim as sim
import numpy as np
import pytest
from antezero_agent.env import ACTIONS
from capacity_budget import step_public
from consumable_death import death_codes
from typed_pack_continuation import aggregate_current


def core_fixture(states):
    n = len(states)
    core, pool = sim.BalatroCoreVecEnv(n, 1, obs_hide_face_down=True), sim.StartPool()
    for i, g in enumerate(states):
        core.set_start(i, pool, pool.add_state(g.state_json()), False)
    live = np.ones(n, np.uint8)
    out = [
        np.zeros((n, 8282), np.float32),
        np.zeros((n, 44), np.float32),
        np.zeros((n, 152), np.uint8),
        np.zeros((n, 32, 3), np.int32),
        np.zeros((n, 32), np.int32),
    ]
    core.reset_active(np.arange(n, dtype=np.uint64), live, *out)
    return core, out


def test_aggregation_invalid_and_unavailable():
    a = np.array([[1, 3, 2, *([2] * 12)], [1, 4, 3, *([-1] * 12)], [0] * 15])
    x = aggregate_current(a)
    np.testing.assert_allclose(x[:3], [2 / 3, 3.5, 2.5])
    np.testing.assert_allclose(x[3:8], [0.5, 2, 1, 0, 0.5])
    assert np.array_equal(aggregate_current(np.zeros((2, 15))), np.zeros(63))
    with pytest.raises(ValueError):
        aggregate_current([[1, 3, 2, *([-2] * 12)]])


def test_seeded_direct_v13_parity():
    g = sim.Game("TYPED1", "b_black", 8)
    post = []
    for i in range(24):
        w = g.clone()
        w.resample_hidden(f"TYPED-WORLD-{i}")
        step_public(w, "select")
        post.append(w)
    core, _ = core_fixture([g, *post])
    old = np.array(core.typed_previews([0], [[["select"]]], 24)[0][0], np.float32)
    now = aggregate_current(core.typed_current(list(range(1, 25))))
    np.testing.assert_array_equal(
        now[[0, 1, 2, *range(3, 63, 5), *range(7, 63, 5)]], old[[0, 1, 2, *range(3, 63, 5), *range(7, 63, 5)]]
    )
    np.testing.assert_allclose(now, old, rtol=2e-6, atol=1e-7)


def test_death_direction_real_actor():
    states, actions = [], []
    for source, target in [(0, 3), (3, 0)]:
        g = sim.Game("ORDERED-DEATH", "b_red", 8)
        step_public(g, "select")
        g.inject("inject_cons 0 13 0")
        g.inject("inject_card 0 14 4 1 1")
        data = json.loads(g.state_json())  # synthetic fixture only
        data["hand"][source], data["deck"][0] = data["deck"][0], data["hand"][source]
        data["hand"][source]["facing"], data["deck"][0]["facing"] = "front", "back"
        g.load_state(json.dumps(data))
        h = g.clone()
        for code in death_codes(0, source, target):
            step_public(h, code)
        after = {c["sort_id"]: c for c in json.loads(h.state_json())["hand"]}
        cols = ("rank", "suit", "key", "edition", "seal", "perma_bonus")
        original = data["hand"][source]
        copied = after[data["hand"][target]["sort_id"]]
        assert all(copied[k] == original[k] for k in cols)
        assert original["key"] != "c_base" or original["edition"] is not None or original["seal"] is not None
        states.extend((g, h))
        actions.append((source, target))
    core, out = core_fixture(states)
    live = np.array([1, 0, 1, 0], np.uint8)
    a = np.full(4, ACTIONS.index("USE_CONS_0"), np.int32)
    p = np.full((4, 5), -1, np.int32)
    p[::2, :2] = actions
    info = core.step_active(a, p, live, *out)
    assert not info["illegal"][::2].any()
    np.testing.assert_array_equal(out[0][::2], out[0][1::2])
    np.testing.assert_array_equal(core.typed_current([0, 2]), core.typed_current([1, 3]))


@pytest.mark.parametrize("before_shop", [False, True])
def test_native_redeal_preserves_public_history(before_shop):
    pool = sim.StartPool()
    if before_shop:
        script, count = "seed TYPED1 deck b_black stake 8\nselect\nplay 0\n", 2
    else:
        script, count = "seed TYPED0 deck b_red stake 8\nselect\nplay 3 4\nplay 0 1 3 5 6\ncash_out\n", 4
    root = pool.add(script, [count])[0]
    alt = pool.with_hidden_redeal(root, "ALT-ROOT")
    core = sim.BalatroCoreVecEnv(2, 1, obs_hide_face_down=True)
    for i, p in enumerate((root, alt)):
        core.set_start(i, pool, p, True)
    out = [
        np.zeros((2, 8282), np.float32),
        np.zeros((2, 44), np.float32),
        np.zeros((2, 152), np.uint8),
        np.zeros((2, 32, 3), np.int32),
        np.zeros((2, 32), np.int32),
    ]
    core.reset_active(np.full(2, 7, np.uint64), np.ones(2, np.uint8), *out)
    assert np.any(out[0][0, 8203:8207] > 0)  # real post-play public history
    if before_shop:
        assert np.all(out[0][:, 43] == 0)  # unseen future voucher is not observed
    else:
        assert np.all(out[0][:, 43] > 0)
    for a in out:
        np.testing.assert_array_equal(a[0], a[1])
    np.testing.assert_array_equal(core.typed_current([0]), core.typed_current([1]))


def test_checkpoint_interrupt_resume_identity(tmp_path):
    from typed_pack_continuation import checkpoint

    path = tmp_path / "isolated.sqlite3"
    identity = {"plan_sha": "fixture", "target_native": "corrected", "worlds": 24}
    j = checkpoint(path, identity)
    j.write([7], {7: {"valid": 24}})
    j.close()  # interruption exactly after one durable root
    j = checkpoint(path, identity)
    try:
        assert j.load([7, 9]) == {7: {"valid": 24}}
        j.write([9], {9: {"valid": 24}})
        assert j.load([7, 9]) == {7: {"valid": 24}, 9: {"valid": 24}}
    finally:
        j.close()
    with pytest.raises(ValueError, match="manifest mismatch"):
        checkpoint(path, {**identity, "target_native": "different"})


def test_record_resume_binds_worlds_and_raw_evidence():
    from typed_pack_continuation import STAGE, WORLD_COUNT, validate_record, worlds

    root = {"deck": "b_red", "seed": 7, "fingerprint": [1, 2]}
    entry = dict(root=root, actions=[[0, [1]]], evidence=dict(source_group="G", split="test"))
    old = [{"values": [0]}]
    raw = [[1, 4, 3, *([2] * 12)]] * WORLD_COUNT
    row = dict(
        root_index=9,
        **root,
        action=[0, [1]],
        source_group="G",
        split="test",
        world_ids=worlds(9, STAGE, WORLD_COUNT),
        old_valid_fraction=0,
        source_hidden_parity=True,
        values=aggregate_current(raw).tolist(),
        status="valid",
        samples=raw,
        sample_status=["valid"] * WORLD_COUNT,
        public_trace=[[[[1, 2], 0, [1]]]] * WORLD_COUNT,
    )
    validate_record(9, [row], entry, old)
    with pytest.raises(ValueError, match="identity changed"):
        validate_record(9, [{**row, "split": "train"}], entry, old)
    with pytest.raises(ValueError, match="aggregate differs"):
        validate_record(9, [{**row, "values": [0] * 63}], entry, old)


def test_retired_source_rejected_before_historical_labels(tmp_path, monkeypatch):
    import typed_pack_continuation as typed

    plan = tmp_path / "retired.json"
    plan.write_text(json.dumps({"wheel_sha": "9f66efff043f38844f8f8c009b3bce8c9e888c8df2abdd65be89510eeaa3ebfe"}))
    monkeypatch.setattr(typed, "PLAN", plan)
    monkeypatch.setattr(typed.os, "sched_getaffinity", lambda _: {0})
    monkeypatch.setattr(typed, "original_tasks", lambda: pytest.fail("must not read retired labels"))
    with pytest.raises(RuntimeError, match="Historical typed source retired"):
        typed.run_targets("corrected-wheel")


def test_raw_common_world_covariance_and_partial_mask():
    from typed_pack_continuation import paired_effects

    ids = list(range(24))
    a = [[1, 4, 3, *([2] * 12)]] * 24
    b = [[1, 4, 3, *([2 + k] * 12)] for k in range(24)]
    base = dict(world_ids=ids, source_hidden_parity=True, samples=a)
    alternative = dict(world_ids=ids, source_hidden_parity=True, samples=b)
    out = paired_effects(base, alternative)
    assert out["complete"] and not out["exact_equal"] and out["common_valid"] == 24
    np.testing.assert_allclose(out["mean_delta"][12:24], 11.5)
    cov = np.zeros((36, 36))
    cov[np.triu_indices(36)] = out["covariance_upper"]
    assert cov[12, 12] == pytest.approx(np.var(np.arange(24), ddof=1))
    assert out["conditional_counts"] == [24] * 12
    assert paired_effects(base, base)["exact_equal"]
    partial = dict(alternative, samples=[[0] * 15, *b[1:]])
    assert paired_effects(base, partial) == {"complete": False, "common_valid": 23}
    with pytest.raises(ValueError, match="world IDs"):
        paired_effects(base, dict(alternative, world_ids=ids[::-1]))


def synthetic_pack(seed, slot):
    g = sim.Game(f"PACK-CURR{seed}", "b_red", 8)
    g.inject("inject_dollars 100")
    g.inject("inject_joker 0 3 0")
    step_public(g, "select")
    while g.phase == "round" and not g.is_terminal():
        masks = [int(c.split()[1]) for c in g.legal_codes() if c.startswith("play ")]
        scores = g.exact_ordered_play_outcomes([[]], [([], m) for m in masks], False)
        step_public(g, f"play {masks[int(scores[0, :, 0].argmax())]}")
    assert g.phase == "round_eval"
    step_public(g, "cash_out")
    step_public(g, f"open {slot}")
    return g


def test_build_catalog_targets_and_actual_pack_legal_macros():
    """Five synthetic seed packs, no development/held rollout or model fitting."""
    from antezero_agent.env import SEL_VERBS
    from mechanic_coverage_audit import group
    from nebula_loss_shop_teacher import broad_candidates, build_coverage, build_selections

    vmap = np.array([SEL_VERBS.index(a) if a in SEL_VERBS else -1 for a in ACTIONS])
    families = [
        (0, 0, "buffoon_pack"),
        (0, 1, "tarot_pack"),
        (1, 1, "planet_pack"),
        (3, 1, "standard_pack"),
        (66, 1, "spectral_pack"),
        (14, 1, "tarot_pack"),
        (6, 1, "tarot_pack"),
    ]
    for seed, slot, family in families:
        g = synthetic_pack(seed, slot)
        # Visible held Death creates both directed actor actions in Arcana (no
        # hand outside Tarot/Spectral). Actual pick contents are naturally drawn.
        if family in ("tarot_pack", "spectral_pack"):
            g.inject("inject_cons 0 13 0")
        core, out = core_fixture([g])
        obs, _, mask, spec, _ = [a[0].copy() for a in out]
        root = dict(ante=1, family=family, action=ACTIONS.index("SKIP_PACK"), picks=[])
        base, candidates, facts = broad_candidates(root, obs, mask, spec, vmap)
        assert facts["pack_picks"] > 0 and base in candidates
        native_verbs = set(ACTIONS[a] for a, _ in candidates)
        for a in np.flatnonzero(mask):
            if ACTIONS[a].startswith(("PICK_", "USE_CONS_", "SELL_")) or ACTIONS[a] == "SKIP_PACK":
                assert ACTIONS[a] in native_verbs
        assert sum(r["available"] for r in build_coverage(candidates)) == len(candidates)
        assert all(r["labeled"] == 0 for r in build_coverage(candidates))
        # Every catalogued macro is accepted by the exact actor, including
        # forced target count, Aura eligibility and directed Death.
        pool = sim.StartPool()
        sid = pool.add_state(g.state_json())
        live = np.ones(1, np.uint8)
        for a, picks in candidates:
            core.set_start(0, pool, sid, False)
            core.reset_active(np.zeros(1, np.uint64), live, *out)
            selected = np.full((1, 5), -1, np.int32)
            selected[0, : len(picks)] = picks
            info = core.step_active(np.array([a], np.int32), selected, live, *out)
            assert not info["illegal"][0], (family, ACTIONS[a], picks)
            if seed == 6 and ACTIONS[a] == "PICK_0" and picks in ((0, 3), (3, 0)):
                # Independent exact native macro: source survives, target copies
                # its public card properties; verify actor output byte-for-byte.
                expected = g.clone()
                for code in death_codes(0, *picks):
                    step_public(expected, code.replace("use ", "pick "))
                _, expected_out = core_fixture([expected])
                # Stage auto-advance can differ for no more pack choices; hand
                # and deck-visible card identities must still match exactly.
                np.testing.assert_array_equal(group(out[0][0], "deck"), group(expected_out[0][0], "deck"))
        if family in ("tarot_pack", "spectral_pack") and "USE_CONS_0" in native_verbs:
            a = ACTIONS.index("USE_CONS_0")
            picks = [p for act, p in candidates if act == a]
            assert picks and all(p[::-1] in picks for p in picks)
            assert len(picks) == len(build_selections(a, "c_death", mask, spec, vmap))
        if family == "standard_pack":
            assert all(
                (d["details"]["rank"] or d["item"] == "m_stone") for d in candidates.values() if d["verb"] == "PICK"
            )
        if seed == 14:
            # Mega pack continuation: first pick leaves the second real choice,
            # whose updated legal offers are re-enumerated, not auto-skipped.
            assert facts["pack_picks"] == 2
            step_public(g, "pick 1 0")  # visible Temperance, no targets
            _, after = core_fixture([g])
            ob, _, ma, sp, _ = [a[0] for a in after]
            _, later, facts2 = broad_candidates(root, ob, ma, sp, vmap)
            assert facts2["pack_picks"] == 1 and any(ACTIONS[a].startswith("PICK_") for a, _ in later)
        assert group(obs, "pack") is not None


def test_build_catalog_every_consumable_native_spec():
    from antezero_agent.env import SEL_VERBS
    from nebula_loss_shop_teacher import broad_candidates

    vmap = np.array([SEL_VERBS.index(a) if a in SEL_VERBS else -1 for a in ACTIONS])
    use, sell = ACTIONS.index("USE_CONS_0"), ACTIONS.index("SELL_CONS_0")
    parent = synthetic_pack(0, 1)
    parent.inject("inject_joker 1 0 0")  # eligible uneditioned Joker for Wheel/Hex/Ectoplasm
    # Create a publicly observed previous Planet use so Fool is legal.
    parent.inject("inject_cons 1 0 0")
    step_public(parent, "use 0 0")
    roots = []
    for kind, count in ((0, 22), (1, 12), (2, 18)):
        for card in range(count):
            g = parent.clone()
            g.inject(f"inject_cons {kind} {card} 0")
            roots.append(g)
    core, out = core_fixture(roots)
    pool = sim.StartPool()
    ids = [pool.add_state(g.state_json()) for g in roots]
    live = np.ones(1, np.uint8)
    actual_uses = 0
    for k, g in enumerate(roots):
        obs, _, mask, spec, _ = [a[k].copy() for a in out]
        root = dict(ante=1, family="tarot_pack", action=ACTIONS.index("SKIP_PACK"), picks=[])
        _, catalog, _ = broad_candidates(root, obs, mask, spec, vmap)
        assert (sell, ()) in catalog
        uses = [arm for arm in catalog if arm[0] == use]
        assert bool(uses) == bool(mask[use])
        if not uses:
            continue  # native public prerequisite not met, never fabricate use
        actual_uses += 1
        core1, b = core_fixture([g])
        for arm in dict.fromkeys((uses[0], uses[-1], (sell, ()))):
            core1.set_start(0, pool, ids[k], False)
            core1.reset_active(np.zeros(1, np.uint64), live, *b)
            picks = np.full((1, 5), -1, np.int32)
            picks[0, : len(arm[1])] = arm[1]
            info = core1.step_active(np.array([arm[0]], np.int32), picks, live, *b)
            assert not info["illegal"][0], catalog[arm]
    assert actual_uses == 52  # every consumable both sellable and legally usable here


def test_v19_order_contract_reachability_and_scoring_gaps():
    import itertools
    import math

    from antezero_agent.env import SEL_VERBS
    from puzzle_order_compute import atomic_reorder_plan, successor_selection_limits

    # Every old prefix maps uniquely to an order with an increasing suffix.
    # Full-row selection maps bijectively to all permutations, not a beam.
    for n in (6, 7, 8, 20):
        g = sim.Game("ORDER-LONG", "b_red", 8)
        step_public(g, "select")
        g.inject("inject_joker 60 0 0")  # Cavendish x3
        g.inject("inject_joker 0 0 0")  # +4 mult
        for _ in range(n - 2):
            g.inject("inject_joker 0 4 0")  # Negative permits a long actual row
        core, out = core_fixture([g])
        a, v = ACTIONS.index("REORDER_JOKERS"), SEL_VERBS.index("REORDER_JOKERS")
        assert out[2][0, a] and tuple(out[3][0, v]) == (5, 5, (1 << n) - 1)
        assert not any(
            out[2][0, a]
            for a, name in enumerate(ACTIONS)
            if name.startswith(("JOKER_FRONT", "JOKER_BACK", "JOKER_RIGHT"))
        )
        if n <= 8:
            got = {atomic_reorder_plan(n, p, 5)[1] for p in itertools.permutations(range(n), 5)}
            assert len(got) == math.perm(n, 5)
            assert all(tuple(sorted(p[5:])) == p[5:] for p in got)
            full = {atomic_reorder_plan(n, p, 20)[1] for p in itertools.permutations(range(n))}
            assert len(full) == math.factorial(n)
        else:
            assert math.perm(n, 5) == 1_860_480 and math.factorial(n) == 2_432_902_008_176_640_000
        desired = (*range(1, n), 0)
        moves, final = atomic_reorder_plan(n, desired, 20)
        assert final == desired
        assert (atomic_reorder_plan(n, desired[:5], 5)[1] == final) == (n == 6)
        scores = g.exact_ordered_play_outcomes([[], moves], [([], 1)], False)[:, 0]
        assert scores[1, 0] > scores[0, 0]
        for bad in ((0,) * n, tuple(range(n - 1)), (*range(n - 1), n)):
            with pytest.raises(ValueError):
                atomic_reorder_plan(n, bad, 20)
        # Actor V19 does reject a malformed duplicate or wrong pick length.
        for bad in ((0, 0, 1, 2, 3), (0, 1, 2, 3)):
            c, b = core_fixture([g])
            p = np.full((1, 5), -1, np.int32)
            p[0, : len(bad)] = bad
            info = c.step_active(np.array([a], np.int32), p, np.ones(1, np.uint8), *b)
            assert info["illegal"][0]
        # V19's legal five-pick gate closes until another decision.
        p = np.array([desired[:5]], np.int32)
        assert not core.step_active(np.array([a], np.int32), p, np.ones(1, np.uint8), *out)["illegal"][0]
        assert not out[2][0, a]
    with pytest.raises(ValueError, match="contract missing"):
        successor_selection_limits(sim)


def test_v19_bell_order_and_held_order_are_distinct_missing_mechanics():
    from antezero_agent.env import SEL_VERBS
    from order_clean_plan import target_arms
    from puzzle_order_compute import actor_hand_plan, required_pick_rule

    # Both ordered directions for a locked target; cannot spend the last
    # remaining selection on a different card or stop before the lock.
    lock, eligible = 1 << 3, 0b11111111
    for first in (0, 3):
        ok, stop = required_pick_rule(eligible, lock, 1 << first, 2, 2)
        assert not stop and (ok & (1 << (3 if first == 0 else 0)))
        if first == 0:
            assert ok == lock
    assert required_pick_rule(eligible, lock, 1 | lock, 2, 2) == (0, True)
    assert required_pick_rule(eligible, lock, 1 | 2, 2, 2) == (0, False)

    def change(card, rank, key="c_base"):
        card.update(rank=rank, card="S_" + {2: "2", 9: "9", 12: "Q", 14: "A"}[rank], suit="Spades", key=key)
        card["ability"]["set"] = "Default" if key == "c_base" else "Enhanced"

    g = sim.Game("BELL-ORDER", "b_red", 8)
    step_public(g, "select")
    g.inject("inject_joker 77 0 0")  # Photograph
    g.inject("inject_joker 114 0 0")  # Hanging Chad
    raw = json.loads(g.state_json())  # intentionally synthetic, never model data
    raw["blind"]["name"] = raw["blind_selected"] = "Cerulean Bell"
    raw["blind_choices"]["Boss"], raw["blind_on_deck"], raw["ante"] = "bl_final_bell", "Boss", 8
    for slot, key in ((0, "m_mult"), (2, "m_glass"), (3, "c_base")):
        change(raw["hand"][slot], 12, key)
    raw["hand"][3]["ability"]["forced_selection"] = True
    raw["hand"][3]["highlighted"] = 1
    g.load_state(json.dumps(raw))
    assert "play 13" in g.legal_codes()
    plans = [actor_hand_plan((0, 2), (3,)), actor_hand_plan((0, 3, 2)), actor_hand_plan((2, 0, 3))]
    scores = g.exact_ordered_play_outcomes([[]], plans, False)[0]
    assert scores[:, 0].tolist() == [4480, 12800, 15680]
    core, out = core_fixture([g])
    aid = ACTIONS.index("PLAY")
    vmap = np.array([SEL_VERBS.index(a) if a in SEL_VERBS else -1 for a in ACTIONS])
    _, _, cards, _, _ = target_arms(g, dict(action=aid, picks=(0, 2)), out[0][0], out[2][0], out[3][0], vmap)
    assert cards[(aid, (0, 2))] == plans[0]  # corrected dormant V19 scorer includes lock
    p = np.array([[0, 2, -1, -1, -1]], np.int32)
    info = core.step_active(np.array([aid], np.int32), p, np.ones(1, np.uint8), *out)
    assert not info["illegal"][0] and info["hand_score"][0] == scores[0, 0]
    # V19 cannot express legal game order with forced card in the middle.
    core, out = core_fixture([g])
    p = np.array([[0, 3, 2, -1, -1]], np.int32)
    assert core.step_active(np.array([aid], np.int32), p, np.ones(1, np.uint8), *out)["illegal"][0]

    # The locked card may legally be the copied target *or* preserved source.
    g.inject("inject_cons 0 13 0")
    cols = ("rank", "suit", "key", "edition", "seal", "perma_bonus")
    src = json.loads(g.state_json())["hand"]
    for source, target in ((3, 0), (0, 3)):
        clone = g.clone()
        for code in death_codes(0, source, target):
            step_public(clone, code)
        after = {c["sort_id"]: c for c in json.loads(clone.state_json())["hand"]}
        assert all(after[src[target]["sort_id"]][k] == src[source][k] for k in cols)
    c, b = core_fixture([g])
    a = ACTIONS.index("USE_CONS_0")
    assert tuple(b[3][0, SEL_VERBS.index("USE_CONS_0")])[:2] == (1, 1)
    assert not c.step_active(
        np.array([a], np.int32), np.array([[0, -1, -1, -1, -1]], np.int32), np.ones(1, np.uint8), *b
    )["illegal"][0]
    c, b = core_fixture([g])
    assert c.step_active(np.array([a], np.int32), np.array([[0, 3, -1, -1, -1]], np.int32), np.ones(1, np.uint8), *b)[
        "illegal"
    ][0]

    # Held order independently matters even when the exact played card is fixed.
    h = sim.Game("HELD-ORDER", "b_red", 8)
    step_public(h, "select")
    h.inject("inject_joker 28 0 0")  # Raised Fist
    raw = json.loads(h.state_json())
    raw["deck"].extend(raw["hand"][3:])
    raw["hand"] = raw["hand"][:3]
    for card in raw["deck"]:
        card["facing"] = "back"
    for card, rank, key in zip(raw["hand"], (14, 9, 2), ("m_steel", "c_base", "c_base"), strict=True):
        change(card, rank, key)
    h.load_state(json.dumps(raw))
    outcomes = h.exact_ordered_play_outcomes([[]], [([], 4), ([(1, 0)], 4)], False)[0]
    assert outcomes[:, 0].tolist() == [136, 199]
    assert "REORDER_HAND" not in ACTIONS
