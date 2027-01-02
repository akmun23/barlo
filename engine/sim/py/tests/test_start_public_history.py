"""Recorded native starts preserve history; dumps cannot certify it."""
import json

import antezero_sim as sim
import numpy as np
import pytest


def assert_public(a, b):
    a_obs = a.encode(8, True, True, True, True)
    b_obs = b.encode(8, True, True, True, True)
    for k in a_obs:
        np.testing.assert_array_equal(a_obs[k], b_obs[k], err_msg=k)
    assert a.legal_codes() == b.legal_codes()
    assert a.joker_posterior() == b.joker_posterior()


def test_recorded_clone_exact_public_and_common_world():
    live = sim.Game("H28D9", "b_red", 8)
    live.step_observed("select")
    live.step_observed("play 1")
    pool = sim.StartPool()
    sid = pool.add("seed H28D9 deck b_red stake 8\nselect\nplay 0\n", [2])[0]
    assert live.state_json() == pool.state_json(sid)
    clone = pool.clone_game(sid)
    assert live.history_complete and clone.history_complete
    assert_public(live, clone)
    assert np.count_nonzero(clone.encode(obs_v2=True)["glob_f"][-4:]) == 4
    for seed in ("CLEAN1", "CLEAN2"):
        a, b = live.clone(), clone.clone()
        a.resample_hidden(seed)
        b.resample_hidden(seed)
        assert_public(a, b)
        assert a.state_json() == b.state_json()
        cmd = next(c for c in a.legal_codes() if c.startswith("play "))
        a.step_observed(cmd)
        b.step_observed(cmd)
        assert a.state_json() == b.state_json()


@pytest.mark.parametrize("deck", ["b_red", "b_black", "b_checkered", "b_zodiac"])
def test_recorded_redraw_matches_independent_full_replay(deck):
    script = (f"seed H28D9 deck {deck} stake 8\nselect\ndiscard 0 1\n"
              "dbg_reorder_hand\nmove_hand 0 1\n")
    pool = sim.StartPool()
    root = pool.add(script, [4])[0]
    before = pool.state_json(root)
    expected_states = {}
    for seed in ("DRAW1", "DRAW2", "DRAW3"):
        sid = pool.redraw(root, seed)
        expected = pool.add(script + f"dbg_redeal {seed}\n", [5])[0]
        a, b = pool.clone_game(sid), pool.clone_game(expected)
        assert pool.script(sid) == pool.script(expected)
        assert a.state_json() == b.state_json()
        assert a.hypothetical_rng_order_reasons() == b.hypothetical_rng_order_reasons()
        assert_public(a, b)
        expected_states[seed] = a.state_json()
    for seed in reversed(tuple(expected_states)):
        assert pool.state_json(pool.redraw(root, seed)) == expected_states[seed]
    assert pool.state_json(root) == before
    raw = pool.add_state(before, allow_history_loss=True)
    count = len(pool)
    for bad_id, bad_seed in ((root, ""), (root, "A B"), (root, "A#B"), (raw, "DRAW1"), (-1, "DRAW1")):
        with pytest.raises(ValueError):
            pool.redraw(bad_id, bad_seed)
        assert len(pool) == count


@pytest.mark.parametrize("deck", ["b_red", "b_black", "b_checkered", "b_zodiac"])
def test_recorded_suffix_matches_full_replay_in_any_request_order(deck):
    prefix = f"seed H28D9 deck {deck} stake 8\nselect\ndiscard 0 1\n"
    suffix = "# comment\ndbg_reorder_hand\nmove_hand 0 1\n\nsort_suit\nplay 0\n"
    pool = sim.StartPool()
    root = pool.add(prefix, [2])[0]
    before = pool.state_json(root)
    for token in ("A", "B"):
        start = pool.redraw(root, token)
        world = prefix + f"dbg_redeal {token}\n"
        counts = [4, 0, 1, 2, 4]
        got = pool.extend_script(start, suffix, counts)
        want = pool.add(world + suffix, [3 + k for k in counts])
        for a, b in zip(got, want, strict=True):
            assert pool.script(a) == pool.script(b)
            assert pool.state_json(a) == pool.state_json(b)
            assert_public(pool.clone_game(a), pool.clone_game(b))
    assert pool.state_json(root) == before
    raw = pool.add_state(before, allow_history_loss=True)
    count = len(pool)
    for sid, invalid, ks in ((root, "bad action\n", [1]), (root, "", [1]), (root, suffix, [-1]), (raw, suffix, [1])):
        with pytest.raises(ValueError):
            pool.extend_script(sid, invalid, ks)
        assert len(pool) == count
    assert pool.extend_script(root, suffix, []) == []


@pytest.mark.parametrize("deck", ["b_red", "b_black", "b_checkered", "b_zodiac"])
@pytest.mark.parametrize("noisy", [False, True])
def test_isolated_recorded_point_retains_history_and_independent_ids(deck, noisy):
    script = f"seed H28D9 deck {deck} stake 8\nselect\ndiscard 0 1\n"
    pool = sim.StartPool()
    if noisy:
        pool.add("seed OTHER deck b_blue stake 1\nselect\n", [0, 1])
    root = pool.add(script, [2])[0]
    before = pool.state_json(root)
    count = len(pool)
    for token in ("DRAW1", "DRAW2"):
        scoped = pool.isolated(root)
        assert len(scoped) == 1 and scoped.script(0) == script
        assert scoped.state_json(0) == before
        world = scoped.redraw(0, token)
        assert len(scoped) == 2 and world == 1
        expected = pool.add(script + f"dbg_redeal {token}\n", [3])[0]
        assert scoped.script(world) == pool.script(expected)
        a, b = scoped.clone_game(world), pool.clone_game(expected)
        assert a.state_json() == b.state_json()
        assert a.hypothetical_rng_order_reasons() == b.hypothetical_rng_order_reasons()
        assert_public(a, b)
        suffix = "play 0\n"
        short = scoped.extend_script(world, suffix, [1])[0]
        replayed = pool.add(pool.script(expected) + suffix, [4])[0]
        assert scoped.state_json(short) == pool.state_json(replayed)
        assert scoped.script(short) == pool.script(replayed)
        assert_public(scoped.clone_game(short), pool.clone_game(replayed))
        assert pool.state_json(root) == before and scoped.state_json(0) == before
    assert len(pool) == count + 4
    raw = pool.add_state(before, allow_history_loss=True)
    for sid in (raw, -1, len(pool)):
        with pytest.raises(ValueError):
            pool.isolated(sid)


def test_raw_dump_and_corrupted_history_not_clean():
    live = sim.Game("H28D9", "b_red", 8)
    live.step_observed("select")
    live.step_observed("play 1")
    raw = json.loads(live.state_json())
    pool = sim.StartPool()
    for changed in (raw, {**raw, "last_hand_score": 987}):
        dump = json.dumps(changed)
        with pytest.raises(ValueError, match="omit public history"):
            pool.add_state(dump)
        sid = pool.add_state(dump, allow_history_loss=True)
        with pytest.raises(ValueError, match="no recorded public history"):
            pool.clone_game(sid)
        imported = sim.Game("LAB")
        imported.load_state(dump)
        assert not imported.history_complete
        assert not imported.clone().history_complete



def test_actor_history_provenance_and_context_schema():
    assert tuple(sim.balatro_selection_limits()) == (5, 20, 24)
    assert sim.balatro_actor_zone_limits() == [
        ("hand", 24), ("joker", 20), ("consumable", 10), ("shop", 8), ("voucher", 4),
        ("booster", 4), ("pack", 8), ("unseen_pool", 120), ("held_tag", 12),
    ]
    assert sim.balatro_public_context_schema() == [
        ("tags", "tag-context-v1", 96),
        ("run_history", "public-history-v1", 48),
        ("seen_discard", "public-discard-v1", 53),
        ("copy_history", "public-copy-v1", 50),
        ("joker_memory", "public-acorn-memory-v1", 151),
        ("hidden_slot_marks", "public-hidden-slot-marks-v1", 257),
        ("resource_context", "public-resource-v1", 15),
    ]
    pool = sim.StartPool()
    known = pool.add("seed HISTORY deck b_red stake 8\nselect\n", [1])[0]
    raw = pool.add_state(pool.state_json(known), allow_history_loss=True)
    core = sim.BalatroCoreVecEnv(2, 1, obs_hide_face_down=True)
    assert tuple(core.actor_public_config()) == (True, False)
    oracle = sim.BalatroCoreVecEnv(1, 1, obs_hide_face_down=False)
    assert tuple(oracle.actor_public_config()) == (False, False)
    for i, sid in enumerate((known, raw)):
        core.set_start(i, pool, sid, False)
    out = [np.zeros((2, sim.balatro_obs_layout()[1]), np.float32), np.zeros((2, 44), np.float32),
           np.zeros((2, 153), np.uint8), np.zeros((2, 33, 3), np.int32), np.zeros((2, 32), np.int32)]
    core.reset_active(np.arange(2, dtype=np.uint64), np.ones(2, np.uint8), *out)
    counts = core.actor_zone_counts([0, 1])
    assert len(counts[0]) == 9 and counts[0] == counts[1]
    assert core.public_history_complete([0, 1]) == [True, False]
    marks = np.asarray(core.public_hidden_slot_contexts_v1([0, 1]))
    assert marks.shape == (2, 257) and np.isfinite(marks).all()
    assert np.isin(marks[:, 0], [0, 1]).all() and not marks[:, 1:].any()
    assert core.public_history_complete([1, 0]) == [False, True]
    with pytest.raises(ValueError, match="invalid public history lane"):
        core.public_history_complete([2])


def test_obs_v2_appends_the_last_hand_globals():
    g = sim.Game("OBSV2PY")
    g.step("select")
    g.step("play 1")
    o1 = g.encode(obs_v2=False)
    o2 = g.encode(obs_v2=True)
    assert o1["glob_f"].shape == (sim.GLOB_FLOAT,)
    assert o2["glob_f"].shape == (sim.GLOB_FLOAT_V2,)
    assert np.array_equal(o2["glob_f"][: sim.GLOB_FLOAT], o1["glob_f"])
    assert np.all(o2["glob_f"][sim.GLOB_FLOAT :] > 0)



@pytest.mark.parametrize(
    ("recording", "steps", "error"),
    [
        ("seed TEST deck b_red stake 1\nselect\nnot_an_action 9\n", [1, 2], "line 2 'not_an_action 9' unparseable"),
        ("seed TEST deck b_red stake 1\nselect\n? select\n", [2], "line 2 '\\? select' unparseable"),
        ("seed TEST deck b_red stake 1\nselect\ncash_out\n", [1, 2], "line 2 'cash_out' failed"),
        ("seed TEST deck b_red stake 1\nselect\n", [1, 3], "script has only 1 action lines"),
        ("seed TEST deck b_red stake garbage\nselect\n", [1], "invalid stake garbage"),
        ("seed TEST deck b_nope stake 1\nselect\n", [1], "unsupported deck b_nope"),
        ("seed TEST\nselect\n", [1], "header 'seed TEST' is not 'seed S deck D stake N'"),
    ],
)
def test_invalid_recorded_starts_are_refused( recording, steps, error):
    pool = sim.StartPool()
    with pytest.raises(ValueError, match=error):
        pool.add(recording, steps)
    assert len(pool) == 0


@pytest.mark.parametrize("deck", ["b_red", "b_black", "b_checkered", "b_ghost"])
def test_outcome_tables_refuse_uncertified_pillar_worlds(deck):
    game = sim.Game("ORDERPILLAR", deck, 8)
    state = json.loads(game.state_json())
    state["blind_choices"]["Boss"] = "bl_pillar"
    state["blind_tags"] = {"Small": "tag_investment", "Big": "tag_handy"}
    game.load_state(json.dumps(state))
    for action in ("skip", "skip", "select"):
        game.step(action)
    # Imported raw states do not certify prior played marks; preserve legal play.
    raw = sim.Game("ORDERPILLAR", deck, 8)
    raw.load_state(game.state_json())
    assert any(c.startswith("play ") for c in raw.legal_codes())
    with pytest.raises(ValueError, match="hidden sort order"):
        raw.hidden_play_outcomes("PILLAR", 3)
    world = raw.clone()
    world.resample_hidden("PILLAR")
    assert world.hypothetical_sort_error()
    with pytest.raises(ValueError, match="hidden sort order"):
        world.exact_play_outcomes()
    with pytest.raises(ValueError, match="hidden sort order"):
        world.exact_ordered_play_outcomes([[]], [([], 1)], False)
    # The same public-state import during a normal round has no Pillar dependency.
    normal = sim.Game("ORDERPILLAR", deck, 8)
    normal.step("select")
    copy = sim.Game("ORDERPILLAR", deck, 8)
    copy.load_state(normal.state_json())
    masks, gains, clears = copy.hidden_play_outcomes("ORDINARY", 2)
    assert masks.size and gains.shape == clears.shape == (2, masks.size)



def test_hidden_outcomes_match_each_independent_world():
    g = sim.Game("PREVIEW", "b_red", 8, True)
    d = json.loads(g.state_json())
    d["blind_choices"]["Boss"] = "bl_wheel"
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(d))
    g.step_observed("select")
    assert any(c["facing"] == "back" for c in json.loads(g.state_json())["hand"])
    before = g.state_json()
    masks, gains, clears = g.hidden_play_outcomes("Q", 5)
    assert masks.size and gains.shape == clears.shape == (5, masks.size)
    for i in range(5):
        world = g.clone()
        world.resample_hidden(f"Q~{i}")
        one = world.exact_play_outcomes()
        assert [m for m, _, _ in one] == masks.tolist()
        assert [x for _, x, _ in one] == gains[i].tolist()
        assert [x for _, _, x in one] == clears[i].tolist()
    empty = g.hidden_play_outcomes("Q", 0)
    assert tuple(x.shape for x in empty) == ((0,), (0, 0), (0, 0))
    assert g.state_json() == before


def actor_buffers(n):
    return [np.zeros((n, sim.balatro_obs_layout()[1]), np.float32),
            np.zeros((n, 44), np.float32),
            np.zeros((n, len(sim.balatro_action_names())), np.uint8),
            np.zeros((n, 33, 3), np.int32), np.zeros((n, 32), np.int32)]


def test_seen_discard_histogram_excludes_concealed_cards():
    first = sim.Game("MOREALIASES", "b_red", 8, True)
    first.step_observed("select")
    hand = json.loads(first.state_json())["hand"]
    i = next(i for i, card in enumerate(hand) if card["card"] != hand[0]["card"])
    states = []
    for slot in (0, i):
        g = first.clone()
        move = f"discard {1 << slot}"
        assert move in g.legal_codes()
        g.step_observed(move)
        state = json.loads(g.state_json())
        assert len(state["discard"]) == 1
        states.append(state)
    hidden = sim.Game("MOREALIASES", "b_red", 8, True)
    d = json.loads(hidden.state_json())
    d["blind_choices"]["Boss"] = "bl_house"
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    hidden.load_state(json.dumps(d))
    hidden.step_observed("select")
    assert all(c["facing"] == "back" for c in json.loads(hidden.state_json())["hand"])
    hidden.step_observed("discard 1")
    states.append(json.loads(hidden.state_json()))
    pool = sim.StartPool()
    core = sim.BalatroCoreVecEnv(3, 1, obs_hide_face_down=True)
    for lane, state in enumerate(states):
        sid = pool.add_state(json.dumps(state), allow_history_loss=True)
        core.set_start(lane, pool, sid, False)
    core.reset_all(np.ones(3, np.uint64), *actor_buffers(3))
    counts = np.asarray(core.public_discard_contexts_v1([0, 1, 2]))
    assert counts.shape == (3, 53)
    assert counts[:2].sum(axis=1).tolist() == [1, 1]
    assert np.count_nonzero(counts[0] != counts[1]) == 2
    assert not counts[2].any(), "concealed discard identity leaked"


@pytest.mark.parametrize("mode", ["active", "all", "automatic"])
def test_preview_cache_reset_isolation(mode):
    width = max(sim.balatro_selection_limits())
    active = np.ones(1, np.uint8)
    seed = np.array([85550114], np.uint64)

    def core():
        env = sim.BalatroCoreVecEnv(1, 1, max_steps=1, obs_hide_face_down=True)
        return env, actor_buffers(1)

    def observe(env, out):
        computed = [np.zeros((1, 34), np.float32), np.zeros((1, 78, 4), np.float32),
                    np.zeros((1, 64), np.int32), np.zeros((1, 64, 2), np.float32)]
        env.computed(active, *computed)
        return [v.copy() for v in out] + computed

    fresh, fo = core()
    fresh.set_deck(0, "b_plasma", 8)
    fresh.reset_active(seed, active, *fo)
    expected = observe(fresh, fo)
    warm, wo = core()
    warm.set_deck(0, "b_yellow", 8)
    warm.reset_active(seed, active, *wo)
    prior = observe(warm, wo)
    assert not np.array_equal(prior[5], expected[5]), "fixture has no meaningful capacity difference"
    if mode == "automatic":
        # The explicit deck change affects the next reset, not the current action.
        action = int(np.flatnonzero(wo[2][0])[0])
    warm.set_deck(0, "b_plasma", 8)
    if mode == "active":
        warm.reset_active(seed, active, *wo)
    elif mode == "all":
        warm.reset_all(seed, *wo)
    else:
        info = warm.step_all(np.array([action], np.int32),
                             np.full((1, width), -1, np.int32), seed, *wo)
        assert info["truncated"][0] and not info["illegal"][0]
    for a, b in zip(observe(warm, wo), expected, strict=True):
        np.testing.assert_array_equal(a, b, err_msg=mode)


def test_preview_cache_load_state_isolation():
    for raw in ("CACHE0", "CACHE1", "CACHE2"):
        yellow, plasma = sim.Game(raw, "b_yellow", 8), sim.Game(raw, "b_plasma", 8)
        yellow.encode()
        yellow.load_state(plasma.state_json())
        a, b = yellow.encode(), plasma.encode()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)



def test_extra_public_history_fields_are_not_lost():
    g = sim.Game("HISTORYPY", "b_red", 8, True)
    base = json.loads(g.state_json())
    altered = json.loads(g.state_json())
    altered.update(temp_handsize=3, boss_rerolled=True, gros_michel_extinct=True)
    altered["consumeable_usage_total"]["tarot"] = 5
    pool = sim.StartPool()
    core = sim.BalatroCoreVecEnv(2, 1, obs_hide_face_down=True)
    for lane, d in enumerate((base, altered)):
        core.set_start(lane, pool, pool.add_state(json.dumps(d), allow_history_loss=True), False)
    core.reset_all(np.ones(2, np.uint64), *actor_buffers(2))
    history = np.asarray(core.public_history_contexts_v1([0, 1]))
    np.testing.assert_array_equal(history[0, :-4], history[1, :-4])
    np.testing.assert_array_equal(history[1, -4:], [3, 1, 1, 5])


def test_concealed_discard_worlds_have_identical_actor_previews():
    g = sim.Game("HOUSE", "b_red", 8, True)
    d = json.loads(g.state_json())
    d["blind_choices"]["Boss"] = "bl_house"
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(d))
    g.step_observed("select")
    g.step_observed("discard 31")
    assert len(json.loads(g.state_json())["discard"]) == 5
    n = 8
    pool = sim.StartPool()
    core = sim.BalatroCoreVecEnv(n, 1, obs_hide_face_down=True)
    hidden_faces = set()
    for i in range(n):
        world = g.clone()
        world.resample_hidden(f"UNSEEN{i}")
        d = json.loads(world.state_json())
        hidden_faces.add(tuple(c["card"] for c in d["discard"]))
        sid = pool.add_state(world.state_json(), allow_history_loss=True)
        core.set_start(i, pool, sid, False)
    assert len(hidden_faces) > 1, "fixture did not vary concealed discard identities"
    out = actor_buffers(n)
    core.reset_all(np.ones(n, np.uint64), *out)
    assert len(set(core.policy_fingerprints(np.arange(n, dtype=np.int64), *out))) == 1
    computed = [np.zeros((n, 34), np.float32), np.zeros((n, 78, 4), np.float32),
                np.zeros((n, 64), np.int32), np.zeros((n, 64, 2), np.float32)]
    core.computed(np.ones(n, np.uint8), *computed)
    assert (computed[0][:, 0] == 1).all(), "fixture has no play previews"
    assert all((arr == arr[:1]).all() for arr in computed), "concealed discards changed public previews"


def test_literal_capacity_views_match_cold_actor_and_reject_mixed_prefixes():
    tape = (
        "seed MBNTX4SD deck b_checkered stake 8\n"
        "skip\nselect\ndiscard 2 4 5 6 7\nmove_hand 1 2\nmove_hand 4 5\n"
        "play 0 1 2 4 5\nmove_hand 1 2\nmove_hand 4 7\nplay 1 2 5 6 7\n"
        "cash_out\nbuy 0\nbuy 0\nopen 0\nskip_pack\nopen 0\npick 4\nredeem 0\nend_shop\n"
    )
    pool = sim.StartPool()
    ids = pool.add(tape, [0, *range(10,19)])
    n = len(ids)
    before = [pool.state_json(i) for i in ids]
    warm = pool.public_capacity_views(ids)
    cold = pool.public_capacity_views(ids, cached=False)
    for a,b in zip(warm,cold,strict=True):
        np.testing.assert_array_equal(a,b)
    core = sim.BalatroCoreVecEnv(n,1,obs_hide_face_down=True)
    for i,sid in enumerate(ids):
        core.set_start(i,pool,sid,False)
    active = np.ones(n,np.uint8)
    buffers = [np.zeros((n,8282),np.float32),np.zeros((n,44),np.float32),
               np.zeros((n,153),np.uint8),np.zeros((n,33,3),np.int32),np.zeros((n,32),np.int32)]
    core.reset_active(np.ones(n,np.uint64),active,*buffers)
    comp = [np.zeros((n,34),np.float32),np.zeros((n,78,4),np.float32),
            np.zeros((n,64),np.int32),np.zeros((n,64,2),np.float32)]
    core.computed(active,*comp)
    np.testing.assert_array_equal(warm[0],comp[0][:,7:14])
    np.testing.assert_array_equal(warm[1],comp[1][:,24:])
    assert (warm[0][:,0]==1).all()
    assert [pool.state_json(i) for i in ids]==before
    other = pool.add("seed OTHER deck b_red stake 1\n",[0])[0]
    round_root = pool.add(tape,[2])[0]
    for bad in ([],[-1],ids[::-1],[ids[0],other],[round_root]):
        with pytest.raises(ValueError):
            pool.public_capacity_views(bad)
