"""The native port of RLBalatro's environment: BalatroCoreEnv, BalatroCoreVecEnv and their start points."""

import json

import numpy as np
import pytest

import antezero_sim as az

PLAY, DISCARD, SELECT_BLIND, PLAY_HAND = 0, 1, 2, 141  # action ids
PAIR = az.balatro_hands().index("Pair")
GROUPS, OBS_SIZE = az.balatro_obs_layout()


def core_env_arrays():
    """The arrays a BalatroCoreEnv writes into: observation, selection, mask, selection specs, hand context."""
    return (
        np.zeros(OBS_SIZE, dtype=np.float32),
        np.zeros(44, dtype=np.float32),
        np.zeros(153, dtype=np.uint8),
        np.zeros((33, 3), dtype=np.int32),
        np.zeros(32, dtype=np.int32),
    )


def vec_env_arrays(n):
    return tuple(np.zeros((n, *a.shape), dtype=a.dtype) for a in core_env_arrays())


def hand_cards(obs):
    """The (rank, suit) of each hand card the observation shows."""
    off, rows, cols = next((off, rows, cols) for name, off, rows, cols in GROUPS if name == "hand")
    return [(int(row[2]), int(row[3])) for row in obs[off : off + rows * cols].reshape(rows, cols) if row[0]]


def test_a_recorded_core_env_game_replays_to_the_same_state():
    env = az.BalatroCoreEnv(record=True)
    live = core_env_arrays()
    env.reset_into(None, "RECORD", *live)
    for action, cards in [(SELECT_BLIND, []), (DISCARD, [0, 5])]:
        assert not env.step_into(action, cards, *live)["illegal"]
    script = env.script()
    assert script == "seed RECORD deck b_red stake 1\nselect\ndiscard 0 5\n"

    pool = az.StartPool()
    assert list(pool.add(script, [2, 0])) == [0, 1]
    assert (pool.script(0), pool.script(1)) == (script, "seed RECORD deck b_red stake 1\n")
    with pytest.raises(ValueError, match="start id 2 is not in the pool"):
        pool.script(2)
    replayed = core_env_arrays()
    env.set_start(pool, 0, False)
    env.reset_into(None, "OTHER", *replayed)
    assert all(np.array_equal(a, b) for a, b in zip(live, replayed))

    env.set_start(pool, 0, True)
    env.reset_into(None, "OTHER", *replayed)
    # Research redeals sample unseen cards without exposing their identities.
    assert all(np.array_equal(a, b) for a, b in zip(live, replayed))
    assert not env.step_into(DISCARD, [5], *replayed)["illegal"]
    redealt = env.script()
    assert redealt == script + "dbg_redeal OTHER\ndiscard 5\n"
    assert list(pool.add(redealt, [4])) == [2]
    with pytest.raises(ValueError, match="negative action count"):
        pool.add(redealt, [4, -1])
    assert len(pool) == 3
    # The recorded redeal must restore the same subsequent public decision.
    restored = core_env_arrays()
    env.set_start(pool, 2, False)
    env.reset_into(None, "FRESH", *restored)
    assert all(np.array_equal(a, b) for a, b in zip(replayed, restored))


def test_the_balatro_core_env_runs_a_seeded_game():
    assert GROUPS and OBS_SIZE > 0
    assert len(az.balatro_hands()) == 12
    assert az.balatro_joker_keys() and az.balatro_voucher_keys()

    def run(seed):
        env = az.BalatroCoreEnv(deck="b_red", stake=1, max_steps=300)
        obs, sel, mask, specs, hctx = core_env_arrays()
        env.reset_into(seed, None, obs, sel, mask, specs, hctx)
        rng = np.random.default_rng(seed)
        trace = []
        for _ in range(300):
            assert mask.any() and np.isfinite(obs).all()
            a = int(rng.choice(np.flatnonzero(mask)))
            info = env.step_into(a, [], obs, sel, mask, specs, hctx)  # a play without picks is illegal
            trace.append((a, bool(info["illegal"]), float(info["reward"])))
            if info["terminated"] or info["truncated"]:
                break
        return trace, obs.copy()

    t1, o1 = run(7)
    t2, o2 = run(7)
    assert t1 == t2 and np.array_equal(o1, o2)
    assert not all(illegal for _, illegal, _ in t1)


def test_a_declared_pair_is_played_with_the_cards_picked():
    env = az.BalatroCoreEnv()
    obs, _, mask, specs, _ = arrays = core_env_arrays()

    def first_hand(seed):
        env.reset_into(seed, None, *arrays)
        env.step_into(SELECT_BLIND, [], *arrays)
        cards = hand_cards(obs)
        return cards, [(i, j) for i in range(len(cards)) for j in range(i) if cards[i][0] == cards[j][0]]

    cards, pairs = next(hand for hand in map(first_hand, range(20)) if len(hand[1]) == 1)
    (i, j) = pairs[0]
    assert mask[PLAY_HAND + PAIR]
    pair_verb = 21 + PAIR  # after PLAY, DISCARD, ten uses, eight pack picks and the joker reorder
    assert tuple(specs[pair_verb][:2]) == (1, 5) and specs[pair_verb][2] == (1 << len(cards)) - 1

    half = env.step_into(PLAY_HAND + PAIR, [i], *arrays)
    assert half["illegal"] and half["hand_played"] == -1
    assert hand_cards(obs) == cards

    info = env.step_into(PLAY_HAND + PAIR, [i, j], *arrays)
    assert not info["illegal"]
    assert (info["hs_declared"], info["hand_played"]) == (PAIR, PAIR)
    assert (info["played_cards"], info["played_scoring"]) == (2, 2)
    assert info["hand_score"] > 0
    left = hand_cards(obs)
    assert cards[i] not in left and cards[j] not in left
    assert all(card in left for k, card in enumerate(cards) if k not in (i, j))


@pytest.mark.parametrize("output", ["strided", "short", "fortran"])
def test_a_step_refused_for_an_output_array_is_not_taken(output):
    env = az.BalatroCoreEnv(record=True)
    arrays = core_env_arrays()
    env.reset_into(None, "REFUSED", *arrays)
    before = [a.copy() for a in arrays]
    i, bad = {
        "strided": (0, np.zeros(2 * OBS_SIZE, dtype=np.float32)[::2]),
        "short": (0, np.zeros(10, dtype=np.float32)),
        "fortran": (3, np.asfortranarray(np.zeros((33, 3), dtype=np.int32))),
    }[output]
    outputs = [*arrays[:i], bad, *arrays[i + 1 :]]
    with pytest.raises(ValueError):
        env.step_into(SELECT_BLIND, [], *outputs)
    with pytest.raises(ValueError):
        env.reset_into(None, "OTHER", *outputs)
    assert env.script() == "seed REFUSED deck b_red stake 1\n"
    assert all(np.array_equal(a, b) for a, b in zip(arrays, before))

    info = env.step_into(SELECT_BLIND, [], *arrays)
    assert not info["illegal"] and info["steps"] == 1
    assert env.script() == "seed REFUSED deck b_red stake 1\nselect\n"


@pytest.mark.parametrize("seed", ["S" * 33, "", "A B", "A#1"])
def test_a_seed_a_script_header_cannot_hold_is_refused(seed):
    env = az.BalatroCoreEnv()
    with pytest.raises(ValueError, match="a seed is 1 to 32 bytes"):
        env.reset_into(None, seed, *core_env_arrays())


@pytest.mark.parametrize("seeds", [(None, None), (1, "BOTH")])
def test_a_reset_takes_exactly_one_seed(seeds):
    env = az.BalatroCoreEnv(record=True)
    arrays = core_env_arrays()
    env.reset_into(None, "ONE", *arrays)
    with pytest.raises(ValueError, match="exactly one of seed_index and seed_str"):
        env.reset_into(*seeds, *arrays)
    assert env.script() == "seed ONE deck b_red stake 1\n"


def test_a_batch_call_with_an_array_of_the_wrong_shape_or_order_changes_no_env():
    n = 2
    env = az.BalatroCoreVecEnv(n, threads=2)
    arrays = vec_env_arrays(n)
    env.reset_all(np.arange(n, dtype=np.uint64), *arrays)
    before = [a.copy() for a in arrays]
    actions = np.full(n, SELECT_BLIND, dtype=np.int32)
    picks = np.full((n, max(az.balatro_selection_limits())), -1, dtype=np.int32)
    seeds = np.arange(n, dtype=np.uint64) + 100
    for bad in [
        (actions[:1], picks, seeds),
        (actions, picks[:1], seeds),
        (actions, picks[:, :3], seeds),
        (actions, picks, seeds[:1]),
        (actions, np.asfortranarray(picks), seeds),
    ]:
        with pytest.raises(ValueError):
            env.step_all(*bad, *arrays)
    with pytest.raises(ValueError):
        env.step_all(actions, picks, seeds, arrays[0][:1], *arrays[1:])
    with pytest.raises(ValueError, match="C-contiguous"):
        env.step_all(actions, picks, seeds, *arrays[:3], np.asfortranarray(arrays[3]), arrays[4])
    with pytest.raises(ValueError):
        env.reset_all(seeds[:1], *arrays)
    with pytest.raises(ValueError):
        env.reset_all(seeds, *arrays[:4], arrays[4][:1])
    assert all(np.array_equal(a, b) for a, b in zip(arrays, before))

    infos = env.step_all(actions, picks, seeds, *arrays)
    assert infos["steps"].tolist() == [1] * n and not infos["illegal"].any()
    assert not np.array_equal(arrays[2], before[2])


def test_one_env_and_a_batch_give_the_same_keys_with_bool_flags():
    env = az.BalatroCoreEnv()
    arrays = core_env_arrays()
    env.reset_into(None, "FLAGS", *arrays)
    one = env.step_into(SELECT_BLIND, [], *arrays)
    vec = az.BalatroCoreVecEnv(1, threads=1)
    batch_arrays = vec_env_arrays(1)
    vec.reset_all(np.zeros(1, dtype=np.uint64), *batch_arrays)
    actions = np.full(1, SELECT_BLIND, dtype=np.int32)
    batch = vec.step_all(actions, np.full((1, max(az.balatro_selection_limits())), -1, dtype=np.int32), np.zeros(1, dtype=np.uint64), *batch_arrays)
    assert list(one) == list(batch)
    flags = ["terminated", "truncated", "capacity_overflow", "unsupported_public_evidence", "approximate_rng_order", "approximate_uniform_rng_order", "approximate_ui_sort_order", "blind_clear_prefix_exact", "won", "illegal", "dead_end", "reorder_unneeded", "round_start"]
    assert [k for k, v in batch.items() if v.dtype == np.bool_] == flags
    assert all(type(one[k]) is bool for k in flags)
    # Selecting a blind has not cleared it; the new pair is an explicit
    # native receipt, not a reconstruction from the current ante.
    assert type(one["blind_clear_prefix_count"]) is int
    assert batch["blind_clear_prefix_count"].dtype == np.int32
    assert one["blind_clear_prefix_count"] == 0
    assert batch["blind_clear_prefix_count"].tolist() == [0]
    assert not one["blind_clear_prefix_exact"]
    assert not batch["blind_clear_prefix_exact"].any()
    assert one["approximate_rng_order"] == (one["approximate_uniform_rng_order"] or one["approximate_ui_sort_order"])
    assert not one["approximate_rng_order"]  # actual seed, not a determinization
    assert not batch["approximate_rng_order"].any()
    assert vec.hypothetical_rng_order_reasons([0]) == [(False, False)]


def test_a_refused_set_deck_changes_neither_the_deck_nor_the_stake():
    env = az.BalatroCoreEnv(record=True)
    arrays = core_env_arrays()
    for deck, stake in [("b_blue", 0), ("b_nope", 2)]:
        with pytest.raises(ValueError):
            env.set_deck(deck, stake)
    env.reset_into(None, "DECK", *arrays)
    assert env.script() == "seed DECK deck b_red stake 1\n"
    env.set_deck("b_blue", 2)
    env.reset_into(None, "DECK", *arrays)
    assert env.script() == "seed DECK deck b_blue stake 2\n"


def test_a_start_id_the_pool_does_not_hold_is_refused():
    pool = az.StartPool()
    assert list(pool.add("seed TEST deck b_red stake 1\nselect\n", [1])) == [0]
    env = az.BalatroCoreEnv()
    arrays = core_env_arrays()

    def started_from():
        env.reset_into(1, None, *arrays)
        return env.episode_start()

    assert json.loads(pool.state_json(0))["round"] == 1
    env.set_start(pool, 0, False)
    for bad in (1, 5, -2):
        with pytest.raises(ValueError, match="not in the pool"):
            env.set_start(pool, bad, True)
        with pytest.raises(ValueError, match="not in the pool"):
            pool.state_json(bad)
        with pytest.raises(ValueError, match="not in the pool"):
            pool.deck_stats(bad)
    assert started_from() == 0
    for no_start in [(pool, -1), (None, -1), (None, 0)]:
        env.set_start(pool, 0, False)
        env.set_start(*no_start, True)
        assert started_from() == -1

    vec = az.BalatroCoreVecEnv(2, threads=1)
    with pytest.raises(ValueError, match="not in the pool"):
        vec.set_start(0, pool, 1, True)
    with pytest.raises(ValueError, match="index out of range"):
        vec.set_start(2, pool, 0, True)
    with pytest.raises(ValueError, match="index out of range"):
        vec.set_deck(2, "b_red", 1)
    with pytest.raises(ValueError, match="index out of range"):
        vec.episode_start(2)
    vec.set_start(1, pool, 0, False)
    vec.reset_all(np.zeros(2, dtype=np.uint64), *vec_env_arrays(2))
    assert [vec.episode_start(i) for i in range(2)] == [-1, 0]


@pytest.mark.parametrize(
    "options",
    [
        {"reward_money": True, "money_per_reward": 0.0},
        {"reward_money": True, "money_per_reward": -15.0},
        {"reward_money": True, "money_per_reward": float("nan")},
        {"reward_money": True, "money_per_reward": float("inf")},
        {"reward_money": True, "reward_best_score": True},
        {"reward_deckfix": -1.0},
        {"reward_deckfix": float("nan")},
        {"max_steps": 0},
    ],
)
def test_options_that_break_the_rewards_or_the_episode_are_refused(options):
    with pytest.raises(ValueError):
        az.BalatroCoreEnv(**options)
    with pytest.raises(ValueError):
        az.BalatroCoreVecEnv(1, **options)


def test_an_unknown_option_or_a_value_of_the_wrong_type_is_refused():
    with pytest.raises(TypeError, match="max_step"):
        az.BalatroCoreEnv(max_step=10)
    with pytest.raises(TypeError, match="max_steps"):
        az.BalatroCoreVecEnv(1, max_steps="10")


def test_a_batch_of_no_envs_or_no_threads_is_refused():
    with pytest.raises(ValueError, match="num_envs"):
        az.BalatroCoreVecEnv(0)
    with pytest.raises(ValueError, match="threads"):
        az.BalatroCoreVecEnv(1, threads=0)


def test_exact_contract_rejects_heuristic_order_pruning():
    with pytest.raises(ValueError, match="reorder_mask is incompatible"):
        az.BalatroCoreEnv(reorder_mask=True)
    with pytest.raises(ValueError, match="reorder_mask is incompatible"):
        az.BalatroCoreVecEnv(1, reorder_mask=True)

def test_public_ordered_play_is_a_nonmutating_exact_macro_score():
    env = az.BalatroCoreVecEnv(1, threads=1)
    arrays = vec_env_arrays(1)
    seeds = np.array([731], dtype=np.uint64)
    env.reset_all(seeds, *arrays)
    actions = np.array([SELECT_BLIND], dtype=np.int32)
    picks = np.full((1, max(az.balatro_selection_limits())), -1, dtype=np.int32)
    env.step_all(actions, picks, seeds, *arrays)
    before = tuple(x.copy() for x in arrays)
    # A single starting card is a legal visible high card (generic PLAY).
    status, summary = env.public_ordered_play(0, PLAY, [0])
    assert status == "deterministic"
    mean, minimum, maximum, clear_fraction, samples = summary
    assert mean == minimum == maximum and samples == 1
    assert clear_fraction in (0.0, 1.0)
    assert env.public_ordered_play(0, PLAY, [0, 0]) == ("unavailable", None)
    assert env.public_ordered_play(0, SELECT_BLIND, [0]) == ("unavailable", None)
    assert env.public_ordered_play(0, PLAY, [24]) == ("unavailable", None)
    with pytest.raises(ValueError):
        env.public_ordered_play(1, PLAY, [0])
    assert all(np.array_equal(a,b) for a,b in zip(arrays,before))
    actions[0] = PLAY
    picks[0,0] = 0
    actual = env.step_all(actions, picks, seeds, *arrays)
    assert not actual["illegal"][0] and actual["hand_score"][0] == mean


def test_public_voucher_pages_replay_8zkku5g5():
    """Private regression tape stays outside the distributed repository."""
    from pathlib import Path

    evidence = (Path(__file__).resolve().parents[4] / "barlo-internal" / "artifacts"
                / "qualified_labeling" / "results" / "held006-capacity-failure.json")
    if not evidence.exists():
        pytest.skip("local held006 regression tape unavailable")
    tape = json.loads(evidence.read_text())["tape"]
    assert tape.startswith("seed 8ZKKU5G5 ") and tape.endswith("cash_out\n")
    pool = az.StartPool()
    steps = len(tape.splitlines()) - 1
    before, after = pool.add(tape, [steps - 1, steps])
    strict = az.BalatroCoreVecEnv(1, threads=1)
    with pytest.raises(ValueError, match="capacity overflow"):
        strict.set_start(0, pool, after, False)
    env = az.BalatroCoreVecEnv(1, threads=1, record=True, voucher_paging=True)
    env.set_start(0, pool, before, False)
    live = vec_env_arrays(1)
    seeds = np.zeros(1, np.uint64)
    env.reset_all(seeds, *live)
    active = np.ones(1, np.uint8)
    picks = np.full((1, max(az.balatro_selection_limits())), -1, np.int32)
    names = az.balatro_action_names()
    cash = np.array([names.index("CASH_OUT")], np.int32)
    flags = np.empty((1, 6), np.uint8)
    env.step_active_flags(cash, picks, active, *live, flags)
    assert not flags.any()
    assert env.recorded_scripts([0]) == [tape]
    assert env.actor_zone_counts([0])[0][4] == 6
    assert env.voucher_pages(0) == [[0, 1, 2, 3], [4, 5]]
    rows = vec_env_arrays(2)
    views = env.voucher_views(0, *rows)
    assert all(a[0].tobytes() == b[0].tobytes() for a, b in zip(live, rows))
    redeem = names.index("REDEEM_0")
    assert rows[2][:, redeem:redeem+4].tolist() == [[1]*4, [1, 1, 0, 0]]
    counts = np.empty((2, 9), np.int32)
    context = np.empty((2, 3 + sum(c for _, _, c in az.balatro_public_context_schema())), np.float32)
    views.public_contexts_into([0, 1], counts, context)
    assert counts[:, 4].tolist() == [4, 2]
    assert np.array_equal(context[0], context[1])
    items = np.empty((2, 78, 4), np.float32)
    views.computed(np.ones(2, np.uint8), np.empty((2, 34), np.float32), items,
                   np.empty((2, 64), np.int32), np.empty((2, 64, 2), np.float32))
    assert np.isfinite(items).all() and not items[1, 64:66].any()
    # In this shop the sixth offer changes the preview, unlike the second.
    assert items[1, 63, 3] == 1 and not np.array_equal(items[1, 63], items[0, 63])
    with pytest.raises(ValueError, match="read-only"):
        views.reset_all(np.zeros(2, np.uint64), *rows)
    assert env.recorded_scripts([0]) == [tape]
    info = env.step_active(np.array([redeem+1], np.int32), picks, active, *live,
                           voucher_indices=np.array([5], np.int32))
    assert not any(info[k][0] for k in ("illegal", "capacity_overflow", "truncated"))
    assert env.voucher_pages(0) == [[0, 1, 2, 3], [4]]
    remaining = vec_env_arrays(2)
    env.voucher_views(0, *remaining)
    recorded = tape + "redeem 5\n"
    assert env.recorded_scripts([0]) == [recorded]
    point, = pool.add(recorded, [steps + 1])
    env.set_start(0, pool, point, False)
    restored = vec_env_arrays(1)
    env.reset_all(seeds, *restored)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(live, restored))
    replay_pages = vec_env_arrays(2)
    env.voucher_views(0, *replay_pages)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(remaining, replay_pages))
