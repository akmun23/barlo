"""Research active-slot backend must match stock native transitions exactly."""
import numpy as np
import pytest

native = pytest.importorskip("antezero_sim")
if hasattr(native, "balatro_selection_limits") or not hasattr(native.Game, "exact_ordered_play_outcomes"):
    pytest.skip("published-layout research backend required", allow_module_level=True)

agent_env = pytest.importorskip("antezero_agent.env")
ACTIONS = agent_env.ACTIONS
BalatroVecEnv = agent_env.BalatroVecEnv


def buffers(env):
    return env._obs, env._sel, env._masks, env._specs, env._hctx


def test_active_slots_native_exact_and_inactive_untouched():
    active = BalatroVecEnv(3, threads=2, obs_hide_face_down=True)
    stock = BalatroVecEnv(3, threads=2, obs_hide_face_down=True)
    seeds = np.array([901, 902, 903], dtype=np.uint64)
    selected = np.array([1, 0, 1], dtype=np.uint8)
    on = selected.astype(bool)
    try:
        active.reset(seeds)
        stock.reset(seeds)
        untouched = [x[~on].copy() for x in buffers(active)]
        fresh = seeds + 100
        active._core.reset_active(fresh, selected, *buffers(active))
        stock.reset(fresh)
        for a, b, old in zip(buffers(active), buffers(stock), untouched, strict=True):
            np.testing.assert_array_equal(a[on], b[on])
            np.testing.assert_array_equal(a[~on], old)
        act = np.full(3, ACTIONS.index('SELECT_BLIND'), dtype=np.int32)
        picks = np.full((3, 5), -1, dtype=np.int32)
        assert active._masks[on, act[0]].all()
        ai = active._core.step_active(act, picks, selected, *buffers(active))
        si = stock.step(act, picks, reset_seeds=fresh)[-1]
        assert not ai['illegal'][on].any()
        assert not ai['terminated'][on].any()
        assert not ai['truncated'][on].any()
        for k, v in ai.items():
            np.testing.assert_array_equal(v[on], si[k][on])
        for a, b, old in zip(buffers(active), buffers(stock), untouched, strict=True):
            np.testing.assert_array_equal(a[on], b[on])
            np.testing.assert_array_equal(a[~on], old)
    finally:
        active.close()
        stock.close()


def test_terminal_slot_not_auto_reset():
    env = BalatroVecEnv(1, threads=1, max_steps=1)
    try:
        seeds = np.array([901], dtype=np.uint64)
        active = np.ones(1, np.uint8)
        env.reset(seeds)
        old = [x.copy() for x in buffers(env)]
        act = np.array([ACTIONS.index('SELECT_BLIND')], dtype=np.int32)
        picks = np.full((1, 5), -1, np.int32)
        info = env._core.step_active(act, picks, active, *buffers(env))
        assert info['truncated'][0] or info['terminated'][0]
        for a, b in zip(buffers(env), old, strict=True):
            np.testing.assert_array_equal(a, b)
        env._core.reset_active(seeds + 1, active, *buffers(env))
        assert any(not np.array_equal(a, b) for a, b in zip(buffers(env), old, strict=True))
    finally:
        env.close()


def test_exact_play_batch_matches_full_step_and_keeps_state():
    import antezero_sim

    for deck in ('b_red', 'b_black', 'b_plasma', 'b_painted'):
        g = antezero_sim.Game('PUZZLE', deck, 8, False)
        g.step('select')
        initial = g.state_json()
        g.resample_hidden('BATCH')
        redealt = g.state_json()
        need = g.blind_chips - g.chips
        expected = []
        for code in g.legal_codes():
            if code.startswith('play '):
                h = g.clone()
                h.step(code)
                gain = h.chips - g.chips
                beat = h.phase != g.phase or h.round != g.round
                won = (beat and not h.is_terminal()) or gain >= need
                expected.append((int(code.split()[1]), need if won else max(0.0, gain), won))
        assert expected
        assert g.exact_play_outcomes() == expected
        assert g.state_json() == redealt
        g.load_state(initial)
        assert g.state_json() == initial


def test_compact_flags_and_recorded_scripts_match_full_step():
    n = 8
    full = BalatroVecEnv(n, threads=2, record=True, max_steps=10)
    fast = BalatroVecEnv(n, threads=2, record=True, max_steps=10)
    seeds = np.arange(n, dtype=np.uint64) + 72314
    on = np.ones(n, dtype=np.uint8)
    flags = np.empty((n, 4), dtype=np.uint8)
    picks = np.full((n, 5), -1, np.int32)
    fields = ('illegal', 'terminated', 'truncated', 'won')
    try:
        full._core.reset_active(seeds, on, *buffers(full))
        fast._core.reset_active(seeds, on, *buffers(fast))
        for k in range(25):
            on[:] = (np.arange(n) + k) % 4 != 0
            # Begin each blind or choose first non-picking legal operation when available.
            acts = np.full(n, -1, np.int32)
            for i in np.flatnonzero(on):
                legal = np.flatnonzero(full._masks[i])
                acts[i] = legal[0] if len(legal) else -1
            info = full._core.step_active(acts, picks, on, *buffers(full))
            fast._core.step_active_flags(acts, picks, on, *buffers(fast), flags)
            for j, field in enumerate(fields):
                np.testing.assert_array_equal(info[field], flags[:, j].astype(bool))
            for a, b in zip(buffers(full), buffers(fast), strict=True):
                np.testing.assert_array_equal(a, b)
            assert full._core.recorded_scripts(list(range(n))) == fast._core.recorded_scripts(list(range(n)))
            reset = (flags[:, 1] | flags[:, 2]) & on
            if reset.any():
                full._core.reset_active(seeds + k + 1, reset, *buffers(full))
                fast._core.reset_active(seeds + k + 1, reset, *buffers(fast))
    finally:
        fast.close()
        full.close()


def test_native_policy_fingerprints_include_all_actor_input_bits():
    n = 8
    env = BalatroVecEnv(n, threads=2, obs_hide_face_down=True)
    try:
        env.reset(np.arange(n, dtype=np.uint64) + 72314)
        ids = np.arange(n, dtype=np.int64)
        buf = buffers(env)
        key = env._core.policy_fingerprints(ids, *buf)
        assert env._core.policy_fingerprints(ids[::-1].copy(), *buf) == key[::-1]
        assert env._core.policy_fingerprints(ids[[4, 1, 0, 4]], *buf) == [key[j] for j in (4, 1, 0, 4)]
        for field in range(len(buf)):
            cp = [a.copy() for a in buf]
            value = cp[field].reshape(n, -1)
            if np.issubdtype(value.dtype, np.floating):
                value[0, 0] = np.nextafter(value[0, 0], np.float32(np.inf))
            else:
                value[0, 0] ^= 1
            changed = env._core.policy_fingerprints(ids, *cp)
            assert changed[0] != key[0]
            assert changed[1:] == key[1:]
        import pytest
        with pytest.raises(ValueError):
            env._core.policy_fingerprints(np.array([n], np.int64), *buf)
    finally:
        env.close()


def test_grouped_native_play_names_match_json_reconstruction():
    import json

    import antezero_sim
    from antezero_agent.env import StartPool

    pool = StartPool()
    jobs, expected = [], []
    for deck in ('b_red', 'b_black', 'b_plasma', 'b_erratic'):
        g = antezero_sim.Game('NAMETEST', deck, 8, False)
        g.step('select')
        id = pool._p.add_state(g.state_json())
        state = pool._p.state_json(id)
        masks = [int(a.split()[1]) for a in g.legal_codes() if a.startswith('play ')][:12]
        names = []
        for mask in masks:
            copy = antezero_sim.Game('LAB', 'b_red', 8, False)
            copy.load_state(state)
            copy.resample_hidden('LAB')
            copy.step(f'play {mask}')
            names.append(json.loads(copy.state_json()).get('last_hand_played'))
        expected.append(names)
        jobs.append((id, masks))
    assert pool._p.exact_play_names(jobs) == expected
