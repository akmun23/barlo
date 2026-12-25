"""Continuous native rollout scheduling for the research simulator."""
from __future__ import annotations

import os

import numpy as np


def run_active(lab, jobs, horizon, *, env_factory, lanes, worlds, miles, handsel,
               round_col, shop, dollars, share):
    n = len(jobs)
    m = min(horizon, miles)
    res = {"won": np.zeros(n), "cleared": np.zeros(n, int), "value": np.full((n, m), np.nan),
           "cash": np.full((n, m), np.nan), "power": np.full((n, m), np.nan), "illegal": np.zeros(n, bool)}
    if n == 0:
        return res
    slots = min(n, lab.max_lanes * lanes)
    if slots <= 0 or horizon <= 0:
        raise ValueError('positive slots and horizon required')
    env = lab.envs.get('active')
    if env is None or env.n != slots:
        if env is not None:
            env.close()
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
        env = lab.envs['active'] = env_factory(slots, threads=min(16, cpus, slots), **lab.opts)
    core = env._core
    buffers = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    act = np.full(slots, -1, np.int32)
    picks = np.full((slots, 5), -1, np.int32)
    seeds = np.zeros(slots, np.uint64)
    live = np.zeros(slots, bool)
    first = np.zeros(slots, bool)
    job_id = np.full(slots, -1, int)
    rounds = np.zeros(slots, float)
    best = np.full(slots, -99.0)
    flags = np.empty((slots, 4), np.uint8)
    info = dict(zip(("illegal", "terminated", "truncated", "won"), flags.view(bool).T, strict=True))
    next_job = 0
    while live.any() or next_job < n:
        refill = np.flatnonzero(~live)[:n - next_job]
        if len(refill):
            reset = np.zeros(slots, np.uint8)
            reset[refill] = 1
            for i in refill:
                r, a, p, w = jobs[next_job]
                env.set_start(int(i), lab.pool, lab.points[r], reseed=True)
                job_id[i] = next_job
                next_job += 1
                seeds[i], act[i] = worlds + w, a
                picks[i].fill(-1)
                picks[i, :len(p)] = p
            core.reset_active(seeds, reset, *buffers)
            for i in refill:
                r = jobs[job_id[i]][0]
                if any(not np.array_equal(buf[i], root) for buf, root in zip(buffers, lab.view[r], strict=True)):
                    raise RuntimeError('a redealt position changed the observation, legality or selection context')
            rounds[refill] = env._obs[refill, round_col] - (env._obs[refill, handsel] == 1)
            best[refill] = -99.0
            live[refill] = first[refill] = True
        core.step_active_flags(act, picks, live.view(np.uint8), *buffers, flags)
        on = np.flatnonzero(live)
        refused = on[np.asarray(info['illegal'], dtype=bool)[on]]
        if len(refused) and not first[refused].all():
            raise RuntimeError('illegal branch action')
        first[on] = False
        res['illegal'][job_id[refused]] = True
        live[refused] = False
        on = np.flatnonzero(live)
        terminal = np.asarray(info['terminated'], bool) | np.asarray(info['truncated'], bool)
        end = on[terminal[on]]
        res['won'][job_id[end]] = info['won'][end]
        live[end] = False
        on = np.flatnonzero(live)
        if not len(on):
            continue
        obs = buffers[0]
        a, pk, win = lab.policy(core, buffers, on)
        share_values = obs[on, share]
        best[on] = np.maximum(best[on], np.where(share_values != 0, share_values, -99))
        arrive = (obs[on, shop] == 1) & (obs[on, round_col] > rounds[on])
        j = np.flatnonzero(arrive)
        i = on[j]
        b = job_id[i]
        c = res['cleared'][b]
        keep = c < m
        res['value'][b[keep], c[keep]] = win[j[keep]]
        res['cash'][b[keep], c[keep]] = obs[i[keep], dollars]
        res['power'][b[keep], c[keep]] = best[i[keep]]
        res['cleared'][b] += 1
        rounds[i], best[i] = obs[i, round_col], -99
        live[i[res['cleared'][b] >= horizon]] = False
        go = live[on]
        act[on[go]], picks[on[go]] = a[go], pk[go]
    return res
