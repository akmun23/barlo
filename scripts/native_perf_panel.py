"""Research-only independent native regression, profiling and CPU benchmark."""

import argparse
import collections
import gzip
import hashlib
import json
import statistics
import time

import antezero_sim as az
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--bank", default="bank.jsonl.gz")
p.add_argument("--threads", type=int, default=3)
p.add_argument("--profile", action="store_true")
p.add_argument("--bench", action="store_true")
p.add_argument("--reps", type=int, default=4)
args = p.parse_args()
shapes = [(8282,), (44,), (152,), (32, 3), (32,)]
dtypes = [np.float32, np.float32, np.uint8, np.int32, np.int32]


def buffers(n):
    return [np.zeros((n, *s), dt) for s, dt in zip(shapes, dtypes)]


def roots(edited, rng):
    groups = collections.defaultdict(list)
    with gzip.open(args.bank, "rt") as f:
        for line in f:
            x = json.loads(line)
            if ("edit" in x) == edited:
                groups[x["focus"] if edited else (x["ante"], x["family"])].append(x)
    return (
        [g[int(rng.integers(len(g)))] for k, g in sorted(groups.items())]
        if edited
        else [g[i] for k, g in sorted(groups.items()) for i in rng.choice(len(g), size=2, replace=False)]
    )


def pool_from(rows):
    pool = az.StartPool()
    ids = []
    for r in rows:
        sc = r["script"]
        lines = sum(1 for ln in sc.splitlines() if ln.split("#")[0].strip()) - 1
        pid = pool.add(sc, [lines])[0]
        if "edit" in r:
            st = pool.state_json(pid)
            ed = r["edit"]
            if ed["sell"]:
                g = az.Game("LAB", "b_red", 8, False)
                g.load_state(st)
                for code in ed["sell"]:
                    g.step(code)
                st = g.state_json()
            if ed["boss"]:
                d = json.loads(st)
                d["blind_choices"]["Boss"] = ed["boss"]
                st = json.dumps(d)
            pid = pool.add_state(st, ed["inject"])
        ids.append(pid)
    return pool, ids


def choices(a, rng, on=None):
    n = len(a[0])
    act = np.full(n, -1, np.int32)
    pk = np.full((n, 5), -1, np.int32)
    for i in range(n) if on is None else on:
        legal = np.flatnonzero(a[2][i])
        legal = legal[legal < 141]
        aa = int(rng.choice(legal))
        act[i] = aa
        verb = (
            aa
            if aa < 2
            else aa - 71 + 2
            if 71 <= aa < 81
            else aa - 32 + 12
            if 32 <= aa < 40
            else 20
            if aa == 140
            else -1
        )
        if verb >= 0:
            lo, hi, bits = a[3][i, verb]
            if hi >= 0:
                eligible = [j for j in range(24) if bits >> j & 1]
                k = int(rng.integers(lo, hi + 1))
                pk[i, :k] = rng.choice(eligible, k, replace=False)
    return act, pk


def env_for(pool, ids, n, hide, max_steps, record=False):
    v = az.BalatroCoreVecEnv(
        n,
        args.threads,
        obs_hide_face_down=hide,
        stake=8,
        disable_softlocks=True,
        reorder_mask=True,
        max_steps=max_steps,
        record=record,
    )
    for i in range(n):
        v.set_start(i, pool, ids[i % len(ids)], True)
    return v


def digest_panel(rows, rng, hide, steps, base):
    pool, ids = pool_from(rows)
    n = len(rows)
    a = buffers(n)
    v = env_for(pool, ids, n, hide, steps)
    seeds = np.arange(n, dtype=np.uint64) + base
    v.reset_all(seeds, *a)
    h = hashlib.sha256()
    for x in a:
        h.update(x.tobytes())
    illegal = 0
    for _ in range(steps):
        act, pk = choices(a, rng)
        info = v.step_all(act, pk, seeds, *a)
        illegal += int(info["illegal"].sum())
        for x in (act, pk, *a):
            h.update(x.tobytes())
        for k in sorted(info):
            h.update(k.encode())
            h.update(info[k].tobytes())
    print("digest", hide, n * steps, illegal, h.hexdigest())
    return h.hexdigest()


def profile_or_bench(rows, rng):
    pool, ids = pool_from(rows)
    n = len(rows) * 4
    a = buffers(n)
    v = env_for(pool, ids, n, True, 150)
    seeds = np.arange(n, dtype=np.uint64) + 810000000
    v.reset_all(seeds, *a)
    trace = []
    for t in range(200):
        act, pk = choices(a, rng)
        v.step_all(act, pk, seeds, *a)
        trace.append((act, pk))
    results = []
    for rep in range(args.reps + 1):
        v.reset_all(seeds, *a)
        start = time.perf_counter()
        for act, pk in trace:
            v.step_all(act, pk, seeds, *a)
        if rep:
            results.append(time.perf_counter() - start)
    print("native step_all", n * len(trace), "times", results, "median", statistics.median(results))
    if not args.profile:
        return
    for record in (False, True):
        w = env_for(pool, ids, n, True, 150, record)
        flags = np.empty((n, 4), np.uint8)
        for _ in range(args.reps):
            w.reset_all(seeds, *a)
            for tick in range(200):
                active = (rng.random(n) < (1.0 if record else 0.75)).astype(np.uint8)
                act, pk = choices(a, rng, np.flatnonzero(active))
                if record:
                    w.recorded_scripts(rng.choice(n, size=16, replace=False).tolist())
                w.step_active_flags(act, pk, active, *a, flags)
                reset = (flags[:, 1] | flags[:, 2]) & active
                if reset.any():
                    w.reset_active(seeds, reset, *a)
    for r, pid in zip(rows, ids, strict=True):
        if r["family"] not in ("play", "discard"):
            continue
        state = pool.state_json(pid)
        for j in range(3):
            g = az.Game("LAB", "b_red", 8, False)
            g.load_state(state)
            g.resample_hidden(f"LAB{j}")
            g.exact_play_outcomes()


if args.bench or args.profile:
    rng = np.random.default_rng(312943)
    profile_or_bench(roots(False, rng), rng)
else:
    rng = np.random.default_rng(312943)
    assert (
        digest_panel(roots(False, rng), rng, True, 150, 810000000)
        == "01a93fbe608f3b9a8057092363019120dbddc0989656e44b812e2682c7a4d37a"
    )
    rng = np.random.default_rng(4118)
    rows = roots(True, rng)
    assert (
        digest_panel(rows, rng, True, 100, 810010000)
        == "8664083ed1503f59f4a3b17a7ec333e21178da33b9e5f36463d04487bf94a14f"
    )
    assert (
        digest_panel(rows, rng, False, 100, 810010000)
        == "2a16549db4e15d793817751868660759893cae71503664012839a228eb68e98f"
    )
