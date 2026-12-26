"""Full development games of one or more policies, on the seeds General and the public 45% model already played.

A policy is a file, "a+b" (mean of log-probabilities) or "a@0.7@b" (weights 0.7 a + 0.3 b).
usage: play.py [--games 900] policy ...     results are kept in artifacts/imitate/games.json
"""

import argparse
import json
import time
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import Buffers, greedy, load_policy
from imitate import cool, gpu

STORE = Path("artifacts/imitate/games.json")


def policies(name, groups, dev):
    get = lambda p: load_policy(mh.MODEL if p == "general" else p, groups, "cpu")[0]  # noqa: E731
    if "@" in name:
        a, k, b = name.split("@")
        a, b, k = get(a), get(b), float(k)
        sa, sb = a.state_dict(), b.state_dict()
        if set(sb) - set(sa):
            raise ValueError("the first policy must hold every weight of the second")
        a.load_state_dict({n: k * v + (1 - k) * sb[n] if n in sb else v for n, v in sa.items()})
        out = [a]
    else:
        out = [get(p) for p in name.split("+")]
    return [m.to(dev).eval() for m in out]


@torch.no_grad()
def games(models, todo, dev, slots=448, threads=8):
    n = min(slots, len(todo))
    env = BalatroVecEnv(n, threads=threads, **mh.options())
    core, seen = env._core, Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    res = {}
    game, live, seeds, queue = np.zeros(n, int), np.zeros(n, np.uint8), np.zeros(n, np.uint64), iter(range(len(todo)))

    def start(free):
        live[free] = 0
        fresh = np.zeros(n, np.uint8)
        for i, g in zip(free, queue):
            game[i], seeds[i], fresh[i] = g, todo[g][1], 1
            env.set_deck(int(i), todo[g][0], 8)
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    start(np.arange(n))
    need = any(hasattr(m, "computed") for m in models)
    while live.any():
        on = np.flatnonzero(live)
        act, picks = np.full(n, -1, np.int32), np.full((n, 5), -1, np.int32)
        comp = seen.rows(live, on) if need else [z[on] for z in seen.all]
        act[on], picks[on] = greedy(models, dev, *(z[on] for z in buf), comp)
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("illegal action")
        over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
        for i in over:
            res[int(game[i])] = (bool(info["won"][i]), min(8, int(info["ante"][i])))
        start(over)
    env.close()
    return np.array([res[g] for g in range(len(todo))], float)


def report(new, baseline):
    w, a = new.T
    n = len(w)
    reach = [(a >= k).sum() for k in range(1, 9)]
    print(
        f"   {100 * w.mean():.1f}% of {n}, mean ante {a.mean():.2f}; clears each ante: "
        + " ".join(f"{100 * (reach[k] if k < 8 else w.sum()) / max(1, reach[k - 1]):.1f}" for k in range(1, 9))
    )
    old = {
        ("General" if k == "general" else "public 45% model"): np.array([x[0] for x in g], float)
        for k, g in baseline["games"].items()
    }
    for k, g in old.items():
        m = min(n, len(g))
        d = (w[:m] - g[:m]).reshape(-1, 15)
        s = d.mean(1)
        print(f"   minus {k}: {100 * d.mean():+.1f} ± {100 * s.std(ddof=1) / len(s) ** 0.5:.1f} ({m} games)")
    print("   by deck: " + ", ".join(f"{k[2:]} {100 * w[i::15].mean():.0f}" for i, k in enumerate(DECKS)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--games", type=int, default=900)
    args = p.parse_args()
    baseline = json.loads(Path("artifacts/upstream/duel_16m.json").read_text())
    cool()
    todo = [(DECKS[g % 15], 63_000_500_000 + g // 15) for g in range(args.games)]
    assert [list(t) for t in todo[:900]] == baseline["todo"][: len(todo)]
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    groups = probe.groups
    probe.close()
    for name in args.names:
        with gpu():
            t0 = time.perf_counter()
            new = games(policies(name, groups, torch.device("cuda")), todo, torch.device("cuda"))
            torch.cuda.empty_cache()
        print(f"{name}: {time.perf_counter() - t0:.0f}s")
        report(new, baseline)
        store = json.loads(STORE.read_text()) if STORE.exists() else {}
        store[name] = new.tolist()
        STORE.write_text(json.dumps(store))
