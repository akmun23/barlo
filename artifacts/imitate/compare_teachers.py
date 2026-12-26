"""Paired games of bootstrap teachers on the same seeds: reach and behaviour, no labels."""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from multiprocessing import get_context

import numpy as np

POLICIES = {"v1": "successor_bootstrap_teacher", "v2": "successor_bootstrap_v2", "own": None}
OWN_MODEL = "artifacts/imitate/own_successor.pt"


def chooser(name, groups):
    """(inputs, packet) -> actions, picks, whether the teacher had no scored reason."""
    if name != "own":
        policy = import_module(POLICIES[name])

        def heuristic(b, packet):
            a, p, decisions = policy.choose(*b, packet, policy.DEFAULT)
            return a, p, [d.evidence == "behavior-only-public-uncertain" for d in decisions]

        return heuristic
    from pathlib import Path

    import antezero_sim
    import torch
    from label_journal import sha
    from successor_actor import actor, load_successor, native_receipt_fields

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    receipt = native_receipt_fields(sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))))
    model = load_successor(OWN_MODEL, groups, antezero_sim, receipt, dev)[0].eval()

    @torch.no_grad()
    def learned(b, packet):
        a, p, *_ = actor(model, dev, *b, packet)
        return a.cpu().numpy().astype(np.int32), p.cpu().numpy().astype(np.int32), [False] * len(a)

    return learned


def play(job):
    """One process plays `todo` with one teacher; returns a row per game."""
    name, todo, slots = job
    import experiment_multihorizon as mh
    import successor_actor as exact
    from antezero_agent.env import BalatroVecEnv
    from mechanic_coverage_audit import family, group
    from nebula_loss_shop_teacher import public_build_item
    from successor_bootstrap_v2 import PLANETS

    names = exact.CANONICAL_ACTIONS
    n = min(slots, len(todo))
    env = BalatroVecEnv(n, threads=4 if name == "own" else 1, **exact.exact_options(mh.options()))
    choose = chooser(name, env.groups)
    core, seen = env._core, exact.Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    live, game, stats, rows = np.zeros(n, np.uint8), np.zeros(n, int), [None] * n, []
    queue = iter(range(len(todo)))

    def start(free):
        live[free] = 0
        fresh, seeds = np.zeros(n, np.uint8), np.zeros(n, np.uint64)
        for i, k in zip(free, queue):
            game[i], seeds[i], fresh[i] = k, todo[k][1], 1
            env.set_deck(int(i), todo[k][0], 8)
            stats[i] = collections.Counter()
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    try:
        start(np.arange(n))
        while live.any():
            on = np.flatnonzero(live)
            b = [z[on] for z in buf]
            a, p, unscored = choose(b, seen.rows(live, on))
            for j, i in enumerate(on):
                s, verb = stats[i], family(names[a[j]])
                s[verb] += 1
                s["unscored"] += unscored[j]
                item = public_build_item(b[0][j], int(a[j]))[0] or ""
                if verb in ("BUY", "BUY_USE", "PICK") and item.startswith("j_"):
                    s["got:" + item] += 1
                elif verb == "SELL_JOKER" and s["got:" + item]:
                    s["got:" + item] -= 1
                    s["joker_churn"] += 1
                offers = {public_build_item(b[0][j], int(q))[0] for q in np.flatnonzero(b[2][j]) if family(names[q]) == "PICK"}
                free = bool(offers & PLANETS)
                s["planet_offers"] += free
                s["planet_skips"] += free and verb != "PICK"
                s["cash"] = int(group(b[0][j], "scalars")[0, 12])
            act, picks = np.full(n, -1, np.int32), np.full_like(env._cards, -1)
            act[on], picks[on] = a, p
            info = core.step_active(act, picks, live, *buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal native decision")
            for i in on:
                stats[i]["blinds"] += int(info["blinds"][i])
            over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
            for i in over:
                row = {k: int(v) for k, v in stats[i].items() if not k.startswith("got:")}
                rows.append(dict(row, policy=name, deck=todo[game[i]][0], seed=todo[game[i]][1], ante=int(info["ante"][i]),
                                 won=int(info["won"][i]), truncated=int(info["truncated"][i])))
            if len(over):
                start(over)
    finally:
        env.close()
    return rows




def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=60)
    p.add_argument("--seed-base", type=int, default=90000000000)
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--out")
    args = p.parse_args()
    # Each worker is one process on one core; libraries read this on import.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    from harvest_coverage import DECKS
    todo = [(DECKS[i % len(DECKS)], args.seed_base + i) for i in range(args.games)]
    # The model shares one GPU batch; the CPU teachers are split over workers.
    size = {name: len(todo) if name == "own" else args.slots for name in args.policies}
    jobs = [(name, todo[k : k + size[name]], 128 if name == "own" else args.slots)
            for name in args.policies for k in range(0, len(todo), size[name])]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for f in as_completed([pool.submit(play, j) for j in jobs]):
            rows += f.result()
    if args.out:
        with open(args.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    by = {n: {r["seed"]: r for r in rows if r["policy"] == n} for n in args.policies}
    keys = ("won", "truncated", "blinds", "ante", "planet_offers", "planet_skips", "joker_churn", "REROLL", "BUY", "OPEN", "SKIP_BLIND", "unscored", "cash")
    for name, games in by.items():
        print(name, len(games), {k: round(float(np.mean([r.get(k, 0) for r in games.values()])), 3) for k in keys},
              "antes", dict(sorted(collections.Counter(r["ante"] for r in games.values()).items())))
    base = args.policies[0]
    for name in args.policies[1:]:
        d = np.array([by[name][s]["blinds"] - by[base][s]["blinds"] for s in by[base]])
        print(f"{name}-{base} blinds {d.mean():+.2f} +- {d.std(ddof=1) / len(d) ** .5:.2f}, better {(d > 0).sum()} worse {(d < 0).sum()}")


if __name__ == "__main__":
    main()
