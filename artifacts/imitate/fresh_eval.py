"""Fresh paired Gold evaluation for our locally trained checkpoints. Research only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import Buffers, greedy, load_policy
from imitate import cool, gpu

OUT = Path("artifacts/imitate")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def games(model, todo, dev, slots=448, threads=8, ranker=None, dual_sort=False):
    n = min(slots, len(todo))
    env = BalatroVecEnv(n, threads=threads, **mh.options())
    core, seen = env._core, Buffers(env._core, n, direct=hasattr(getattr(model, "computed", None), "direct"))
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    res = {}
    game = np.zeros(n, int)
    live = np.zeros(n, np.uint8)
    seeds = np.zeros(n, np.uint64)
    queue = iter(range(len(todo)))
    need = hasattr(model, "computed")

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
    tick = time.monotonic()
    report_at = 100
    looks = 0
    while live.any():
        on = np.flatnonzero(live)
        act = np.full(n, -1, np.int32)
        picks = np.full((n, 5), -1, np.int32)
        if dual_sort:
            looks += int(np.count_nonzero(core.acquire_sort_evidence(live)))
        comp = seen.rows(live, on) if need else [z[on] for z in seen.all]
        if ranker is None:
            act[on], picks[on] = greedy([model], dev, *(z[on] for z in buf), comp)
        else:
            decks = [DECKS.index(todo[int(game[i])][0]) for i in on]
            if hasattr(ranker, "native_context"):
                ranker.native_context(core, on)
            act[on], picks[on] = ranker.act(model, dev, *(z[on] for z in buf), comp, decks)
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("illegal action in held-out evaluation")
        over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
        for i in over:
            idx = int(game[i])
            res[idx] = dict(
                deck=todo[idx][0],
                seed=int(todo[idx][1]),
                won=bool(info["won"][i]),
                ante=min(8, int(info["ante"][i])),
                terminated=bool(info["terminated"][i]),
                truncated=bool(info["truncated"][i]),
                steps=int(info["steps"][i]),
            )
        start(over)
        if len(res) >= report_at:
            print("progress", len(res), "of", len(todo), "seconds", round(time.monotonic() - tick, 1), flush=True)
            report_at += 100
    env.close()
    if dual_sort:
        print(json.dumps(dict(dual_sort_acquisitions=looks)), flush=True)
    return [res[g] for g in range(len(todo))]


def summary(rows):
    by_deck = {}
    for d in DECKS:
        r = [x for x in rows if x["deck"] == d]
        reached, cleared = [], []
        for a in range(1, 9):
            reached.append(
                sum(x["ante"] > a or (x["ante"] == a and x["terminated"]) or (a == 8 and x["won"]) for x in r)
            )
            cleared.append(sum(x["ante"] > a or (a == 8 and x["won"]) for x in r))
        by_deck[d] = dict(
            games=len(r),
            wins=sum(x["won"] for x in r),
            reached=reached,
            cleared=cleared,
            truncated=sum(x["truncated"] for x in r),
        )
    return dict(
        games=len(rows),
        wins=sum(x["won"] for x in rows),
        mean_ante=float(np.mean([x["ante"] for x in rows])),
        truncated=sum(x["truncated"] for x in rows),
        by_deck=by_deck,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--games", type=int, default=900)
    p.add_argument("--seed-base", type=int, default=68_250_000_000)
    p.add_argument("--slots", type=int, default=448)
    p.add_argument("--out", default="fresh_68250.json")
    p.add_argument("--deck", choices=DECKS, default=None)
    p.add_argument("--ranker", default=None)
    p.add_argument("--dual-sort", action="store_true")
    args = p.parse_args()
    decks = [args.deck] if args.deck else DECKS
    if args.games % len(decks):
        raise ValueError("use equal deck counts")
    cool()
    torch.set_num_threads(2)
    todo = [(decks[i % len(decks)], args.seed_base + i // len(decks)) for i in range(args.games)]
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    groups = probe.groups
    probe.close()
    dest = OUT / args.out
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    meta = dict(
        seed_base=args.seed_base,
        games=args.games,
        stake=8,
        native_sha=sha(wheel),
        evaluation="research computed-input contract, BF16 policy, full Gold validation",
    )
    if args.deck:
        meta["deck"] = args.deck
    if args.ranker:
        meta["ranker_sha"] = sha(args.ranker)
    if args.dual_sort:
        meta["dual_sort"] = True
    results = json.loads(dest.read_text()) if dest.exists() else dict(meta=meta, policies={})
    if results["meta"] != meta:
        raise ValueError("existing results use a different panel or native simulator")
    for path in args.models:
        if path in results["policies"]:
            if results["policies"][path]["sha"] != sha(path):
                raise ValueError("checkpoint changed")
            continue
        model, config = load_policy(path, groups, "cpu")
        with gpu():
            t0 = time.perf_counter()
            model.to("cuda").eval()
            ranker = None
            if args.ranker:
                from blind_ranker import BlindRanker

                ranker = BlindRanker(args.ranker)
            rows = games(model, todo, torch.device("cuda"), args.slots, ranker=ranker, dual_sort=args.dual_sort)
            del model
            torch.cuda.empty_cache()
        result = dict(sha=sha(path), config=config, summary=summary(rows), rows=rows, seconds=time.perf_counter() - t0)
        if args.ranker:
            result["ranker_changes"] = ranker.changed
            result["ranker_opportunities"] = ranker.eligible
        results["policies"][path] = result
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        print(path, json.dumps(result["summary"]), "seconds", round(result["seconds"]), flush=True)


if __name__ == "__main__":
    main()
