"""Harvest our selected local policy's exact native training starts and complete outcomes."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import Buffers, greedy, load_policy
from imitate import cool, gpu


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/imitate/b_25_last.pt")
    p.add_argument("--games", type=int, default=900)
    p.add_argument("--seed-base", type=int, default=69_000_000_000)
    p.add_argument("--out", default="artifacts/imitate/own_harvest_69000.jsonl.gz")
    args = p.parse_args()
    if args.games % len(DECKS):
        raise ValueError("use equal deck counts")
    cool()
    torch.set_num_threads(2)
    todo = [(DECKS[i % 15], args.seed_base + i // 15) for i in range(args.games)]
    n = min(448, len(todo))
    opts = {**mh.options(), "record": True}
    env = BalatroVecEnv(n, threads=6, **opts)
    core, seen = env._core, Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    model, config = load_policy(args.model, env.groups, "cpu")
    game, live, seeds = np.zeros(n, int), np.zeros(n, np.uint8), np.zeros(n, np.uint64)
    queue = iter(range(len(todo)))
    roots = [[] for _ in range(n)]
    tags = [set() for _ in range(n)]
    counts = np.zeros((15, 8), int)
    won_count = completed = 0

    def start(free):
        live[free] = 0
        fresh = np.zeros(n, np.uint8)
        for i, g in zip(free, queue):
            game[i], seeds[i], fresh[i] = g, todo[g][1], 1
            env.set_deck(int(i), todo[g][0], 8)
            roots[i], tags[i] = [], set()
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp.gz")
    t0 = time.monotonic()
    with gzip.open(tmp, "wt") as f, gpu(), torch.no_grad():
        model.to("cuda").eval()
        start(np.arange(n))
        while live.any():
            on = np.flatnonzero(live)
            act, picks = np.full(n, -1, np.int32), np.full((n, 5), -1, np.int32)
            comp = seen.rows(live, on)
            act[on], picks[on] = greedy([model], torch.device("cuda"), *(z[on] for z in buf), comp)
            selected = []
            for i in on:
                ante = min(8, max(1, int(buf[0][i, 10])))
                phase = "blind" if buf[0][i, 0] == 1 else "shop" if buf[0][i, 3] == 1 else None
                if phase is None or (ante, phase) in tags[i]:
                    continue
                tags[i].add((ante, phase))
                selected.append(int(i))
            if selected:
                scripts = core.recorded_scripts(selected)
                fp = core.policy_fingerprints(np.asarray(selected, np.int64), *buf)
                for i, script, fingerprint in zip(selected, scripts, fp, strict=True):
                    ante = min(8, max(1, int(buf[0][i, 10])))
                    d, seed = todo[game[i]]
                    phase = "blind" if buf[0][i, 0] == 1 else "shop"
                    root = dict(
                        deck=d,
                        seed=seed,
                        game=int(game[i]),
                        ante=ante,
                        family=phase,
                        script=script,
                        fingerprint=[int(v) for v in fingerprint],
                        action=int(act[i]),
                        picks=[int(c) for c in picks[i] if c >= 0],
                    )
                    roots[i].append(root)
            info = core.step_active(act, picks, live, *buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal native action")
            over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
            if len(over):
                final_scripts = core.recorded_scripts(over.tolist())
                for i, script in zip(over, final_scripts, strict=True):
                    d, seed = todo[game[i]]
                    outcome = dict(
                        won=bool(info["won"][i]),
                        ante=int(info["ante"][i]),
                        terminated=bool(info["terminated"][i]),
                        truncated=bool(info["truncated"][i]),
                    )
                    for root in roots[i]:
                        root["outcome"] = outcome
                        counts[DECKS.index(root["deck"]), root["ante"] - 1] += 1
                    f.write(
                        json.dumps(dict(deck=d, seed=seed, final_script=script, outcome=outcome, roots=roots[i])) + "\n"
                    )
                    completed += 1
                    won_count += outcome["won"]
                if completed % 100 < len(over):
                    print("progress", completed, "wins", won_count, round(time.monotonic() - t0, 1), flush=True)
                start(over)
        del model
        torch.cuda.empty_cache()
    env.close()
    tmp.replace(dest)
    print(
        json.dumps(
            dict(
                games=completed,
                wins=won_count,
                roots=int(counts.sum()),
                counts=counts.tolist(),
                seconds=time.monotonic() - t0,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
