"""Own-policy failure and control records from actual fresh Gold blind decisions."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv
from computed import Buffers, greedy, load_policy
from imitate import cool, gpu

BASE = Path("artifacts/imitate")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--balanced", type=int, default=300)
    p.add_argument("--black-extra", type=int, default=300)
    p.add_argument("--focus-decks", nargs="+", choices=DECKS, default=[])
    p.add_argument("--per-focus", type=int, default=200)
    p.add_argument("--ranker")
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed-base", type=int, default=73_000_000_000)
    p.add_argument("--out", default=str(BASE / "own_risk_harvest.jsonl.gz"))
    args = p.parse_args()
    if args.balanced % 15:
        raise ValueError("use equal deck counts")
    todo = [(DECKS[i % 15], args.seed_base + i // 15) for i in range(args.balanced)]
    todo.extend(("b_black", args.seed_base + 100000 + i) for i in range(args.black_extra))
    for j, deck in enumerate(args.focus_decks):
        todo.extend((deck, args.seed_base + 200000 + j * 10000 + k) for k in range(args.per_focus))
    ranker = None
    if args.ranker:
        from blind_ranker import BlindRanker

        ranker = BlindRanker(args.ranker)
    n = min(args.slots, len(todo))
    opts = {**mh.options(), "record": True}
    env = BalatroVecEnv(n, threads=6, **opts)
    core, seen = env._core, Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    model, _ = load_policy(str(BASE / "b_25_last.pt"), env.groups, "cpu")
    game, live, seeds = np.zeros(n, int), np.zeros(n, np.uint8), np.zeros(n, np.uint64)
    round_seen = np.full(n, -1, int)
    recent = [[] for _ in range(n)]
    cleared = [{} for _ in range(n)]
    queue = iter(range(len(todo)))
    completed = losses = roots = 0

    def refill(free):
        live[free] = 0
        fresh = np.zeros(n, np.uint8)
        for i, k in zip(free, queue):
            game[i], seeds[i], fresh[i] = k, todo[k][1], 1
            env.set_deck(int(i), todo[k][0], 8)
            recent[i], round_seen[i], cleared[i] = [], -1, {}
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp.gz")
    t0 = time.monotonic()
    cool()
    torch.set_num_threads(2)
    with gzip.open(tmp, "wt") as f, gpu(), torch.no_grad():
        model.to("cuda").eval()
        refill(np.arange(n))
        while live.any():
            on = np.flatnonzero(live)
            act, picks = np.full(n, -1, np.int32), np.full((n, 5), -1, np.int32)
            comp = seen.rows(live, on)
            if ranker is None:
                act[on], picks[on] = greedy([model], torch.device("cuda"), *(z[on] for z in buf), comp)
            else:
                decks = [DECKS.index(todo[int(game[i])][0]) for i in on]
                act[on], picks[on] = ranker.act(model, torch.device("cuda"), *(z[on] for z in buf), comp, decks)
            selected = []
            meta = {}
            for j, i in enumerate(on):
                if buf[0][i, 1] != 1:
                    continue
                round_id = int(buf[0][i, 11])
                if round_seen[i] != round_id:
                    if recent[i]:
                        previous = recent[i]
                        ante = previous[0]["ante"]
                        # Give each successfully cleared ante equal support, including games eventually lost.
                        cleared[i][ante] = [previous[0], previous[-1]] if len(previous) > 1 else [previous[0]]
                    recent[i], round_seen[i] = [], round_id
                name = ACTIONS[act[i]]
                if not (name.startswith("PLAY") or name == "DISCARD"):
                    continue
                hands = float(buf[0][i, 13])
                ds = float(buf[0][i, 14])
                mask = sum(1 << int(k) for k in picks[i] if k >= 0)
                plays, values = comp[2][j], comp[3][j]
                best = float(values[:, 1].max(initial=0))
                matches = np.flatnonzero(plays == mask)
                base_clear = float(values[matches[0], 1]) if name.startswith("PLAY") and len(matches) else None
                # Preserve actual ordered choices both before and near a terminal blind failure.
                # A candidate need not have an immediate-clear alternative; the teacher can search draws.
                selected.append(int(i))
                meta[i] = (hands, ds, best, base_clear, name, mask)
            if selected:
                scripts = core.recorded_scripts(selected)
                fps = core.policy_fingerprints(np.asarray(selected, np.int64), *buf)
                for i, script, fp in zip(selected, scripts, fps, strict=True):
                    hands, ds, best, bc, name, mask = meta[i]
                    d, seed = todo[game[i]]
                    row = dict(
                        deck=d,
                        seed=int(seed),
                        game=int(game[i]),
                        ante=int(buf[0][i, 10]),
                        round=int(buf[0][i, 11]),
                        family="risk",
                        script=script,
                        fingerprint=[int(v) for v in fp],
                        action=int(act[i]),
                        picks=[int(k) for k in picks[i] if k >= 0],
                        hands=hands,
                        discards=ds,
                        best_clear=best,
                        incumbent_clear=bc,
                        mask=mask,
                    )
                    # Keep first two decisions and most recent ten of each current blind.
                    keep = recent[i]
                    keep.append(row)
                    if len(keep) > 12:
                        del keep[2]
            info = core.step_active(act, picks, live, *buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal native action")
            over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
            for i in over:
                d, seed = todo[game[i]]
                outcome = dict(
                    won=bool(info["won"][i]),
                    ante=int(info["ante"][i]),
                    terminated=bool(info["terminated"][i]),
                    truncated=bool(info["truncated"][i]),
                )
                if outcome["terminated"]:
                    loss = not outcome["won"]
                    losses += loss
                    keep = recent[i]
                    # If terminal no blind roots were seen, do not fabricate one.
                    if keep:
                        if loss:
                            # Last decision, earliest decision, and last few actionable predecessors.
                            idx = list(
                                dict.fromkeys([len(keep) - 1, 0] + list(range(max(0, len(keep) - 5), len(keep) - 1)))
                            )
                        else:
                            idx = [len(keep) - 1]
                        for q in idx:
                            keep[q]["outcome"] = outcome
                        selected_roots = [keep[q] for q in idx]
                        if not loss:
                            cleared[i][keep[0]["ante"]] = [keep[0], keep[-1]] if len(keep) > 1 else [keep[0]]
                        control_roots = [
                            {**r, "outcome": outcome, "blind_cleared": True} for rs in cleared[i].values() for r in rs
                        ]
                        roots += len(selected_roots)
                        f.write(
                            json.dumps(
                                dict(
                                    deck=d,
                                    seed=int(seed),
                                    outcome=outcome,
                                    roots=selected_roots,
                                    cleared_roots=control_roots,
                                )
                            )
                            + "\n"
                        )
                completed += 1
            refill(over)
            if completed and completed % 100 < len(over):
                print(
                    json.dumps(dict(games=completed, losses=losses, roots=roots, seconds=time.monotonic() - t0)),
                    flush=True,
                )
    env.close()
    tmp.replace(dest)
    print(json.dumps(dict(games=completed, losses=losses, roots=roots, seconds=time.monotonic() - t0)), flush=True)


if __name__ == "__main__":
    main()
