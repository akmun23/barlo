"""Resumable native training games with action-opportunity coverage.

Record real public states for both actions the policy takes and less frequent
legal alternatives. Each completed game is committed durably before being
replaced; a pause or interruption only loses currently unfinished games.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import time
import zlib
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv
from blind_ranker import BlindRanker
from computed import Buffers, load_policy
from imitate import cool, gpu
from label_journal import PAUSE, sha
from own_terminal_teacher import BASE, MODEL

PHASES = (
    "blind",
    "hand",
    "cashout",
    "shop",
    "tarot_pack",
    "planet_pack",
    "spectral_pack",
    "standard_pack",
    "buffoon_pack",
)
FAMILIES = (
    "SELECT",
    "SKIP",
    "PLAY",
    "DISCARD",
    "BUY_USE",
    "BUY",
    "SELL",
    "REROLL",
    "REDEEM",
    "OPEN",
    "PICK",
    "USE_CONS",
    "REORDER",
    "END_SHOP",
)
ACTION_FAMILY = np.asarray([next((i for i, f in enumerate(FAMILIES) if a.startswith(f)), -1) for a in ACTIONS])
FAMILY_MASK = np.asarray([ACTION_FAMILY == i for i in range(len(FAMILIES))], np.uint8)


def record_shard(todo, db, group, model, ranker, slots):
    n = min(slots, len(todo))
    env = BalatroVecEnv(n, threads=6, **{**mh.options(), "record": True})
    core, seen = env._core, Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    roots = [[] for _ in range(n)]
    tags = [set() for _ in range(n)]
    game = np.zeros(n, int)
    live = np.zeros(n, np.uint8)
    seeds = np.zeros(n, np.uint64)
    queue = iter(range(len(todo)))
    completed = 0

    def start(free):
        live[free] = 0
        fresh = np.zeros(n, np.uint8)
        for i, k in zip(free, queue):
            game[i], seeds[i], fresh[i] = k, todo[k][1], 1
            env.set_deck(int(i), todo[k][0], 8)
            roots[i] = []
            tags[i] = set()
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    try:
        with gpu(), torch.no_grad():
            dev = torch.device("cuda")
            model.to(dev).eval()
            start(np.arange(n))
            try:
                while live.any():
                    on = np.flatnonzero(live)
                    b = [z[on] for z in buf]
                    comp = seen.rows(live, on)
                    decks = [DECKS.index(todo[game[i]][0]) for i in on]
                    a, p = ranker.act(model, dev, *b, comp, decks)
                    act = np.full(n, -1, np.int32)
                    picks = np.full((n, 5), -1, np.int32)
                    act[on] = a
                    picks[on] = p
                    avail = (b[2] @ FAMILY_MASK.T) > 0
                    selected = {}
                    for j, i in enumerate(on):
                        phase = int(np.argmax(b[0][j, :10]))
                        if phase >= len(PHASES):
                            continue
                        ante = min(8, max(1, int(b[0][j, 10])))
                        family = PHASES[phase]
                        # Record first actual opportunity for each action family,
                        # whether or not the current policy chooses it, per ante.
                        potential = {(ante, family, int(q)) for q in np.flatnonzero(avail[j])}
                        new = potential - tags[i]
                        if not new:
                            continue
                        tags[i].update(new)
                        selected[int(i)] = (ante, family, [FAMILIES[q] for _, _, q in sorted(new)])
                    if selected:
                        idx = list(selected)
                        scripts = core.recorded_scripts(idx)
                        fps = core.policy_fingerprints(np.asarray(idx, np.int64), *buf)
                        for i, s, fp in zip(idx, scripts, fps, strict=True):
                            ante, family, opportunities = selected[i]
                            deck, seed = todo[game[i]]
                            roots[i].append(
                                dict(
                                    deck=deck,
                                    seed=seed,
                                    ante=ante,
                                    family=family,
                                    opportunities=opportunities,
                                    script=s,
                                    fingerprint=[int(v) for v in fp],
                                    action=int(act[i]),
                                    picks=[int(c) for c in picks[i] if c >= 0],
                                )
                            )
                    info = core.step_active(act, picks, live, *buf)
                    if info["illegal"][on].any():
                        raise RuntimeError("illegal native decision")
                    over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                    if len(over):
                        scripts = core.recorded_scripts(over.tolist())
                        batch = []
                        for i, s in zip(over, scripts, strict=True):
                            deck, seed = todo[game[i]]
                            outcome = dict(
                                won=bool(info["won"][i]),
                                ante=int(info["ante"][i]),
                                terminated=bool(info["terminated"][i]),
                                truncated=bool(info["truncated"][i]),
                            )
                            for r in roots[i]:
                                r["outcome"] = outcome
                            payload = dict(deck=deck, seed=seed, outcome=outcome, final_script=s, roots=roots[i])
                            batch.append((group, deck, seed, zlib.compress(json.dumps(payload).encode(), 3)))
                            completed += 1
                        # One transaction over completed games; never replay completed games after interrupt.
                        with db:
                            db.executemany("INSERT OR REPLACE INTO games VALUES (?,?,?,?)", batch)
                        start(over)
            finally:
                model.to("cpu")
                torch.cuda.empty_cache()
    finally:
        env.close()
    return completed


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--games", type=int, default=3600)
    q.add_argument("--seed-base", type=int, default=77000000000)
    q.add_argument("--shard", type=int, default=150)
    q.add_argument("--ranker", default=str(BASE / "own_blind_ranker_extended_last.pt"))
    q.add_argument("--export-only", action="store_true")
    args = q.parse_args()
    if args.games % 15 or args.shard < 15:
        raise ValueError("use deck-balanced games and shards")
    t0 = time.monotonic()
    if not args.export_only:
        cool()
    torch.set_num_threads(2)
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    group = json.dumps(
        dict(base=args.seed_base, model=sha(MODEL), ranker=sha(args.ranker), native=sha(wheel), coverage_version=1),
        sort_keys=True,
    )
    path = BASE / "overnight_coverage.sqlite3"
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS games(run TEXT,deck TEXT,seed INTEGER,payload BLOB,PRIMARY KEY(run,deck,seed))"
    )
    todo = [(DECKS[i % 15], args.seed_base + i) for i in range(args.games)]
    done = set(db.execute("SELECT deck,seed FROM games WHERE run=?", (group,)))
    missing = [t for t in todo if t not in done]
    print(json.dumps(dict(resumed=len(done), total=len(todo))), flush=True)
    if not args.export_only:
        probe = BalatroVecEnv(1, threads=1, **mh.options())
        model, _ = load_policy(str(MODEL), probe.groups, "cpu")
        probe.close()
        ranker = BlindRanker(args.ranker)
        for start in range(0, len(missing), args.shard):
            while PAUSE.exists():
                time.sleep(2)
            shard = missing[start : start + args.shard]
            record_shard(shard, db, group, model, ranker, len(shard))
            done.update(shard)
            print(json.dumps(dict(games=len(done), total=len(todo), seconds=time.monotonic() - t0)), flush=True)
            time.sleep(0.5)
    dest = BASE / "overnight_coverage.jsonl.gz"
    tmp = dest.with_suffix(".tmp.gz")
    counts = {}
    expected = set(todo)
    with gzip.open(tmp, "wt") as f:
        for deck, seed, payload in db.execute(
            "SELECT deck,seed,payload FROM games WHERE run=? ORDER BY seed,deck", (group,)
        ):
            if (deck, seed) not in expected:
                continue
            raw = zlib.decompress(payload).decode()
            ep = json.loads(raw)
            for root in ep["roots"]:
                for k in root["opportunities"]:
                    counts[k] = counts.get(k, 0) + 1
            f.write(raw + "\n")
    tmp.replace(dest)
    db.close()
    print(json.dumps(dict(games=len(done), opportunity_roots=counts, seconds=time.monotonic() - t0)), flush=True)


if __name__ == "__main__":
    main()
