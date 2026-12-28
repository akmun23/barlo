"""New Gold games of the strongest model with the judge, every move the likeliest one, written down like own_all so that the reviews can replay them.
usage: games.py OUTDIR FILES GAMES JUDGE:MARGIN   (seeds 356,000,000,000 + 1,000 x file; deck = seed % 15)"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import judge
import search_base as L

lb, exact = L.lb, L.exact
out = pathlib.Path(sys.argv[1])
files, games = range(*map(int, sys.argv[2].split("-"))), int(sys.argv[3])
assert games <= 1000
out.mkdir(exist_ok=True)
n = 300
rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
model = L.network(rec, "cuda")
J = judge.Judge(*sys.argv[4].split(":"))
env = L.BalatroVecEnv(n, threads=6, **exact.exact_options(L.research_options()))
core = env._core
buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
see = exact.Buffers(core, n)
begin = time.time()
with torch.inference_mode():
    for k in files:
        name = out / f"{k}.npz"
        first = 356_000_000_000 + 1000 * k
        if name.exists():
            continue
        live, job, todo, moves, won = (
            np.zeros(n, np.uint8),
            np.zeros(n, int),
            iter(range(games)),
            [[] for _ in range(games)],
            np.full(games, -1),
        )
        while True:
            fresh, seeds = np.zeros(n, np.uint8), np.zeros(n, np.uint64)
            for i, g in zip(np.flatnonzero(live == 0), todo):
                job[i] = g
                fresh[i] = 1
                seeds[i] = first + g
                env.set_deck(int(i), L.DECKS[(first + g) % 15], 8)
            if fresh.any():
                core.reset_active(seeds, fresh, *buf)
                live |= fresh
            if not live.any():
                break
            on = np.flatnonzero(live)
            try:
                packet = see.rows(live, on)
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                live[[int(x[0]) for x in e.details]] = 0
                continue
            b = [x[on] for x in buf]
            c = packet.device("cuda", b[4])
            legal, spec = torch.from_numpy(b[2]).cuda().bool(), torch.from_numpy(b[3]).cuda().long()
            o = exact.successor_forward(
                model,
                torch.from_numpy(np.concatenate(b[:2], 1)).cuda(),
                b[0],
                c,
                encoder_type=lb.HalfPrecision,
                amp=True,
            )
            a, p, *_ = exact.macros(model, o, c, legal, spec, b[4])
            a, p = a.cpu().numpy().copy(), p.cpu().numpy().astype(np.int32).copy()
            for j, x in J(model, b, packet, c, o, legal, spec, a, p).items():
                a[j], p[j] = x[1], x[2]
            for j, i in enumerate(on):
                moves[job[i]].append(np.r_[a[j], p[j]].astype(np.int16))
            acts, picks = np.full(n, -1, np.int32), np.full((n, exact.WIDTH), -1, np.int32)
            acts[on], picks[on] = a, p
            info = core.step_active(acts, picks, live, *buf)
            assert not info["illegal"][on].any()
            for i in on:
                if any(info[q][i] for q in L.BAD):
                    live[i] = 0
            for i, (w, _) in exact.successor_terminal_status(info, live):
                live[i] = 0
                won[job[i]] = w
        ok = np.flatnonzero(won >= 0)
        np.savez_compressed(
            name.with_suffix(".part.npz"),
            head=json.dumps(
                dict(model=L.MODEL_SHA, judge=J.name, native=rec["native"], stake=8, first=first, games=games)
            ),
            index=ok,
            n=np.array([len(moves[g]) for g in ok]),
            won=won[ok].astype(np.uint8),
            moves=np.concatenate([np.stack(moves[g]) for g in ok]),
        )
        name.with_suffix(".part.npz").replace(name)
        print(k, len(ok), "won", round(float(won[ok].mean()), 3), round(time.time() - begin), "s", flush=True)
