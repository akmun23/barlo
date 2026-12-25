"""Reproduce the native observation-cache parity and step-time measurement.

Run with the same pinned Python agent and checkpoint, once per isolated wheel.
The record has every observation/legality array, ordered decision and info in
its digest. Replaying a fixed trace excludes model inference and hashing from
native step timing. No model or simulator is installed or modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np


def digest_arrays(h, *arrays):
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())


def digest_step(h, env, action, picks, info):
    digest_arrays(h, action, picks, env._obs, env._sel, env._masks, env._specs, env._hctx)
    for k in sorted(info):
        h.update(k.encode())
        digest_arrays(h, info[k])


def make_env(n, threads, hidden):
    from antezero_agent.env import DECKS, BalatroVecEnv, env_kwargs

    from barlo.eval import DEFAULTS

    opts = env_kwargs({**DEFAULTS, "obs_hide_face_down": hidden})
    env = BalatroVecEnv(n, threads=threads, **opts)
    for i in range(n):
        env.set_deck(i, DECKS[i % len(DECKS)], 8)
    return env


def native_hash():
    import antezero_sim

    package = Path(antezero_sim.__file__).parent
    libraries = [p for p in package.iterdir() if p.suffix in (".so", ".pyd")]
    if len(libraries) != 1:
        raise RuntimeError(f"expected a single native extension: {package}")
    return hashlib.sha256(libraries[0].read_bytes()).hexdigest()


def record(args):
    import torch
    from antezero_agent.models import load

    from barlo.cpu_eval import enable_cpu_eval_compaction, greedy_eval_step

    if args.games % 15:
        raise ValueError("use a complete set of 15 decks")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cpu")
    seeds = np.asarray([args.seed_base + i // 15 for i in range(args.games)], dtype=np.uint64)
    env = make_env(args.games, args.threads, not args.show_hidden)
    model, _ = load(args.model, env.groups, "cpu")
    model.float().eval()
    enable_cpu_eval_compaction(model, dev)
    pending = np.ones(args.games, bool)
    rows = [None] * args.games
    actions, card_picks = [], []
    h = hashlib.sha256()
    t0 = time.perf_counter()
    try:
        _, info = env.reset(seeds=seeds)
        digest_arrays(h, env._obs, env._sel, env._masks, env._specs, env._hctx)
        with torch.no_grad():
            for _ in range(3000):
                x = torch.from_numpy(np.concatenate([env._obs, env._sel], axis=1))
                mask = torch.from_numpy(info["action_mask"])
                spec = torch.from_numpy(info["sel_spec"]).long()
                ctx = info["hand_ctx"]
                a, p, v = greedy_eval_step(model, x, mask, spec, torch.from_numpy(ctx).long(), ctx)
                a = a.cpu().numpy().astype(np.int32)
                p = p.cpu().numpy().astype(np.int32)
                digest_arrays(h, v.cpu().numpy())
                actions.append(a)
                card_picks.append(p)
                _, _, term, trunc, info = env.step(a, p, reset_seeds=seeds)
                digest_step(h, env, a, p, info)
                if info["illegal"].any():
                    raise RuntimeError("policy proposed an illegal action")
                for i in np.flatnonzero(pending & (term | trunc)):
                    rows[i] = dict(seed=int(seeds[i]), deck=int(i % 15), won=bool(info["won"][i]),
                                   ante=int(info["ante"][i]), truncated=bool(trunc[i]), steps=int(info["steps"][i]))
                pending &= ~(term | trunc)
                if not pending.any():
                    break
        if pending.any():
            raise RuntimeError("unfinished evaluation")
    finally:
        env.close()
    if any(r["truncated"] for r in rows):
        raise RuntimeError("truncated evaluation")
    np.savez_compressed(args.trace, actions=np.stack(actions), picks=np.stack(card_picks), seeds=seeds,
                        hidden=not args.show_hidden)
    return dict(native=native_hash(), digest=h.hexdigest(), games=args.games, ticks=len(actions),
                wins=sum(r["won"] for r in rows), rows=rows, seconds=time.perf_counter()-t0)


def replay(args):
    with np.load(args.trace) as t:
        actions, picks, seeds, hidden = t["actions"], t["picks"], t["seeds"], bool(t["hidden"])
    env = make_env(len(seeds), args.threads, hidden)
    try:
        h = hashlib.sha256()
        _, _ = env.reset(seeds=seeds)
        digest_arrays(h, env._obs, env._sel, env._masks, env._specs, env._hctx)
        for a, p in zip(actions, picks, strict=True):
            _, _, _, _, info = env.step(a, p, reset_seeds=seeds)
            digest_step(h, env, a, p, info)
            if info["illegal"].any():
                raise RuntimeError("trace replay produced an illegal action")
        seconds = []
        for _ in range(args.reps):
            env.reset(seeds=seeds)
            start = time.perf_counter()
            for a, p in zip(actions, picks, strict=True):
                env.step(a, p, reset_seeds=seeds)
            seconds.append(time.perf_counter() - start)
        return dict(native=native_hash(), digest=h.hexdigest(), decisions=int(actions.size),
                    seconds=seconds, median_seconds=statistics.median(seconds))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--model", type=Path, required=True)
    rec.add_argument("--trace", type=Path, required=True)
    rec.add_argument("--games", type=int, default=30)
    rec.add_argument("--seed-base", type=int, default=84_210_000_000)
    rec.add_argument("--show-hidden", action="store_true")
    rep = sub.add_parser("replay")
    rep.add_argument("--trace", type=Path, required=True)
    rep.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(record(args) if args.command == "record" else replay(args)), flush=True)


if __name__ == "__main__":
    main()
