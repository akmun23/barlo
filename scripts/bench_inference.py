#!/usr/bin/env python3
"""Benchmark single-decision policy latency (forward pass + card picker).

Measures the model call only (observation already built), greedy, repeated on
the starting hand of a fixed seed. Run inside `.venv-azm`:

  .venv-azm/bin/python scripts/bench_inference.py --model barlo-green --device cpu
  .venv-azm/bin/python scripts/bench_inference.py --model barlo-green --device cuda
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="barlo-green")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    import torch
    from antezero_agent.env import BalatroEnv

    from barlo.play.runner import env_options, load_policy_for_env, resolve_model_path

    path, model_id, cfg_path, contract = resolve_model_path(args.model)
    env = BalatroEnv(**env_options(cfg_path))
    env.set_deck("b_green", 8)
    obs, info = env.reset(options={"seed_str": "32000000"})
    # advance to the first hand decision
    for _ in range(2):
        legal = np.flatnonzero(info["action_mask"])
        obs, _, term, trunc, info = env.step((int(legal[0]), ()))
        if term or trunc:
            break
    model, _, dev = load_policy_for_env(path, env, args.device)
    x = torch.from_numpy(np.concatenate([env.obs_buffer, obs["selection"]]).astype(np.float32)).unsqueeze(0).to(dev)
    mask = torch.from_numpy(np.asarray(info["action_mask"])).unsqueeze(0).to(dev)
    spec = torch.from_numpy(env.sel_specs()).unsqueeze(0).to(dev).long()
    hctx = env.hand_ctx()
    hctx_t = torch.from_numpy(hctx).unsqueeze(0).to(dev).long()
    hctx_np = np.asarray(hctx, dtype=np.int32)[None, :]

    def one() -> None:
        with torch.no_grad():
            model.act(x, mask, spec, hctx_t, hctx_np, amp=False, pick_fn=model.pick_cards, greedy=True)

    for _ in range(args.warmup):
        one()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        one()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    print(f"model={model_id} device={dev} iters={args.iters} contract={contract['obs_schema']}/{contract['action_schema']}/{contract['env_schema']} sim={contract['sim_commit'][:12]}")
    print(f"median={statistics.median(times):.2f} ms  mean={statistics.mean(times):.2f} ms  p95={sorted(times)[int(0.95 * len(times)) - 1]:.2f} ms")


if __name__ == "__main__":
    main()
