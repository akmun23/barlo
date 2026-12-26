r"""Evaluate a Barlo policy on literal or canonical seed panels.

Greedy play, no search, no hidden information, stopping at the ante-8 win
(``endless_ante=8``). Reports win rate with a 95% Wilson interval and mean
ante. Uses FP32 inference for both seed modes; every requested seed contributes
to the denominator, even if truncated or unfinished. Mirrors the observation/action layout of the AnteZero-master simulator.

Examples:
  barlo eval --model barlo-green --deck b_green --stake 8 \
    --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250
  barlo eval --model barlo-blue --deck b_blue --stake 8 \
    --seed-mode canonical --seed-base 3000000000 --episodes 1000 --batch 250
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .models.contracts import (
    BASELINE_CONTRACT,
    ContractError,
    ensure_supported_contract,
    validate_manifest,
)
from .models.registry import resolve_name

DEFAULTS = {
    "max_steps": 3000,
    "max_free_actions": 10,
    "endless_ante": 8,
    "disable_softlocks": True,
    "obs_hide_face_down": True,
    "win_log": True,
    "reward_skip_deferred": True,
    "reward_mode": "blinds",
    "money_per_reward": 15.0,
    "reward_blind": 1.0,
    "reward_win": 10.0,
    "reward_deckfix": 0.0,
    "reorder_mask": False,
}


def research_options():
    """Common native options for local research and testing."""
    from antezero_agent.env import env_kwargs

    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "models/barlo_general/config.json").read_text())
    return env_kwargs({**DEFAULTS, **config, "endless_ante": 8, "obs_hide_face_down": True})


def wilson(w: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, c - h), min(1.0, c + h)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_model(model: str, config: str | None) -> tuple[Path, Path | None, dict[str, Any], str]:
    p = Path(model).expanduser()
    if p.exists():
        if p.is_dir():
            p = p / "model.pt" if (p / "model.pt").exists() else p / "ckpt.pt"
        manifest_path = p.parent / "model.json"
        if manifest_path.is_file():
            try:
                contract = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, ContractError) as exc:
                raise ContractError(f"{manifest_path}: {exc}") from exc
        else:
            contract = copy.deepcopy(BASELINE_CONTRACT)
        ensure_supported_contract(contract)
        cfg = Path(config) if config else (p.parent / "config.json")
        return p, cfg if cfg.exists() else None, contract, _sha256_file(p)
    from .models.registry import download_model, get_entry, read_card_path

    name = resolve_name(model)
    entry = get_entry(name)
    ensure_supported_contract(entry.contract)
    path = download_model(name)
    cfg = Path(config) if config else read_card_path(name, "config")
    return path, cfg if cfg and cfg.exists() else None, entry.contract, entry.sha256


def _episode_record(seed: int, info: dict, terminated: bool, truncated: bool, steps: int, **extra) -> dict:
    dead_end = bool(info.get("dead_end", False))
    won = bool(info.get("won", False)) and terminated and not truncated and not dead_end
    outcome = (
        "truncated" if truncated else
        "dead_end" if dead_end else
        "won" if won else
        "lost" if terminated else "unfinished"
    )
    return {
        "seed": str(seed),
        "won": won,
        "ante": int(info.get("ante", 0) or 0),
        "steps": int(info.get("steps", steps)),
        "trunc": bool(truncated),
        "terminated": bool(terminated),
        "dead_end": dead_end,
        "illegal": bool(info.get("illegal", False)),
        "outcome": outcome,
        **extra,
    }


def _panel_stats(rows: list[dict], episodes: int, seed_base: int) -> dict:
    if [r["seed"] for r in rows] != [str(seed_base + i) for i in range(episodes)]:
        raise RuntimeError("evaluation did not record exactly one result per requested seed")
    wins = sum(r["won"] for r in rows)
    antes = [r["ante"] for r in rows]
    outcomes = {status: sum(r["outcome"] == status for r in rows)
                for status in ("won", "lost", "truncated", "dead_end", "unfinished")}
    lo, hi = wilson(wins, episodes)
    return {
        "episodes": episodes,
        "wins": wins,
        "win_rate": wins / episodes,
        "win_ci95": [lo, hi],
        "outcomes": outcomes,
        "softlocks_avoided": sum(r.get("softlocks_avoided", 0) for r in rows),
        "mean_ante": float(np.mean(antes)),
        "ante_hist": {str(k): antes.count(k) for k in sorted(set(antes))},
    }


def _canonical_panel(model, dev, opts, threads, deck, stake, seed_base, episodes, batch, max_steps):
    """Reuse completed vector slots on a deterministic, preassigned seed queue.

    Independent seed queues preserve the requested canonical panel regardless
    of episode length. As before, auto-reset padding is ignored.
    """
    import torch
    from antezero_agent.env import BalatroVecEnv

    from .cpu_eval import greedy_eval_step

    n = min(batch, episodes)
    queues = [range(i, episodes, n) for i in range(n)]
    cursor = np.zeros(n, dtype=np.int64)
    seeds = np.asarray([seed_base + q[0] for q in queues], dtype=np.uint64)
    reset = np.asarray([seed_base + q[min(1, len(q) - 1)] for q in queues], dtype=np.uint64)
    pending = np.ones(n, dtype=bool)
    steps = np.zeros(n, dtype=np.int64)
    softlocks = np.zeros(n, dtype=np.int64)
    rec = {}
    computed = useful = ticks = 0
    env = BalatroVecEnv(n, threads=threads, **opts)
    try:
        for i in range(n):
            env.set_deck(i, deck, stake)
        o, info = env.reset(seeds=seeds)
        while pending.any():
            if ticks >= max(map(len, queues)) * max_steps:
                raise RuntimeError("native episodes did not terminate within max_steps")
            useful += int(pending.sum())
            computed += n
            x = torch.cat([
                torch.from_numpy(np.ascontiguousarray(env.obs_buffer)).to(dev),
                torch.from_numpy(np.ascontiguousarray(o["selection"])).to(dev),
            ], 1)
            mask = torch.from_numpy(np.ascontiguousarray(info["action_mask"])).to(dev)
            spec = torch.from_numpy(np.ascontiguousarray(info["sel_spec"])).to(dev).long()
            hctx = torch.from_numpy(np.ascontiguousarray(info["hand_ctx"])).to(dev).long()
            a, pk, _ = greedy_eval_step(model, x, mask, spec, hctx, info["hand_ctx"])
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            o, _, term, trunc, info = env.step(
                apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32), reset_seeds=reset,
            )
            steps += pending
            softlocks += info["softlocks_avoided"] * pending
            for i in np.flatnonzero((term | trunc) & pending):
                j = queues[i][cursor[i]]
                item = {key: info[key][i] for key in ("won", "ante", "steps", "dead_end", "illegal")}
                rec[j] = _episode_record(
                    seed_base + j, item, bool(term[i]), bool(trunc[i]), int(steps[i]),
                    batch=(j // n) * n, slot=int(i), softlocks_avoided=int(softlocks[i]),
                )
                cursor[i] += 1
                steps[i] = softlocks[i] = 0
                if cursor[i] == len(queues[i]):
                    pending[i] = False
                else:
                    reset[i] = seed_base + queues[i][min(int(cursor[i]) + 1, len(queues[i]) - 1)]
            ticks += 1
    finally:
        env.close()
    return [rec[j] for j in range(episodes)], computed, useful


def _literal_panel(model, dev, opts, deck, stake, seed_base, episodes, batch, max_steps):
    """Run literal seeds with native resources released even on exceptions."""
    import torch
    from antezero_agent.env import BalatroEnv

    from .cpu_eval import greedy_eval_step

    seeds = [str(seed_base + i) for i in range(episodes)]
    results: dict[str, dict] = {}
    t0 = time.time()
    done = 0
    batch_size = min(batch, len(seeds))
    for start in range(0, len(seeds), batch_size):
        seed_batch = seeds[start : start + batch_size]
        envs = []
        obs = []
        infos = []
        closed = set()
        try:
            for s in seed_batch:
                e = BalatroEnv(**opts)
                envs.append(e)
                e.set_deck(deck, stake)
                o, info = e.reset(options={"seed_str": s})
                obs.append(o)
                infos.append(info)
            active = list(range(len(envs)))
            steps = [0] * len(envs)
            softlocks_avoided = [0] * len(envs)
            while active:
                xs = []
                masks = []
                specs = []
                hctxs = []
                for idx in active:
                    e = envs[idx]
                    o = obs[idx]
                    info = infos[idx]
                    xs.append(np.concatenate([e.obs_buffer, o["selection"]]))
                    masks.append(info["action_mask"])
                    specs.append(e.sel_specs())
                    hctxs.append(e.hand_ctx())
                x = torch.from_numpy(np.stack(xs)).to(dev)
                mask = torch.from_numpy(np.stack(masks)).to(dev)
                spec_t = torch.from_numpy(np.stack(specs)).to(dev).long()
                hctx_n = np.asarray(hctxs, dtype=np.int32)
                hctx_t = torch.from_numpy(hctx_n).to(dev).long()
                a, pk, _ = greedy_eval_step(model, x, mask, spec_t, hctx_t, hctx_n)
                a = a.cpu().numpy()
                pk = pk.cpu().numpy()
                nxt = []
                for j, idx in enumerate(active):
                    e = envs[idx]
                    cards = [int(c) for c in pk[j] if int(c) >= 0]
                    o, r, term, trunc, info = e.step((int(a[j]), cards))
                    steps[idx] += 1
                    softlocks_avoided[idx] += int(info["softlocks_avoided"])
                    if term or trunc or steps[idx] >= max_steps:
                        s = seed_batch[idx]
                        results[s] = _episode_record(int(s), info, bool(term), bool(trunc), steps[idx],
                                                     softlocks_avoided=softlocks_avoided[idx])
                        e.close()
                        closed.add(idx)
                        done += 1
                    else:
                        nxt.append(idx)
                        obs[idx] = o
                        infos[idx] = info
                active = nxt
        finally:
            for idx, env in enumerate(envs):
                if idx not in closed:
                    env.close()
        if start == 0 or done % 100 < batch_size:
            print("batch done", done, "/", len(seeds), "wins", sum(v["won"] for v in results.values()), "t", round(time.time() - t0, 1), flush=True)
    rows = [results[s] for s in seeds]
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="registry id/name, or path to model.pt")
    ap.add_argument("--config", default=None, help="run config.json for env options")
    ap.add_argument("--deck", default="b_green", help="deck key or name (b_green, green, ...)")
    ap.add_argument("--stake", default="8", help="1-8 or stake name (gold, ...)")
    ap.add_argument("--seed-base", type=int, default=32000000)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed-mode", choices=["numeric", "canonical"], default="numeric")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, ...")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--records", default=None)
    args = ap.parse_args(argv)
    if args.episodes < 1 or args.batch < 1:
        ap.error("--episodes and --batch must be positive")
    if args.seed_mode == "canonical" and not 0 <= args.seed_base <= 2**64 - args.episodes:
        ap.error("canonical seed panel must fit in uint64")

    try:
        import torch
        from antezero_agent.env import BalatroEnv, env_kwargs
        from antezero_agent.models import load as load_model
    except ImportError as exc:
        raise SystemExit(
            "The Barlo simulator backend is not installed. Run `./setup.sh` "
            "and use `.venv-azm/bin/barlo eval ...`."
        ) from exc

    from .play.runner import normalize_deck, normalize_stake

    args.deck = normalize_deck(args.deck)
    args.stake = normalize_stake(args.stake)
    model_path, cfg_path, model_contract, model_sha256 = _resolve_model(args.model, args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {}
    opts_src = {**DEFAULTS, **cfg}
    opts_src["endless_ante"] = 8
    opts = env_kwargs(opts_src)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    # Evaluation evidence must use FP32 independently of the training precision.
    torch.set_float32_matmul_precision("highest")
    if dev.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    probe = BalatroEnv(**opts)
    try:
        model, _ = load_model(model_path, probe.groups, str(dev))
    finally:
        probe.close()
    model.float().eval()
    from .cpu_eval import enable_cpu_eval_compaction
    enable_cpu_eval_compaction(model, dev)
    max_steps = int(opts_src["max_steps"])
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    if args.seed_mode == "canonical":
        t0 = time.time()
        rows, computed_rows, useful_rows = _canonical_panel(
            model, dev, opts, int(cfg.get("env_threads", 8)), args.deck, args.stake,
            args.seed_base, args.episodes, args.batch, max_steps,
        )
    else:
        computed_rows = useful_rows = None
        t0 = time.time()
        rows = _literal_panel(
            model, dev, opts, args.deck, args.stake,
            args.seed_base, args.episodes, args.batch, max_steps,
        )
    out = {
        "model": str(model_path),
        "model_sha256": model_sha256,
        "contract": model_contract,
        "deck": args.deck,
        "stake": args.stake,
        "seed_base": args.seed_base,
        "seed_mode": args.seed_mode,
        "precision": "fp32",
        "eval_protocol": "canonical-refill-v1" if args.seed_mode == "canonical" else "literal-batched-v1",
        "device": str(dev),
        "batch": args.batch,
        "max_steps": max_steps,
        "disable_softlocks": bool(opts_src["disable_softlocks"]),
        **_panel_stats(rows, args.episodes, args.seed_base),
        "seconds": round(time.time() - t0, 1),
    }
    if computed_rows is not None:
        out.update(computed_rows=computed_rows, useful_rows=useful_rows)
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "rows": rows}, indent=1), encoding="utf-8")
    if args.records:
        with open(args.records, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
