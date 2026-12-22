r"""Evaluate a Barlo policy on literal or canonical seed panels.

Greedy play, no search, no hidden information, stopping at the ante-8 win
(``endless_ante=8``). Reports win rate with a 95% Wilson interval and mean
ante. Mirrors the observation/action layout of the AnteZero-master simulator.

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
    "reward_win_log": True,
    "reward_skip_deferred": True,
    "reward_money": False,
    "money_per_reward": 15.0,
    "reward_best_score": False,
    "reward_blind": 1.0,
    "reward_win": 10.0,
    "reward_deckfix": 0.0,
    "reorder_mask": False,
}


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

    try:
        import torch
        from antezero_agent.env import BalatroEnv, BalatroVecEnv, env_kwargs
        from antezero_agent.models import load as load_model
    except ImportError as exc:
        raise SystemExit(
            "The Barlo simulator backend is not installed. Run `bash scripts/setup_antezero_master.sh` "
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
    probe = BalatroEnv(**opts)
    model, mc = load_model(model_path, probe.groups, str(dev))
    model.eval()

    if args.seed_mode == "canonical":
        t0 = time.time()
        G = args.episodes
        E = min(args.batch, G)
        wins = 0
        antes: list[int] = []
        rows: list[dict] = []
        for start in range(0, G, E):
            n = min(E, G - start)
            env = BalatroVecEnv(n, threads=int(cfg.get("env_threads", 8)), **env_kwargs(opts_src))
            for i in range(n):
                env.set_deck(i, args.deck, args.stake)
            o, info = env.reset(seeds=np.arange(args.seed_base + start, args.seed_base + start + n, dtype=np.uint64))
            cur = np.arange(n)
            nxt = np.arange(n, 2 * n)
            queue = 2 * n
            rec: dict[int, dict] = {}
            left = n
            steps = 0
            while left > 0 and steps <= int(opts_src.get("max_steps", 3000)) + 10:
                x = torch.cat(
                    [
                        torch.from_numpy(np.ascontiguousarray(env.obs_buffer)).to(dev),
                        torch.from_numpy(np.ascontiguousarray(o["selection"])).to(dev),
                    ],
                    1,
                )
                mask = torch.from_numpy(np.ascontiguousarray(info["action_mask"])).to(dev)
                spec = torch.from_numpy(np.ascontiguousarray(info["sel_spec"])).to(dev).long()
                hctx = torch.from_numpy(np.ascontiguousarray(info["hand_ctx"])).to(dev)
                with torch.no_grad():
                    a, lp, val, pk, sp, pm = model.act(
                        x,
                        mask,
                        spec,
                        hctx,
                        info["hand_ctx"],
                        amp=(dev.type == "cuda" and bool(cfg.get("bf16", False))),
                        pick_fn=model.pick_cards,
                        greedy=True,
                    )
                apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
                o, _, term, trunc, info = env.step(
                    apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32), reset_seeds=args.seed_base + nxt
                )
                steps += 1
                fin = np.flatnonzero(term | trunc)
                for i in fin:
                    if cur[i] < n:
                        won = bool(info["won"][i])
                        ante = int(info["ante"][i] or 0)
                        rec[int(cur[i])] = {"won": won, "ante": ante, "steps": int(info["steps"][i]) if "steps" in info else steps}
                        left -= 1
                        wins += won
                        antes.append(ante)
                    cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            rows += [{"batch": start, "slot": k, **v} for k, v in rec.items()]
        n = len(antes)
        lo, hi = wilson(wins, n)
        out = {
            "model": str(model_path),
            "model_sha256": model_sha256,
            "contract": model_contract,
            "deck": args.deck,
            "stake": args.stake,
            "seed_base": args.seed_base,
            "seed_mode": "canonical",
            "episodes": n,
            "wins": wins,
            "win_rate": wins / max(1, n),
            "win_ci95": [lo, hi],
            "mean_ante": float(np.mean(antes)) if antes else 0.0,
            "ante_hist": {str(k): int(sum(1 for x in antes if x == k)) for k in sorted(set(antes))},
            "seconds": round(time.time() - t0, 1),
        }
        print(json.dumps(out, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps({**out, "rows": rows}, indent=1), encoding="utf-8")
        return

    seeds = [str(args.seed_base + i) for i in range(args.episodes)]
    results: dict[str, dict] = {}
    t0 = time.time()
    done = 0
    batch_size = min(args.batch, len(seeds))
    for start in range(0, len(seeds), batch_size):
        batch = seeds[start : start + batch_size]
        envs = []
        obs = []
        infos = []
        for s in batch:
            e = BalatroEnv(**opts)
            e.set_deck(args.deck, args.stake)
            o, info = e.reset(options={"seed_str": s})
            envs.append(e)
            obs.append(o)
            infos.append(info)
        active = list(range(len(envs)))
        steps = 0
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
            hctx_t = torch.from_numpy(np.stack(hctxs)).to(dev).long()
            hctx_n = np.stack(hctxs).astype(np.int32)
            with torch.no_grad():
                a, lp, val, pk, sp, pm = model.act(
                    x, mask, spec_t, hctx_t, hctx_n, amp=False, pick_fn=model.pick_cards, greedy=True
                )
            a = a.cpu().numpy()
            pk = pk.cpu().numpy()
            nxt = []
            for j, idx in enumerate(active):
                e = envs[idx]
                cards = [int(c) for c in pk[j] if int(c) >= 0]
                o, r, term, trunc, info = e.step((int(a[j]), cards))
                steps += 1
                if term or trunc:
                    s = batch[idx]
                    won = bool(info.get("won", False))
                    ante = int(info.get("ante", 0) or 0)
                    results[s] = {
                        "seed": s,
                        "won": won,
                        "ante": ante,
                        "steps": steps,
                        "trunc": bool(trunc),
                        "illegal": bool(info.get("illegal", False)),
                    }
                    done += 1
                else:
                    nxt.append(idx)
                    obs[idx] = o
                    infos[idx] = info
            active = nxt
        if start == 0 or done % 100 < batch_size:
            print("batch done", done, "/", len(seeds), "wins", sum(v["won"] for v in results.values()), "t", round(time.time() - t0, 1), flush=True)
    rows = list(results.values())
    n = len(rows)
    wins = sum(r["won"] for r in rows)
    lo, hi = wilson(wins, n)
    out = {
        "model": str(model_path),
        "model_sha256": model_sha256,
        "contract": model_contract,
        "deck": args.deck,
        "stake": args.stake,
        "seed_base": args.seed_base,
        "seed_mode": args.seed_mode,
        "episodes": n,
        "wins": wins,
        "win_rate": wins / max(1, n),
        "win_ci95": [lo, hi],
        "mean_ante": float(np.mean([r["ante"] for r in rows])) if rows else 0.0,
        "ante_hist": {str(k): sum(1 for r in rows if r["ante"] == k) for k in sorted(set(r["ante"] for r in rows))},
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "rows": rows}, indent=1), encoding="utf-8")
    if args.records:
        with open(args.records, "w", encoding="utf-8") as f:
            for r in sorted(rows, key=lambda r: r["seed"]):
                f.write(json.dumps(r) + "\n")
