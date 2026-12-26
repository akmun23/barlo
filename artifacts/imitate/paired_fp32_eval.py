"""Fresh, checkpointed paired FP32 Gold panel for the current own incumbent.

Both policies see identical deck/seed keys, with no BF16 batch-composition
confound. Each complete balanced chunk is committed before yielding the GPU.
The selected checkpoints are immutable and the panel is never training data.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import time
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from blind_ranker import BlindRanker
from computed import load_policy
from fresh_eval import games, sha, summary
from imitate import cool, gpu

OUT = Path("artifacts/imitate")


def panel(seed_base, n, decks=DECKS):
    decks = list(decks)
    if not decks or len(set(decks)) != len(decks) or any(d not in DECKS for d in decks) or n <= 0 or n % len(decks):
        raise ValueError("the panel must cover distinct selected decks equally")
    return [(decks[i % len(decks)], seed_base + i // len(decks)) for i in range(n)]


def paired_eval(args):
    decks = args.decks or DECKS
    todo = panel(args.seed_base, args.games, decks)
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    meta = {
        "seed_base": args.seed_base,
        "games": args.games,
        "stake": 8,
        "precision": "FP32",
        "model_sha": sha(args.model),
        "ranker_sha": sha(args.ranker),
        "native_sha": sha(wheel),
        "chunk": 150 // len(decks) * len(decks),
        "slots": args.slots,
        "torch": str(torch.__version__),
    }
    device = torch.device(args.device)
    if device.type != "cuda":
        meta["device"] = device.type
    if list(decks) != list(DECKS):
        meta["decks"] = list(decks)
    if args.base_ranker:
        meta["base_ranker_sha"] = sha(args.base_ranker)
    if args.candidate_model:
        meta["candidate_model_sha"] = sha(args.candidate_model)
    db = sqlite3.connect(OUT / "paired_fp32_eval.sqlite3", timeout=60)
    db.execute("pragma journal_mode=WAL")
    db.execute("pragma synchronous=FULL")
    db.execute("create table if not exists panels (key text primary key, metadata text not null)")
    db.execute(
        "create table if not exists chunks (key text, phase text, batch integer, result text, primary key(key,phase,batch))"
    )
    key = str(args.seed_base)
    with db:
        db.execute("insert or ignore into panels values (?,?)", (key, json.dumps(meta, sort_keys=True)))
        if json.loads(db.execute("select metadata from panels where key=?", (key,)).fetchone()[0]) != meta:
            raise ValueError("this held-out seed panel already belongs to different artifacts")
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    model, _ = load_policy(args.model, probe.groups, "cpu")
    candidate = load_policy(args.candidate_model, probe.groups, "cpu")[0] if args.candidate_model else model
    probe.close()
    model.eval_fp32 = candidate.eval_fp32 = True
    if device.type == "cuda":
        cool()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    try:
        # Alternate within each batch to reduce thermal/setup drift.
        for b, i in enumerate(range(0, len(todo), meta["chunk"])):
            if (OUT / "pause_labeling").exists():
                while (OUT / "pause_labeling").exists():
                    time.sleep(2)
            for phase in ("base", "rescue") if b % 2 == 0 else ("rescue", "base"):
                if db.execute("select 1 from chunks where key=? and phase=? and batch=?", (key, phase, b)).fetchone():
                    continue
                chosen = model if phase == "base" else candidate
                ranker_path = args.base_ranker if phase == "base" else args.ranker
                ranker = BlindRanker(ranker_path) if ranker_path else None
                with gpu() if device.type == "cuda" else contextlib.nullcontext():
                    chosen.to(device).eval()
                    rows = games(chosen, todo[i : i + meta["chunk"]], device, args.slots, ranker=ranker)
                    chosen.to("cpu")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if any(r["truncated"] or not r["terminated"] for r in rows):
                    raise RuntimeError("unresolved game in validation panel")
                with db:
                    db.execute("insert into chunks values (?,?,?,?)", (key, phase, b, json.dumps(rows)))
                print(
                    json.dumps(
                        {
                            "phase": phase,
                            "games": min(i + meta["chunk"], len(todo)),
                            "seconds": time.monotonic() - start,
                        }
                    ),
                    flush=True,
                )
        rows = {
            phase: [
                r
                for (v,) in db.execute("select result from chunks where key=? and phase=? order by batch", (key, phase))
                for r in json.loads(v)
            ]
            for phase in ("base", "rescue")
        }
    finally:
        db.close()
    for phase in rows:
        if [(r["deck"], r["seed"]) for r in rows[phase]] != todo:
            raise RuntimeError("invalid paired identity")
    a, b = (np.array([r["won"] for r in rows[phase]], bool) for phase in ("base", "rescue"))
    gain, harm = int((~a & b).sum()), int((a & ~b).sum())
    # Source seeds cluster the deck variants.
    diff = (b.astype(float) - a).reshape(-1, len(decks)).mean(1)
    rng = np.random.default_rng(8145)
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    report = {
        "meta": meta,
        "summary": {k: summary(v) for k, v in rows.items()},
        "gains": gain,
        "harms": harm,
        "delta_pp": float(100 * (b.mean() - a.mean())),
        "cluster_ci_pp": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
        "rows": rows,
    }
    dest = OUT / f"paired_fp32_{key}.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report))
    temp.replace(dest)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(OUT / "b_25_last.pt"))
    parser.add_argument("--ranker", default=str(OUT / "own_blind_ranker_extended_last.pt"))
    parser.add_argument("--candidate-model")
    parser.add_argument("--base-ranker")
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--games", type=int, default=1800)
    parser.add_argument("--slots", type=int, default=150)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--decks", nargs="+", choices=DECKS, help="predeclared specialist confirmation panel; default all decks"
    )
    paired_eval(parser.parse_args())


if __name__ == "__main__":
    main()
