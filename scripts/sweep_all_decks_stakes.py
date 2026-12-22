#!/usr/bin/env python3
"""Sweep a Barlo policy across every deck and stake and render a win-rate matrix.

Runs ``barlo eval`` once per (deck, stake) cell using literal numeric seeds
(``--seed-mode numeric``) on a fresh panel, aggregates the per-cell JSONs, and
writes ``summary.json``, ``summary.md`` and a matrix table. Use ``--workers``
to run cells in parallel (each worker uses the GPU/CPU independently).

Example:
  .venv-azm/bin/python scripts/sweep_all_decks_stakes.py \
    --model barlo-general --episodes 50 --seed-base 50000000 \
    --out-dir artifacts/sweep_general --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
from pathlib import Path

DECKS = [
    ("red", "b_red"),
    ("blue", "b_blue"),
    ("yellow", "b_yellow"),
    ("green", "b_green"),
    ("black", "b_black"),
    ("magic", "b_magic"),
    ("nebula", "b_nebula"),
    ("ghost", "b_ghost"),
    ("abandoned", "b_abandoned"),
    ("checkered", "b_checkered"),
    ("zodiac", "b_zodiac"),
    ("painted", "b_painted"),
    ("anaglyph", "b_anaglyph"),
    ("plasma", "b_plasma"),
    ("erratic", "b_erratic"),
]
STAKES = [
    ("white", 1),
    ("red", 2),
    ("green", 3),
    ("black", 4),
    ("blue", 5),
    ("purple", 6),
    ("orange", 7),
    ("gold", 8),
]


def wilson(w: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, c - h), min(1.0, c + h)


def run_cell(args_tuple) -> dict:
    cell, cell_args = args_tuple
    deck_name, deck_key, stake_name, stake = cell
    out_file = Path(cell_args["out_dir"]) / f"{deck_key}_s{stake}.json"
    if out_file.exists() and cell_args["skip_existing"]:
        data = json.loads(out_file.read_text(encoding="utf-8"))
        data.pop("rows", None)
        return data
    cmd = [
        cell_args["python"],
        "-m",
        "barlo.cli",
        "eval",
        "--model",
        cell_args["model"],
        "--deck",
        deck_key,
        "--stake",
        str(stake),
        "--seed-mode",
        "numeric",
        "--seed-base",
        str(cell_args["seed_base"]),
        "--episodes",
        str(cell_args["episodes"]),
        "--batch",
        str(cell_args["batch"]),
        "--device",
        cell_args["device"],
        "--out",
        str(out_file),
    ]
    if cell_args.get("config"):
        cmd += ["--config", cell_args["config"]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "deck": deck_key,
            "stake": stake,
            "error": (proc.stderr or proc.stdout)[-2000:],
        }
    data = json.loads(out_file.read_text(encoding="utf-8"))
    # Strip per-episode rows for the compact summary.
    data.pop("rows", None)
    data.update({"deck_name": deck_name, "stake_name": stake_name, "artifact": out_file.name})
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-base", type=int, default=50_000_000)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--decks", default="all", help="'all' or comma-separated deck keys")
    ap.add_argument("--stakes", default="all", help="'all' or comma-separated stake numbers/names")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decks = DECKS
    if args.decks != "all":
        want = {d.strip() for d in args.decks.split(",")}
        decks = [d for d in DECKS if d[0] in want or d[1] in want]
    stakes = STAKES
    if args.stakes != "all":
        want = {s.strip().lower() for s in args.stakes.split(",")}
        stakes = [s for s in STAKES if s[0] in want or str(s[1]) in want]
    cells = [(dn, dk, sn, s) for dn, dk in decks for sn, s in stakes]
    batch = args.batch or args.episodes
    cell_args = {
        "model": args.model,
        "config": args.config,
        "episodes": args.episodes,
        "seed_base": args.seed_base,
        "batch": batch,
        "device": args.device,
        "python": args.python,
        "out_dir": str(out_dir),
        "skip_existing": args.skip_existing,
    }
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, res in enumerate(pool.map(run_cell, [(c, cell_args) for c in cells]), 1):
            tag = f"{res.get('deck')} s{res.get('stake')}"
            if "error" in res:
                print(f"[{i}/{len(cells)}] {tag}: ERROR {res['error'][:200]}", flush=True)
            else:
                print(
                    f"[{i}/{len(cells)}] {tag}: {res['wins']}/{res['episodes']} = {100 * res['win_rate']:.1f}%",
                    flush=True,
                )
            results.append(res)

    ok = [r for r in results if "error" not in r]
    first = ok[0] if ok else {}
    summary = {
        "model": args.model,
        "model_sha256": first.get("model_sha256"),
        "contract": first.get("contract"),
        "episodes_per_cell": args.episodes,
        "seed_base": args.seed_base,
        "seed_mode": "numeric",
        "cells": sorted(ok, key=lambda r: (r["deck"], r["stake"])),
        "errors": [r for r in results if "error" in r],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    by_cell = {(r["deck"], r["stake"]): r for r in ok}
    lines = [
        f"# Deck x stake sweep — {args.model}",
        "",
        f"{args.episodes} literal numeric seeds per cell (seed base {args.seed_base}), greedy, no search, Gold-stake stop at ante 8.",
        "",
        "| Deck | " + " | ".join(sn.title() for sn, _ in stakes) + " | Avg |",
        "|---|" + "---|" * (len(stakes) + 1),
    ]
    for dn, dk in decks:
        row = []
        vals = []
        for sn, s in stakes:
            r = by_cell.get((dk, s))
            if r:
                row.append(f"{100 * r['win_rate']:.0f}%")
                vals.append(r["win_rate"])
            else:
                row.append("—")
        avg = f"{100 * sum(vals) / len(vals):.1f}%" if vals else "—"
        lines.append(f"| {dn.title()} | " + " | ".join(row) + f" | {avg} |")
    if len(stakes) > 1:
        avg_row = []
        all_vals = []
        for sn, s in stakes:
            vals = [by_cell[(dk, s)]["win_rate"] for _, dk in decks if (dk, s) in by_cell]
            all_vals += vals
            avg_row.append(f"{100 * sum(vals) / len(vals):.1f}%" if vals else "—")
        lines.append("| **All decks** | " + " | ".join(avg_row) + f" | **{100 * sum(all_vals) / len(all_vals):.1f}%** |" if all_vals else "")
    lines += ["", "Per-cell raw results and Wilson intervals are in `summary.json` and the individual JSON files."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
