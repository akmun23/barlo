"""Evaluate one AnteZero-master checkpoint across all 15 decks on one fresh seed panel.

Runs ``barlo eval`` once per deck (using the current Python
interpreter, so invoke this script with the `.venv-azm` Python), then aggregates
the per-deck JSONs into ``summary.json`` and ``summary.md`` with Wilson CIs,
mean ante, and the pooled all-deck win rate.

Example:
  .venv-azm/bin/python scripts/all_decks_eval.py \
    --model models/barlo_general/model.pt \
    --config models/barlo_green/config.json \
    --episodes 500 --seed-base 2000000000 --seed-mode canonical --batch 250 \
    --out-dir artifacts/all_decks_2b500

Use --decks to restrict to a subset (comma-separated keys, e.g. b_black,b_plasma),
--skip-existing to resume, or --aggregate-only to rebuild the summary from
existing per-deck JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

DECKS = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
]


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z / d) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, c - h), min(1.0, c + h)


def resolve_decks(spec: str) -> list[str]:
    if spec.strip().lower() == "all":
        return list(DECKS)
    decks = [d.strip() for d in spec.split(",") if d.strip()]
    unknown = [d for d in decks if d not in DECKS]
    if unknown:
        raise SystemExit(f"unknown deck(s): {unknown}; valid: {', '.join(DECKS)}")
    return decks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None, help="run config.json passed to barlo eval")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=2_000_000_000)
    ap.add_argument("--seed-mode", choices=["canonical", "numeric"], default="canonical")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--decks", default="all", help="'all' or comma-separated deck keys")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--eval-script", help="optional per-deck evaluator (e.g. the private stock evaluator)")
    ap.add_argument("--fp32", action="store_true", help="request full precision from the explicit evaluator")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.fp32 and not args.eval_script:
        ap.error("--fp32 requires an explicit evaluator supporting that flag")
    evaluator = [args.eval_script] if args.eval_script else ["-c", "from barlo.eval import main; main()"]
    decks = resolve_decks(args.decks)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for deck in decks:
        out_path = out_dir / f"{deck}_{args.seed_mode}_{args.seed_base}_{args.episodes}.json"
        if args.aggregate_only or (args.skip_existing and out_path.exists()):
            continue
        cmd = [
            args.python,
            *evaluator,
            "--model",
            args.model,
            "--deck",
            deck,
            "--stake",
            str(args.stake),
            "--episodes",
            str(args.episodes),
            "--seed-base",
            str(args.seed_base),
            "--seed-mode",
            args.seed_mode,
            "--batch",
            str(args.batch),
            "--device",
            args.device,
            "--out",
            str(out_path),
        ]
        if args.config:
            cmd += ["--config", args.config]
        if args.fp32:
            cmd += ["--fp32"]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    rows = []
    missing = []
    model_sha256 = None
    contract = None
    for deck in decks:
        out_path = out_dir / f"{deck}_{args.seed_mode}_{args.seed_base}_{args.episodes}.json"
        if not out_path.exists():
            missing.append(deck)
            continue
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if model_sha256 is None:
            model_sha256 = data.get("model_sha256")
            contract = data.get("contract")
        n = int(data.get("episodes", 0))
        w = int(data.get("wins", 0))
        lo, hi = wilson(w, n)
        rows.append(
            {
                "deck": deck,
                "episodes": n,
                "wins": w,
                "win_rate": w / n if n else 0.0,
                "win_ci95": [lo, hi],
                "mean_ante": float(data.get("mean_ante", 0.0)),
                "artifact": str(out_path),
            }
        )

    total_n = sum(r["episodes"] for r in rows)
    total_w = sum(r["wins"] for r in rows)
    lo, hi = wilson(total_w, total_n)
    summary = {
        "model": args.model,
        "model_sha256": model_sha256,
        "contract": contract,
        "config": args.config,
        "stake": args.stake,
        "seed_mode": args.seed_mode,
        "seed_base": args.seed_base,
        "episodes_per_deck": args.episodes,
        "tag": args.tag,
        "decks": rows,
        "missing": missing,
        "pooled": {
            "episodes": total_n,
            "wins": total_w,
            "win_rate": total_w / total_n if total_n else 0.0,
            "win_ci95": [lo, hi],
            "mean_ante": (
                sum(r["mean_ante"] * r["episodes"] for r in rows) / total_n
                if total_n
                else 0.0
            ),
            "n_decks": len(rows),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    lines = [
        f"# All-decks eval: {Path(args.model).name}",
        "",
        (
            f"- stake {args.stake}, seed_mode {args.seed_mode}, "
            f"seed_base {args.seed_base}, {args.episodes} games/deck"
        ),
        (
            f"- pooled: **{total_w}/{total_n} = {summary['pooled']['win_rate']:.1%}** "
            f"(Wilson 95% CI [{lo:.1%}, {hi:.1%}]), "
            f"mean ante {summary['pooled']['mean_ante']:.3f}"
        ),
        "",
        "| Deck | Wins/N | Win rate | 95% CI | Mean ante |",
        "|---|---:|---:|---|---:|",
    ]
    for r in sorted(rows, key=lambda x: x["win_rate"], reverse=True):
        dlo, dhi = r["win_ci95"]
        lines.append(
            f"| {r['deck']} | {r['wins']}/{r['episodes']} | {r['win_rate']:.1%} | "
            f"[{dlo:.1%}, {dhi:.1%}] | {r['mean_ante']:.3f} |"
        )
    if missing:
        lines += ["", f"Missing decks: {', '.join(missing)}"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nwrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
