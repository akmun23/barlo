"""Barlo command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .models.contracts import ContractError
from .models.registry import (
    cache_dir,
    download_model,
    default_model_for,
    get_entry,
    load_registry,
    resolve_cache_path,
)


def _cmd_models_list(_args: argparse.Namespace) -> None:
    raw = load_registry()
    print(f"Registry: models/registry.json   HF repo: {raw['hf_repo']}")
    print()
    for name in raw["models"]:
        entry = get_entry(name)
        path = resolve_cache_path(entry)
        cached = "cached" if path.is_file() else "not downloaded"
        decks = entry.decks
        decks = "all" if decks == "all" else ",".join(d.replace("b_", "") for d in decks)
        print(f"{name}")
        print(f"  {entry.display_name}")
        print(f"  decks={decks}  stake={entry.stakes}  status={cached}")
        print(f"  {entry.headline}")
        print(f"  card: {entry.card}")
        print()


def _cmd_download(args: argparse.Namespace) -> None:
    names = list(args.names)
    if args.all:
        names = list(load_registry()["models"].keys())
    if not names:
        raise SystemExit("Specify model names, or --all. Try `barlo models`.")
    for name in names:
        download_model(name, assume_yes=args.yes)


def _run_replay(args: argparse.Namespace):
    from .play.runner import normalize_deck, normalize_stake, run_game

    model = args.model or default_model_for(normalize_deck(args.deck), normalize_stake(args.stake))
    on_step = None
    if not args.quiet:
        from .play.terminal import format_step

        def on_step(step):
            print(format_step(step), flush=True)

    replay = run_game(
        model,
        deck=args.deck,
        stake=args.stake,
        seed=args.seed,
        seed_mode=args.seed_mode,
        max_decisions=args.max_decisions,
        device=args.device,
        greedy=not args.sample,
        on_step=on_step,
    )
    if not args.quiet:
        from .play.terminal import format_result

        print(format_result(replay), flush=True)
    return replay


def _cmd_play(args: argparse.Namespace) -> None:
    _run_replay(args)


def _cmd_watch(args: argparse.Namespace) -> None:
    from .viz.html import write_replay_html

    replay = _run_replay(args)
    out = write_replay_html(replay, args.out)
    print(f"Replay written to {out} ({len(replay['steps'])} decisions, {replay['result']['won'] and 'won' or 'lost'})")
    if args.save_json:
        import json

        Path(args.save_json).write_text(json.dumps(replay, indent=1), encoding="utf-8")
        print(f"Replay JSON written to {args.save_json}")
    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())


def _cmd_doctor(_args: argparse.Namespace) -> None:
    import importlib.util

    print(f"barlo {__version__}  python {sys.version.split()[0]}  cache {cache_dir()}")
    for mod in ("torch", "numpy", "antezero_sim", "antezero_agent"):
        spec = importlib.util.find_spec(mod)
        print(f"  {mod:16s} {'installed' if spec else 'MISSING'}")
    if importlib.util.find_spec("torch"):
        try:
            import torch

            print(f"  cuda available: {torch.cuda.is_available()}")
        except Exception as exc:  # pragma: no cover
            print(f"  torch import failed: {exc}")
    if importlib.util.find_spec("antezero_agent") is None:
        print("\nSimulator backend missing: run `bash scripts/setup_antezero_master.sh` and use `.venv-azm/bin/barlo`.")


def _cmd_eval(argv: list[str]) -> None:
    from .eval import main as eval_main

    try:
        eval_main(argv)
    except ContractError as exc:
        raise SystemExit(f"error: {exc}") from exc


def _add_play_args(p: argparse.ArgumentParser) -> None:
    from .play.runner import DECKS, STAKES

    p.add_argument("--model", "-m", help="model id or path to model.pt (default: matching specialist, otherwise general)")
    p.add_argument("--deck", default="b_green", help=f"deck key or name: {', '.join(DECKS)}")
    p.add_argument("--stake", default="8", help=f"1-8 or name: {', '.join(STAKES)}")
    p.add_argument("--seed", default="32000000", help="seed string (literal mode) or integer (canonical mode)")
    p.add_argument("--seed-mode", choices=["literal", "canonical"], default="literal")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, ...")
    p.add_argument("--max-decisions", type=int, default=None)
    p.add_argument("--sample", action="store_true", help="sample actions instead of greedy argmax")
    p.add_argument("--quiet", action="store_true", help="do not print each decision")


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover - non-standard streams
                pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "eval":
        _cmd_eval(argv[1:])
        return

    ap = argparse.ArgumentParser(prog="barlo", description="Barlo — a Balatro-playing AI")
    ap.add_argument("--version", action="version", version=f"barlo {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("models", help="list registered models")
    p.set_defaults(func=lambda a: _cmd_models_list(a))

    p = sub.add_parser("download", help="download and verify model weights from Hugging Face")
    p.add_argument("names", nargs="*", help="model ids (e.g. barlo-green)")
    p.add_argument("--all", action="store_true", help="download every registered model")
    p.add_argument("-y", "--yes", action="store_true", help="skip the download confirmation prompt")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("play", help="play one simulated game and stream the decisions")
    _add_play_args(p)
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("watch", help="play one simulated game and write an HTML replay viewer")
    _add_play_args(p)
    p.add_argument("--out", "-o", default="barlo_replay.html", help="output HTML file")
    p.add_argument("--save-json", default=None, help="also save the raw replay JSON")
    p.add_argument("--no-open", dest="open", action="store_false", default=True, help="do not open a browser")
    p.set_defaults(func=_cmd_watch)

    p = sub.add_parser("doctor", help="check environment and model cache")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("eval", help="evaluate a model on a seed panel (see `barlo eval --help`)")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(func=lambda a: _cmd_eval(a.args))

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except ContractError as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
