"""Own-game paired SELECT/SKIP terminal labels, with immutable resumable plans.

CPU-only planning reads completed SQLite games, reconstructs actual public
roots, verifies fingerprints and legal direct actions, and balances decks,
antes and offered tags. Only --run starts GPU grading. Both actions receive
all common discovery and independent confirmation worlds, including losses.
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import zlib
from pathlib import Path

import antezero_sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from blind_ranker import BlindRanker
from computed import load_policy
from label_journal import run_batched, sha
from opus_strategic_ranker import ON_DECK, SKIP_TAGS, tables
from own_terminal_teacher import BASE, MODEL, Native, score, worlds

SELECT, SKIP = (ACTIONS.index(x) for x in ("SELECT_BLIND", "SKIP_BLIND"))
RANKER = BASE / "own_blind_ranker_extended_last.pt"
STEM = "skip_terminal_teacher"
PLAN = BASE / (STEM + ".plan.json")
DB = BASE / "overnight_coverage.sqlite3"


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def source():
    """One read-only snapshot of the completed games, not a mutable export."""
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60) as db:
        db.execute("BEGIN")
        groups = db.execute("SELECT run,count(*) FROM games GROUP BY run").fetchall()
        if len(groups) != 1:
            raise RuntimeError("expected exactly one own-coverage source run")
        run, count = groups[0]
        rows = []
        for (blob,) in db.execute("SELECT payload FROM games WHERE run=? ORDER BY seed,deck", (run,)):
            ep = json.loads(zlib.decompress(blob))
            if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
                continue
            for r in ep["roots"]:
                if (
                    r["family"] == "blind"
                    and "SKIP" in r["opportunities"]
                    and r["action"] in (SELECT, SKIP)
                    and not r["picks"]
                ):
                    rows.append(r)
    return run, count, rows


def balance(rows, n, seed):
    """Choose one decision per independent source seed, spreading rare tags."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    by_deck = collections.defaultdict(list)
    for i in order:
        by_deck[rows[i]["deck"]].append(rows[i])
    used = set()
    ante = collections.Counter()
    tags = collections.Counter()
    strata = collections.Counter()
    arms = collections.Counter()
    selected = []
    while len(selected) < n:
        before = len(selected)
        for deck in DECKS:
            available = [r for r in by_deck[deck] if r["seed"] not in used]
            if not available:
                continue
            r = min(
                available,
                key=lambda r: (
                    ante[r["ante"]],
                    tags[r["skip_tag"]],
                    strata[deck, r["ante"]],
                    arms[r["action"]],
                ),
            )
            selected.append(r)
            used.add(r["seed"])
            ante[r["ante"]] += 1
            tags[r["skip_tag"]] += 1
            strata[deck, r["ante"]] += 1
            arms[r["action"]] += 1
            if len(selected) == n:
                break
        if before == len(selected):
            break
    return selected


def config(args):
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    return dict(
        roots=args.roots,
        seed=args.seed,
        discovery=args.discovery,
        confirm=args.confirm,
        model=sha(MODEL),
        ranker=sha(RANKER),
        native=sha(wheel),
        version=1,
    )


def plan(args, meta):
    run, games, rows = source()
    native = Native(rows, args.slots)
    valid = []
    try:
        # Computing model features is unnecessary for sampling public tags.
        for start in range(0, len(rows), native.n):
            inds = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
            if not inds:
                continue
            active = native.reset([(i, 0) for i in inds], False)
            on = np.flatnonzero(active)
            obs, _, mask, _, _ = (a[on] for a in native.buf)
            verified = native.verify(on, inds)
            for k, i in enumerate(inds):
                if not verified[k]:
                    continue
                if not mask[k, [SELECT, SKIP]].all():
                    continue
                blind = int(obs[k, ON_DECK]) - 1
                if blind not in (0, 1):
                    continue
                tag = int(obs[k, SKIP_TAGS + blind])
                if tag <= 0:
                    continue
                valid.append(dict(rows[i], skip_tag=tag, skip_blind=blind))
    finally:
        native.close()
    selected = balance(valid, args.roots, args.seed)
    if not selected:
        raise RuntimeError("no verified paired skip roots")
    report = dict(
        config=meta,
        source_run=json.loads(run),
        source_games=games,
        candidate_roots=len(rows),
        verified_roots=len(valid),
        roots=selected,
        decks=dict(collections.Counter(r["deck"] for r in selected)),
        antes=dict(collections.Counter(str(r["ante"]) for r in selected)),
        tags=dict(collections.Counter(str(r["skip_tag"]) for r in selected)),
        incumbent_actions=dict(collections.Counter(ACTIONS[r["action"]] for r in selected)),
        unique_seeds=len({r["seed"] for r in selected}),
    )
    atomic_json(PLAN, report)
    return report


def prepare(native, pair=(SELECT, SKIP)):
    arms = {}
    for start in range(0, len(native.rows), native.n):
        inds = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, b, comp = native.input_rows(active)
        for k, ok in enumerate(native.verify(on, inds)):
            i = inds[k]
            if not ok or not b[2][k, list(pair)].all():
                raise RuntimeError(f"saved root {i} no longer verifies")
            base = native.rows[i]["action"]
            if base not in pair:
                raise RuntimeError(f"saved incumbent {i} is not in the action pair")
            arms[i] = [base, pair[1] if base == pair[0] else pair[0]]
            native.public_computed[i] = tuple(z[k].copy() for z in comp)
    return arms


def label(args, report, device="cuda", *, pair=(SELECT, SKIP), stem=None, stage_ids=(8280, 8281)):
    stem = STEM if stem is None else stem
    native = Native(report["roots"], args.slots)
    try:
        arms = prepare(native, pair)
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        native.ranker = BlindRanker(str(RANKER))
        dev = torch.device(device)
        if dev.type == "cpu":
            model.eval_fp32 = True
        stages = (("discovery", stage_ids[0], args.discovery), ("confirmation", stage_ids[1], args.confirm))
        all_results = {}
        for name, stage, n in stages:
            tasks = [(i, a, w) for i, cs in arms.items() for w in worlds(i, stage, n) for a in cs]
            all_results[name] = run_batched(
                stem + "-" + name, native, model, dev, tasks, "grade", MODEL, RANKER, version=1
            )
        records = []
        gains = harms = incomplete = 0
        for i, cs in arms.items():
            r = dict(root_index=i, root=native.rows[i], actions=cs, confirmation_actions=cs)
            for name, stage, n in stages:
                w = worlds(i, stage, n)
                r[name] = [score(all_results[name], i, a, w) for a in cs]
                r["seeds" if name == "discovery" else "confirmation_seeds"] = w
            # Keep failures as actual outcomes, but never train on incomplete paired worlds.
            if any(x is None for name, _, _ in stages for arm in r[name] for x in arm):
                incomplete += 1
                continue
            t = tables(r)
            gains += int(t[1, 1, 2])
            harms += int(t[1, 1, 3])
            records.append(r)
        out = dict(
            roots=records,
            eligible=len(arms),
            incomplete=incomplete,
            gains=gains,
            harms=harms,
            config=report["config"],
            source_run=report["source_run"],
            execution=dev.type,
        )
        atomic_json(BASE / (stem + ".json"), out)
        print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)
    finally:
        native.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", type=int, default=600)
    p.add_argument("--slots", type=int, default=192)
    p.add_argument("--seed", type=int, default=8282)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--run", action="store_true", help="explicitly enable GPU labeling")
    args = p.parse_args()
    if not 0 < args.discovery <= 100 or not 0 < args.confirm <= 100 or args.roots < 1:
        p.error("positive roots and 1..100 worlds per stage required")
    torch.set_num_threads(2)
    meta = config(args)
    if PLAN.exists():
        report = json.loads(PLAN.read_text())
        if report["config"] != meta:
            raise ValueError("existing immutable plan has different configuration")
    else:
        report = plan(args, meta)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"}), flush=True)
    if args.run:
        label(args, report)


if __name__ == "__main__":
    main()
