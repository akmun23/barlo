"""Adaptive paired terminal labels with a held-out final confirmation horizon.

Share every random future across all surviving actions at a root. Elimination
is uncertainty-based, never just the highest score among a few noisy samples.
The fixed independent confirmation set is kept separate from adaptive discovery.
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import time
import zlib

import numpy as np
import torch
from antezero_agent.env import DECKS
from blind_ranker import BlindRanker
from computed import load_policy
from imitate import cool, gpu
from label_journal import run_batched, sha
from own_terminal_teacher import BASE, MODEL, worlds
from strategic_pairs import PairNative, sample


def paired_stats(x, y):
    valid = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    gain = sum(b[0] and not a[0] for a, b in valid)
    harm = sum(a[0] and not b[0] for a, b in valid)
    n = len(valid)
    # Symmetric Dirichlet prior over gain, tie, harm. Var(p_gain - p_harm).
    alpha, beta, total = gain + 0.5, harm + 0.5, n + 1.5
    mean = (alpha - beta) / total
    var = ((alpha + beta) / total - mean**2) / (total + 1)
    return dict(n=n, gain=gain, harm=harm, mean=mean, se=float(np.sqrt(max(var, 0))))


def coverage_sample(n, seed):
    """Freeze diverse real shop decisions from completed own games.

    Three quarters target Antes 1–4 (engine building, the main failure
    source); the remainder ensures late-game survival and resale coverage.
    One root per independent source seed, with balanced deck/outcome strata.
    """
    path = BASE / "overnight_coverage.sqlite3"
    rng = np.random.default_rng(seed)
    bank = collections.defaultdict(list)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60) as db:
        db.execute("BEGIN")
        for (blob,) in db.execute("select payload from games order by seed,deck"):
            ep = json.loads(zlib.decompress(blob))
            if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
                continue
            for r in ep["roots"]:
                if r["family"] == "shop" and not r["picks"]:
                    bank[r["deck"], r["ante"], ep["outcome"]["won"]].append(r)
    for rows in bank.values():
        rng.shuffle(rows)
    out, used, counts = [], set(), collections.Counter()
    while len(out) < n:
        before = len(out)
        for deck in DECKS:
            early = counts[deck, "early"] < 3 * (counts[deck, "late"] + 1)
            candidates = [k for k, rows in bank.items() if k[0] == deck and rows and (k[1] <= 4) == early]
            if not candidates:
                candidates = [k for k, rows in bank.items() if k[0] == deck and rows]
            candidates.sort(key=lambda k: (counts[k], rng.random()))
            for k in candidates:
                rows = bank[k]
                while rows:
                    r = rows.pop()
                    if r["seed"] in used:
                        continue
                    out.append(r)
                    used.add(r["seed"])
                    counts[k] += 1
                    counts[deck, "early" if r["ante"] <= 4 else "late"] += 1
                    break
                else:
                    continue
                break
            if len(out) >= n:
                break
        if before == len(out):
            break
    if len(out) != n:
        raise RuntimeError(f"only {len(out)} independent shop roots available, requested {n}")
    return out


def frozen_shop_roots(args):
    from pathlib import Path

    import antezero_sim

    dest = BASE / (args.stem + ".plan.json")
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    meta = {
        "roots": args.roots,
        "seed": args.seed,
        "native": sha(wheel),
        "model": sha(MODEL),
        "ranker": sha(BASE / "own_blind_ranker_extended_last.pt"),
        "stages": [8, 8, 16],
        "confirm": 24,
    }
    if dest.exists():
        plan = json.loads(dest.read_text())
        if plan["meta"] != meta:
            raise ValueError("shop label plan belongs to a different configuration")
        return plan["roots"]
    rows = coverage_sample(args.roots, args.seed)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": meta, "roots": rows}))
    tmp.replace(dest)
    print(
        json.dumps(
            {
                "source_roots": len(rows),
                "independent_seeds": len({r["seed"] for r in rows}),
                "ante": dict(collections.Counter(r["ante"] for r in rows)),
                "deck": dict(collections.Counter(r["deck"] for r in rows)),
            }
        ),
        flush=True,
    )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--coverage", action="store_true", help="use a frozen diverse own coverage shop panel")
    p.add_argument("--stem", default="strategic_racing")
    p.add_argument("--seed", type=int, default=1973)
    args = p.parse_args()
    if args.coverage and args.stem == "strategic_racing":
        raise ValueError("choose a distinct stem for the fresh shop panel")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    cool()
    rows = frozen_shop_roots(args) if args.coverage else sample(args.roots, args.seed)
    native = PairNative(rows, args.slots)
    dev = torch.device("cuda")
    ranker = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
    t0 = time.monotonic()
    report = {}
    discovered = 0
    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        arms = native.shortlist_pairs(model, dev)
        model.to("cpu")
        torch.cuda.empty_cache()
    active = {i: cs[:] for i, cs in arms.items()}
    history = {i: {a: [] for a in cs} for i, cs in arms.items()}
    # Each successive block uses different random worlds. At least
    # 8 initial worlds; more only where the comparison remains meaningful.
    for stage, block in enumerate((8, 8, 16) if args.coverage else (8, 8, 16, 32)):
        if not active:
            break
        future = {i: worlds(i, (8392 if args.coverage else 7892) + stage, block) for i in active}
        tasks = [(i, a, w) for i, cs in active.items() for w in future[i] for a in cs]
        d = run_batched(
            (f"{args.stem}-{stage}" if args.coverage else f"strategic-racing-{stage}"),
            native,
            model,
            dev,
            tasks,
            "paired",
            MODEL,
            BASE / "own_blind_ranker_extended_last.pt",
            extra=(ranker,),
        )
        discovered += len(tasks)
        next_active = {}
        for i, cs in active.items():
            common = future[i]
            for a in cs:
                history[i][a].extend(d.get((i, a, w)) for w in common)
            base = cs[0]
            scores = {a: paired_stats(history[i][base][: len(history[i][a])], history[i][a]) for a in cs[1:]}
            if not scores:
                continue
            # A candidate must remain competitive against zero and the
            # current best lower interval to receive the next block.
            best_lower = max(0, max(s["mean"] - 2 * s["se"] for s in scores.values()))
            keep = [a for a, s in scores.items() if s["n"] and s["mean"] + 2 * s["se"] >= best_lower]
            if keep:
                next_active[i] = [base, *keep]
            # All eliminated arms still contribute labels.
        active = next_active
        print(
            json.dumps(
                dict(
                    stage=stage,
                    discovery_worlds=discovered,
                    active_roots=len(active),
                    active_arms=sum(map(len, active.values())),
                )
            ),
            flush=True,
        )
    finalist = {}
    for i, cs in arms.items():
        base = cs[0]
        stats = {a: paired_stats(history[i][base][: len(history[i][a])], history[i][a]) for a in cs[1:]}
        valid = [a for a, s in stats.items() if s["n"]]
        if not valid:
            continue
        best = max(valid, key=lambda a: stats[a]["mean"] - stats[a]["se"])
        # Preserve a random comparator as a control, including negative actions.
        random = int(rng.choice(valid))
        finalist[i] = list(dict.fromkeys([base, best, random]))
        report[i] = dict(root=rows[i], actions=cs, discovery={str(a): history[i][a] for a in cs}, discovery_stats=stats)
    dest = BASE / (args.stem + ".json")
    dest.with_suffix(".discovery.json").write_text(json.dumps(list(report.values())))
    tasks = [
        (i, a, w) for i, cs in finalist.items() for w in worlds(i, 8400 if args.coverage else 7900, 24) for a in cs
    ]
    d = run_batched(
        (f"{args.stem}-confirm" if args.coverage else "strategic-racing-confirm"),
        native,
        model,
        dev,
        tasks,
        "paired",
        MODEL,
        BASE / "own_blind_ranker_extended_last.pt",
        extra=(ranker,),
    )
    native.close()
    gains = harms = 0
    for i, cs in finalist.items():
        w = worlds(i, 8400 if args.coverage else 7900, 24)
        v = [[d.get((i, a, s)) for s in w] for a in cs]
        r = report[i]
        r.update(confirmation_actions=cs, confirmation=v, confirmation_seeds=w)
        for y in v[1:]:
            s = paired_stats(v[0], y)
            gains += s["gain"]
            harms += s["harm"]
    out = dict(
        roots=list(report.values()),
        eligible=len(arms),
        discovery_worlds=discovered,
        confirmation_worlds=len(tasks),
        gains=gains,
        harms=harms,
        seconds=time.monotonic() - t0,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
