"""Adaptive paired terminal labels with a held-out final confirmation horizon.

Share every random future across all surviving actions at a root. Elimination
is uncertainty-based, never just the highest score among a few noisy samples.
The fixed independent confirmation set is kept separate from adaptive discovery.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from blind_ranker import BlindRanker
from computed import load_policy
from imitate import cool, gpu
from label_journal import run_batched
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--slots", type=int, default=384)
    args = p.parse_args()
    torch.manual_seed(1973)
    torch.set_num_threads(2)
    rng = np.random.default_rng(1973)
    cool()
    rows = sample(args.roots, 1973)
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
    for stage, block in enumerate((8, 8, 16, 32)):
        if not active:
            break
        future = {i: worlds(i, 7892 + stage, block) for i in active}
        tasks = [(i, a, w) for i, cs in active.items() for w in future[i] for a in cs]
        d = run_batched(
            f"strategic-racing-{stage}",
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
    dest = BASE / "strategic_racing.json"
    dest.with_suffix(".discovery.json").write_text(json.dumps(list(report.values())))
    tasks = [(i, a, w) for i, cs in finalist.items() for w in worlds(i, 7900, 24) for a in cs]
    d = run_batched(
        "strategic-racing-confirm",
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
        w = worlds(i, 7900, 24)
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
