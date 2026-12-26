"""Regrade own previously discovered puzzles with actual terminal outcomes.

All candidate discovery used our own simulator and policies. Old proxy outcomes are
only a proposal mechanism. Both incumbent and alternatives are simulated to terminal
under the same locally trained continuation; every branch gets paired future draws.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import greedy, load_policy
from imitate import cool, gpu
from own_terminal_teacher import BASE, MODEL, Native, score, worlds


def select(n, seed):
    data = {}
    for path in sorted(glob.glob("artifacts/lab/graded*.jsonl.gz")):
        for line in gzip.open(path, "rt"):
            r = json.loads(line)
            # Old reserved seeds and synthetic edits are not part of this initial comparison.
            if "edit" in r or int(r["seed"]) % 8 == 0:
                continue
            key = (r["deck"], r["seed"], r["step"])
            data[key] = r
    buckets = {}
    for r in data.values():
        buckets.setdefault((r["deck"], r["family"], min(3, (r["ante"] - 1) // 2)), []).append(r)
    rng = np.random.default_rng(seed)
    keys = list(buckets)
    rng.shuffle(keys)
    # Give the weakest deck more independent source roots, but retain all families and all decks.
    black = [k for k in keys if k[0] == "b_black"]
    keys = black + keys + black
    out, used = [], set()
    for k in keys:
        for u in rng.permutation(len(buckets[k])):
            r = buckets[k][u]
            group = (r["deck"], r["seed"])
            if group not in used:
                out.append(r)
                used.add(group)
                break
        if len(out) == n:
            break
    return out


def allowed(a, picks, mask, spec, vmap):
    if not mask[a] or len(picks) > 5 or len(set(picks)) != len(picks) or any(p < 0 or p >= 24 for p in picks):
        return False
    vi = vmap[a]
    if vi < 0 or spec[vi, 1] < 0:
        return not picks
    lo, hi, bits = map(int, spec[vi])
    return lo <= len(picks) <= hi and all(bits & (1 << p) for p in picks)


def successor_legal_shape(a, picks, mask, spec, vmap):
    """Full-width candidate shape; actual ordered prefix/STOP proven at preflight."""
    from successor_actor import pad_macro
    if not mask[a]:
        return False
    try:
        pad_macro(a,picks)
    except ValueError:
        return False
    vi=vmap[a]
    if vi<0 or spec[vi,1]<0:
        return not picks
    lo,hi,bits=map(int,spec[vi])
    return lo<=len(picks)<=hi and all(bits & (1<<p) for p in picks)


class Historical(Native):
    @torch.no_grad()
    def shortlist(self, model, dev):
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 69_992_000_000) for i in inds], False)
            on, b, comp = self.input_rows(active)
            a, pk = greedy([model], dev, *b, comp)
            fingerprints = self.core.policy_fingerprints(on.astype(np.int64), *self.buf)
            for j, i in enumerate(inds):
                r = self.rows[i]
                if int(b[0][j, 10]) != int(r["ante"]):
                    continue
                incumbent = int(a[j]), tuple(int(p) for p in pk[j] if p >= 0)
                mask, spec = b[2][j], b[3][j]
                if not allowed(*incumbent, mask, spec, vmap):
                    continue
                proposals = [incumbent]
                prior = r["actions"]

                def add(z):
                    if z["action"] not in ACTIONS:
                        return
                    arm = ACTIONS.index(z["action"]), tuple(z["picks"])
                    if allowed(*arm, mask, spec, vmap) and arm not in proposals:
                        proposals.append(arm)

                for z in sorted(prior, key=lambda x: x["value"], reverse=True)[:3]:
                    add(z)
                for z in sorted(prior, key=lambda x: x.get("clear", 0), reverse=True)[:2]:
                    add(z)
                # A physically stronger native play is a proposal, not a hardcoded decision.
                plays, values = comp[2][j], comp[3][j]
                best = sorted(
                    (k for k, m in enumerate(plays) if m > 0), key=lambda k: (values[k, 1], values[k, 0]), reverse=True
                )
                for k in best[:2]:
                    m = int(plays[k])
                    arm = (ACTIONS.index("PLAY"), tuple(p for p in range(24) if m & (1 << p)))
                    if allowed(*arm, mask, spec, vmap) and arm not in proposals:
                        proposals.append(arm)
                if len(proposals) > 1:
                    res[i] = proposals[:5]
                    r["fingerprint"] = [int(v) for v in fingerprints[j]]
                    self.public_computed[i] = tuple(arr[j].copy() for arr in comp)
        return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--discovery", type=int, default=6)
    p.add_argument("--confirm", type=int, default=12)
    p.add_argument("--seed", type=int, default=831)
    p.add_argument("--out", default=str(BASE / "own_action_teacher.json"))
    args = p.parse_args()
    t0 = time.monotonic()
    selected = select(args.roots, args.seed)
    native = Historical(selected, args.slots)
    dev = torch.device("cuda")
    torch.set_num_threads(2)
    cool()
    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        candidates = native.shortlist(model, dev)
        print(
            json.dumps(
                dict(
                    roots=len(selected),
                    eligible=len(candidates),
                    arms=sum(map(len, candidates.values())),
                    by_deck={d: sum(selected[i]["deck"] == d for i in candidates) for d in DECKS},
                    by_family={
                        f: sum(selected[i]["family"] == f for i in candidates) for f in {r["family"] for r in selected}
                    },
                )
            ),
            flush=True,
        )
        todo = [
            (i, a, w) for i, arms in candidates.items() for w in worlds(i, 2 * args.seed, args.discovery) for a in arms
        ]
        discovery = native.grade(model, dev, todo)
        finalists = {}
        for i, arms in candidates.items():
            w = worlds(i, 2 * args.seed, args.discovery)
            vals = [score(discovery, i, a, w) for a in arms]
            if any(v is None for v in vals[0]):
                continue
            wins = [sum(v[0] for v in x) if all(v is not None for v in x) else -1 for x in vals]
            j = int(np.argmax(wins))
            if wins[j] > wins[0]:
                finalists[i] = [arms[0], arms[j]]
        todo = [
            (i, a, w) for i, arms in finalists.items() for w in worlds(i, 2 * args.seed + 1, args.confirm) for a in arms
        ]
        confirmation = native.grade(model, dev, todo)
    native.close()
    report = []
    for i, arms in finalists.items():
        w = worlds(i, 2 * args.seed + 1, args.confirm)
        x, y = [score(confirmation, i, a, w) for a in arms]
        if any(v is None for v in x + y):
            continue
        plus = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
        minus = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
        report.append(
            dict(
                root=selected[i],
                actions=arms,
                names=[ACTIONS[a] for a, _ in arms],
                discovery=[score(discovery, i, a, worlds(i, 2 * args.seed, args.discovery)) for a in arms],
                confirmation=[x, y],
                plus=plus,
                minus=minus,
            )
        )
    out = dict(
        args=vars(args),
        selected=len(selected),
        eligible=len(candidates),
        finalists=len(finalists),
        confirmed=len(report),
        gains=sum(r["plus"] for r in report),
        harms=sum(r["minus"] for r in report),
        seconds=time.monotonic() - t0,
        roots=report,
    )
    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
