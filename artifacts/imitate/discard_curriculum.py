"""Enumerate legal discard sets in real difficult early blind states.

Instead of sampling the incumbent's discard head, grade every legal subset
in common public-compatible worlds, then independently check finalists.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import time

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from blind_ranker import BlindRanker
from computed import load_policy
from imitate import cool, gpu
from label_journal import run_batched
from own_action_teacher import allowed
from own_blind_teacher import RiskTeacher
from own_terminal_teacher import BASE, MODEL, score, worlds


def sample(path, n, seed):
    rng = np.random.default_rng(seed)
    buckets = collections.defaultdict(list)
    focus = {"b_black", "b_nebula", "b_plasma"}
    for line in gzip.open(path, "rt"):
        ep = json.loads(line)
        if ep["deck"] not in focus or not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"] + ep.get("cleared_roots", []):
            if r["ante"] <= 4 and r["discards"] > 0 and r["best_clear"] < 0.5:
                buckets[r["deck"], r["ante"], r.get("blind_cleared", False)].append(r)
    keys = list(buckets)
    rng.shuffle(keys)
    out, used = [], set()
    for _ in range(10):
        for k in keys:
            bank = buckets[k]
            while bank:
                r = bank.pop(int(rng.integers(len(bank))))
                g = r["deck"], r["seed"]
                if g not in used:
                    used.add(g)
                    out.append(r)
                    break
            if len(out) >= n:
                return out
    return out


class ExhaustiveDiscard(RiskTeacher):
    @torch.no_grad()
    def all_arms(self, model):
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        discard = ACTIONS.index("DISCARD")
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 0) for i in inds], False)
            on, b, comp = self.input_rows(active)
            valid = self.verify(on, inds)
            for j, i in enumerate(inds):
                r = self.rows[i]
                base = (int(r["action"]), tuple(r["picks"]))
                if not valid[j] or not allowed(*base, b[2][j], b[3][j], vmap) or not b[2][j, discard]:
                    continue
                lo, hi, bits = map(int, b[3][j, vmap[discard]])
                cards = [k for k in range(24) if bits & (1 << k)]
                arms = [base]
                for n in range(max(1, lo), min(5, hi, len(cards)) + 1):
                    for pick in itertools.combinations(cards, n):
                        if base[0] == discard and set(pick) == set(base[1]):
                            continue
                        if allowed(discard, pick, b[2][j], b[3][j], vmap):
                            arms.append((discard, pick))
                # Include immediate-play candidates so the teacher can prefer playing.
                for k in np.argsort(comp[3][j, :, 0])[-3:][::-1]:
                    mask = int(comp[2][j, k])
                    arm = (ACTIONS.index("PLAY"), tuple(q for q in range(24) if mask & (1 << q)))
                    if mask and arm not in arms and allowed(*arm, b[2][j], b[3][j], vmap):
                        arms.append(arm)
                if len(arms) > 1:
                    res[i] = arms
                    self.public_computed[i] = tuple(arr[j].copy() for arr in comp)
        return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=48)
    p.add_argument("--source", default=str(BASE / "own_risk_harvest_weak.jsonl.gz"))
    p.add_argument("--discovery", type=int, default=4)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--terminal", type=int, default=12)
    p.add_argument("--slots", type=int, default=384)
    args = p.parse_args()
    t0 = time.monotonic()
    rng = np.random.default_rng(1814)
    torch.manual_seed(1814)
    torch.set_num_threads(2)
    cool()
    rows = sample(args.source, args.roots, 1814)
    native = ExhaustiveDiscard(rows, args.slots)
    native.ranker = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
    dev = torch.device("cuda")
    stages = [5442, 5443, 5444]

    def todo(arms, stage, n):
        return [(i, a, w) for i, cs in arms.items() for w in worlds(i, stages[stage], n) for a in cs]

    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        arms = native.all_arms(model)
        model.to("cpu")
        torch.cuda.empty_cache()
    print(json.dumps(dict(roots=len(rows), eligible=len(arms), legal_arms=sum(map(len, arms.values())))), flush=True)
    d = run_batched(
        "discard-discovery",
        native,
        model,
        dev,
        todo(arms, 0, args.discovery),
        "grade_blind",
        MODEL,
        BASE / "own_blind_ranker_extended_last.pt",
    )
    dest = BASE / "discard_curriculum.json"
    records, confirm = [], {}
    for i, cs in arms.items():
        w = worlds(i, stages[0], args.discovery)
        v = [score(d, i, a, w) for a in cs]
        valid = [j for j in range(1, len(cs)) if all(x is not None for x in v[j])]
        if not valid or any(x is None for x in v[0]):
            continue

        def objective(j):
            return sum(x[0] for x in v[j]), sum(x[1] for x in v[j])

        ranked = sorted(valid, key=objective, reverse=True)
        selected = list(dict.fromkeys([0, *ranked[:3], int(rng.choice(valid))]))
        confirm[i] = [cs[j] for j in selected]
        records.append(dict(root_index=i, root=rows[i], actions=cs, seeds=w, discovery=v))
    dest.with_suffix(".discovery.json").write_text(json.dumps(records))
    c = run_batched(
        "discard-confirm",
        native,
        model,
        dev,
        todo(confirm, 1, args.confirm),
        "grade_blind",
        MODEL,
        BASE / "own_blind_ranker_extended_last.pt",
    )
    finalists, reports = {}, []
    for i, cs in confirm.items():
        w = worlds(i, stages[1], args.confirm)
        v = [score(c, i, a, w) for a in cs]
        if any(x is None for x in v[0]):
            continue
        x = v[0]
        for a, y in zip(cs[1:], v[1:], strict=True):
            if any(z is None for z in y):
                continue
            p = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
            m = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
            reports.append(
                dict(root_index=i, root=rows[i], actions=[cs[0], a], confirmation=[x, y], seeds=w, plus=p, minus=m)
            )
            if p >= m + 3:
                finalists.setdefault(i, [cs[0]]).append(a)
    t = run_batched(
        "discard-terminal",
        native,
        model,
        dev,
        todo(finalists, 2, args.terminal),
        "grade",
        MODEL,
        BASE / "own_blind_ranker_extended_last.pt",
    )
    native.close()
    for r in reports:
        i = r["root_index"]
        if i not in finalists or r["actions"][1] not in finalists[i]:
            continue
        w = worlds(i, stages[2], args.terminal)
        x, y = [score(t, i, a, w) for a in r["actions"]]
        r["terminal"] = [x, y]
        r["terminal_seeds"] = w
        if not any(z is None for z in x + y):
            r["terminal_plus"] = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
            r["terminal_minus"] = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
    out = dict(
        roots=reports,
        eligible=len(arms),
        compared=len(reports),
        blind_gains=sum(r["plus"] for r in reports),
        blind_harms=sum(r["minus"] for r in reports),
        terminal_gains=sum(r.get("terminal_plus", 0) for r in reports),
        terminal_harms=sum(r.get("terminal_minus", 0) for r in reports),
        seconds=time.monotonic() - t0,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
