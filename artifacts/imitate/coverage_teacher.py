"""Teach legal rare mechanics at actual game states, not synthetic end-win imitation."""

from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from blind_ranker import BlindRanker
from computed import forward, load_policy, on_device
from imitate import cool, gpu
from label_journal import run_batched
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from preview_accuracy import item_index
from puzzle_rollout_compute import action_logp
from train_blind_preferences import canonical, macro

TARGET = ("REORDER", "USE_CONS", "SELL", "PICK", "OPEN", "REDEEM", "SKIP", "BUY_USE")


def sample(n, seed):
    rng = np.random.default_rng(seed)
    bank = collections.defaultdict(list)
    for line in gzip.open(BASE / "overnight_coverage.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            for f in r["opportunities"]:
                if f in TARGET:
                    bank[f, r["deck"], r["ante"], ep["outcome"]["won"]].append(r)
    keys = list(bank)
    rng.shuffle(keys)
    used = set()
    out = []
    for _ in range(10):
        for k in keys:
            rows = bank[k]
            while rows:
                r = rows.pop(int(rng.integers(len(rows))))
                g = r["deck"], r["seed"]
                if g not in used:
                    used.add(g)
                    out.append({**r, "focus": k[0]})
                    break
            if len(out) == n:
                return out
    return out


class CoverageNative(Native):
    @torch.no_grad()
    def arms(self, model, dev, seed):
        rng = np.random.default_rng(seed)
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 0) for i in inds], False)
            on, b, c = self.input_rows(active)
            valid = self.verify(on, inds)
            obs, sel, mask, spec, hctx = b
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            o = forward(model, x, obs, on_device(dev, c, hctx), amp=False)
            logs = action_logp(model, o[0], o[3].float(), torch.from_numpy(mask).to(dev).bool()).cpu().numpy()
            for j, i in enumerate(inds):
                r = self.rows[i]
                base = macro(r["action"], r["picks"])
                if not valid[j] or not allowed(*base, mask[j], spec[j], vmap):
                    continue
                arms = [base]
                seen = {canonical(base)}

                def add(a, p):
                    q = macro(a, p)
                    k = canonical(q)
                    if k not in seen and allowed(*q, mask[j], spec[j], vmap):
                        seen.add(k)
                        arms.append(q)

                direct = [int(a) for a in np.flatnonzero(mask[j]) if allowed(int(a), (), mask[j], spec[j], vmap)]
                focus = [int(a) for a in np.flatnonzero(mask[j]) if ACTIONS[a].startswith(r["focus"])]
                # BUY_USE is encoded under BUY in the broad family; retain every
                # valid subfamily that the actual phase offered.
                if r["focus"] == "BUY":
                    focus = [a for a in focus if ACTIONS[a].startswith("BUY")]
                focus.sort(key=lambda a: logs[j, a], reverse=True)
                for a in focus[:3]:
                    if a in direct:
                        add(a, ())
                        continue
                    vi = vmap[a]
                    if vi < 0:
                        continue
                    lo, hi, bits = map(int, spec[j, vi])
                    cards = [k for k in range(24) if bits & (1 << k)]
                    if ACTIONS[a].startswith("REORDER"):
                        opts = list(itertools.permutations(cards, 2)) if lo <= 2 <= hi else []
                    else:
                        opts = [
                            q
                            for n in range(max(lo, 1), min(5, hi, len(cards)) + 1)
                            for q in itertools.combinations(cards, n)
                        ]
                    # Spread targets: existing-order, reverse and distinct random
                    # legal choices. Exact simulated confirmation determines labels.
                    if opts:
                        for k in rng.permutation(len(opts))[: min(5, len(opts))]:
                            add(a, opts[k])
                for a in direct:
                    if ACTIONS[a] in ("END_SHOP", "SKIP_PACK", "SELECT_BLIND", "SKIP_BLIND"):
                        add(a, ())
                offers = [a for a in direct if item_index(a) is not None and c[1][j, item_index(a), 3] > 0]
                for a in sorted(offers, key=lambda a: c[1][j, item_index(a), 0], reverse=True)[:2]:
                    add(a, ())
                for a in sorted(direct, key=lambda a: logs[j, a], reverse=True)[:2]:
                    add(a, ())
                if len(arms) > 1:
                    res[i] = arms[:9]
                    self.public_computed[i] = tuple(z[j].copy() for z in c)
        return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=300)
    p.add_argument("--slots", type=int, default=384)
    args = p.parse_args()
    torch.manual_seed(2029)
    torch.set_num_threads(2)
    cool()
    rng = np.random.default_rng(2029)
    rows = sample(args.roots, 2029)
    native = CoverageNative(rows, args.slots)
    dev = torch.device("cuda")
    ranker_path = BASE / "own_blind_ranker_extended_last.pt"
    native.ranker = BlindRanker(str(ranker_path))
    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        arms = native.arms(model, dev, 2029)
        model.to("cpu")
        torch.cuda.empty_cache()
    print(
        json.dumps(
            dict(
                eligible=len(arms),
                arms=sum(map(len, arms.values())),
                coverage=collections.Counter(rows[i]["focus"] for i in arms),
            )
        ),
        flush=True,
    )
    s0, s1 = 8200, 8201
    tasks = [(i, a, w) for i, cs in arms.items() for w in worlds(i, s0, 8) for a in cs]
    d = run_batched("coverage-discovery", native, model, dev, tasks, "grade", MODEL, ranker_path)
    records = []
    final = {}
    for i, cs in arms.items():
        w = worlds(i, s0, 8)
        v = [score(d, i, a, w) for a in cs]
        valid = [j for j in range(1, len(cs)) if all(x is not None for x in v[j])]
        if not valid or any(x is None for x in v[0]):
            continue
        best = max(valid, key=lambda j: sum(x[0] for x in v[j]))
        final[i] = [cs[k] for k in dict.fromkeys([0, best, int(rng.choice(valid))])]
        records.append(dict(root_index=i, root=rows[i], actions=cs, discovery=v, seeds=w))
    dest = BASE / "coverage_teacher.json"
    dest.with_suffix(".discovery.json").write_text(json.dumps(records))
    tasks = [(i, a, w) for i, cs in final.items() for w in worlds(i, s1, 24) for a in cs]
    c = run_batched("coverage-confirm", native, model, dev, tasks, "grade", MODEL, ranker_path)
    native.close()
    gains = harms = 0
    for r in records:
        i = r["root_index"]
        w = worlds(i, s1, 24)
        v = [score(c, i, a, w) for a in final[i]]
        r.update(confirmation_actions=final[i], confirmation=v, confirmation_seeds=w)
        for y in v[1:]:
            good = [(a, b) for a, b in zip(v[0], y, strict=True) if a is not None and b is not None]
            gains += sum(b[0] and not a[0] for a, b in good)
            harms += sum(a[0] and not b[0] for a, b in good)
    out = dict(roots=records, eligible=len(arms), gains=gains, harms=harms)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
