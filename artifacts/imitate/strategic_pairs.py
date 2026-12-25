"""Paired terminal action advantages under the current rescue-augmented policy.

Balanced source games, not repeated roots. Discover every short-listed action
under common random futures; independently confirm both good and bad choices.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import time

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from blind_ranker import BlindRanker
from computed import forward, greedy, load_policy, on_device
from imitate import cool, gpu
from label_journal import run_batched
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, worlds
from preview_accuracy import item_index
from puzzle_rollout_compute import action_logp


def sample(n, seed):
    rng = np.random.default_rng(seed)
    buckets = collections.defaultdict(list)
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            if r["family"] not in ("shop", "blind") or r["picks"]:
                continue
            buckets[r["deck"], r["ante"], r["family"], ep["outcome"]["won"]].append(r)
    keys = list(buckets)
    rng.shuffle(keys)
    used, out = set(), []
    for _ in range(20):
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


class PairNative(Native):
    @torch.no_grad()
    def shortlist_pairs(self, model, dev):
        choices = {}
        vmap = model.sel_vmap.cpu().numpy()
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 0) for i in inds], False)
            on, b, c = self.input_rows(active)
            valid = self.verify(on, inds)
            obs, sel, mask, spec, ctx = b
            a, p = greedy([model], dev, *b, c)
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            o = forward(model, x, obs, on_device(dev, c, ctx), amp=False)
            logs = action_logp(model, o[0], o[3].float(), torch.from_numpy(mask).to(dev).bool()).cpu().numpy()
            for j, i in enumerate(inds):
                base = int(a[j])
                if not valid[j] or np.any(p[j] >= 0):
                    continue
                direct = [int(q) for q in np.flatnonzero(mask[j]) if allowed(int(q), (), mask[j], spec[j], vmap)]
                if base not in direct:
                    continue
                arms = [base]

                def add(q):
                    if q in direct and q not in arms:
                        arms.append(q)

                for q in direct:
                    if ACTIONS[q] in ("SELECT_BLIND", "SKIP_BLIND", "END_SHOP", "REROLL", "REROLL_BOSS"):
                        add(q)
                offered = [(q, item_index(q)) for q in direct]
                offered = [(q, k) for q, k in offered if k is not None and c[1][j, k, 3] > 0]
                for q, _ in sorted(offered, key=lambda x: c[1][j, x[1], 0], reverse=True)[:2]:
                    add(q)
                for q in sorted(direct, key=lambda q: logs[j, q], reverse=True)[:3]:
                    add(q)
                if len(arms) > 1:
                    choices[i] = arms[:7]
                    self.public_computed[i] = tuple(arr[j].copy() for arr in c)
        return choices

    @torch.no_grad()
    def paired(self, model, dev, tasks, ranker):
        results = {}
        for start in range(0, len(tasks), self.n):
            batch = tasks[start : start + self.n]
            active = self.reset([(i, s) for i, _, s in batch], True)
            on, b, comp = self.input_rows(active)
            valid = self.verify(on, [i for i, _, _ in batch])
            for j, (i, a, s) in enumerate(batch):
                if (
                    not valid[j]
                    or not b[2][j, a]
                    or not all(np.array_equal(z[j], v) for z, v in zip(comp, self.public_computed[i], strict=True))
                ):
                    active[j] = 0
                    results[i, a, s] = None
            first = True
            while active.any():
                on = np.flatnonzero(active)
                act = np.full(self.n, -1, np.int32)
                picks = np.full((self.n, 5), -1, np.int32)
                if first:
                    act[on] = [batch[j][1] for j in on]
                else:
                    comp = self.computed.rows(active, on)
                    decks = [DECKS.index(self.rows[batch[j][0]]["deck"]) for j in on]
                    act[on], picks[on] = ranker.act(model, dev, *(a[on] for a in self.buf), comp, decks)
                info = self.core.step_active(act, picks, active, *self.buf)
                if info["illegal"][on].any():
                    raise RuntimeError("illegal native decision")
                over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                for j in over:
                    results[batch[j]] = [bool(info["won"][j]), int(info["ante"][j])] if info["terminated"][j] else None
                active[over] = 0
                first = False
            print(json.dumps(dict(progress=min(start + self.n, len(tasks)), total=len(tasks))), flush=True)
        return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=600)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--confirm", type=int, default=12)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed", type=int, default=1261)
    p.add_argument("--ranker", default=str(BASE / "own_blind_ranker_extended_last.pt"))
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    cool()
    rows = sample(args.roots, args.seed)
    native = PairNative(rows, args.slots)
    dev = torch.device("cuda")
    ranker = BlindRanker(args.ranker)
    s0, s1 = args.seed * 2, args.seed * 2 + 1
    t0 = time.monotonic()
    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        arms = native.shortlist_pairs(model, dev)
        model.to("cpu")
        torch.cuda.empty_cache()
    print(json.dumps(dict(roots=len(rows), eligible=len(arms), arms=sum(map(len, arms.values())))), flush=True)
    tasks = [(i, a, w) for i, cs in arms.items() for w in worlds(i, s0, args.worlds) for a in cs]
    d = run_batched(
        "strategic-pairs-discovery", native, model, dev, tasks, "paired", MODEL, args.ranker, extra=(ranker,)
    )
    records, confirm = [], {}
    for i, cs in arms.items():
        w = worlds(i, s0, args.worlds)
        v = [[d.get((i, a, s)) for s in w] for a in cs]
        if any(x is None for x in v[0]):
            continue
        valid = [j for j in range(1, len(cs)) if all(x is not None for x in v[j])]
        if not valid:
            continue

        def count(j):
            return sum(x[0] for x in v[j])

        best = max(valid, key=count)
        # Even negative and tied actions get labels; do not filter by eventual win.
        random = int(rng.choice(valid))
        chosen = list(dict.fromkeys([0, best, random]))
        confirm[i] = [cs[j] for j in chosen]
        records.append(dict(root_index=i, root=rows[i], actions=cs, seeds=w, discovery=v))
    dest = BASE / "strategic_pairs.json"
    dest.with_suffix(".discovery.json").write_text(json.dumps(records))
    tasks = [(i, a, w) for i, cs in confirm.items() for w in worlds(i, s1, args.confirm) for a in cs]
    c = run_batched(
        "strategic-pairs-confirmation", native, model, dev, tasks, "paired", MODEL, args.ranker, extra=(ranker,)
    )
    native.close()
    gains = harms = pairs = 0
    for r in records:
        i = r["root_index"]
        w = worlds(i, s1, args.confirm)
        r["confirmation_seeds"] = w
        r["confirmation_actions"] = confirm[i]
        r["confirmation"] = [[c.get((i, a, s)) for s in w] for a in confirm[i]]
        base = r["confirmation"][0]
        for alt in r["confirmation"][1:]:
            good = [(x, y) for x, y in zip(base, alt, strict=True) if x is not None and y is not None]
            gains += sum(y[0] and not x[0] for x, y in good)
            harms += sum(x[0] and not y[0] for x, y in good)
            pairs += len(good)
    out = dict(
        args=vars(args),
        eligible=len(arms),
        recorded=len(records),
        pairs=pairs,
        gains=gains,
        harms=harms,
        seconds=time.monotonic() - t0,
        roots=records,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
