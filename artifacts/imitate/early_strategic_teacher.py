"""Own-policy paired action values in early shops before the measured midgame bottleneck."""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import forward, load_policy, on_device
from imitate import cool, gpu
from own_action_teacher import allowed
from own_terminal_teacher import BASE, worlds
from preview_accuracy import item_index
from puzzle_rollout_compute import action_logp
from selfplay_own import add_win_head
from strategic_value_teacher import ValueNative


def sample(n, seed):
    diagnostic = {
        (r["deck"], r["seed"], r["ante"]): r
        for r in json.loads((BASE / "build_bottleneck.json").read_text())["records"]
    }
    buckets = collections.defaultdict(list)
    rng = np.random.default_rng(seed)
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        o = ep["outcome"]
        if not o["terminated"] or (not o["won"] and o["ante"] not in (5, 6)):
            continue
        for r in ep["roots"]:
            if r["family"] != "shop" or r["ante"] not in (2, 3, 4) or r["picks"]:
                continue
            k = r["deck"], r["seed"], r["ante"]
            if k not in diagnostic:
                continue
            row = {**r, "build": diagnostic[k]}
            buckets[r["deck"], r["ante"], bool(o["won"])].append(row)
    keys = list(buckets)
    rng.shuffle(keys)
    out = []
    used = set()
    for _ in range(10):
        for k in keys:
            rows = buckets[k]
            # For losses, emphasize weaker public capacity. For winning controls
            # sample broadly, keeping source games independent across all roots.
            if not k[-1]:
                order = sorted(rng.permutation(len(rows)), key=lambda i: rows[i]["build"]["boss_log_ratio"])
                order = order[: max(5, len(order) // 2)] + order[max(5, len(order) // 2) :]
            else:
                order = rng.permutation(len(rows))
            for i in order:
                r = rows[i]
                g = (r["deck"], r["seed"])
                if g not in used:
                    out.append(r)
                    used.add(g)
                    break
            if len(out) == n:
                return out
    return out


class EarlyNative(ValueNative):
    @torch.no_grad()
    def shortlist(self, model, dev):
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 0) for i in inds], False)
            on, b, c = self.input_rows(active)
            valid = self.verify(on, inds)
            obs, sel, masks, spec, hctx = b
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            o = forward(model, x, obs, on_device(dev, c, hctx), amp=False)
            scores = action_logp(model, o[0], o[3].float(), torch.from_numpy(masks).to(dev).bool()).cpu().numpy()
            for j, i in enumerate(inds):
                if not valid[j] or obs[j, 3] != 1:
                    continue
                r = self.rows[i]
                base = int(r["action"])
                direct = [int(a) for a in np.flatnonzero(masks[j]) if allowed(int(a), (), masks[j], spec[j], vmap)]
                if base not in direct:
                    continue
                ranked = sorted(direct, key=lambda a: scores[j, a], reverse=True)
                arms = [base]

                def add(a):
                    if a in direct and a not in arms:
                        arms.append(a)

                for a in ranked:
                    if ACTIONS[a] in ("END_SHOP", "REROLL"):
                        add(a)
                offers = [a for a in direct if item_index(a) is not None and c[1][j, item_index(a), 3] > 0]
                for a in sorted(offers, key=lambda a: c[1][j, item_index(a), 0], reverse=True)[:2]:
                    add(a)
                for a in sorted(
                    offers, key=lambda a: (c[1][j, item_index(a), 2], c[1][j, item_index(a), 1]), reverse=True
                )[:1]:
                    add(a)
                for a in ranked[:3]:
                    add(a)
                if len(arms) > 1:
                    res[i] = arms[:7]
                    self.public_computed[i] = tuple(arr[j].copy() for arr in c)
        return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=150)
    p.add_argument("--worlds", type=int, default=6)
    p.add_argument("--confirm", type=int, default=12)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed", type=int, default=1012)
    p.add_argument("--out", default=str(BASE / "early_strategic_teacher.json"))
    args = p.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(2)
    cool()
    rows = sample(args.roots, args.seed)
    native = EarlyNative(rows, args.slots)
    dev = torch.device("cuda")
    stages = [2 * args.seed, 2 * args.seed + 1]
    rng = np.random.default_rng(args.seed)
    with gpu():
        model, _ = load_policy(str(BASE / "own_value_pretrained.pt"), native.env.groups, str(dev))
        model = add_win_head(model, str(BASE / "own_value_pretrained.pt")).to(dev).eval()
        arms = native.shortlist(model, dev)
        print(
            json.dumps(
                dict(
                    roots=len(rows),
                    eligible=len(arms),
                    arms=sum(map(len, arms.values())),
                    decks={d: sum(rows[i]["deck"] == d for i in arms) for d in DECKS},
                )
            ),
            flush=True,
        )
        todo = [(i, a, w) for i, cs in arms.items() for w in worlds(i, stages[0], args.worlds) for a in cs]
        disc = native.grade_value(model, dev, todo)
        records = []
        final = {}
        for i, cs in arms.items():
            w = worlds(i, stages[0], args.worlds)
            v = [[disc.get((i, a, s)) for s in w] for a in cs]
            if any(x is None for x in v[0]):
                continue
            wins = [sum(x[0] for x in r) if all(x is not None for x in r) else -1 for r in v]
            j = int(np.argmax(wins))
            # Confirm genuine discovery gain AND randomly sampled non-winners,
            # so the dataset also teaches bad decisions and controls.
            proposed = [0]
            if j:
                proposed.append(j)
            candidates = [q for q in range(1, len(cs)) if wins[q] >= 0 and q not in proposed]
            if candidates and rng.random() < 0.35:
                proposed.append(int(rng.choice(candidates)))
            if len(proposed) > 1:
                final[i] = [cs[q] for q in proposed]
            records.append(dict(root_index=i, root=rows[i], actions=cs, seeds=w, discovery=v))
        dest = Path(args.out)
        dest.with_suffix(".discovery.json").write_text(json.dumps(records))
        todo = [(i, a, w) for i, cs in final.items() for w in worlds(i, stages[1], args.confirm) for a in cs]
        conf = native.grade_value(model, dev, todo)
    native.close()
    gains = harms = pairs = 0
    for r in records:
        i = r["root_index"]
        if i not in final:
            continue
        w = worlds(i, stages[1], args.confirm)
        r["confirmation_seeds"] = w
        r["confirmation_actions"] = final[i]
        r["confirmation"] = [[conf.get((i, a, s)) for s in w] for a in final[i]]
        x = r["confirmation"][0]
        for y in r["confirmation"][1:]:
            if any(v is None for v in x + y):
                continue
            gains += sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
            harms += sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
            pairs += 1
    out = dict(
        args=vars(args),
        eligible=len(arms),
        confirmed_pairs=pairs,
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
