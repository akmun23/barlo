"""Audit whether the calibrated terminal critic can rank early strategic choices.

All branches resample public-compatible future worlds and use our own unchanged
policy. The critic predicts before the branch outcome, not from final game data.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from computed import greedy, load_policy, on_device
from imitate import cool, gpu
from own_terminal_teacher import BASE, Native, roots, worlds
from selfplay_own import add_win_head, forward_dual


class ValueNative(Native):
    @torch.no_grad()
    def values(self, model, dev, indices, active):
        if not len(indices):
            return np.empty(0)
        obs, sel, _, _, ctx = [a[indices] for a in self.buf]
        comp = self.computed.rows(active, indices)
        x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
        _, w, _ = forward_dual(model, x, obs, on_device(dev, comp, ctx))
        return w.sigmoid().cpu().numpy()

    @torch.no_grad()
    def grade_value(self, model, dev, tasks):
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
                    or not all(np.array_equal(z[j], ref) for z, ref in zip(comp, self.public_computed[i], strict=True))
                ):
                    active[j] = 0
                    results[i, a, s] = None
            initial_round = self.buf[0][:, 11].copy()
            v0 = np.full(self.n, np.nan, np.float32)
            v1 = np.full(self.n, np.nan, np.float32)
            first = True
            while active.any():
                on = np.flatnonzero(active)
                act = np.full(self.n, -1, np.int32)
                picks = np.full((self.n, 5), -1, np.int32)
                if first:
                    act[on] = [batch[j][1] for j in on]
                else:
                    comp = self.computed.rows(active, on)
                    act[on], picks[on] = greedy([model], dev, *(a[on] for a in self.buf), comp)
                info = self.core.step_active(act, picks, active, *self.buf)
                if info["illegal"][on].any():
                    raise RuntimeError("illegal native decision")
                over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                live = on[~(info["terminated"] | info["truncated"])[on].astype(bool)]
                for j in over:
                    if info["truncated"][j]:
                        results[batch[j]] = None
                    else:
                        won = bool(info["won"][j])
                        a = float(v0[j]) if np.isfinite(v0[j]) else float(won)
                        b = float(v1[j]) if np.isfinite(v1[j]) else float(won)
                        results[batch[j]] = [won, int(info["ante"][j]), a, b]
                active[over] = 0
                if first and len(live):
                    v0[live] = self.values(model, dev, live, active)
                next_blind = live[
                    (self.buf[0][live, 0] == 1) & (self.buf[0][live, 11] > initial_round[live]) & ~np.isfinite(v1[live])
                ]
                if len(next_blind):
                    v1[next_blind] = self.values(model, dev, next_blind, active)
                first = False
            print(json.dumps(dict(progress=min(start + self.n, len(tasks)), total=len(tasks))), flush=True)
        return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=240)
    p.add_argument("--worlds", type=int, default=6)
    p.add_argument("--confirm", type=int, default=12)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed", type=int, default=966)
    p.add_argument("--out", default=str(BASE / "strategic_value_teacher.json"))
    args = p.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(2)
    cool()
    chosen = roots(args.roots, args.seed)
    native = ValueNative(chosen, args.slots)
    dev = torch.device("cuda")
    stages = [2 * args.seed, 2 * args.seed + 1]
    with gpu():
        model, _ = load_policy(str(BASE / "own_value_pretrained.pt"), native.env.groups, str(dev))
        model = add_win_head(model, str(BASE / "own_value_pretrained.pt")).to(dev).eval()
        arms = native.shortlist(model, dev)
        print(json.dumps(dict(roots=len(chosen), eligible=len(arms), arms=sum(map(len, arms.values())))), flush=True)
        todo = [(i, a, w) for i, cs in arms.items() for w in worlds(i, stages[0], args.worlds) for a in cs]
        disc = native.grade_value(model, dev, todo)
        records = []
        final = {}
        for i, cs in arms.items():
            w = worlds(i, stages[0], args.worlds)
            v = [[disc.get((i, a, s)) for s in w] for a in cs]
            if any(x is None for x in v[0]):
                continue
            val = np.array(
                [np.mean([x[2:4] for x in r], axis=0) if all(x is not None for x in r) else [-1, -1] for r in v]
            )
            # Compare the successor critic and the next-blind lookahead independently.
            picks = [int(np.argmax(val[:, k])) for k in range(2)]
            selected = list(dict.fromkeys([0, *picks]))
            if len(selected) > 1:
                final[i] = [cs[j] for j in selected]
            records.append(
                dict(
                    root_index=i,
                    root=chosen[i],
                    actions=cs,
                    seeds=w,
                    discovery=v,
                    critic_picks=[cs[j] for j in picks],
                    value=val.tolist(),
                )
            )
        dest = Path(args.out)
        partial = dest.with_suffix(".discovery.json")
        partial.write_text(json.dumps(records))
        todo = [(i, a, w) for i, cs in final.items() for w in worlds(i, stages[1], args.confirm) for a in cs]
        conf = native.grade_value(model, dev, todo)
    native.close()
    gains = [0, 0]
    harms = [0, 0]
    n = [0, 0]
    for r in records:
        i = r["root_index"]
        if i not in final:
            continue
        w = worlds(i, stages[1], args.confirm)
        r["confirmation_seeds"] = w
        r["confirmation"] = [[conf.get((i, a, s)) for s in w] for a in final[i]]
        r["confirmation_actions"] = final[i]
        for k, a in enumerate(r["critic_picks"]):
            if a == final[i][0]:
                continue
            base, alt = r["confirmation"][0], r["confirmation"][final[i].index(a)]
            if any(x is None for x in base + alt):
                continue
            gains[k] += sum(y[0] and not x[0] for x, y in zip(base, alt, strict=True))
            harms[k] += sum(x[0] and not y[0] for x, y in zip(base, alt, strict=True))
            n[k] += 1
    out = dict(
        args=vars(args),
        eligible=len(arms),
        recorded=len(records),
        confirmed_roots=n,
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
