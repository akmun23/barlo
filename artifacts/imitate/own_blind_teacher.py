"""Short-horizon mastery for real failed blinds; terminal confirmation stays separate."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import choose, forward, greedy, load_policy, on_device
from imitate import cool, gpu
from label_journal import run_batched
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, action_cards, action_index, score, worlds


def select(n, seed, controls=False, source=BASE / "own_risk_harvest.jsonl.gz"):
    eps = [json.loads(line) for line in gzip.open(source, "rt")]
    rng = np.random.default_rng(seed)
    buckets = {}
    for e in eps:
        if controls and "cleared_roots" in e:
            source_roots = e["cleared_roots"]
        elif bool(e["outcome"]["won"]) == controls:
            source_roots = e["roots"]
        else:
            continue
        for r in source_roots:
            buckets.setdefault((r["deck"], r["ante"]), []).append(r)
    # Choose one state per independent failed game. Prefer credible immediate rescue opportunities
    # while allocating other roots to earlier planning; never pick using future cards.
    keys = list(buckets)
    rng.shuffle(keys)
    out = []
    used = set()
    for _ in range(6):
        for key in keys:
            rows = buckets[key]
            if not rows:
                continue
            inds = rng.permutation(len(rows))
            take = None
            for j in inds:
                r = rows[j]
                g = (r["deck"], r["seed"])
                if g in used:
                    continue
                if take is None:
                    take = r
                b = r["incumbent_clear"]
                if r["best_clear"] >= 0.75 and (b is None or b < r["best_clear"] - 0.25):
                    take = r
                    break
            if take is None:
                continue
            out.append(take)
            used.add((take["deck"], take["seed"]))
            if len(out) == n:
                return out
    return out


class RiskTeacher(Native):
    @torch.no_grad()
    def shortlist(self, model, dev):
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        discard = ACTIONS.index("DISCARD")
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 73_999_000_000) for i in inds], False)
            on, b, comp = self.input_rows(active)
            ok = self.verify(on, inds)
            obs, sel, masks, spec, hctx = b
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            c = on_device(dev, comp, hctx)
            o = forward(model, x, obs, c, amp=False)
            acts = torch.full((len(on),), discard, dtype=torch.long, device=dev)
            vi = int(vmap[discard])
            ss = torch.from_numpy(spec[:, vi]).to(dev).long()
            r = torch.from_numpy(np.flatnonzero(masks[:, discard] & (spec[:, vi, 1] > 0))).to(dev)
            disc = {}
            if len(r):
                hc = torch.from_numpy(hctx).to(dev).long()
                for _ in range(5):
                    pk, _ = choose(
                        [model],
                        [1.0],
                        [o],
                        c,
                        r,
                        acts[r],
                        torch.full_like(r, vi),
                        ss[r, 0],
                        ss[r, 1],
                        ss[r, 2],
                        hc[r],
                        hctx,
                        sample=True,
                    )
                    for j, p in zip(r.cpu().numpy(), pk.cpu().numpy(), strict=True):
                        disc.setdefault(int(j), []).append(tuple(int(k) for k in p if k >= 0))
            for j, i in enumerate(inds):
                if not ok[j]:
                    continue
                root = self.rows[i]
                inc = (root["action"], tuple(root["picks"]))
                if not allowed(*inc, masks[j], spec[j], vmap):
                    continue
                arms = [inc]

                def add(a, p):
                    arm = (a, p)
                    if allowed(*arm, masks[j], spec[j], vmap) and arm not in arms:
                        arms.append(arm)

                plays, values = comp[2][j], comp[3][j]
                ranked = sorted(
                    (k for k, m in enumerate(plays) if m > 0), key=lambda k: (values[k, 1], values[k, 0]), reverse=True
                )
                for k in ranked[:3]:
                    mask = int(plays[k])
                    cards = tuple(p for p in range(24) if mask & (1 << p))
                    add(ACTIONS.index("PLAY"), cards)
                    if len(cards) > 1 and k == ranked[0]:
                        add(ACTIONS.index("PLAY"), cards[::-1])
                for p in disc.get(j, [])[:4]:
                    add(discard, p)
                # Retain exact incumbent orders even if a generic PLAY action is also legal.
                if len(arms) > 1:
                    res[i] = arms[:8]
                    self.public_computed[i] = tuple(arr[j].copy() for arr in comp)
        return res

    @torch.no_grad()
    def grade_blind(self, model, dev, tasks):
        results = {}
        for start in range(0, len(tasks), self.n):
            batch = tasks[start : start + self.n]
            active = self.reset([(i, s) for i, _, s in batch], True)
            on, b, comp = self.input_rows(active)
            valid = self.verify(on, [i for i, _, _ in batch])
            for j, (i, a, s) in enumerate(batch):
                if (
                    not valid[j]
                    or not b[2][j, action_index(a)]
                    or not all(
                        np.array_equal(arr[j], ref) for arr, ref in zip(comp, self.public_computed[i], strict=True)
                    )
                ):
                    active[j] = 0
                    results[i, a, s] = None
            first = True
            steps = 0
            while active.any():
                on = np.flatnonzero(active)
                act = np.full(self.n, -1, np.int32)
                picks = np.full((self.n, 5), -1, np.int32)
                if first:
                    act[on] = [action_index(batch[j][1]) for j in on]
                    for j in on:
                        cards = action_cards(batch[j][1])
                        picks[j, : len(cards)] = cards
                else:
                    comp = self.computed.rows(active, on)
                    if getattr(self, "ranker", None) is None:
                        act[on], picks[on] = greedy([model], dev, *(a[on] for a in self.buf), comp)
                    else:
                        decks = [DECKS.index(self.rows[batch[j][0]]["deck"]) for j in on]
                        act[on], picks[on] = self.ranker.act(model, dev, *(a[on] for a in self.buf), comp, decks)
                info = self.core.step_active(act, picks, active, *self.buf)
                bad = on[info["illegal"][on].astype(bool)]
                if len(bad):
                    if not first:
                        raise RuntimeError("continuation illegal")
                    for j in bad:
                        results[batch[j]] = None
                    active[bad] = 0
                    on = on[~info["illegal"][on].astype(bool)]
                obs = self.buf[0]
                clear = (obs[:, 2] == 1) | (obs[:, 3] == 1) | (obs[:, 0] == 1)
                # A terminal loss never receives a successful blind label.
                over = on[(clear | info["terminated"] | info["truncated"])[on].astype(bool)]
                for j in over:
                    if info["truncated"][j]:
                        results[batch[j]] = None
                    else:
                        good = bool(info["won"][j]) if info["terminated"][j] else bool(clear[j])
                        results[batch[j]] = [good, float(obs[j, 12]), float(obs[j, 13])]
                active[over] = 0
                first = False
                steps += 1
                if steps > 256:
                    # Not a labelled loss; a stalled/exceptional branch is excluded.
                    for j in np.flatnonzero(active):
                        results[batch[j]] = None
                    active[:] = 0
            print(
                json.dumps(dict(stage="blind", progress=min(start + self.n, len(tasks)), total=len(tasks))), flush=True
            )
        return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=180)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--discovery", type=int, default=12)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--terminal", type=int, default=8)
    p.add_argument("--seed", type=int, default=953)
    p.add_argument("--out", default=str(BASE / "own_blind_teacher.json"))
    p.add_argument("--controls", action="store_true")
    p.add_argument("--source", default=str(BASE / "own_risk_harvest.jsonl.gz"))
    p.add_argument("--direct-roots", action="store_true")
    p.add_argument("--ranker")
    args = p.parse_args()
    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cool()
    rows = (
        [json.loads(line) for line in gzip.open(args.source, "rt")][: args.roots]
        if args.direct_roots
        else select(args.roots, args.seed, args.controls, args.source)
    )
    native = RiskTeacher(rows, args.slots)
    if args.ranker:
        from blind_ranker import BlindRanker

        native.ranker = BlindRanker(args.ranker)
    dev = torch.device("cuda")
    stages = [args.seed * 3 + i for i in range(3)]

    def todo(arms, k, n):
        return [(i, a, w) for i, cs in arms.items() for w in worlds(i, stages[k], n) for a in cs]

    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        candidates = native.shortlist(model, dev)
        model.to("cpu")
        torch.cuda.empty_cache()
    print(
        json.dumps(
            dict(
                roots=len(rows),
                eligible=len(candidates),
                arms=sum(map(len, candidates.values())),
                decks={d: sum(rows[i]["deck"] == d for i in candidates) for d in DECKS},
            )
        ),
        flush=True,
    )
    discovery = run_batched(
        f"blind-{args.seed}-discovery",
        native,
        model,
        dev,
        todo(candidates, 0, args.discovery),
        "grade_blind",
        MODEL,
        args.ranker,
    )
    finalists = {}
    all_rows = []
    for i, arms in candidates.items():
        w = worlds(i, stages[0], args.discovery)
        vals = [score(discovery, i, a, w) for a in arms]
        all_rows.append(dict(root_index=i, root=rows[i], actions=arms, discovery=vals, seeds=w))
        wins = [sum(v[0] for v in x) if all(v is not None for v in x) else -1 for x in vals]
        if wins[0] < 0:
            continue
        j = int(np.argmax(wins))
        if wins[j] >= wins[0] + 2:
            finalists[i] = [arms[0], arms[j]]
    dest = Path(args.out)
    partial = dest.with_suffix(".discovery.json")
    partial.write_text(json.dumps(all_rows))
    confirms = run_batched(
        f"blind-{args.seed}-confirm",
        native,
        model,
        dev,
        todo(finalists, 1, args.confirm),
        "grade_blind",
        MODEL,
        args.ranker,
    )
    report = []
    terminal = {}
    for i, arms in finalists.items():
        w = worlds(i, stages[1], args.confirm)
        x, y = [score(confirms, i, a, w) for a in arms]
        if any(v is None for v in x + y):
            continue
        gains = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
        harms = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
        report.append(
            dict(root_index=i, root=rows[i], actions=arms, confirmation=[x, y], plus=gains, minus=harms, seeds=w)
        )
        if gains >= harms + 3:
            terminal[i] = arms
    all_terminal = run_batched(
        f"blind-{args.seed}-terminal", native, model, dev, todo(terminal, 2, args.terminal), "grade", MODEL, args.ranker
    )
    native.close()
    for rec in report:
        i = rec["root_index"]
        if i not in terminal:
            continue
        w = worlds(i, stages[2], args.terminal)
        x, y = [score(all_terminal, i, a, w) for a in terminal[i]]
        rec["terminal"] = [x, y]
        rec["terminal_seeds"] = w
        if not any(v is None for v in x + y):
            rec["terminal_plus"] = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
            rec["terminal_minus"] = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
    out = dict(
        args=vars(args),
        eligible=len(candidates),
        confirmed=len(report),
        terminal_confirmed=len(terminal),
        blind_gains=sum(r["plus"] for r in report),
        blind_harms=sum(r["minus"] for r in report),
        terminal_gains=sum(r.get("terminal_plus", 0) for r in report),
        terminal_harms=sum(r.get("terminal_minus", 0) for r in report),
        seconds=time.monotonic() - t0,
        roots=report,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
