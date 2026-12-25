"""Plays full Gold games against the game itself and learns from their outcome (PPO; RESEARCH ONLY).

The recipe is the one the better models were trained with: many short parallel rollouts, a binned value head,
Black and Plasma decks twice as often, wide batches, a low learning rate, and an average of the weights over the
run (saved as --out; the last weights are in <out>.last). Every batch also holds some moves of the published 64%
games, so that what was learnt from them is not lost.
usage: selfplay.py --start a.pt --out b.pt [--updates N] [--lr f] [--expert f] ...
"""

import argparse
import json
import time
from types import SimpleNamespace

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.algorithms.optim import build_optimizer
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import Buffers, choose, forward, load_policy, on_device
from imitate import Games, ahead, buffers, cool, expert_logp, gpu, stream
from puzzle_rollout_compute import action_logp
from torch import nn

DECK_P = np.array([2.0 if k in ("b_black", "b_plasma") else 1.0 for k in DECKS])
DECK_P /= DECK_P.sum()


def spec_rows(m, act, spec):
    vi = m.sel_vmap[act]
    lo, hi, el = spec.long().gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    return torch.where((vi >= 0) & (hi >= 0))[0], vi, lo, hi, el


class Arena:
    """n lanes of full games on training seeds; a finished game is followed by a new one."""

    def __init__(self, n, steps, seed, threads=6):
        self.n, self.T, self.rng, self.next = n, steps, np.random.default_rng(seed), 60_000_000_000 + seed * 100_000_000
        self.env = e = BalatroVecEnv(n, threads=threads, **mh.options())
        self.core, self.seen = e._core, Buffers(e._core, n)
        self.buf = (e._obs, e._sel, e._masks, e._specs, e._hctx)
        self.all = np.ones(n, np.uint8)
        self.done = []
        self.start(np.arange(n))
        keep = [np.concatenate([e._obs, e._sel], 1), *self.buf[2:], *self.seen.all]
        self.store = [np.zeros((steps, *z.shape), z.dtype) for z in keep]

    def start(self, free):
        if not len(free):
            return
        fresh, seeds = np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint64)
        fresh[free] = 1
        for i, d in zip(free, self.rng.choice(len(DECKS), len(free), p=DECK_P)):
            self.env.set_deck(int(i), DECKS[d], 8)
        seeds[free] = np.arange(self.next, self.next + len(free))
        self.next += len(free)
        self.core.reset_active(seeds, fresh, *self.buf)

    def now(self):
        comp = self.seen.rows(self.all, slice(None))
        return [np.concatenate(self.buf[:2], 1), *self.buf[2:], *comp]

    @torch.no_grad()
    def play(self, m, dev):
        """One rollout: the stored inputs, and (action, picks, log-prob, advantage, return, value) per decision."""
        T, n = self.T, self.n
        act, picks = np.zeros((T, n), np.int32), np.zeros((T, n, 5), np.int32)
        lp, val, rew, end = (np.zeros((T, n), np.float32) for _ in range(4))
        m.eval()
        val = np.zeros((T + 1, n), np.float32)
        for t in range(T + 1):
            z = self.now()
            to = lambda q: torch.from_numpy(q).to(dev)  # noqa: E731
            c = on_device(dev, z[4:], z[3])
            o = forward(m, to(z[0]), z[0], c)
            val[t] = m.value(o[1]).cpu().numpy()
            if t == T:
                break
            for s, q in zip(self.store, z):
                s[t] = q
            la = action_logp(m, o[0], o[3].float(), to(z[1]).bool())
            a = (la - torch.empty_like(la).exponential_().log()).argmax(1)
            logp = la.gather(1, a[:, None])[:, 0]
            r, vi, lo, hi, el = spec_rows(m, a, to(z[2]))
            pk = torch.full((n, 5), -1, dtype=torch.long, device=dev)
            if len(r):
                pk[r], extra = choose(
                    [m], [1.0], [o], c, r, a[r], vi[r], lo[r], hi[r], el[r], to(z[3]).long()[r], z[3], sample=True
                )
                logp = logp.index_add(0, r, extra)
            act[t], picks[t], lp[t] = a.cpu().numpy(), pk.cpu().numpy(), logp.cpu().numpy()
            info = self.core.step_active(act[t], picks[t], self.all, *self.buf)
            if info["illegal"].any():
                raise RuntimeError("illegal action")
            over = (info["terminated"] | info["truncated"]).astype(bool)
            rew[t], end[t] = info["reward"], over
            over = np.flatnonzero(over)
            self.done += [(bool(info["won"][i]), min(8, int(info["ante"][i]))) for i in over]
            self.start(over)
        adv, g = np.zeros((T, n), np.float32), 0.0
        for t in reversed(range(T)):
            g = rew[t] + val[t + 1] * (1 - end[t]) - val[t] + 0.95 * (1 - end[t]) * g
            adv[t] = g
        flat = lambda q: q.reshape(T * n, *q.shape[2:])  # noqa: E731
        return [flat(s) for s in self.store], [flat(q) for q in (act, picks, lp, adv, adv + val[:-1], val[:-1])]


def evaluate(m, dev, inp, act, picks):
    """Log-probability and entropy of stored moves, and the value output."""
    to = lambda q: torch.from_numpy(np.ascontiguousarray(q)).to(dev, non_blocking=True)  # noqa: E731
    c = on_device(dev, inp[4:], inp[3])
    o = forward(m, to(inp[0]), inp[0], c)
    a, pk = to(act).long(), to(picks).long()
    la = action_logp(m, o[0], o[3].float(), to(inp[1]).bool())
    lp, ent = la.gather(1, a[:, None])[:, 0], -(la.exp() * la.clamp(min=-1e4)).sum(1)
    r, vi, lo, hi, el = spec_rows(m, a, to(inp[2]))
    if len(r):
        x, e = choose(
            [m], [1.0], [o], c, r, a[r], vi[r], lo[r], hi[r], el[r], to(inp[3]).long()[r], inp[3], order=pk[r]
        )
        lp, ent = lp.index_add(0, r, x), ent.index_add(0, r, e)
    return lp, ent, o[1].float()


def main():
    p = argparse.ArgumentParser()
    add = p.add_argument
    add("--start")
    add("--out")
    add("--updates", type=int, default=100)
    add("--lr", type=float, default=1e-5)
    add("--lanes", type=int, default=512)
    add("--steps", type=int, default=64)
    add("--batch", type=int, default=4096)
    add("--micro", type=int, default=512)
    add("--expert", type=float, default=0.1)
    add("--ent", type=float, default=0.01)
    add("--warm", type=int, default=3)
    add("--every", type=int, default=25)
    add("--ema", type=float, default=0.98)
    add("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cool()
    dev = torch.device("cuda")
    arena = Arena(args.lanes, args.steps, args.seed)
    m, config = load_policy(args.start, arena.env.groups)
    mean = None
    if not m.v_bins:
        raise ValueError("the policy needs a binned value head: train it with imitate.py --value first")
    if args.expert:
        G = Games()
        src = ahead(buffers(stream(G, np.flatnonzero(G.k % 20 != 0), 256, 2, args.seed + 7, True), 4096, args.seed), 1)
        pool, used = next(src), 0
    rng, opt = np.random.default_rng(args.seed), None
    print(json.dumps(vars(args)), flush=True)
    for u in range(1, args.updates + 1):
        with gpu():
            t0 = time.perf_counter()
            m.to(dev)
            if opt is None:
                opt, _ = build_optimizer(
                    m, SimpleNamespace(embed_adam=True, fast_opt=True, optimizer="muon", muon_wd=0.05, lr=args.lr), dev
                )
                mean = {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}
            inp, (act, picks, old, adv, ret, val) = arena.play(m, dev)
            t1 = time.perf_counter()
            n = len(act)
            m.train()
            logs = []
            for g in opt.param_groups:
                g["lr"] = args.lr
            for q in m.parameters():
                q.requires_grad_(u > args.warm)
            for q in m.v.parameters():
                q.requires_grad_(True)
            order = rng.permutation(n)
            for s in range(0, n, args.batch):
                j = order[s : s + args.batch]
                nb = len(j)
                ad = (adv[j] - adv[j].mean()) / (adv[j].std() + 1e-8)
                acc = torch.zeros(6, device=dev)
                for q in range(0, nb, args.micro):
                    i = j[q : q + args.micro]
                    A = torch.from_numpy(ad[q : q + args.micro]).to(dev)
                    lp, ent, vo = evaluate(m, dev, [z[i] for z in inp], act[i], picks[i])
                    d = lp - torch.from_numpy(old[i]).to(dev)
                    ratio = d.exp()
                    pg = torch.max(-A * ratio, -A * ratio.clamp(0.8, 1.2)).sum() / nb
                    vl = m.value_loss(vo, torch.from_numpy(ret[i]).to(dev)).sum() / nb
                    (pg * (u > args.warm) + vl - args.ent * ent.sum() / nb * (u > args.warm)).backward()
                    acc += torch.stack(
                        [
                            pg.detach(),
                            vl.detach(),
                            ent.detach().sum() / nb,
                            (ratio - 1 - d).detach().sum() / nb,
                            ((ratio - 1).abs() > 0.2).sum() / nb,
                            torch.zeros((), device=dev),
                        ]
                    )
                if args.expert and u > args.warm:
                    if used + args.micro > len(pool[4]):
                        pool, used = next(src), 0
                    la, lc, _, _ = expert_logp(m, dev, [z[used : used + args.micro] for z in pool])
                    used += args.micro
                    bc = -(la + lc).mean()
                    (args.expert * bc).backward()
                    acc[5] += bc.detach()
                nn.utils.clip_grad_norm_(m.parameters(), 0.5)
                opt.step()
                opt.zero_grad()
                logs.append(acc)
            keep = min(args.ema, 1 - 1 / max(1, u - args.warm))  # a plain average at first, then a sliding one
            for k, v in m.state_dict().items():
                mean[k] = keep * mean[k] + (1 - keep) * v.detach().cpu() if v.is_floating_point() else v.cpu()
            pg, vl, ent, kl, clip, bc = torch.stack(logs).mean(0).tolist()
            w = np.array(arena.done[-1000:], float).reshape(-1, 2)
            torch.cuda.empty_cache()
        print(
            json.dumps(
                {
                    "update": u,
                    "games": len(arena.done),
                    "last 1000: win %": round(100 * w[:, 0].mean(), 1) if len(w) else None,
                    "ante": round(w[:, 1].mean(), 2) if len(w) else None,
                    "kl": round(kl, 5),
                    "clip %": round(100 * clip, 2),
                    "entropy": round(ent, 3),
                    "value loss": round(vl, 3),
                    "explained": round(1 - float(np.var(ret - val) / np.var(ret)), 3),
                    "expert loss": round(bc, 3),
                    "play s": round(t1 - t0, 1),
                    "learn s": round(time.perf_counter() - t1, 1),
                    "gpu MB": torch.cuda.max_memory_allocated() >> 20,
                }
            ),
            flush=True,
        )
        if u % args.every == 0 or u == args.updates:
            for path, w in ((args.out, mean), (args.out + ".last", m.state_dict())):
                torch.save({"model": w, "config": config, "update": u, "args": vars(args)}, path)
        time.sleep(1)


if __name__ == "__main__":
    main()
