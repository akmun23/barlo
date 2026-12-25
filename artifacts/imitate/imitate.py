"""Teach a policy the moves of the 10,000 published 64% games (RESEARCH ONLY).

The games are replayed natively while training, so the inputs are exactly those of our environment.
Every 20th game (k % 20 == 0) is held out. Order: plays, Death and joker orders are exact sequences; the
cards of a discard, of a play whose order does not change its score (checked natively), and targets of cards
other than Death are sets that the policy takes in its own order.
usage: imitate.py --start general|model.pt --out x.pt [--steps N] [--lr f] ...
"""

import argparse
import contextlib
import ctypes
import fcntl
import gzip
import json
import queue
import threading
import time

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, IDS, BalatroVecEnv, StartPool
from antezero_agent.models import _make
from computed import Buffers, Computed, choose, forward, load_policy, on_device
from puzzle_rollout_compute import action_logp
from torch import nn

A = {k: i for i, k in enumerate(ACTIONS)}
IS_PLAY = np.array([a.startswith("PLAY") for a in ACTIONS])
FAMILY = np.array(
    [
        0
        if a.startswith("PLAY")
        else 1
        if a == "DISCARD"
        else 2
        if a == "REORDER_JOKERS"
        else 3
        if a.startswith(("PICK", "SKIP_PACK"))
        else 4
        if a.startswith(("BUY", "REDEEM", "OPEN"))
        else 5
        if a in ("REROLL", "END_SHOP")
        else 6
        if a.startswith("SELL")
        else 7
        if a.startswith("USE")
        else 8
        for a in ACTIONS
    ]
)
NAMES = ["play", "discard", "joker order", "pack pick", "buy", "reroll/leave", "sell", "use", "blind"]
DEATH = IDS["center"].index("c_death") if isinstance(IDS["center"], list) else IDS["center"]["c_death"]


class Games:
    def __init__(self):
        z = [np.load(f"artifacts/imitate/expert_{q}.npz") for q in range(0, 10000, 2000)]
        self.k, self.won, n, self.acts = (np.concatenate([x[f] for x in z]) for f in ("k", "won", "n", "acts"))
        assert all(x["good"].all() for x in z)
        self.at = np.concatenate([[0], np.cumsum(n)])
        self.ret = np.load("artifacts/imitate/returns.npy")
        with gzip.open("artifacts/upstream/games/games.jsonl.gz", "rt") as f:
            self.head = [json.loads(x)["script"].split("\n", 1)[0] + "\n" for x in f]


def stream(games, ids, lanes, threads, seed, forever):
    """Decisions of many games at once: (obs, mask, spec, hctx, action, picks, free, game, computed inputs,
    reward still to come), one row per lane."""
    rng = np.random.default_rng(seed)
    env, pool = BalatroVecEnv(lanes, threads=threads, **mh.options()), StartPool()
    point = {}
    seen = Buffers(env._core, lanes)
    core, buf = env._core, (env._obs, env._sel, env._masks, env._specs, env._hctx)
    cons, pack = (dict((g[0], g[1]) for g in env.groups)[k] + 1 for k in ("consumables", "pack"))

    def order():
        while True:
            yield from rng.permutation(ids)
            if not forever:
                return

    todo, live = order(), np.zeros(lanes, np.uint8)
    at, end, game = (np.zeros(lanes, int) for _ in range(3))
    wait = rng.integers(0, 300, lanes) if forever else np.zeros(lanes, int)  # spreads the lanes over the antes
    t = 0
    while True:
        need, fresh = np.flatnonzero((live == 0) & (wait <= t)), np.zeros(lanes, np.uint8)
        for i, g in zip(need, todo):
            if g not in point:
                point[g] = pool.add(games.head[games.k[g]], [0])[0]
            env.set_start(int(i), pool, point[g], reseed=False)
            game[i], at[i], end[i], fresh[i] = g, games.at[g], games.at[g + 1], 1
        if fresh.any():
            core.reset_active(np.zeros(lanes, np.uint64), fresh, *buf)
            live |= fresh
        t += 1
        on = np.flatnonzero(live)
        if not len(on):
            if forever:
                continue
            env.close()
            return
        row = games.acts[at[on]]
        a, pk = row[:, 0].astype(np.int32), row[:, 1:].astype(np.int32)
        if not env._masks[on, a].all():
            raise RuntimeError("an expert move is not allowed here")
        act, picks = np.full(lanes, -1, np.int32), np.full((lanes, 5), -1, np.int32)
        act[on], picks[on] = a, pk
        many = np.zeros(lanes, np.uint8)
        many[on] = (FAMILY[a] == 0) & (pk[:, 1] >= 0)
        free = (a == A["DISCARD"]) | np.array(core.any_order(picks, many))[on]
        for j in np.flatnonzero((pk[:, 1] >= 0) & (FAMILY[a] != 0) & ~free & (a != A["REORDER_JOKERS"])):
            slot = a[j] - A["USE_CONS_0"] if FAMILY[a[j]] == 7 else a[j] - A["PICK_0"]
            free[j] = env._obs[on[j], (cons if FAMILY[a[j]] == 7 else pack) + 39 * slot] != DEATH
        yield (
            np.concatenate([env._obs[on], env._sel[on]], 1),
            env._masks[on],
            env._specs[on],
            env._hctx[on],
            a,
            pk,
            free,
            game[on].copy(),
            *seen.rows(live, on),
            games.ret[at[on]],
        )
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("illegal expert move")
        at[on] += 1
        over = on[at[on] >= end[on]]
        if not (info["terminated"] | info["truncated"])[over].all():
            raise RuntimeError("an expert game did not end where it should")
        live[over] = 0


def buffers(parts, rows, seed):
    """Mixes the decisions of several steps before they are used."""
    rng, held, n = np.random.default_rng(seed), [], 0
    for p in parts:
        held.append(p)
        n += len(p[4])
        if n >= rows:
            b = [np.concatenate(z) for z in zip(*held)]
            ix = rng.permutation(n)
            held, n = [], 0
            yield [z[ix] for z in b]
    if held:
        yield [np.concatenate(z) for z in zip(*held)]


def ahead(it, size=2):
    q = queue.Queue(size)

    def work():
        try:
            for x in it:
                q.put(x)
            q.put(None)
        except BaseException as e:  # noqa: BLE001 - shown by the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not None:
        if isinstance(x, BaseException):
            raise x
        yield x


def expert_logp(m, dev, b, amp=True):
    """Log-probability of the expert's action, of its cards, the policy's own action, and the value loss per row."""
    obs, mask, spec, hctx, a, pk, free, _, *comp, ret = b
    T = lambda z: torch.from_numpy(np.ascontiguousarray(z)).to(dev, non_blocking=True)  # noqa: E731
    act, pk, c = T(a).long(), T(pk).long(), on_device(dev, comp, hctx)
    out = forward(m, T(obs), obs, c, amp)
    lpa = action_logp(m, out[0], out[3].float(), T(mask).bool())
    la = lpa.gather(1, act[:, None])[:, 0]
    vi = m.sel_vmap[act]
    lo, hi, el = T(spec).long().gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    r = torch.where((vi >= 0) & (hi >= 0))[0]
    vi, lo, hi, el, pk, hc, ar = vi[r], lo[r], hi[r], el[r], pk[r], T(hctx).long()[r], act[r]
    lp, _ = choose([m], [1.0], [out], c, r, ar, vi, lo, hi, el, hc, hctx, order=pk, free=T(free)[r])
    value = m.value_loss(out[1].float(), T(ret)) if m.v_bins else torch.zeros_like(la)
    return la, torch.zeros_like(la).index_put((r,), lp), lpa, value


def judge(m, dev, bank):
    """On held-out games: how likely the expert's moves are, and how often the policy's first choice is the same."""
    m.eval()
    la, lc, same, vs = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(bank[4]), 1024):
            b = [z[s : s + 1024] for z in bank]
            p, c, lpa, v = expert_logp(m, dev, b)
            vs.append(v.cpu())
            la.append(p.cpu())
            lc.append(c.cpu())
            top = lpa.argmax(1).cpu().numpy()
            same.append((top == b[4]) | (IS_PLAY[top] & IS_PLAY[b[4]]))
    la, lc, same, fam = torch.cat(la).numpy(), torch.cat(lc).numpy(), np.concatenate(same), FAMILY[bank[4]]
    out = {
        "loss": round(float(-(la + lc).mean()), 4),
        "action": round(float(-la.mean()), 4),
        "cards": round(float(-lc.mean()), 4),
        "same kind %": round(100 * float(same.mean()), 1),
        "value loss": round(float(torch.cat(vs).mean()), 3),
    }
    out["same by family"] = {NAMES[f]: round(100 * float(same[fam == f].mean()), 1) for f in np.unique(fam)}
    out["card loss by family"] = {
        NAMES[f]: round(float(-lc[fam == f].mean()), 2) for f in np.unique(fam) if lc[fam == f].any()
    }
    out["impossible"] = int((la + lc < -1e6).sum())
    return out


def cool():
    """Sleep, not spin, while the GPU works: a spinning core heats the laptop's shared cooler and slows the GPU.
    To be called before anything uses the GPU."""
    cuda = ctypes.CDLL("libcuda.so.1")
    dev = ctypes.c_int()
    for code in (cuda.cuInit(0), cuda.cuDeviceGet(ctypes.byref(dev), 0), cuda.cuDevicePrimaryCtxSetFlags_v2(dev, 4)):
        if code:
            raise RuntimeError(f"CUDA error {code}")


@contextlib.contextmanager
def gpu():
    with open("artifacts/.gpu.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def main():
    p = argparse.ArgumentParser()
    add = p.add_argument
    add("--start", default="general")
    add("--out")
    add("--steps", type=int, default=2400)
    add("--lr", type=float, default=1e-4)
    add("--batch", type=int, default=1024)
    add("--lanes", type=int, default=1024)
    add("--micro", type=int, default=512)
    add("--every", type=int, default=400)
    add("--seed", type=int, default=0)
    add("--games", type=int, default=0)
    add("--computed", action="store_true")
    add("--new-lr", type=float, default=1e-3)
    add("--value", type=float, default=0.0)
    add("--first", type=int, default=0)  # continue a stopped run (--start its file) at this step
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cool()
    G, dev = Games(), torch.device("cuda")
    held = G.k % 20 == 0
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    m, config = load_policy(mh.MODEL if args.start == "general" else args.start, probe.groups)
    probe_groups = probe.groups
    probe.close()
    if args.value and not m.v_bins:  # a fresh binned value head (HL-Gauss), as the better models train with
        config = {**config, "value_bins": 64, "value_range": [-2.0, 42.0]}
        fresh = _make(config, probe_groups).float()
        old = {k: v for k, v in m.state_dict().items() if not k.startswith("v.")}
        assert all(k.startswith("v.") for k in fresh.load_state_dict(old, strict=False).missing_keys)
        m = fresh
    if args.computed and not hasattr(m, "computed"):
        m.computed = Computed(m.d)
    rng = np.random.default_rng(1)
    keep = []
    for b in stream(G, np.flatnonzero(held), 250, 4, 0, False):
        pick = rng.random(len(b[4])) < 0.09
        keep.append([z[pick] for z in b])
    bank = [np.concatenate(z) for z in zip(*keep)]
    del keep
    train = np.flatnonzero(~held)[: args.games or None]
    for n, q in m.named_parameters():
        q.requires_grad_(args.value > 0 or not n.startswith("v."))
    params = [q for q in m.parameters() if q.requires_grad]
    print(json.dumps({"train games": len(train), "held-out decisions": len(bank[4]), "args": vars(args)}), flush=True)
    src, step, sums, t0 = (
        ahead(buffers(stream(G, train, args.lanes, 4, args.seed + args.first, True), 8 * args.lanes, args.seed)),
        args.first,
        [],
        time.perf_counter(),
    )
    opt = None
    while step <= args.steps:
        with gpu():
            m.to(dev)
            if opt is None:
                new = {
                    id(q)
                    for n, q in m.named_parameters()
                    if n.startswith("computed.") or (args.value and args.start == "general" and n.startswith("v."))
                }
                opt = torch.optim.AdamW(
                    [
                        {"params": [q for q in params if id(q) not in new], "k": 1.0},
                        *([{"params": [q for q in params if id(q) in new], "k": args.new_lr / args.lr}] if new else []),
                    ],
                    lr=args.lr,
                    weight_decay=0.0,
                    fused=True,
                )
                print(json.dumps({"step": step, **judge(m, dev, bank)}), flush=True)
            t1 = time.perf_counter()
            while step < args.steps and time.perf_counter() - t1 < 150:
                b = next(src)
                for s in range(0, len(b[4]) - args.batch + 1, args.batch):
                    if step >= args.steps:
                        break
                    lr = (
                        args.lr
                        * min(1, (step - args.first + 1) / 100)
                        * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * step / args.steps)))
                    )
                    for g in opt.param_groups:
                        g["lr"] = lr * g["k"]
                    for q in range(s, s + args.batch, args.micro):
                        la, lc, _, v = expert_logp(m, dev, [z[q : q + args.micro] for z in b])
                        loss = -(la + lc).sum() / args.batch
                        (loss + args.value * v.sum() / args.batch).backward()
                        sums.append(loss.detach() * args.batch / args.micro)
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % args.every == 0 or step == args.steps:
                        print(
                            json.dumps(
                                {
                                    "step": step,
                                    "train loss": round(float(torch.stack(sums).mean()), 4),
                                    "s": round(time.perf_counter() - t0),
                                    "gpu MB": torch.cuda.max_memory_allocated() >> 20,
                                    **judge(m, dev, bank),
                                }
                            ),
                            flush=True,
                        )
                        sums = []
                        if args.out:
                            torch.save(
                                {"model": m.state_dict(), "config": config, "step": step, "args": vars(args)}, args.out
                            )
            torch.cuda.empty_cache()  # leave the memory to whoever takes the next turn
        if step >= args.steps:
            break
        time.sleep(3)


if __name__ == "__main__":
    main()
