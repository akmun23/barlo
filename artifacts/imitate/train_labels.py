"""Train the policy on every move the labels tested, certain or not, without forgetting the rest of its play.

RESEARCH ONLY. For each decision the tested moves get a gain over the model's own move, measured in the same worlds and
shrunk towards nothing by how uncertain it is. The policy moves towards `old policy^(1/FLATTEN) * exp(gain / BETA)` over those moves.
Decisions with nothing to teach hold it where it was. Games are kept apart: one in ten is only used to measure.
"""

import argparse
import collections
import copy
import json
import time
from contextlib import closing
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
import torch
from label_batch import saved
from own_terminal_teacher import SuccessorNative
from selfplay_own import atomic, qualified_receipt

#: Gain in win rate that makes a move e times as likely.
BETA = 0.02
#: How far the old policy's preference among tested moves is flattened. Its certainty says nothing of who is right: rivals
#: gained as much where it was 10 and more nats against them as where it nearly chose them.
FLATTEN = 10.0
#: What surviving the next blinds is worth in runs won.
SHORT_WORTH = 0.4
#: Tested moves per decision that a training step looks at, the model's own and its rival among them.
MOVES = 8
HELD_OUT = 10


def paired(x, y):
    """Mean and squared standard error of y - x over the worlds both have: runs won, never less uncertain than one surprise."""
    d = np.array([b[0] - a[0] for a, b in zip(x, y, strict=False) if a is not None and b is not None], float)
    n = len(d)
    return (0.0, 1.0, 0) if not n else (d.mean(), (np.square(d - d.mean()).sum() + 1) / n / n, n)


def gains(row):
    """[(move, gain over the model's own, squared error)]; the rival is judged only by worlds after the race that chose it."""
    race = [((a, tuple(p)), out) for (a, p), out in row["race"]]
    own, own_out = race[0]
    rival = next(m for m in ((x[0], tuple(x[1])) for x in (row["better"], row["worse"])) if m != own)
    scale = SHORT_WORTH if row["short"] else 1.0
    out = []
    for move, seen in race[1:]:
        mean, var, n = paired(row["outcomes"]["own"], row["outcomes"]["rival"]) if move == rival else paired(own_out, seen)
        if n:
            out.append((move, mean * scale, var * scale**2, move == rival))
    return own, out


def spread(rows):
    """How much gains truly differ from move to move, by kind of decision: what is left of their size after chance."""
    size = collections.defaultdict(list)
    for r in rows:
        for _, mean, var, rival in r["gains"]:
            size[r["root"]["kind"], r["short"], rival].append((mean, var))
    out = {}
    for key, v in size.items():
        mean, var = np.array(v).T
        # The centre matters too: most moves are worse than the model's own.
        w = 1 / (var + np.var(mean) + 1e-6)
        centre = (w * mean).sum() / w.sum()
        out[key] = float(centre), float(max(np.mean(np.square(mean - centre) - var), 1e-5))
    return out


def load(paths):
    rows, seen = [], set()
    for path in paths:
        with path.open() as f:
            short = bool(json.loads(next(f))["short"])
        for r in saved(path):
            key = r["root"]["seed"], tuple(r["root"]["fingerprint"])
            if key in seen:
                continue
            seen.add(key)
            r["short"] = short
            r["own"], r["gains"] = gains(r) if "result" in r else ((r["root"]["action"], tuple(r["root"]["picks"])), [])
            rows.append({k: r[k] for k in ("root", "short", "own", "gains")})
    prior = spread(rows)
    for r in rows:
        shrunk = []
        for move, mean, var, rival in r["gains"]:
            centre, true = prior[r["root"]["kind"], r["short"], rival]
            shrunk.append((move, (mean * true + centre * var) / (true + var), mean, rival))
        r["gains"] = shrunk
    return rows, prior


def inputs_of(rows, receipt, model_path, slots=64):
    """What the model is given in every decision, from replaying its game."""
    parts = []
    for at in range(0, len(rows), slots):
        roots = [r["root"] for r in rows[at:at + slots]]
        with closing(SuccessorNative(roots, len(roots), receipt=receipt, model_path=model_path)) as native:
            on, b, packet = native.input_rows(native.reset([(i, 0) for i in range(len(roots))], False))
            if not all(native.verify(on, list(range(len(roots))))):
                raise ValueError("replayed decision differs from the recorded one")
            parts.append([np.array(a) for a in (*b, *packet.arrays())])
    return [np.concatenate(c) for c in zip(*parts, strict=True)]


def likelihood(model, dev, data, rows, moves):
    """Log-probability of each of `moves`, one of them for every entry of `rows`."""
    rows = np.asarray(rows)
    pick = [c[rows] for c in data]
    forced = (torch.tensor([m[0] for m in moves], device=dev),
              torch.tensor(np.array([exact.pad_macro(*m) for m in moves]), device=dev, dtype=torch.long))
    return exact.actor(model, dev, *pick[:5], exact.Packet(*pick[5:]), forced=forced)[2]


def chosen(r, rng):
    """The moves of a decision one step looks at, with their gains; the own move and the rival are always there."""
    rival = [g for g in r["gains"] if g[3]]
    rest = [g for g in r["gains"] if not g[3]]
    some = [rest[k] for k in rng.permutation(len(rest))[:MOVES - 1 - len(rival)]] if rng is not None else []
    return [r["own"], *(g[0] for g in rival + some)], [0.0, *(g[1] for g in rival + some)]


@torch.no_grad()
def measure(model, dev, data, rows, ids, size=48):
    """On decisions never trained on: how often the rival is now preferred, and what that wins in worlds that did not choose it."""
    out = collections.defaultdict(list)
    ids = [i for i in ids if any(g[3] for g in rows[i]["gains"])]
    for at in range(0, len(ids), size):
        batch = ids[at:at + size]
        rival = [next(g for g in rows[i]["gains"] if g[3]) for i in batch]
        lp = likelihood(model, dev, data, [*batch, *batch], [*(rows[i]["own"] for i in batch), *(g[0] for g in rival)]).view(2, -1)
        for i, g, better in zip(batch, rival, (lp[1] > lp[0]).tolist(), strict=True):
            for key in (f"{'short' if rows[i]['short'] else 'long'} {rows[i]['root']['kind']}", "all short" if rows[i]["short"] else "all long"):
                out[key].append((better, g[2] if better else 0.0, max(g[2], 0.0)))
    report = {}
    for key, v in sorted(out.items()):
        v = np.array(v, float)
        report[key] = dict(n=len(v), switched=round(v[:, 0].mean(), 3), gain=round(100 * v[:, 1].mean(), 2),
                           error=round(100 * v[:, 1].std() / len(v) ** .5, 2), possible=round(100 * v[:, 2].mean(), 2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path, nargs="+")
    p.add_argument("--start", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=8, help="decisions with tested moves per step; as many again hold the policy")
    p.add_argument("--hold", type=float, default=1.0)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    dev, rng, t0 = "cuda" if torch.cuda.is_available() else "cpu", np.random.default_rng(0), time.monotonic()
    receipt = qualified_receipt()
    rows, prior = load(args.labels)
    data = inputs_of(rows, receipt, args.start)
    model, config = exact.load_successor(args.start, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, dev)
    model.eval()
    old = copy.deepcopy(model).requires_grad_(False)
    apart = np.array([r["root"]["seed"] % HELD_OUT == 0 for r in rows])
    taught = np.array([bool(r["gains"]) for r in rows])
    teach, hold, test = np.flatnonzero(~apart & taught), np.flatnonzero(~apart & ~taught), np.flatnonzero(apart & taught)
    print(json.dumps(dict(decisions=len(rows), teach=len(teach), hold=len(hold), held_out=len(test), seconds=round(time.monotonic() - t0),
                          prior={" ".join(map(str, k)): [round(100 * v[0], 2), round(100 * v[1] ** .5, 2)] for k, v in prior.items()})), flush=True)
    print(json.dumps(dict(epoch=0, held_out=measure(model, dev, data, rows, test))), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps = args.epochs * (len(teach) // args.batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 50) * max(0.05, 1 - k / steps))
    for epoch in range(1, args.epochs + 1):
        total = collections.Counter()
        order = rng.permutation(teach)
        for at in range(0, len(order) - args.batch + 1, args.batch):
            ids, moves, target, groups = [], [], [], []
            for g, i in enumerate(order[at:at + args.batch]):
                m, gain = chosen(rows[i], rng)
                ids += [i] * len(m)
                moves += m
                target += gain
                groups += [g] * len(m)
            still = rng.choice(hold, min(len(hold), 2 * args.batch), replace=False)
            ids += [*still]
            moves += [rows[i]["own"] for i in still]
            with torch.no_grad():
                before = likelihood(old, dev, data, ids, moves)
            now = likelihood(model, dev, data, ids, moves)
            n, groups = len(groups), torch.tensor(groups, device=dev)
            goal = before[:n] / FLATTEN + torch.tensor(target, device=dev, dtype=before.dtype) / BETA

            def share(x):
                top = x.new_full((args.batch,), -torch.inf).scatter_reduce(0, groups, x, "amax")
                return x - top[groups] - x.new_zeros(args.batch).index_add(0, groups, (x - top[groups]).exp()).log()[groups]  # noqa: B023

            q, r = share(goal), share(now[:n])
            learn = (q.exp() * (q - r)).sum() / args.batch
            # Own moves stay as likely as they were: exact for the move, so card choices are held too.
            keep = torch.nn.functional.huber_loss(now[n:], before[n:]) if len(still) else now.sum() * 0
            loss = learn + args.hold * keep
            if not torch.isfinite(loss):
                raise FloatingPointError("the loss is not finite")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            plan.step()
            total.update(learn=learn.item(), keep=keep.item(), steps=1)
        print(json.dumps(dict(epoch=epoch, learn=round(total["learn"] / total["steps"], 4), keep=round(total["keep"] / total["steps"], 4),
                              held_out=measure(model, dev, data, rows, test), seconds=round(time.monotonic() - t0))), flush=True)
    with atomic(args.out) as f:
        torch.save(dict(model=model.state_dict(), config=config, successor_contract=receipt), f)


if __name__ == "__main__":
    main()
