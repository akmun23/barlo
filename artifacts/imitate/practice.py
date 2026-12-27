"""Our own model gets better from its own games: it plays, learns from what each move led to, and plays on. RESEARCH ONLY.

One process with a graphics card, or many on ordinary processors, one per core, each with its own games; what they learn
is averaged at every step, so all hold the same model. A move is judged by how the chance of winning, by the model's own estimate, changes over the
decisions after it, up to a real win or loss (generalised advantage estimation, then PPO). Playing is cheap and
learning is dear, so decisions are learned from in proportion to how much they can teach, and weighted to stay fair.

Moves are drawn from the policy, but it plays for real by taking the likeliest. A policy as undecided as imitation leaves
it won 39% drawn and 51% likeliest, and practice then improved the drawn play and harmed the real one. So it is first
made --sharp times as decided, which changes no likeliest move (0.5 heat: 48%, 0.3 heat: 51%).

A share of the games starts from positions of a puzzle bank, those about the rarest items and antes most often, with
all hidden cards drawn anew. The saved model is the running average of the weights. Goes on where it was stopped.
"""

import argparse
import collections
import gc
import gzip
import json
import os
import time
from contextlib import closing
from pathlib import Path

import antezero_sim
import computed
import numpy as np
import successor_actor as exact
import torch
import torch.distributed as dist
from antezero_agent.env import DECKS
from label_batch import numpy_moves
from own_terminal_teacher import SuccessorNative

LOST = ("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end")
#: Positions of the bank that each process starts games from.
STARTS = 1000


class HalfPrecision(computed.WithTokens):
    """The encoder with gradients, in 16 bits."""

    def forward(self, x, src_key_padding_mask):
        x = self.add(x)
        with torch.autocast(x.device.type, torch.bfloat16):
            return computed.PackedEncoder.forward(self, x, src_key_padding_mask).float()


def advantages(value, gone, trace):
    """What each move turned out better or worse than expected: `value` (T + 1, N) before every move and at the end,
    `gone` (T, N) says how a game ended with that move, 1 won, 2 lost, 3 given up unjudged."""
    gain, after = np.zeros(gone.shape), np.zeros(gone.shape[1])
    for t in range(len(gone) - 1, -1, -1):
        to = np.select([gone[t] == 0, gone[t] == 3], [value[t + 1], value[t]], gone[t] == 1)
        after = gain[t] = to - value[t] + trace * after * (gone[t] == 0)
    return gain


class Table:
    """Games that never stop: a lane whose game ends starts another."""

    def __init__(self, args, receipt, seed, roots):
        self.args, self.seed, self.roots, self.rng = args, seed, roots, np.random.default_rng(seed)
        self.native = SuccessorNative(roots, args.lanes, receipt=receipt, model_path=args.start, threads=args.threads)
        self.live, self.kind, self.ended = np.zeros(args.lanes, np.uint8), np.zeros(args.lanes, int), []

    def deal(self):
        native, dead = self.native, np.flatnonzero(self.live == 0)
        whole, fresh, seeds = [], np.zeros(native.n, np.uint8), np.zeros(native.n, np.uint64)
        for lane in dead:
            self.seed += 1
            self.live[lane] = 1
            if self.roots and self.rng.random() < self.args.puzzles and not native.redraw([(int(self.rng.integers(len(self.roots))), self.seed)], [int(lane)]):
                self.kind[lane] = 1
            else:
                whole.append(lane)
                self.kind[lane], fresh[lane], seeds[lane] = 0, 1, self.seed
                native.env.set_start(int(lane))
                native.env.set_deck(int(lane), DECKS[self.seed % len(DECKS)], 8)
        if whole:
            native.core.reset_active(seeds, fresh, *native.buf)

    @torch.no_grad()
    def play(self, model, encoder):
        """The decisions of `steps` moves in every lane, each with its advantage and the return the critic should expect."""
        native, n, steps = self.native, self.args.lanes, self.args.steps
        value, gone = np.zeros((steps + 1, n)), np.zeros((steps, n), np.int8)  # 1: won, 2: lost, 3: given up
        rows = []
        for t in range(steps + 1):
            while True:
                self.deal()
                try:
                    on, inputs, packet = native.input_rows(self.live)
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for lane in {row[0] for row in e.details}:
                        self.live[lane] = 0
                        if t and not gone[t - 1, lane]:
                            gone[t - 1, lane] = 3
            result = exact._actor_from_valid_packet(model, self.args.dev, *inputs, packet, encoder_type=encoder, sample=True)
            value[t] = model.value(result[4]).clamp(0, 1).cpu().numpy()
            if t == steps:
                break
            a, picks = map(np.ascontiguousarray, numpy_moves(result))
            rows.append((*inputs, *packet.arrays(), a, picks, result[2].cpu().numpy()))
            info = native.core.step_active(a, picks, self.live, *native.buf)
            if info["illegal"].any():
                raise RuntimeError("illegal move")
            for key in LOST:
                lanes = np.asarray(info[key], bool) & (self.live == 1)
                gone[t, lanes], self.live[lanes] = 3, 0
            for lane, (won, ante) in exact.successor_terminal_status(info, self.live):
                gone[t, lane], self.live[lane] = 1 if won else 2, 0
                self.ended.append((self.kind[lane], won, ante))
        gain, seen = advantages(value, gone, self.args.trace), advantages(value, gone, 0.95)
        data = [np.concatenate(c) for c in zip(*rows, strict=True)]
        return data, gain.ravel().astype(np.float32), np.clip(value[:-1] + seen, 0, 1).ravel().astype(np.float32), value[:-1].ravel()


def positions(paths, n, seed):
    """n positions of the banks, those that show what the fewest others show most often."""
    games, rows = [], []
    for path in paths:
        with gzip.open(path, "rt") as f:
            next(f)
            for g in map(json.loads, f):
                rows += [(len(games), d["length"], d["cells"]) for d in g["decisions"]]
                games.append(g["script"])
    seen = collections.Counter(c for r in rows for c in r[2])
    weight = np.array([sum(1 / seen[c] for c in r[2]) for r in rows])
    return [dict(script=games[rows[k][0]][:rows[k][1]]) for k in np.random.default_rng(seed).choice(len(rows), n, p=weight / weight.sum())]


def chance_loss(model, v, chance):
    """The critic learned from games won or lost, so a chance of 0.6 is six wins in ten to it, not a result of 0.6. Taught
    the latter it changed its whole output in every game, and the policy, which shares its layers, got worse."""
    return chance * model.value_loss(v, torch.ones_like(chance)) + (1 - chance) * model.value_loss(v, torch.zeros_like(chance))


def together(x):
    """The sum over all processes."""
    x = torch.as_tensor(np.asarray(x, np.float64))
    dist.all_reduce(x)
    return x.numpy()


def learn(model, mean, opt, table, played, args, only_value):
    data, gain, target, _ = played
    lp = data[-1]
    size = (together([np.square(gain).sum()])[0] / together([len(gain)])[0]) ** .5 + 1e-6
    # A move the model was sure of cannot be made much likelier; one that changed little teaches little.
    teach = np.abs(gain) / size * (1 - np.exp(lp)) + 0.03
    wanted = args.share * len(gain)
    keep = np.minimum(1, teach / teach.mean() * args.share)
    for _ in range(5):  # what is cut off at 1 goes to the others
        keep = np.minimum(1, keep * (wanted / keep.sum()))
    chosen = table.rng.permutation(np.flatnonzero(table.rng.random(len(keep)) < keep))
    dev = args.dev

    def on(z):
        return torch.from_numpy(z).to(dev)

    total, note = together([len(gain)])[0], collections.Counter()
    params = [p for p in model.parameters() if p.requires_grad]
    for ids in np.array_split(chosen, args.batches):
        ids = ids[np.argsort((data[0][ids] != 0).sum(1))]
        for s in range(0, len(ids), args.micro):
            k = ids[s:s + args.micro]
            part = [c[k] for c in data]
            _, _, now, entropy, v = exact._actor_from_valid_packet(
                model, dev, *part[:5], exact.Packet(*part[5:-3]), forced=(on(part[-3]).long(), on(part[-2]).long()),
                encoder_type=HalfPrecision)
            w = on(1 / keep[k]).float() * args.batches / total
            change = now - on(part[-1])
            a, ratio = on(gain[k] / size).float(), change.exp()
            better = torch.minimum(a * ratio, a * ratio.clamp(1 - args.clip, 1 + args.clip))
            critic = chance_loss(model, v, on(target[k]))
            loss = (w * (args.critic * critic - (0 if only_value else 1) * (better + args.entropy * entropy))).sum()
            loss.backward()
            with torch.no_grad():
                share = w / args.batches
                note.update(critic=float((share * critic).sum()), entropy=float((share * entropy).sum()),
                            kl=float((share * (change.expm1() - change)).sum()), clipped=float((share * ((ratio - 1).abs() > args.clip)).sum()))
        grads = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).ravel() for p in params])
        if dist.get_world_size() > 1:
            dist.all_reduce(grads)
        norm = float(grads.norm())
        if not np.isfinite(norm):
            raise FloatingPointError("the gradient is not finite")
        grads *= min(1, 0.5 / (norm + 1e-6))
        at = 0
        for p in params:
            p.grad = grads[at:at + p.numel()].view_as(p).clone()
            at += p.numel()
        opt.step()
        opt.zero_grad(set_to_none=True)
        note["norm"] += norm / args.batches / dist.get_world_size()
        with torch.no_grad():
            torch._foreach_lerp_(list(mean.values()), [v for v in model.state_dict().values() if v.is_floating_point()], 1 - args.average)
    note["learned"] = len(chosen)
    names = sorted(note)
    return dict(zip(names, together([note[k] for k in names]).tolist(), strict=True)) | dict(size=size)


def sharpen(model, times):
    """Every choice, of the action and of each card, `times` as decided."""
    order = model.computed.successor_order
    with torch.no_grad():
        for layer in (model.verb_head, model.glob_head, model.jmove_gate, order.gate, model.sel_k, model.computed.pick[-1], order.pick):
            for q in layer.parameters():
                q *= times
        model.sel_stop *= times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, nargs="*", default=[])
    p.add_argument("--puzzles", type=float, default=0.25, help="share of games that start from the bank")
    p.add_argument("--seed", type=int, required=True, help="first seed; every process and every start has its own range after it")
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--warm", type=int, default=10, help="first iterations, in which only the critic's own layers learn")
    p.add_argument("--sharp", type=float, default=1.0, help="how much more decided the policy is made before the first round")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--micro", type=int, default=48)
    p.add_argument("--lanes", type=int, default=32)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--share", type=float, default=0.25, help="of the decisions played that are learned from")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--trace", type=float, default=0.95, help="how far ahead a move is judged; the critic itself always looks far")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--critic", type=float, default=0.25)
    p.add_argument("--entropy", type=float, default=0.0)
    p.add_argument("--average", type=float, default=0.995)
    p.add_argument("--every", type=int, default=25)
    args = p.parse_args()
    args.dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    from cpu_encoder import encoder

    receipt = exact.native_receipt_fields(exact.native_binary_sha(antezero_sim))
    model, config = exact.load_successor(args.start, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, args.dev)
    model.eval()
    if args.sharp != 1:
        sharpen(model, args.sharp)  # a saved state, if there is one, replaces it below
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
    state, done = args.out.with_suffix(".state.pt"), 0
    mean = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    if state.exists():
        old = torch.load(state, map_location=args.dev, weights_only=True)
        model.load_state_dict(old["model"]), opt.load_state_dict(old["opt"])
        done = old["done"]
        mean = {k: old["mean"][k].clone() for k in mean}
        del old
    for group in opt.param_groups:
        group["lr"] = args.lr
    # Never the same games twice: every start of the program counts on from the iterations already done.
    seed = args.seed + (done // args.every) * 10**8 + rank * 2 * 10**6
    torch.manual_seed(seed)
    roots = [[]]
    if args.bank and args.puzzles:
        some = positions(args.bank, STARTS * world, seed) if rank == 0 else None
        dist.scatter_object_list(roots, [some[k::world] for k in range(world)] if rank == 0 else None)
        del some
    table, t0 = Table(args, receipt, seed, roots[0]), time.monotonic()
    while done < args.iterations:
        t = [time.monotonic()]
        warm = done < args.warm
        for n, q in model.named_parameters():
            q.requires_grad_(not warm or n.startswith("v."))
        fast = model.__dict__["_research_encoder"] = None
        gc.collect()  # the last round's encoder refers to itself, and holds a copy of all weights
        fast = encoder(model, "bf16") if args.dev == "cpu" else HalfPrecision
        t.append(time.monotonic())
        played = table.play(model, fast)
        t.append(time.monotonic())
        note = learn(model, mean, opt, table, played, args, warm)
        t.append(time.monotonic())
        done += 1
        error = np.square(played[2] - played[3])
        whole = [e for e in table.ended if not e[0]]
        puzzle = [e for e in table.ended if e[0]]
        table.ended = []
        sums = together([len(whole), sum(e[1] for e in whole), sum(e[2] for e in whole), len(puzzle), sum(e[1] for e in puzzle), len(error), error.sum()])
        if rank == 0:
            note |= dict(iteration=done, seconds=round(time.monotonic() - t0), spent=np.diff(t).round(1).tolist(),
                         games=int(sums[0]), won=sums[1] / max(1, sums[0]), ante=sums[2] / max(1, sums[0]), puzzles=int(sums[3]), puzzles_won=sums[4] / max(1, sums[3]),
                         played=int(sums[5]))
            print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in note.items()}), flush=True)
            if done % args.every == 0 or done == args.iterations:
                whole = {**model.state_dict(), **mean}
                for path, content in ((args.out, dict(model=whole, config=config, successor_contract=receipt)),
                                      (state, dict(model=model.state_dict(), mean=mean, opt=opt.state_dict(), done=done))):
                    tmp = path.with_name(path.name + ".tmp")
                    torch.save(content, tmp)
                    tmp.replace(path)
    with closing(table.native):
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
