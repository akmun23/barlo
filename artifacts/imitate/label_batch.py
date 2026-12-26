"""Label decisions of our own model by playing the alternatives out. RESEARCH ONLY.

Our model plays Gold games; one decision per game is sampled. Its own move and
the most likely other actions are then played to the end by the same model, all
in the same worlds. A world keeps everything the player can see and redraws the
rest. A world that any alternative cannot finish on supported evidence is
withheld for all of them, never counted as a loss.
"""
import argparse
import collections
import json
import math
import time
from itertools import combinations
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from label_journal import sha
from own_terminal_teacher import SuccessorNative
from successor_mechanic_candidates import VMAP, CandidateTargetShortage, successor_candidate_arms

NAMES = exact.CANONICAL_ACTIONS
PHASES = {"play": (1,), "shop": (3,), "pack": (4, 5, 6, 7, 8), "blind": (0,)}
WORLD_BASE = 95_000_000_000


def numpy_moves(result):
    return (result[0].cpu().numpy().astype(np.int32), result[1].cpu().numpy().astype(np.int32))


@torch.no_grad()
def harvest(model, dev, n, base, antes, wanted=None):
    """One sampled decision per game with at least two legal actions; `wanted(obs, packet, row)` narrows it."""
    env = BalatroVecEnv(n, threads=6, **exact.exact_options({**mh.options(), "record": True}))
    core, seen = env._core, exact.Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    rng, kinds = np.random.default_rng(base), list(PHASES)
    live, matched, roots = np.ones(n, np.uint8), np.zeros(n, int), {}
    for i in range(n):
        env.set_deck(i, DECKS[i % len(DECKS)], 8)
    core.reset_active(np.arange(n, dtype=np.uint64) + base, live, *buf)
    while live.any():
        on = np.flatnonzero(live)
        b = [z[on] for z in buf]
        try:
            packet = seen.rows(live, on)
        except exact.UnsupportedPublicEvidence as e:
            live[[i for i, _ in e.details]] = 0
            continue
        a, p = numpy_moves(exact.actor(model, dev, *b, packet))
        for j, i in enumerate(on):
            kind, ante = kinds[i % len(kinds)], int(b[0][j, 10])
            if int(b[0][j, :10].argmax()) not in PHASES[kind] or not antes[0] <= ante <= antes[1] or b[2][j].sum() < 2:
                continue
            if wanted is not None and not wanted(b[0][j], packet, j):
                continue
            matched[i] += 1
            if rng.random() * matched[i] < 1:
                roots[int(i)] = dict(
                    deck=DECKS[i % len(DECKS)], seed=base + int(i), ante=ante, kind=kind, action=int(a[j]),
                    picks=[int(x) for x in p[j] if x >= 0], hctx=b[4][j].tolist(), zone_counts=packet.zone_counts[j].tolist(),
                    script=core.recorded_scripts([int(i)])[0],
                    fingerprint=[int(v) for v in core.policy_fingerprints(np.asarray([i], np.int64), *buf)[0]])
        act, picks = np.full(n, -1, np.int32), np.full_like(env._cards, -1)
        act[on], picks[on] = a, p
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("model proposed an illegal move")
        live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
    env.close()
    return [roots[i] for i in sorted(roots)]


class Labeller(SuccessorNative):
    @torch.no_grad()
    def arms(self, model, dev, most):
        """The model's move first, then its best version of each other likely action."""
        out = {}
        for i, root in enumerate(self.rows):
            active = self.reset([(i, 0)], False)
            on, b, packet = self.input_rows(active)
            if not all(self.verify(on, [i])):
                raise ValueError("replayed decision differs from the recorded one")
            self.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            own = (root["action"], tuple(root["picks"]))
            again = numpy_moves(exact.actor(model, dev, *b, packet))
            if own != (int(again[0][0]), exact.unpack_macro(int(again[0][0]), again[1][0])):
                raise ValueError("model does not repeat its recorded move")
            try:
                every = successor_candidate_arms(root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], VMAP, packet, 0)
            except CandidateTargetShortage as e:
                out[i] = str(e)
                continue
            every = list(dict.fromkeys([own, *((int(a), tuple(p)) for a, p in every)]))
            lp = []
            for k in range(0, len(every), 64):
                part = every[k : k + 64]
                rep = np.zeros(len(part), int)
                forced = (torch.tensor([a for a, _ in part], device=dev),
                          torch.tensor(np.stack([exact.pad_macro(a, p) for a, p in part]), device=dev).long())
                lp += exact.actor(model, dev, *(z[rep] for z in b), exact.Packet(*(z[rep] for z in packet.arrays())), forced=forced)[2].tolist()
            best = {}
            for arm, v in zip(every, lp, strict=True):
                if arm[0] != own[0] and v > best.get(arm[0], (None, -math.inf))[1]:
                    best[arm[0]] = arm, v
            likely = [arm for arm, _ in sorted(best.values(), key=lambda q: -q[1])[: self.n - 1]]
            same = self.rejoining(model, dev, i, [own, *likely])
            others = [arm for arm in likely if arm not in same][: most - 1]
            out[i] = [own, *others] if others else "no alternative leads elsewhere"
        return out

    def rejoining(self, model, dev, i, arms, worlds=2, steps=12):
        """Alternatives that only reorder the model's plan: their line comes back
        to a decision of the model's own line in every world tried."""
        same = set(arms[1:])
        for w in range(worlds):
            live = self.reset([(i, WORLD_BASE - 1 - w)] * len(arms), True)
            self.verify_packet(live, [i] * len(arms))
            seen = [set() for _ in arms]
            for step in range(steps):
                on = np.flatnonzero(live)
                act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
                if step == 0:
                    for k, (a, p) in enumerate(arms):
                        act[k], picks[k] = a, exact.pad_macro(a, p)
                else:
                    try:
                        on, b, packet = self.input_rows(live)
                    except exact.UnsupportedPublicEvidence as e:
                        live[[k for k, _ in e.details]] = 0
                        on = np.flatnonzero(live)
                        if not len(on):
                            break
                        on, b, packet = self.input_rows(live)
                    for k, fp in zip(on, self.core.policy_fingerprints(np.asarray(on, np.int64), *self.buf), strict=True):
                        seen[k].add(tuple(fp))
                    act[on], picks[on] = numpy_moves(exact.actor(model, dev, *b, packet))
                info = self.core.step_active(act, picks, live, *self.buf)
                if info["illegal"][on].any():
                    raise RuntimeError("illegal move while screening alternatives")
                live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
                if not live.any():
                    break
            same &= {arm for arm, s in zip(arms[1:], seen[1:], strict=True) if s & seen[0]}
        return same

    @torch.no_grad()
    def play_out(self, model, dev, tasks):
        """{(root, arm, world): [won, ante, blinds beaten, approximate order] or None if withheld}."""
        results, queue, job = {}, iter(tasks), [None] * self.n
        live, blinds = np.zeros(self.n, np.uint8), np.zeros(self.n, int)
        while True:
            fresh, free = {}, np.flatnonzero(live == 0)
            for lane, task in zip(free, queue):
                fresh[int(lane)] = job[lane] = task
            if fresh:
                started = self.reset([(i, w) for i, _, w in fresh.values()], True, lanes=list(fresh))
                # Same public decision in the new world, down to every model input.
                self.verify_packet(started, [fresh[k][0] for k in sorted(fresh)])
                live[started == 1], blinds[started == 1] = 1, 0
            if not live.any():
                return results
            act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
            going = live.copy()
            going[list(fresh)] = 0
            while going.any():
                try:
                    on, b, packet = self.input_rows(going)
                except exact.UnsupportedPublicEvidence as e:
                    for lane in {i for i, _ in e.details}:
                        results[job[lane]] = None
                        live[lane] = going[lane] = 0
                    continue
                act[on], picks[on] = numpy_moves(exact.actor(model, dev, *b, packet))
                break
            for lane, (_, (a, p), _) in fresh.items():
                act[lane], picks[lane] = a, exact.pad_macro(a, p)
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal move while playing out")
            for lane in on:
                blinds[lane] += int(info["blinds"][lane])
                if info["truncated"][lane]:
                    results[job[lane]] = None
                elif info["terminated"][lane]:
                    results[job[lane]] = [int(info["won"][lane]), int(info["ante"][lane]), int(blinds[lane]),
                                          int(info["approximate_rng_order"][lane])]
                if info["truncated"][lane] or info["terminated"][lane]:
                    live[lane] = 0


def sign_p(better, worse):
    """Two-sided exact sign test on the worlds where two alternatives differ."""
    n = better + worse
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(better, worse), n + 1)) / 2**n) if n else 1.0


def compare(x, y):
    """y against x over the worlds both have: wins first, blinds beaten as the finer measure."""
    both = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    row = dict(worlds=len(both))
    for name, at in (("win", 0), ("blinds", 2)):
        d = [b[at] - a[at] for a, b in both]
        up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
        row[name] = dict(mean=round(float(np.mean(d)), 3) if d else None, better=up, worse=down, p=round(sign_p(up, down), 4))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", type=int, default=8)
    p.add_argument("--arms", type=int, default=4)
    p.add_argument("--worlds", type=int, default=24)
    p.add_argument("--antes", type=int, nargs=2, default=(1, 3))
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--seed-base", type=int, default=94_000_000_000)
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.monotonic()
    native_sha = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    receipt = exact.native_receipt_fields(native_sha)
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    model = exact.load_successor(args.model, probe.groups, antezero_sim, receipt, dev)[0].eval()
    probe.close()
    roots = harvest(model, dev, args.roots, args.seed_base, args.antes)
    print(f"{len(roots)} decisions sampled, {time.monotonic() - t0:.0f}s", flush=True)
    native = Labeller(roots, args.slots, receipt=receipt, model_path=args.model, threads=6)
    try:
        arms = native.arms(model, dev, args.arms)
        ready = {i: v for i, v in arms.items() if not isinstance(v, str)}
        tasks = [(i, arm, WORLD_BASE + roots[i]["seed"] % 10**8 * 1000 + w) for i, v in ready.items() for w in range(args.worlds) for arm in v]
        done = native.play_out(model, dev, tasks)
        # The same tasks in another order and other lanes must end the same.
        check = tasks[:: max(1, len(tasks) // 32)][::-1]
        if native.play_out(model, dev, check) != {t: done[t] for t in check}:
            raise ValueError("playing the same task again gave another result")
    finally:
        native.close()
    rows, skipped = [], {i: v for i, v in arms.items() if isinstance(v, str)}
    for i, v in ready.items():
        seeds = [WORLD_BASE + roots[i]["seed"] % 10**8 * 1000 + w for w in range(args.worlds)]
        outcomes = [[done[i, arm, s] for s in seeds] for arm in v]
        pairs = [dict(a=a, b=b, **compare(outcomes[a], outcomes[b])) for a, b in combinations(range(len(v)), 2)]
        rows.append(dict(root=roots[i], arms=v, seeds=seeds, outcomes=outcomes, pairs=pairs))
    args.out.write_text(json.dumps(dict(native=native_sha, model=sha(args.model), stake=8, rows=rows,
                                        skipped=[dict(root=roots[i], reason=r) for i, r in skipped.items()])))
    for r in rows:
        q = r["root"]
        print(f"\n{q['deck']} {q['seed']} ante {q['ante']} {q['kind']}")
        for arm, out in zip(r["arms"], r["outcomes"], strict=True):
            ok = [x for x in out if x is not None]
            print(f"  {NAMES[arm[0]]} {list(arm[1])}: wins {sum(x[0] for x in ok)}/{len(ok)}, blinds {np.mean([x[2] for x in ok]):.1f}")
    pairs = [q for r in rows for q in r["pairs"]]
    print(f"\n{len(rows)} labelled, skipped {collections.Counter(skipped.values())}, {len(tasks)} playouts, "
          f"{sum(v is None for v in done.values())} withheld, {len(check)} repeated identically, {time.monotonic() - t0:.0f}s")
    print(f"{len(pairs)} pairs: win differs p<0.05 in {sum(q['win']['p'] < .05 for q in pairs)}, "
          f"blinds in {sum(q['blinds']['p'] < .05 for q in pairs)}; same result everywhere {sum(not (q['win']['better'] + q['win']['worse'] + q['blinds']['better'] + q['blinds']['worse']) for q in pairs)}")


if __name__ == "__main__":
    main()
