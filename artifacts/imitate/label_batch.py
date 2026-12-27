"""Label decisions by playing the alternatives out. RESEARCH ONLY.

Our model plays Gold games and one decision per game is sampled. The model does
not choose what is tested: every legal kind of action is, with several versions
where cards are chosen. They race: all play a few shared worlds, the weaker ones
drop out and the rest get more. The winner is then judged against the model's
own move in fresh worlds the race never saw, so a lucky run is not a label.

A world keeps everything the player can see and redraws the rest. The model only
plays the rest of the game after each alternative. A world it cannot finish on
supported evidence is withheld, never counted as a loss.
"""
import argparse
import collections
import hashlib
import itertools
import json
import math
import struct
import time
from pathlib import Path

import antezero_sim
import computed
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import sha
from own_terminal_teacher import SuccessorNative
from successor_mechanic_candidates import VMAP, CandidateTargetShortage, successor_candidate_arms

from barlo.eval import research_options

NAMES = exact.CANONICAL_ACTIONS
PHASES = {"play": (1,), "shop": (3,), "pack": (4, 5, 6, 7, 8), "blind": (0,)}
WORLD_BASE = 95_000_000_000
REJOIN_WORLDS = 2
#: Worlds in which the model's own move must reach the goal every time for a short puzzle to be left out.
SCOUT_WORLDS = 24
#: Blinds a short puzzle goes on for: a move during a blind shows its worth in that blind, any other in the next ante.
SHORT = {"play": 1, "shop": 3, "pack": 3, "blind": 3}
HARVEST_THREADS = 6
#: Columns of `public_facts_into`.
FACTS = 19
#: Share of the positions met before that are worked out again to check them.
AUDIT = 1 / 32
#: What a face-down card shows for its kind, in column 1 of its token.
HIDDEN = 300
#: A remembered move: action, card slots and what the model was given.
MOVE = struct.Struct(f"<h{exact.WIDTH}s8s")
MOVE_ROW = np.dtype([("action", "<i2"), ("picks", "i1", exact.WIDTH), ("inputs", "V8")])


class HalfPrecision(computed.WithTokens):
    """The encoder in 16 bits, for playing games on: about twice as fast, and nearly always the same move."""

    def forward(self, x, src_key_padding_mask):
        with torch.autocast(x.device.type, torch.float16):
            out = super().forward(x, src_key_padding_mask).float()
        if not torch.isfinite(out).all():
            raise FloatingPointError("16 bits are too few for this position")
        return out


def packet_prints(packet):
    columns = [np.ascontiguousarray(a).reshape(len(a), -1).view(np.uint8) for a in packet.arrays()]
    return [hashlib.blake2b(row, digest_size=8).digest() for row in np.concatenate(columns, 1)]


def numpy_moves(result):
    actions, picks = result[:2]
    if actions.is_cuda:
        moves = torch.cat((actions[:, None], picks), 1).int().cpu().numpy()
        return moves[:, 0], moves[:, 1:]
    return actions.cpu().numpy().astype(np.int32), picks.cpu().numpy().astype(np.int32)


def root_at(b, a, p, packet, fingerprint, j):
    """What proves that a replayed decision is the one in row `j` of the batch, and the model's move there."""
    return dict(
        ante=int(b[0][j, 10]), state=int(b[0][j, :10].argmax()), action=int(a[j]), picks=[int(x) for x in p[j] if x >= 0],
        hctx=b[4][j].tolist(), zone_counts=packet.zone_counts[j].tolist(), fingerprint=[int(v) for v in fingerprint])


@torch.no_grad()
def harvest(model, dev, n, base, antes, wanted=None):
    """One sampled decision per game with at least two legal actions; `wanted(obs, packet, row)` narrows it."""
    env = BalatroVecEnv(n, threads=HARVEST_THREADS, **exact.exact_options({**research_options(), "record": True}))
    core, seen = env._core, exact.Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    rng, kinds = np.random.default_rng(base), list(PHASES)
    live, matched, roots = np.ones(n, np.uint8), np.zeros(n, int), {}
    for i in range(n):
        env.set_deck(i, DECKS[i % len(DECKS)], 8)
    core.reset_active(np.arange(n, dtype=np.uint64) + base, live, *buf)
    while live.any():
        try:
            on, b, packet, result = seen.decide(model, dev, buf, live)
        except exact.UnsupportedPublicEvidence as e:
            live[[i for i, _ in e.details]] = 0
            continue
        a, p = numpy_moves(result)
        prints = None
        for j, i in enumerate(on):
            kind, ante = kinds[i % len(kinds)], int(b[0][j, 10])
            if int(b[0][j, :10].argmax()) not in PHASES[kind] or not antes[0] <= ante <= antes[1] or b[2][j].sum() < 2:
                continue
            if wanted is not None and not wanted(b[0][j], packet, j):
                continue
            matched[i] += 1
            if rng.random() * matched[i] < 1:
                if prints is None:
                    prints = core.policy_fingerprints(on, *buf)
                roots[int(i)] = dict(
                    root_at(b, a, p, packet, prints[j], j),
                    seed=base + int(i), deck=DECKS[i % len(DECKS)], kind=kind, script=core.recorded_scripts([int(i)])[0])
        act, picks = np.full(n, -1, np.int32), np.full_like(env._cards, -1)
        act[on], picks[on] = a, p
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("model proposed an illegal move")
        live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
    env.close()
    return [roots[i] for i in sorted(roots)]


def spread(own, every, packet, versions, rng):
    """Alternatives covering every legal action, chosen without asking the model.

    A play keeps the card sets the engine's own scoring rates best; discards and
    card targets are drawn at random. Pure reordering is tested only where the
    engine finds an order that scores more.
    """
    kinds = collections.defaultdict(list)
    for a, p in every:
        name = NAMES[a]
        if (a, tuple(p)) != own and a not in (exact.JOKER_ACTION, exact.HAND_ACTION):
            # Declaring the hand changes nothing: PLAY_FLUSH and PLAY of the same cards are one move.
            kinds["PLAY" if name.startswith("PLAY") else a].append((int(a), tuple(int(x) for x in p)))
    out = []
    for kind, arms in kinds.items():
        if kind == "PLAY":
            worth = {int(m): (float(clear), float(share)) for m, (share, clear) in zip(packet.plays[0], packet.values[0], strict=True) if m > 0}
            best = {}
            for arm in arms:
                cards = sum(1 << x for x in arm[1])
                if cards in worth and (own[0] != arm[0] or set(own[1]) != set(arm[1])):
                    best.setdefault(cards, arm)
            out += [best[m] for m in sorted(best, key=worth.get, reverse=True)[:versions]]
        else:
            out += [arms[k] for k in sorted(rng.permutation(len(arms))[:versions])]
    for action, selector in ((exact.JOKER_ACTION, exact.JOKER_SELECTOR), (exact.HAND_ACTION, exact.HAND_SELECTOR)):
        gains = [(float(packet.order_features[0, k, 0]), k) for k in np.flatnonzero(packet.order_valid[0]) if packet.order_selector[0, k] == selector]
        if gains and max(gains)[0] > 0:
            arm = action, tuple(int(x) for x in packet.order_picks[0, max(gains)[1]] if x >= 0)
            if arm != own:
                out.append(arm)
    return list(dict.fromkeys(out))


class Labeller(SuccessorNative):
    #: Stop every game after the blinds in SHORT: did the move survive those, not win the run.
    short = False
    #: Stop every game after so many further decisions and take the model's own judgement of how likely it is to be won.
    horizon = 0
    #: What games are played on with.
    encoder = computed.WithTokens

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moves, self.root_keys, self.rng = {}, {}, np.random.default_rng(0)

    @torch.no_grad()
    def arms(self, model, dev, versions):
        """The model's move first, then every other legal kind of action."""
        out, spare = {}, {}
        for i, root in enumerate(self.rows):
            on, b, packet = self.input_rows(self.reset([(i, 0)], False))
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
            others = spread(own, every, packet, versions, np.random.default_rng(root["seed"]))
            if self.redraw([(i, WORLD_BASE - 1 - w) for w in range(REJOIN_WORLDS)], range(REJOIN_WORLDS)):
                out[i] = "hidden cards cannot be redrawn exactly"
                continue
            if self.short:
                # The same plan in another order ends alike in every world, so the race needs no screening for it.
                spare[i] = [own, *others]
                continue
            if len(others) >= self.n:
                raise ValueError("more alternatives than lanes")
            same = self.rejoining(model, dev, i, [own, *others]) if others else set()
            others = [arm for arm in others if arm not in same]
            out[i] = [own, *others] if others else "no alternative leads elsewhere"
        scouts = self.play_out(model, dev, [(i, v[0], WORLD_BASE - 100 - w) for i, v in spare.items() for w in range(SCOUT_WORLDS)])
        lost = {i for (i, _, _), x in scouts.items() if x is not None and not x[0]}
        for i, v in spare.items():
            out[i] = "the next blinds are already safe" if i not in lost else v if len(v) > 1 else "no alternative leads elsewhere"
        return out

    def rejoining(self, model, dev, i, arms, steps=12):
        """Alternatives that only reorder the model's plan: their line comes back
        to a decision of the model's own line in every world tried."""
        same = set(arms[1:])
        for w in range(REJOIN_WORLDS):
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

    def keys(self, on):
        """One short key per lane of all the scores and proposed orders depend on: the observation, the public context
        and the visible cards counted. Finding them is what costs, so lanes with a known key are spared it."""
        facts = np.empty((len(on), FACTS), np.float32)
        self.core.public_facts_into(on.tolist(), facts)
        columns = (np.array(self.core.policy_fingerprints(on, *self.buf), np.uint64), *self.computed.context(on), facts)
        rows = np.concatenate([np.ascontiguousarray(a).view(np.uint8).reshape(len(on), -1) for a in columns], 1)
        return [hashlib.blake2b(row, digest_size=16).digest() for row in rows]

    def concealed(self, on):
        """Which lanes have a face-down hand card or Joker. Their scores also depend on what the player has worked out
        about those cards, which no key holds."""
        obs = self.buf[0][on]
        return np.any([(obs[:, at + 1:at + n * width:width] == HIDDEN).any(1) for name, at, n, width in self.env.groups
                       if name in ("hand", "jokers")], 0)

    def audited(self, n):
        """Which of n known positions are worked out again all the same, to prove that the key says it all."""
        return self.rng.random(n) < AUDIT

    def decide(self, model, dev, active):
        """The model's moves. About a third of the positions come up again, in another world or after another first
        move: a position that is the same in every input gets the move it got before, unless a card is face down."""
        on = np.flatnonzero(active)
        keys = [j if hidden else key for j, (key, hidden) in enumerate(zip(self.keys(on), self.concealed(on), strict=True))]
        audit = self.audited(len(on))
        first = {key: j for j, key in reversed(list(enumerate(keys))) if key not in self.moves}
        todo = sorted({*first.values(), *np.flatnonzero(audit)})
        if todo:
            some = np.zeros_like(active)
            some[on[todo]] = 1
            _, inputs, packet = self.input_rows(some, snapshot=False)
            prints = packet_prints(packet)
            result = exact._actor_from_valid_packet(model, dev, *inputs, packet, encoder_type=self.encoder)
            for j, action, picks, seen in zip(todo, *numpy_moves(result), prints, strict=True):
                move = self.moves.setdefault(keys[j], MOVE.pack(action, bytes(picks.astype(np.int8)), seen))
                if MOVE.unpack(move)[2] != seen:
                    raise ValueError("a position with the same key has other inputs")
        moves = np.frombuffer(b"".join(self.moves.pop(key) if isinstance(key, int) else self.moves[key] for key in keys), MOVE_ROW)
        return on, moves["action"].astype(np.int32), moves["picks"].astype(np.int32)

    def worth(self, model, dev, active):
        """(lanes, how likely the model thinks each game is to be won from here)."""
        on, inputs, packet = self.input_rows(active, snapshot=False)
        return on, model.value(exact._actor_from_valid_packet(model, dev, *inputs, packet, encoder_type=self.encoder)[4]).clamp(0, 1).tolist()

    @torch.no_grad()
    def play_out(self, model, dev, tasks):
        """{(root, arm, world): [won, ante, blinds beaten, approximate order] or None if withheld}.

        In short puzzles, beating the blinds in SHORT is what counts as won.
        """
        results, queue, job = {}, iter(tasks), [None] * self.n
        live, blinds, age = np.zeros(self.n, np.uint8), np.zeros(self.n, int), np.zeros(self.n, int)
        goal = np.full(self.n, np.iinfo(int).max)
        act = np.empty(self.n, np.int32)
        picks = np.empty((self.n, exact.WIDTH), np.int32)
        while True:
            fresh, free = {}, np.flatnonzero(live == 0)
            for lane, task in zip(free, queue):
                fresh[int(lane)] = job[lane] = task
                if self.short:
                    goal[lane] = SHORT[self.rows[task[0]]["kind"]]
            if fresh:
                refused = self.redraw([(i, w) for i, _, w in fresh.values()], list(fresh))
                for lane in refused:
                    results[fresh.pop(lane)] = None
                if refused and not fresh and not live.any():
                    continue
                started = np.zeros(self.n, np.uint8)
                started[list(fresh)] = 1
            if fresh:
                # Same public decision in the new world, down to every model input.
                lanes = np.array(sorted(fresh))
                roots, keys = [fresh[k][0] for k in lanes], self.keys(lanes)
                if any(self.root_keys.get(i, key) != key for i, key in zip(roots, keys, strict=True)):
                    raise ValueError("a new world shows the player something else")
                full = self.audited(len(lanes)) | [i not in self.root_keys for i in roots]
                if full.any():
                    started[lanes[~full]] = 0
                    self.verify_packet(started, [i for i, f in zip(roots, full, strict=True) if f])
                    started[lanes] = 1
                self.root_keys.update(zip(roots, keys, strict=True))
                live[started == 1], blinds[started == 1], age[started == 1] = 1, 0, 0
            if not live.any():
                return results
            act.fill(-1)
            picks.fill(-1)
            going = live.copy()
            going[list(fresh)] = 0
            due = (going & (age >= self.horizon)).astype(np.uint8) if self.horizon else np.zeros_like(going)
            while due.any():
                try:
                    for lane, v in zip(*self.worth(model, dev, due), strict=True):
                        results[job[lane]] = [round(v, 4), 0, 0, 0]
                        live[lane] = going[lane] = 0
                    break
                except exact.UnsupportedPublicEvidence as e:
                    for lane in {i for i, _ in e.details}:
                        results[job[lane]] = None
                        live[lane] = going[lane] = due[lane] = 0
            while going.any():
                try:
                    on, *moves = self.decide(model, dev, going)
                except exact.UnsupportedPublicEvidence as e:
                    for lane in {i for i, _ in e.details}:
                        results[job[lane]] = None
                        live[lane] = going[lane] = 0
                    continue
                act[on], picks[on] = moves
                break
            for lane, (_, (a, p), _) in fresh.items():
                act[lane], picks[lane] = a, exact.pad_macro(a, p)
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            age[on] += 1
            if info["illegal"][on].any():
                raise RuntimeError("illegal move while playing out")
            blinds[on] += info["blinds"][on]
            beaten = blinds >= goal
            finished = (info["truncated"] | info["terminated"]).astype(bool) | beaten
            for lane in on[finished[on]]:
                if not self.short and len(results) % 200 == 0:
                    print(f"  {len(results)}/{len(tasks)}", flush=True)
                if info["truncated"][lane]:
                    results[job[lane]] = None
                else:
                    results[job[lane]] = [int(info["won"][lane] or beaten[lane]), int(info["ante"][lane]), 0 if self.horizon else int(blinds[lane]),
                                          int(info["approximate_rng_order"][lane])]
                live[lane] = 0


def one_sided(better, worse):
    """Chance of a lead this large in the predicted direction if both moves were equal."""
    n = better + worse
    return sum(math.comb(n, k) for k in range(better, n + 1)) / 2**n if n else 1.0


def compare(x, y):
    """y against x over the worlds both have: wins first, blinds beaten as the finer measure."""
    both = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    row = dict(worlds=len(both))
    for name, at in (("win", 0), ("blinds", 2)):
        d = [b[at] - a[at] for a, b in both]
        up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
        row[name] = dict(mean=round(float(np.mean(d)), 3) if d else None, better=up, worse=down, p=round(one_sided(up, down), 5))
    return row


def settled(x, y):
    """After a third of the final check: so clear that the rest cannot matter, or no sign of a difference."""
    win = compare(x, y)["win"]
    p = min(win["p"], one_sided(win["worse"], win["better"]))
    return p < 0.0005 or p > 0.3


def merit(outcomes):
    """Order in the race: wins, and blinds beaten where wins say nothing yet."""
    ok = [x for x in outcomes if x is not None]
    return float(np.mean([x[0] + 0.02 * x[2] for x in ok])) if ok else -1.0


def race(arms, rounds, play):
    """{root: (reached, survivors)}; `play(tasks)` returns results, worlds are shared by all."""
    left, seen, dull = {i: list(v) for i, v in arms.items()}, collections.defaultdict(list), set()
    at = 0
    for r, worlds in enumerate(rounds):
        tasks = [(i, arm, at + w) for i, v in left.items() if i not in dull for w in range(worlds) for arm in v]
        done = play(tasks)
        for i, arm, w in tasks:
            seen[i, arm].append(done[i, arm, w])
        at += worlds
        for i, v in left.items():
            if i in dull:
                continue
            if r == 0 and len({json.dumps([x and x[:3] for x in seen[i, arm]]) for arm in v}) == 1:
                dull.add(i)  # every move ends the same: nothing to teach here
                continue
            keep = 2 if r == len(rounds) - 1 else max(3, math.ceil(len(v) / 3))
            ranked = sorted(v, key=lambda arm: merit(seen[i, arm]), reverse=True)[:keep]
            left[i] = ranked
    return left, seen, dull


def judge(model, dev, roots, args, receipt):
    """One line per decision: every tested move with its outcomes, and the winner's result in fresh worlds."""
    native = Labeller(roots, args.slots, receipt=receipt, model_path=args.model, threads=args.threads)
    native.short, native.horizon, native.encoder = args.short, args.horizon, args.encoder

    def play(tasks):
        """Worlds are numbered per decision; the same number is the same world for every move."""
        seed = lambda i, w: WORLD_BASE + roots[i]["seed"] % 10**8 * 1000 + w  # noqa: E731
        done = native.play_out(model, dev, [(i, arm, seed(i, w)) for i, arm, w in tasks])
        return {(i, arm, w): done[i, arm, seed(i, w)] for i, arm, w in tasks}

    try:
        arms = native.arms(model, dev, args.versions)
        ready = {i: v for i, v in arms.items() if not isinstance(v, str)}
        left, seen, dull = race(ready, args.rounds, play)
        # The race's best other than the model's move, against the model's move, in
        # worlds numbered after all the race used.
        rival = {i: next(arm for arm in v if arm != ready[i][0]) for i, v in left.items() if i not in dull}
        first = sum(args.rounds)
        done, open_, tasks, at = {}, set(rival), [], 0
        for worlds in (args.confirm // 3, args.confirm - args.confirm // 3):
            more = [(i, arm, first + w) for i in rival if i in open_ for w in range(at, at + worlds) for arm in (ready[i][0], rival[i])]
            tasks, at = tasks + more, at + worlds
            done |= play(more)
            open_ = {i for i in open_ if not settled(*([done[i, arm, first + w] for w in range(at)] for arm in (ready[i][0], rival[i])))}
        check = tasks[:: max(1, len(tasks) // 24)][::-1]
        again = play(check)
        # Rounding differs with the company a position has in its batch, so a rare near tie may fall the other way.
        if sum(again[t] != done[t] for t in check) > len(check) // 8:
            raise ValueError("playing the same tasks again gave other results")
    finally:
        native.close()
    for i, root in enumerate(roots):
        if i not in rival:
            yield dict(root=root, skipped=arms[i] if isinstance(arms[i], str) else "every move ends the same")
            continue
        own, arm = ready[i][0], rival[i]
        a, b = ([done[i, x, first + w] for w in range(args.confirm) if (i, x, first + w) in done] for x in (own, arm))
        # The race's own order is the prediction the fresh worlds test.
        ahead = merit(seen[i, arm]) > merit(seen[i, own][: len(seen[i, arm])])
        better, worse = (arm, own) if ahead else (own, arm)
        yield dict(root=root, race=[[x, seen[i, x]] for x in ready[i]], better=better, worse=worse, model_was_right=not ahead,
                   result=compare(a, b) if ahead else compare(b, a), outcomes=dict(own=a, rival=b))


def line(r):
    q = r["root"]
    if "skipped" in r:
        return f"{q['deck']} ante {q['ante']} {q['kind']}: {r['skipped']}"
    w, n = r["result"]["win"], r["result"]["blinds"]
    text = lambda arm: f"{NAMES[arm[0]]}{list(arm[1]) or ''}"  # noqa: E731
    return (f"{q['deck']} ante {q['ante']} {q['kind']}, {len(r['race'])} tested: {text(r['better'])} over {text(r['worse'])}"
            f" ({'model right' if r['model_was_right'] else 'model wrong'}): wins {w['mean']:+.3f} p={w['p']:.3f}, blinds {n['mean']:+.2f} p={n['p']:.3f}")


def saved(path):
    """The rows of an output file, without a last line that a stopped run left unfinished."""
    with path.open() as f:
        next(f, None)
        yield from (json.loads(row) for row in f if row.endswith("\n"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, nargs="+", help="label puzzle banks together, least covered items first")
    p.add_argument("--roots", type=int, help="stop after this many decisions instead of going on to the last")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th decision, from the K-th")
    p.add_argument("--short", action="store_true", help="judge by whether the next blinds are beaten, not the run")
    p.add_argument("--horizon", type=int, default=0, help="judge by the model's own value of the position after so many decisions")
    p.add_argument("--kinds", nargs="+", choices=PHASES, default=list(PHASES), help="label only these kinds of decisions")
    p.add_argument("--versions", type=int, default=5, help="versions per action where cards are chosen")
    p.add_argument("--rounds", type=int, nargs="+", default=(4, 8, 16))
    p.add_argument("--confirm", type=int, default=96)
    p.add_argument("--slots", type=int, default=192)
    p.add_argument("--cpu", choices=("f32", "bf16", "i8"), help="use no graphics card, and OpenVINO in this precision")
    p.add_argument("--threads", type=int, default=8, help="for the engine; with --cpu 1 is best, with a process per core")
    p.add_argument("--batch", type=int, default=12, help="decisions played at the same time, saved together")
    p.add_argument("--seed-base", type=int, default=94_000_000_000)
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--skip", type=Path, nargs="+", default=[], help="files of lines whose decisions need no labelling again")
    p.add_argument("--out", type=Path, required=True, help="a file of lines; labelling goes on where it ended")
    args = p.parse_args()
    torch.set_num_threads(min(2, args.threads))
    dev, t0 = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu", time.monotonic()
    native_sha = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    receipt = exact.native_receipt_fields(native_sha)
    probe = BalatroVecEnv(1, threads=1, **research_options())
    model = exact.load_successor(args.model, probe.groups, antezero_sim, receipt, dev)[0].eval()
    probe.close()
    args.encoder = HalfPrecision if dev == "cuda" else computed.WithTokens
    if args.cpu:
        from cpu_encoder import encoder

        args.encoder = encoder(model, args.cpu, args.threads)
    head = dict(native=native_sha, model=sha(args.model), stake=8)
    if args.bank:
        from puzzle_bank import in_turns

        roots = in_turns(args.bank, head, args.kinds)
    else:
        roots = (q for q in harvest(model, dev, args.roots or 8, args.seed_base, (1, 8)) if q["kind"] in args.kinds)
    head |= dict(short=args.short and SHORT, horizon=args.horizon, kinds=args.kinds, versions=args.versions, rounds=list(args.rounds), confirm=args.confirm)
    def known(q):
        return q["seed"], tuple(q["fingerprint"])

    done, confirmed = {known(row["root"]) for path in args.skip for row in saved(path)}, collections.Counter()
    count = judged = 0

    def record(r):
        nonlocal count, judged
        count += 1
        done.add(known(r["root"]))
        if "result" in r:
            judged += 1
            confirmed.update(name for name in ("win", "blinds") if r["result"][name]["p"] < .05)

    if args.out.exists() and b"\n" in (text := args.out.read_bytes()):
        previous = json.loads(text[: text.index(b"\n")])
        if {k: v for k, v in previous.items() if k != "native"} != {k: v for k, v in head.items() if k != "native"}:
            raise ValueError("the output file was started with another model or settings")
        for row in saved(args.out):
            record(row)
        with args.out.open("r+b") as f:
            f.truncate(text.rindex(b"\n") + 1)
    elif args.out.exists():
        args.out.unlink()

    def fresh(roots):
        for q in roots:
            if known(q) not in done:
                done.add(known(q))
                yield q

    todo = fresh(itertools.islice(roots, args.part[0], args.roots and args.roots * args.part[1], args.part[1]))
    with args.out.open("a") as f:
        if not f.tell():
            f.write(json.dumps(head) + "\n")
        while batch := list(itertools.islice(todo, args.batch)):
            for r in judge(model, dev, batch, args, receipt):
                record(r)
                f.write(json.dumps(dict(r, native=native_sha)) + "\n")
                print(line(r), flush=True)
            f.flush()
            print(f"-- {count} decisions, {judged} judged, {time.monotonic() - t0:.0f}s; confirmed at p<0.05: "
                  + ", ".join(f"{name} {confirmed[name]}" for name in ("win", "blinds"))
                  + f"; luck alone gives at most {.05 * judged:.1f}", flush=True)


if __name__ == "__main__":
    main()
