"""Full Gold games of the strongest model in which its shop and pack choices are replaced where another choice is clearly better.

Better means: from the same visible position, with everything hidden drawn anew, the model plays on after each choice until the next
blind is beaten and its shop is reached (or the game ends), and the model's own judged chance to win there is higher. The choice is
picked in some worlds and must hold in other, fresh worlds. The real hidden cards of the game are never used. Every search is written
down with its outcomes: these are the candidates for shop puzzles, and the games themselves show whether such choices win more.
usage: lookahead.py OUT FIRST_GAME LAST_GAME STEP [cpu|cuda] [together]"""

import pathlib
import zlib

import antezero_sim as sim
import judged
import label_batch as lb
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS as DECKS
from antezero_agent.env import BalatroVecEnv as BalatroVecEnv
from computed import sha as sha
from own_terminal_teacher import StartPool
from own_terminal_teacher import _count as _count

from barlo.eval import research_options as research_options

SCHEMA = "lookahead-games-v1"
MODEL = pathlib.Path("artifacts/imitate/night/barlo_judged_v1.pt")  # the one model; the searches use its network
MODEL_SHA = "6daa027213eae52dc8f75645105bbb27555e5b9a7cd9a9ba3dc8261b3d26be07"  # names that network in everything already recorded: its file before it was folded into MODEL
NETWORK_SHA = "446f72c7"  # and its numbers inside MODEL (judged.digest)
GAMES, WORLDS, BANK = 353_000_000_000, 354_000_000_000, 200_000
SCREEN, CONFIRM = (4, 12), 32
SHOP = (3, 4, 5, 6, 7, 8)
NAMES = exact.CANONICAL_ACTIONS
ORDER = (exact.JOKER_ACTION, exact.HAND_ACTION)
BAD = ("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end")


def network(rec, dev):
    ck = judged.read(MODEL)
    assert ck["head"]["network_sha"].startswith(NETWORK_SHA)
    return judged.network_part(ck, sim.balatro_obs_layout()[0], sim, rec, dev)


def world(root, w):
    """Worlds 0..99 choose, 100..199 confirm, 200..299 confirm once more, 300.. are for real endings: four separate banks, no world twice."""
    h = zlib.crc32(f"{root['script'].split()[1]}|{root['deck']}|{root['at']}".encode())
    bank = min(w // 100, 3)
    size = BANK // 4
    return WORLDS + bank * size + (h + 97 * (w - 100 * bank)) % size


class Ahead(lb.Labeller):
    deep = 1  # shops to be reached
    next_ante = False  # go on to the first shop of the next ante, so that skipping and playing a blind are compared at the same place
    to_end = False  # play to the end of the game: real wins, no estimate
    short = True  # no screening for moves that lead back to the model's own line: it is found in the race

    def __init__(self, slots, receipt, threads=1):
        super().__init__([], slots, receipt=receipt, model_path=MODEL, threads=threads, world_base=0, stride=1)

    def corrected(self, model):
        """The win chance as judged, corrected by who really won 36,257 recorded games (value_fit.py)."""
        net = torch.load(pathlib.Path(__file__).parent / "value_net.pt", map_location="cpu")
        self.net = net["state"], net["mu"], net["sd"]
        self.last = []
        model.v.register_forward_pre_hook(lambda m, x: self.last.append(x[0].detach().float().cpu()))
        self.jo = next((o, r, c) for m, o, r, c in sim.balatro_obs_layout()[0] if m == "jokers")

    def worth(self, model, dev, active):
        self.last.clear()
        on, v = super().worth(model, dev, active)
        S, mu, sd = self.net
        (h,) = self.last
        o, n, c = self.jo
        b = self.buf[0][on]
        y = torch.logit(torch.tensor(v).clamp(0.003, 0.997))
        more = np.stack(
            [b[:, 10] / 8, b[:, 12] / 50, (b[:, o : o + n * c].reshape(-1, n, c)[:, :, 0] > 0).sum(1) / 5], 1
        ).astype(np.float32)
        z = torch.nn.functional.linear(
            torch.cat([(h - mu) / sd, y[:, None], torch.from_numpy(more)], 1), S["n.0.weight"], S["n.0.bias"]
        )
        return on, torch.sigmoid(
            torch.nn.functional.linear(torch.nn.functional.gelu(z), S["n.3.weight"], S["n.3.bias"])[:, 0] + y
        ).tolist()

    def take(self, roots):
        """New decisions; what was remembered for the last ones is dropped."""
        self.rows, self.pool, self.root_keys, self.public_computed = roots, StartPool(), {}, {}
        self.ids = [int(self.pool.add(r["script"], [r["at"]])[0]) for r in roots]
        if len(self.moves) > 60_000:
            self.moves = {}

    def choices(self, model, dev):
        """{root: [own move, other moves]} without any reordering; a string says why there is nothing to try."""
        out = {}
        for i, root in enumerate(self.rows):
            if self.ids[i] < 0:
                out[i] = "cannot be replayed"
                continue
            on, b, packet = self.input_rows(self.reset([(i, 0)], False))
            if not all(self.verify(on, [i])):
                raise ValueError("replayed decision differs from the game")
            self.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            own = root["action"], tuple(root["picks"])
            root["hctx"], root["zone_counts"] = b[4][0].tolist(), packet.zone_counts[0].tolist()
            try:
                every = lb.successor_candidate_arms(
                    root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], lb.VMAP, packet, 0
                )
            except lb.CandidateTargetShortage as e:
                out[i] = str(e)
                continue
            rng = np.random.default_rng(world(root, 0))
            kinds = {}
            for a, p in every:
                if a not in ORDER and (a, tuple(p)) != own:
                    kinds.setdefault(int(a), []).append((int(a), tuple(int(x) for x in p)))
            others = [v[k] for v in kinds.values() for k in sorted(rng.permutation(len(v))[:3])]
            out[i] = [own, *others] if others else "nothing else to do"
        return out

    @torch.no_grad()
    def outcomes(self, model, dev, tasks):
        """{(root, move, world): judged chance to win at the next shop after a beaten blind, or 0/1 at the end of the game, or None}"""
        res, queue, job = {}, iter(tasks), [None] * self.n
        live, blinds = np.zeros(self.n, np.uint8), np.zeros(self.n, int)
        while True:
            fresh = {}
            for lane, task in zip(np.flatnonzero(live == 0), queue):
                fresh[int(lane)] = job[lane] = task
            if fresh:
                for lane in self.redraw([(i, world(self.rows[i], w)) for i, _, w in fresh.values()], list(fresh)):
                    res[fresh.pop(lane)] = None
                if not fresh and not live.any():
                    continue
                lanes = np.array(sorted(fresh), int)
                if len(lanes):
                    for i, key in zip([fresh[k][0] for k in lanes], self.keys(lanes), strict=True):
                        if self.root_keys.setdefault(i, key) != key:
                            raise ValueError("a new world shows the player something else")
                    live[lanes], blinds[lanes] = 1, 0
            if not live.any():
                return res
            act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
            going = live.copy()
            going[list(fresh)] = 0
            while going.any():
                try:
                    on, a, p = self.decide(model, dev, going)
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for lane in {int(x[0]) for x in e.details}:
                        res[job[lane]] = None
                        live[lane] = going[lane] = 0
                    continue
                act[on], picks[on] = a, p
                break
            for lane, (_, (a, p), _) in fresh.items():
                act[lane], picks[lane] = a, exact.pad_macro(a, p)
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal move while playing on")
            blinds[on] += info["blinds"][on]
            for lane in on:
                if any(info[k][lane] for k in BAD):
                    res[job[lane]] = None
                    live[lane] = 0
            for lane, (won, _) in exact.successor_terminal_status(info, live):
                res[job[lane]] = float(won)
                live[lane] = 0
            far = (
                blinds >= self.deep
                if not self.next_ante
                else np.array(
                    [j is not None and self.buf[0][k, 10] > self.rows[j[0]]["ante"] for k, j in enumerate(job)]
                )
            )
            due = (live.astype(bool) & (not self.to_end) & far & (self.buf[0][:, :10].argmax(1) == 3)).astype(np.uint8)
            while due.any():
                try:
                    for lane, v in zip(*self.worth(model, dev, due), strict=True):
                        res[job[lane]] = round(float(v), 4)
                        live[lane] = 0
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for lane in {int(x[0]) for x in e.details}:
                        res[job[lane]] = None
                        live[lane] = due[lane] = 0


def gain(x, y):
    """Mean and error of y - x over the worlds in which both are known."""
    d = np.array([b - a for a, b in zip(x, y, strict=True) if a is not None and b is not None])
    return (
        (0.0, 1.0, len(d))
        if len(d) < 4
        else (float(d.mean()), float(max(d.std(ddof=1) / len(d) ** 0.5, 0.002)), len(d))
    )


def self_best(g):
    """Even the best other move looks clearly worse: the model's own is worth keeping."""
    return KEEP and g[0] < -0.015 and g[0] < -2 * g[1]


KEEP = False


def search(ahead, model, dev, roots):
    ahead.take(roots)
    ahead.deep = 1
    arms = ahead.choices(model, dev)
    left = {i: v for i, v in arms.items() if not isinstance(v, str)}
    seen = {(i, m): [] for i, v in left.items() for m in v}
    out, at = [dict(root=r, skipped=arms[i]) if isinstance(arms[i], str) else None for i, r in enumerate(roots)], 0
    for n in SCREEN:
        done = ahead.outcomes(model, dev, [(i, m, at + w) for i, v in left.items() for m in v for w in range(n)])
        for i, v in left.items():
            for m in v:
                seen[i, m] += [done[i, m, at + w] for w in range(n)]
        at += n
        for i, v in left.items():  # those that may still be the best
            score = {m: gain(seen[i, v[0]], seen[i, m]) for m in v[1:]}
            if at == SCREEN[0]:
                keep = sorted(score, key=lambda m: -score[m][0])[:4]
            else:
                keep = sorted(score, key=lambda m: -score[m][0])[:1]
                keep = [m for m in keep if score[m][0] > max(0.004, 0.7 * score[m][1]) or self_best(score[m])]
            left[i] = [v[0], *keep]
    left = {i: v for i, v in left.items() if len(v) > 1}
    ahead.deep, at = 2, 100
    done = ahead.outcomes(model, dev, [(i, m, at + w) for i, v in left.items() for m in v for w in range(CONFIRM)])
    for i, r in enumerate(roots):
        if out[i] is not None:
            continue
        row = out[i] = dict(root=r, screened=[[m, seen[i, m]] for m in arms[i]])
        if i in left:
            own, rival = left[i]
            x, y = ([done[i, m, at + w] for w in range(CONFIRM)] for m in (own, rival))
            g, e, n = gain(x, y)
            row.update(
                rival=rival,
                confirm=[x, y],
                gain=round(g, 4),
                error=round(e, 4),
                worlds=n,
                better=bool(n >= CONFIRM - 1 and g >= 0.01 and g > 2 * e),
            )
            if KEEP:
                row.update(keep=bool(n >= CONFIRM - 1 and g <= -0.01 and g < -2 * e))
    return out
