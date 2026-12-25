"""Which face-down Joker lies where (Amber Acorn), from what a player can see. RESEARCH ONLY, CPU only.

Before the Acorn turns them over, every Joker is known. Afterwards the player knows
  - the same Jokers lie in some order, every order equally likely (the game shuffles them);
  - which slots can be sold: an Eternal Joker cannot, so the Eternals lie in exactly the slots without a sale;
  - Jokers that lie face up (made after the flip) and every move the player makes;
  - what each action did to the round score and the money.
The belief is a weighted list of rows ("this card in this slot"). An action is played in our simulator for each
row, in worlds with randomness of our own, and a row is weighted by how often it gives what was seen. No Joker is
modelled by hand, and nothing here chooses an action.

`View` is the only code that reads the live game. It drops the game's random streams, the deck's order and
whatever lies face down.

Not used, although a player of the real game sees it: which slot lights up while a hand is scored, the last hand's
chips and mult apart, and the backs sliding during the shuffle. The simulator does not report these.
"""

import itertools
import json
from collections import Counter
from math import factorial

import numpy as np

EXACT_ROWS = 5_040  # list every row up to here (7 different Jokers), else sample
DRAWS, MAX_BATCHES, MIN_ALIVE = (
    5_000,
    4,
    300,
)  # sampled rows per batch; batches at most; more until they are worth this many
WORLDS, BLOCK, HITS, FLOOR = (
    1_024,
    64,
    40,
    0.25,
)  # chance: worlds at most, worlds between checks, matches wanted, added to every count
PLAYED = 250_000  # hands simulated per observed action at most (but 64 worlds): about 5 s


def text(card):
    """A Joker as the player knows it: no id, and not which side is up."""
    return json.dumps({k: v for k, v in card.items() if k not in ("sort_id", "facing")}, sort_keys=True)


def name(card):
    return json.loads(card)["key"]


class View:
    """Everything the belief may use of a game state."""

    def __init__(self, g):
        d = json.loads(g.state_json())
        row = d.pop("jokers")
        del d["rng"]
        d["deck"].sort(key=lambda c: json.dumps(c, sort_keys=True))
        sales = {int(c.split()[1]) for c in g.legal_codes() if c.startswith("sell_joker ")}
        self.jokers = tuple(None if c["facing"] == "back" else text(c) for c in row)
        self.sellable = tuple(i in sales for i in range(len(row)))
        self.state, self.phase, self.steamodded = d, g.phase, g.steamodded
        self.chips, self.dollars = g.chips, g.dollars

    def world(self, sim, row):
        """This state with the Jokers `row`, face up so that resampling leaves them where they are."""
        g = sim.Game("JOKERBELIEF")
        first = self.state["sort_id"] + 1
        jokers = [dict(json.loads(c), facing="front", sort_id=first + i) for i, c in enumerate(row)]
        rng = json.loads(g.state_json())["rng"]
        g.load_state(json.dumps({**self.state, "jokers": jokers, "rng": rng, "sort_id": first + len(row)}))
        g.steamodded = self.steamodded
        return g


def orders(cards):
    """Every different order of a multiset, once."""
    left = Counter(cards)

    def go(done):
        if len(done) == len(cards):
            yield tuple(done)
            return
        for c in sorted(left):
            if left[c]:
                left[c] -= 1
                yield from go([*done, c])
                left[c] += 1

    return go([])


def n_orders(cards):
    n = factorial(len(cards))
    for k in Counter(cards).values():
        n //= factorial(k)
    return n


def moves(row, target):
    """Joker moves that turn `row` into `target`."""
    cur, out = list(row), []
    for i, c in enumerate(target):
        j = cur.index(c, i)
        if j != i:
            out.append((j, i))
            cur.insert(i, cur.pop(j))
    return out


def rng_of(g):
    return json.loads(g.state_json())["rng"]


class Classes:
    """The face-down cards split by whether they can be sold, and the slots of each class."""

    def __init__(self, view, cards):
        eternal = lambda c: json.loads(c)["ability"]["eternal"]  # noqa: E731
        down = [i for i, c in enumerate(view.jokers) if c is None]
        self.row = view.jokers
        self.parts = [
            ([i for i in down if view.sellable[i] == s], sorted(c for c in cards if eternal(c) != s))
            for s in (True, False)
        ]
        if any(len(slots) != len(cs) for slots, cs in self.parts):
            raise ValueError("the known Jokers do not fit the slots that can and cannot be sold")

    def count(self):
        return n_orders(self.parts[0][1]) * n_orders(self.parts[1][1])

    def fill(self, *parts):
        row = list(self.row)
        for (slots, _), cs in zip(self.parts, parts, strict=True):
            for i, c in zip(slots, cs, strict=True):
                row[i] = c
        return tuple(row)

    def all(self):
        return [self.fill(a, b) for a, b in itertools.product(*(list(orders(cs)) for _, cs in self.parts))]

    def draw(self, rng, n):
        return [self.fill(*([cs[i] for i in rng.permutation(len(cs))] for _, cs in self.parts)) for _ in range(n)]

    def marginal(self):
        """Exact at any number of slots: the shares of the cards within a slot's class."""
        out = [None if c is None else {c: 1.0} for c in self.row]
        for slots, cs in self.parts:
            for i in slots:
                out[i] = {c: k / len(cs) for c, k in Counter(cs).items()}
        return out


class JokerBelief:
    """`JokerBelief.start(sim, before, after)`, then `observe(before, action, after)` for every action (all but
    the first argument are `View`s); `marginal()` and `values()` answer at any time."""

    def __init__(self, sim, view, cards, exact_rows=EXACT_ROWS, seed=0):
        """`cards`: the texts of the Jokers known to lie face down in `view`."""
        self.sim, self.prior, self.history = sim, Classes(view, cards), []
        self.known = []  # per step of the history {row: (row after, chance of what was seen)}
        self.rng, self.exact = np.random.default_rng(seed), self.prior.count() <= exact_rows
        self.rows = self.prior.all() if self.exact else self.prior.draw(self.rng, DRAWS)
        self.weights = np.ones(len(self.rows))
        self.revealed = not any(c is None for c in view.jokers)
        self.last = {}

    @classmethod
    def start(cls, sim, before, after, **kw):
        """From the views before and after the blind was selected. The cards that lie face down follow from
        playing the selection in our own worlds."""
        seen = set()
        world = before.world(sim, before.jokers)
        for k in range(4):
            w = world.clone()
            w.resample_hidden(f"START{k}")
            w.step("select")
            seen.add(tuple(sorted(text(c) for c in json.loads(w.state_json())["jokers"] if c["facing"] == "back")))
        if len(seen) != 1:
            raise ValueError("which Jokers lie face down depends on chance")
        return cls(sim, after, list(seen.pop()), **kw)

    def observe(self, before, action, after):
        """Updates on a legal action that was taken. `last` tells how."""
        self.last = {}
        if self.revealed or None not in after.jokers:
            self.rows, self.weights, self.revealed = [after.jokers], np.ones(1), True
            return self
        if after.phase != "round":
            return self  # the run is lost: nothing left to predict
        self.history.append((before, action, after))
        self.known.append({})
        self.rows, self.weights = self._update(self.rows, self.weights, len(self.history) - 1)
        if self.exact:
            total = Counter()
            for r, w in zip(self.rows, self.weights, strict=True):
                total[r] += w
            self.rows, self.weights = list(total), np.array(list(total.values()), float)
        else:
            # More draws from the prior, taken through the whole history, are more of the same sample.
            batches = 1
            while self.effective() < MIN_ALIVE and batches < MAX_BATCHES:
                rows, weights = self.prior.draw(self.rng, DRAWS), np.ones(DRAWS)
                for s in range(len(self.history)):
                    rows, weights = self._update(rows, weights, s)
                self.rows, self.weights = self.rows + rows, np.concatenate([self.weights, weights])
                batches += 1
            self.last["batches"] = batches
        if not self.rows:
            raise RuntimeError(
                "no sampled order explains what was seen" if not self.exact else "no order explains what was seen"
            )
        if self.exact:
            self.weights = self.weights / self.weights.sum()
        return self

    def _update(self, rows, weights, step):
        """Rows and weights after a step of the history; each different row is worked out once."""
        known = self.known[step]
        todo = [r for r in dict.fromkeys(rows) if r not in known]
        if todo:
            known.update(zip(todo, zip(*self._likelihood(todo, step, *self.history[step]), strict=True), strict=True))
        got = [(*known[r], w) for r, w in zip(rows, weights, strict=True)]
        got = [(new, like * w) for new, like, w in got if new is not None]
        return [g[0] for g in got], np.array([g[1] for g in got])

    def _likelihood(self, rows, step, before, action, after):
        """Per row: the row the action leaves (None if it cannot give what was seen) and the chance of that sight."""
        kind, *args = action.split()
        args = [int(a) for a in args]
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(tuple(sorted(r)), []).append(i)
        groups = [
            (before.world(self.sim, rows[ix[0]]), np.array(ix), [moves(rows[ix[0]], rows[i]) for i in ix])
            for ix in groups.values()
        ]
        seen = (after.chips - before.chips, after.dollars - before.dollars)

        def ended(world, mv):
            w = world.clone()
            for a, b in mv:
                w.step(f"move_joker {a} {b}")
            w.step(action)
            return w

        def matches(world, mvs):
            if kind == "play":
                o = world.exact_ordered_play_outcomes(mvs, [([], args[0])], False)[:, 0]
                return (o[:, 0] == seen[0]) & (o[:, 2] == seen[1]) & (o[:, 1] == 0) & (o[:, 3] == 0)
            ws = (ended(world, mv) for mv in mvs)
            return np.array(
                [w.phase == "round" and (w.chips - before.chips, w.dollars - before.dollars) == seen for w in ws]
            )

        worlds = {}

        def world(j, k):
            if k not in worlds:
                worlds.clear()
                worlds[k] = [g.clone() for g, _, _ in groups]
                for g in worlds[k]:
                    g.resample_hidden(f"W{step}~{k}")
            return worlds[k][j]

        # Does the action draw random numbers in our worlds? Checked on a few orders of each set of Jokers.
        chance = False
        for j, (_, ix, mvs) in enumerate(groups):
            before_rng = rng_of(world(j, 0))
            for i in np.linspace(0, len(ix) - 1, min(8, len(ix))).astype(int):
                chance |= rng_of(ended(world(j, 0), mvs[i])) != before_rng
        hits, first, k = np.zeros(len(rows)), np.zeros(len(rows), int), 0
        if not chance:
            for j, (_, ix, mvs) in enumerate(groups):
                hits[ix] = matches(world(j, 0), mvs)
            if self.exact and not hits.any():
                chance = True
        if chance:
            hits[:] = 0
            for k in range(max(BLOCK, min(WORLDS, PLAYED // len(rows)))):
                for j, (_, ix, mvs) in enumerate(groups):
                    m = matches(world(j, k), mvs)
                    first[ix[m & (hits[ix] == 0)]] = k
                    hits[ix] += m
                if (k + 1) % BLOCK == 0 and hits.max() >= HITS:
                    break
            like = (hits + FLOOR) / (k + 1 + FLOOR)
        else:
            like = hits
        self.last.update(chance=bool(chance), worlds=k + 1, unexplained=not hits.any())
        # The rows after the action: Jokers grow, leave and move as the simulator says.
        slots = list(range(len(before.jokers)))
        if kind == "sell_joker":
            slots.pop(args[0])
        elif kind == "move_joker":
            slots.insert(args[1], slots.pop(args[0]))
        out, new = {}, [None] * len(rows)

        def after_row(j, i, mv):
            w = ended(world(j, first[i]), mv)
            return tuple(text(c) for c in json.loads(w.state_json())["jokers"])

        for j, (_, ix, mvs) in enumerate(groups):
            alive = sorted((int(first[i]), int(i), n) for n, i in enumerate(ix) if like[i] > 0)
            sample = (
                alive
                if chance or len(alive) <= 256
                else [alive[t] for t in np.linspace(0, len(alive) - 1, 64).astype(int)]
            )
            becomes = {}
            for _, i, n in sample:
                out[i] = after_row(j, i, mvs[n])
                if len(out[i]) == len(slots):
                    for s, c in zip(slots, out[i], strict=True):
                        becomes.setdefault(rows[i][s], set()).add(c)
                else:
                    becomes[None] = ()
            if len(sample) < len(alive):
                # Each Joker changed in the same way wherever it lay in 64 orders: so it does in the others.
                if all(len(c) == 1 for c in becomes.values()):
                    grown = {c: next(iter(s)) for c, s in becomes.items()}
                    for _, i, _ in alive:
                        out[i] = tuple(grown[rows[i][s]] for s in slots)
                else:
                    for _, i, n in alive:
                        out[i] = after_row(j, i, mvs[n])
        for i, r in out.items():
            if len(r) == len(after.jokers):
                r = tuple(c if v is None else v for c, v in zip(r, after.jokers, strict=True))
                if all(s != json.loads(c)["ability"]["eternal"] for c, s in zip(r, after.sellable, strict=True)):
                    new[i] = r
        return new, like

    def effective(self):
        """How many equally weighted rows the weighted ones are worth."""
        return self.weights.sum() ** 2 / max((self.weights**2).sum(), 1e-300)

    def marginal(self):
        """Per slot {Joker text: probability}."""
        if not self.history and not self.revealed:
            return self.prior.marginal()
        out = [Counter() for _ in self.rows[0]]
        for r, w in zip(self.rows, self.weights / self.weights.sum(), strict=True):
            for slot, c in zip(out, r, strict=True):
                slot[c] += w
        return [dict(c) for c in out]

    def names(self):
        """Per slot {Joker key: probability}."""
        out = []
        for slot in self.marginal():
            c = Counter()
            for card, p in slot.items():
                c[name(card)] += p
            out.append(dict(c))
        return out

    def values(self, view, masks, rows=64, worlds=8):
        """[masks, 4]: expected score gain, clear, money and loss of plays now, over the belief and chance."""
        p = self.weights / self.weights.sum()
        if len(p) > rows:
            at = np.minimum(np.searchsorted(np.cumsum(p), (np.arange(rows) + 0.5) / rows), len(p) - 1)
            chosen, p = [self.rows[i] for i in at], np.full(rows, 1 / rows)
        else:
            chosen = self.rows
        plays, total, groups = [([], int(m)) for m in masks], np.zeros((len(masks), 4)), {}
        for r, w in zip(chosen, p, strict=True):
            groups.setdefault(tuple(sorted(r)), []).append((r, w))
        for g in groups.values():
            world = view.world(self.sim, g[0][0])
            mvs = [moves(g[0][0], r) for r, _ in g]
            for k in range(worlds):
                w = world.clone()
                w.resample_hidden(f"V{k}")
                total += np.tensordot([q for _, q in g], w.exact_ordered_play_outcomes(mvs, plays, False), 1) / worlds
        return total
