"""An exact model of `sim::belief`, checked against the list of all worlds.

    python belief_model.py [--cases N] [--seed N]

Standard library only and in fractions, so equality is exact. It follows the
Rust module function by function; it tests the counting, not the Rust code.
A place is (rank_place, suit_place, face_card, edition), a shown card
(rank_place, suit_place, face), a pool card (face, has_edition).
"""

import argparse
import itertools
import random
import time
from collections import Counter
from fractions import Fraction
from math import comb, factorial, perm

FACES = 53
STONE = 52
MOST_PARTS = 512
RANK, SUIT = 0, 1


def is_face_card(f):
    return f != STONE and 9 <= f % 13 <= 11


def key(f, sort):
    """Smaller sorts first; suits are listed Spades, Hearts, Clubs, Diamonds."""
    if f == STONE:
        return (99, 99)
    return (-(f % 13), f // 13) if sort == RANK else (f // 13, -(f % 13))


ORDER = [sorted(range(FACES), key=lambda f, s=s: key(f, s)) for s in (RANK, SUIT)]
INDEX = [[order.index(f) for f in range(FACES)] for order in ORDER]


class Belief:
    """The worlds some evidence allows, or `None` as `parts` if there is none."""

    def __init__(self, sort, both, places, shown, cards):
        self.shows_editions = any(p[3] is not None for p in places)
        self.pool = [[0, 0] for _ in range(FACES)]
        for f, e in cards:
            self.pool[f][self.kind(e)] += 1
        self.class_left = [sum(n[c] for n in self.pool) for c in (0, 1)]
        self.face_left = [sum(self.pool[f][c] for f in range(FACES) if is_face_card(f)) for c in (0, 1)]
        self.face_places = [[], [], []]  # by class, then of any class
        self.class_places = [[], []]
        self.free_places = []
        linked = []
        for k, (*at, face_card, edition) in enumerate(places):
            if at[sort] is not None:
                linked.append(k)
                self.class_left[self.kind(edition)] -= 1
            elif face_card:
                self.face_places[2 if edition is None else edition].append(k)
            elif edition is not None:
                self.class_places[edition].append(k)
            else:
                self.free_places.append(k)
        self.open = ([len(p) for p in self.face_places], [len(p) for p in self.class_places])
        self.tied = Counter(s[2] for s in shown if s[sort] is not None)
        self.walk = RANK if both else sort
        self.parts = None
        links = self.bounds(sort, both, places, shown, linked)
        if links is None:
            return
        parts = self.split(places, links) if both else [links]
        if parts is None:
            return
        self.parts = [(p, self.count(p, self.ways)) for p in parts]
        self.parts = [p for p in self.parts if p[1][0, 0, 0, 0] > 0]
        self.all = sum(after[0, 0, 0, 0] for _, after in self.parts)
        if not self.all:
            self.parts = None

    def kind(self, edition):
        return int(self.shows_editions and bool(edition))

    def bounds(self, sort, both, places, shown, linked):
        """Each link, in the order walked: (place, faces it can have, class)."""
        allowed = {k: {f for f in range(FACES) if is_face_card(f) or not places[k][2]} for k in linked}
        for s in (RANK, SUIT) if both else (sort,):
            if any(places[k][s] is None for k in linked):
                return None
            seen = sorted((c[s], INDEX[s][c[2]]) for c in shown if c[s] is not None)
            if any(a[1] > b[1] for a, b in itertools.pairwise(seen)):
                return None
            for k in linked:
                low = max((i for at, i in seen if at < places[k][s]), default=0)
                high = min((i for at, i in seen if at > places[k][s]), default=FACES - 1)
                allowed[k] &= set(ORDER[s][low : high + 1])
        if both:
            # Cards of one face lie in the same order after either sort.
            for k in linked:
                for c in shown:
                    if None not in c[:2] and (c[0] < places[k][0]) != (c[1] < places[k][1]):
                        allowed[k].discard(c[2])
        linked.sort(key=lambda k: places[k][self.walk])
        return [(k, allowed[k], self.kind(places[k][3])) for k in linked]

    def split(self, places, links):
        """The links for every way to cut the suit order into suits (and Stone)."""
        by_suit = sorted(range(len(links)), key=lambda j: places[links[j][0]][SUIT])
        suits = [set(range(13 * s, 13 * s + 13)) for s in range(4)] + [{STONE}]
        parts = []

        def cut(at, suit, chosen):
            if at == len(by_suit):
                parts.append([chosen[j] for j in range(len(links))])
                return len(parts) <= MOST_PARTS
            j = by_suit[at]
            k, allowed, kind = links[j]
            for s in range(suit, 5):
                # Within a suit both sorts go by rank: the walk's order holds.
                if at and s == suit and by_suit[at - 1] > j and chosen[by_suit[at - 1]][1] <= suits[s]:
                    continue
                if allowed & suits[s] and not cut(at + 1, s, {**chosen, j: (k, allowed & suits[s], kind)}):
                    return False
            return True

        return parts if cut(0, 0, {}) else None

    @staticmethod
    def ways_left(face_left, class_left, opened):
        """The ways to fill the open places that need a face card or a class."""
        (f0, f1, any_class), (g0, g1) = opened
        total = 0
        for x in range(any_class + 1):
            a, b = f0 + any_class - x, f1 + x
            if a <= face_left[0] and b <= face_left[1] and a <= class_left[0] and b <= class_left[1]:
                total += (
                    comb(any_class, x)
                    * perm(face_left[0], a)
                    * perm(face_left[1], b)
                    * perm(class_left[0] - a, g0)
                    * perm(class_left[1] - b, g1)
                )
        return total

    def ways(self, used):
        left = [self.face_left[c] - used[c] for c in (0, 1)]
        if min(left) < 0 or min(self.class_left) < 0:
            return 0
        return self.ways_left(left, self.class_left, self.open)

    def moves(self, links, i, j, used):
        f = self.walk_order[i]
        counted = is_face_card(f) and any(self.open[0])
        taken, used, weight, k = [0, 0], list(used), Fraction(1), 0
        while True:
            yield k, weight, tuple(taken), (i + 1, j + k, *used)
            if j + k == len(links):
                return
            _, allowed, c = links[j + k]
            n = self.pool[f][c] - taken[c]
            if f not in allowed or n == 0:
                return
            k += 1
            weight *= Fraction(n, self.tied[f] + k)
            taken[c] += 1
            used[c] += counted

    @property
    def walk_order(self):
        return ORDER[self.walk]

    def count(self, links, end):
        n = [sum(c == kind for _, _, c in links) for kind in (0, 1)] if any(self.open[0]) else [0, 0]
        states = list(itertools.product(range(n[0] + 1), range(n[1] + 1)))
        after = {(FACES, j, *u): end(u) if j == len(links) else 0 for j in range(len(links) + 1) for u in states}
        for i in reversed(range(FACES)):
            for j in range(len(links) + 1):
                for u in states:
                    after[i, j, *u] = sum(w * after.get(to, 0) for _, w, _, to in self.moves(links, i, j, u))
        return after

    def fixed(self):
        """For each group of constrained places, each class and kind of card it
        takes: the ways to fill the rest once such a card is at such a place."""
        for group, places in enumerate([*self.face_places, *self.class_places]):
            if not places:
                continue
            opened = ([*self.open[0]], [*self.open[1]])
            opened[group // 3][group % 3] -= 1
            for c in (0, 1) if group == 2 else (group % 3,):
                for face_card in (True,) if group < 3 else (True, False):

                    def end(used, c=c, face_card=face_card, opened=opened):
                        left = [self.face_left[k] - used[k] - (face_card and k == c) for k in (0, 1)]
                        cards = [self.class_left[k] - (k == c) for k in (0, 1)]
                        return 0 if min(left + cards) < 0 else self.ways_left(left, cards, opened)

                    yield places, c, face_card, end

    def marginals(self, n):
        probs = [[Fraction(0)] * FACES for _ in range(n)]
        dealt = [Fraction(0)] * FACES
        for links, after in self.parts:
            fixed = [(p, c, k, self.count(links, end)) for p, c, k, end in self.fixed()]
            before = Counter({(0, 0, 0, 0): Fraction(1)})
            for i, f in enumerate(self.walk_order):
                for state in [s for s in before if s[0] == i]:
                    reached, j = before[state], state[1]
                    for k, w, taken, to in self.moves(links, i, j, state[2:]):
                        before[to] += reached * w
                        p = reached * w * after[to] / self.all
                        for place, _, _ in links[j : j + k]:
                            probs[place][f] += p
                        dealt[f] += p * k
                        for places, c, face_card, ways in fixed:
                            if is_face_card(f) == face_card:
                                p = reached * w * (self.pool[f][c] - taken[c]) * ways[to] / self.all
                                for place in places:
                                    probs[place][f] += p
                                dealt[f] += p * len(places)
        left = sum(map(sum, self.pool)) - (n - len(self.free_places))
        rest = [(sum(self.pool[f]) - dealt[f]) / left if left else Fraction(0) for f in range(FACES)]
        for place in self.free_places:
            probs[place] = rest
        return probs, rest if left > len(self.free_places) else [Fraction(0)] * FACES

    def deal(self, cards, rng):
        """The pool card at every place, as `Belief::deal` draws them."""
        n = sum(map(len, [*self.face_places, *self.class_places, self.free_places])) + len(self.parts[0][0])
        at, taken = [None] * n, set()

        def take(place, fits):
            i = rng.choice([i for i, c in enumerate(cards) if i not in taken and fits(c[0], self.kind(c[1]))])
            taken.add(i)
            at[place] = i

        links, after = rng.choices(self.parts, [float(p[1][0, 0, 0, 0]) for p in self.parts])[0]
        state = (0, 0, 0, 0)
        for i, f in enumerate(self.walk_order):
            moves = list(self.moves(links, i, state[1], state[2:]))
            k, _, _, to = rng.choices(moves, [float(w * after[to]) for _, w, _, to in moves])[0]
            for place, _, c in links[state[1] : state[1] + k]:
                take(place, lambda g, e, f=f, c=c: g == f and e == c)
            state = to
        opened = ([*self.open[0]], [*self.open[1]])
        face_left = [sum(is_face_card(f) and self.kind(e) == c and i not in taken for i, (f, e) in enumerate(cards))
                     for c in (0, 1)]
        class_left = list(self.class_left)
        for place in self.face_places[2]:
            opened[0][2] -= 1
            weights = []
            for c in (0, 1):
                left = [face_left[k] - (k == c) for k in (0, 1)]
                both = [class_left[k] - (k == c) for k in (0, 1)]
                weights.append(face_left[c] * self.ways_left(left, both, opened) if min(left + both) >= 0 else 0)
            c = rng.choices((0, 1), weights)[0]
            face_left[c] -= 1
            class_left[c] -= 1
            take(place, lambda g, e, c=c: is_face_card(g) and e == c)
        for c in (0, 1):
            for place in self.face_places[c]:
                take(place, lambda g, e, c=c: is_face_card(g) and e == c)
        for c in (0, 1):
            for place in self.class_places[c]:
                take(place, lambda _, e, c=c: e == c)
        for place in self.free_places:
            take(place, lambda _g, _e: True)
        return at


def believe(sort, places, shown, cards):
    """The belief on the most evidence that can be used, and which that was."""
    either = [(None, None, False, p[3]) for p in places]
    nothing = [(None, None, False, None)] * len(places)
    for level, (both, p, s) in enumerate(
        [(True, places, shown), (False, places, shown), (False, either, []), (False, nothing, [])]
    ):
        belief = Belief(sort, both, p, s, cards)
        if belief.parts is not None:
            return level, belief
    raise AssertionError("without evidence any deal is possible")


def weight(places, shown, sorts, dealt):
    """How likely the evidence is once the cards lie as `dealt`: 0, or one over
    the orders the hidden tie-break could have left each group of equal faces in."""
    hand = [(*p[:2], f) for p, (f, _) in zip(places, dealt, strict=True)] + shown
    for s in sorts:
        faces = [INDEX[s][c[2]] for c in sorted((c for c in hand if c[s] is not None), key=lambda c: c[s])]
        if faces != sorted(faces):
            return 0
    out = Fraction(1)
    for f in {c[2] for c in hand}:
        group = [c for c in hand if c[2] == f and c[sorts[0]] is not None]
        if len(sorts) == 2:
            old = [c[1 - sorts[0]] for c in sorted(group, key=lambda c: c[sorts[0]]) if c[1 - sorts[0]] is not None]
            if old != sorted(old):
                return 0
        out /= factorial(len(group))
    return out


def listed(sort, level, places, shown, cards):
    if level >= 2:
        places = [(None, None, False, p[3] if level == 2 else None) for p in places]
        shown = []
    sorts = (sort, 1 - sort) if level == 0 else (sort,)
    n = len(places)
    probs, draw, total = [[Fraction(0)] * FACES for _ in range(n)], [Fraction(0)] * FACES, 0
    worlds = {}
    for deal in itertools.permutations(range(len(cards)), n):
        dealt = [cards[i] for i in deal]
        if any((p[2] and not is_face_card(f)) or (p[3] is not None and p[3] != e)
               for p, (f, e) in zip(places, dealt, strict=True)):
            continue
        w = weight(places, shown, sorts, dealt)
        if not w:
            continue
        total += w
        worlds[deal] = w
        for p, (f, _) in zip(probs, dealt, strict=True):
            p[f] += w
        for i, (f, _) in enumerate(cards):
            if i not in deal:
                draw[f] += w / (len(cards) - n)
    if not total:
        return None
    return [[x / total for x in p] for p in probs], [x / total for x in draw], {d: w / total for d, w in worlds.items()}


def case(rng):
    """A round as the simulator makes one: a hand sorted one way, then maybe
    cards drawn and the hand sorted the other way, some lying face down."""
    n = rng.randint(1, 4)
    ranks = rng.sample([7, 9, 10, 11, 12], 2)
    card = lambda: (STONE if rng.random() < 0.12 else rng.randrange(4 if rng.random() < 0.3 else 2) * 13 + rng.choice(ranks),
                    rng.random() < 0.4)
    down, up, deck = [card() for _ in range(n)], [card() for _ in range(rng.randint(0, 3))], [
        card() for _ in range(rng.randint(0, 6 - n))]
    aura, mark = rng.random() < 0.6, rng.random() < 0.35
    # The first hidden cards lie in the hand, the others were discarded.
    held = rng.randint(max(0, n - 2), n)
    hand = [("down", i, c) for i, c in enumerate(down[:held])] + [("up", i, c) for i, c in enumerate(up)]
    rng.shuffle(hand)  # the hidden tie-break: a stable sort keeps it
    sort, at = rng.randrange(2), {}
    late = {x[:2] for x in hand if rng.random() < 0.15}  # drawn after the first sort
    loose = {x[:2] for x in hand if rng.random() < 0.15}  # added after the last one
    for s, left_out in ((1 - sort, late | loose), (sort, loose)):
        if s == sort or rng.random() < 0.8:
            order = sorted((x for x in hand if x[:2] not in left_out), key=lambda x, s=s: key(x[2][0], s))
            at.update({(s, *x[:2]): k for k, x in enumerate(order)})
    places = [(at.get((RANK, "down", i)), at.get((SUIT, "down", i)), mark and is_face_card(f),
               e if aura and i < held else None) for i, (f, e) in enumerate(down)]
    shown = [(at.get((RANK, "up", i)), at.get((SUIT, "up", i)), f) for i, (f, _) in enumerate(up)]
    if rng.random() < 0.1:
        rng.shuffle(shown)  # an edited state: the evidence may contradict itself
        shown = [(*s[:2], card()[0]) for s in shown]
    cards = down + deck
    rng.shuffle(cards)
    return sort, places, shown, cards


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=int, default=3000)
    p.add_argument("--seed", type=int, default=1)
    o = p.parse_args()
    rng, start, seen = random.Random(o.seed), time.perf_counter(), Counter()
    most = 0
    for n in range(o.cases):
        sort, places, shown, cards = case(rng)
        level, belief = believe(sort, places, shown, cards)
        # Evidence is dropped only if it contradicts itself or is incomplete.
        for higher in range(level):
            linked = [q for q in places if q[sort] is not None]
            if higher == 0 and any(q[1 - sort] is None for q in linked):
                continue
            assert listed(sort, higher, places, shown, cards) is None, (n, higher)
        probs, draw, worlds = listed(sort, level, places, shown, cards)
        got = belief.marginals(len(places))
        assert got == (probs, draw), (n, level, sort, places, shown, cards)
        for _ in range(10):
            assert tuple(belief.deal(cards, rng)) in worlds, "a world the evidence rules out"
        if n % 150 == 0:
            draws, counts = 4000, Counter()
            for _ in range(draws):
                counts[tuple(belief.deal(cards, rng))] += 1
            for deal, w in worlds.items():
                sigma = (float(w * (1 - w)) / draws) ** 0.5
                assert abs(counts[deal] / draws - w) <= 5.5 * sigma + 1e-3, (n, deal, counts[deal] / draws, float(w))
            seen["cases sampled 4000 times"] += 1
        seen[f"level {level}"] += 1
        seen["editions public"] += belief.shows_editions
        seen["several parts"] += len(belief.parts) > 1
        seen["unsorted or discarded face card"] += any(map(len, belief.face_places))
        most = max(most, len(belief.parts))
    print(f"{o.cases} cases equal the listed worlds exactly, {time.perf_counter() - start:.1f}s")
    print(dict(sorted(seen.items())), "most parts", most)


if __name__ == "__main__":
    main()
