"""Native checks of the hidden-card belief (`sim::belief`) on real boss rounds.

    python check_hidden_belief.py SITE [--seeds N] [--only NAME]

SITE holds the unpacked wheel to test. The true hidden cards are read only to
score a prediction already made, or to build a world the player cannot tell
apart. Exact small-round marginals are compared against the independent
brute-force reference below. Public arrays and cache resets are also checked.
"""

import argparse
import copy
import itertools
import json
import sys
import time
from collections import Counter
from fractions import Fraction
from math import factorial

import numpy as np

SUITS = {"Spades": 0, "Hearts": 1, "Clubs": 2, "Diamonds": 3}
LETTER = "23456789TJQKA"
FACE_CARDS = np.array([f < 52 and 9 <= f % 13 <= 11 for f in range(53)])
BOSSES = ("bl_mark", "bl_house", "bl_wheel", "bl_fish")
sim = None


def face(c):
    return 52 if c["key"] == "m_stone" else SUITS[c["suit"]] * 13 + int(c["rank"]) - 2


def order_key(f, sort):
    """Higher sorts first; the game's `get_nominal` for what shows."""
    if f == 52:
        return (float("-inf"),)
    return (f % 13, -(f // 13)) if sort == 0 else (-(f // 13), f % 13)


def state(g):
    return json.loads(g.state_json())


def is_hidden(c):
    return c["facing"] == "back"


def fixture(seed, boss, deck="b_red", sort=0, edit=None, jokers=()):
    """A round against `boss`, dealt by the simulator itself."""
    g = sim.Game(seed, deck, 8)
    d = state(g)
    d["blind_choices"]["Boss"] = boss
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    if edit:
        edit(d)
    g.load_state(json.dumps(d))
    keys = [c[0] for c in sim.centers()]
    for j in jokers:
        g.inject(f"inject_joker {keys.index(j)} 0 0")
    g.step("select")
    if boss == "bl_fish":
        g.step("play 1")
    if sort and g.phase == "round":
        g.step("sort 1")
    return g


def stones_and_editions(d):
    for i, c in enumerate(d["deck"]):
        if i % 6 == 0:
            c["key"] = "m_stone"
        elif i % 6 == 1:
            c["edition"] = "foil"


def fixtures(seeds):
    for boss, sort, i in itertools.product(BOSSES, (0, 1), range(seeds)):
        edit = stones_and_editions if i % 4 == 3 else None
        g = fixture(f"HB{boss[3:]}{sort}{i:03}", boss, "b_erratic" if i % 3 == 0 else "b_red", sort, edit)
        if g.phase == "round" and any(map(is_hidden, state(g)["hand"])):
            yield boss, sort, g


def same_public(a, b):
    """The observation (with scored candidates) and every legal action."""
    x, y = (g.encode(8, True, True, True) for g in (a, b))
    assert all(np.array_equal(x[k], y[k]) for k in x), [k for k in x if not np.array_equal(x[k], y[k])]
    assert a.legal_codes() == b.legal_codes()


def public_card(c):
    """A visible Stone conceals its original rank and suit, even face up."""
    hidden = ("card", "rank", "suit", "suit_nominal_original") if c["key"] == "m_stone" else ()
    visible = {k: v for k, v in c.items() if k not in hidden}
    # A physical copy's played marker is latent; actual public Pillar debuffs,
    # observation arrays and legal actions are still compared independently.
    visible["ability"] = {k: v for k, v in c["ability"].items() if k != "played_this_ante"}
    return visible


def check_world(d, w, boss, sort):
    """`w` is a world the player cannot tell from `d`."""
    for a, b in zip(d["hand"], w["hand"], strict=True):
        assert is_hidden(a) == is_hidden(b)
        assert is_hidden(a) or public_card(a) == public_card(b), "a card that shows changed"
    keys = [order_key(face(c), sort) for c in w["hand"]]
    assert keys == sorted(keys, reverse=True), "the hand is not in its sort order"
    if boss == "bl_mark":
        assert all(FACE_CARDS[face(c)] for c in w["hand"] if is_hidden(c))
        assert all(FACE_CARDS[face(c)] for c in w["discard"] if c["ability"]["wheel_flipped"])
    cards = [Counter(json.dumps([c["sort_id"], face(c), c["edition"]]) for z in ("hand", "deck", "discard")
                     for c in x[z]) for x in (d, w)]
    assert cards[0] == cards[1], "a card was lost or made"


def test_worlds_keep_what_is_public(o):
    """Every sampled world keeps order, Mark, observation and legality."""
    worlds = hidden = 0
    for boss, sort, g in fixtures(o.seeds):
        d = state(g)
        hidden += sum(map(is_hidden, d["hand"]))
        assert g.hidden_posterior()["conditioned"]
        for k in range(3):
            w = g.clone()
            w.resample_hidden(f"W{k}")
            same_public(g, w)
            check_world(d, state(w), boss, sort)
            worlds += 1
    assert worlds > 100
    return f"{worlds} worlds, {hidden} hidden cards"


def test_posterior_scores(o):
    """Truth always possible; better than the pool alone."""
    pooled, exact, n = 0.0, 0.0, 0
    for _boss, _sort, g in fixtures(o.seeds):
        p = g.hidden_posterior()
        obs = g.encode(0, False, False, False)
        pool = np.append(np.rint(obs["glob_f"][80:132] * 2), 0)
        d = state(g)
        pool[52] = sum(c["key"] == "m_stone" for c in d["deck"] + [c for c in d["hand"] if is_hidden(c)])
        assert np.allclose(p["hand"].sum(1), 1) and np.isclose(p["draw"].sum(), 1)
        # Expected cards over all places and the deck are the pool.
        left = len(d["deck"])
        assert np.allclose(p["hand"].sum(0) + p["discard"].sum(0) + left * p["draw"], pool)
        truth = [face(d["hand"][i]) for i in p["hand_slots"]]
        got = p["hand"][np.arange(len(truth)), truth]
        assert (got > 0).all(), "the true card was called impossible"
        exact -= np.log(got).sum()
        pooled -= np.log(pool[truth] / pool.sum()).sum()
        n += len(truth)
    assert exact < 0.85 * pooled
    return f"NLL {pooled / n:.3f} from the pool, {exact / n:.3f} from the posterior, {n} cards"


def small_round(rng, boss):
    """A boss round with a handful of cards left, so its worlds can be listed."""
    faces = [int(rng.choice([7, 9, 11, 12])) + 13 * int(rng.integers(2)) for _ in range(9)]
    stone = [bool(rng.random() < 0.12) for _ in faces]
    foil = [bool(rng.random() < 0.4) for _ in faces]

    def edit(d):
        d["deck"] = d["deck"][: len(faces)]
        for c, f, s, e in zip(d["deck"], faces, stone, foil, strict=True):
            suit = list(SUITS)[f // 13]
            rank = f % 13 + 2
            c.update(suit=suit, rank=rank, card=f"{suit[0]}_{LETTER[rank - 2]}", key="m_stone" if s else "c_base",
                     suit_nominal_original=[0.004, 0.003, 0.002, 0.001][f // 13], edition="foil" if e else None)
        d["hand_limit"] = d["hand_real_limit"] = 5

    return fixture(f"SM{rng.integers(10**6)}", boss, edit=edit)


def public_evidence(d, earlier, boss):
    """The input of the exhaustive reference for the state `d` of a sorted hand. `earlier`
    are the cards in the order of the last sort the other way, as a player
    saw them move: ids only follow the cards, the harness never reads a face
    from them."""
    sort = int(d["sort_mode"] == "suit desc")
    aura = any(c["key"] == "c_aura" for c in d["consumables"])

    def places(i, c):
        at = [None, None]
        at[sort] = i
        if c["sort_id"] in earlier:
            at[1 - sort] = earlier.index(c["sort_id"])
        return at

    hand = list(enumerate(d["hand"]))
    down = [(i, c) for i, c in hand if is_hidden(c)]
    seen = [c for c in d["discard"] if c["ability"]["wheel_flipped"]]
    evidence = [(*places(i, c), boss == "bl_mark", bool(c["edition"]) if aura else None) for i, c in down]
    evidence += [(None, None, boss == "bl_mark", None)] * len(seen)
    shown = [(*places(i, c), face(c)) for i, c in hand if not is_hidden(c)]
    cards = [(face(c), bool(c["edition"])) for c in [*(c for _, c in down), *seen, *d["deck"]]]
    return sort, evidence, shown, cards


# Independent exhaustive reference, never calls the production belief algorithm.
FACES = 53
STONE = 52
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


def test_matches_listed_worlds(o):
    """Exact against brute force on small native rounds: ties, Stone, hands
    sorted both ways and the editions an Aura shows included."""
    aura = SPECTRALS.index("c_aura")
    rng, cases, discards, stones, ties = np.random.default_rng(3), Counter(), 0, 0, 0
    kinds = Counter()
    for attempt in range(4000):
        if sum(cases.values()) >= 200:
            break
        boss = BOSSES[attempt % 4]
        g = small_round(rng, boss)
        if g.phase != "round":
            continue
        if rng.random() < 0.5:
            g.inject(f"inject_cons 2 {aura} 0")
        earlier = []
        if rng.random() < 0.5:
            earlier = [c["sort_id"] for c in state(g)["hand"]]
            g.step("sort 1")
        d = state(g)
        down = [i for i, c in enumerate(d["hand"]) if is_hidden(c)]
        if boss != "bl_house" and len(down) > 1 and d["deck"]:
            g.step(f"discard {1 << down[0]}")
            d = state(g)
        n = sum(map(is_hidden, d["hand"])) + sum(bool(c["ability"]["wheel_flipped"]) for c in d["discard"])
        if not any(map(is_hidden, d["hand"])) or n > 5:
            # Five of nine cards are listed in 15,120 deals.
            continue
        sort, places, shown, cards = public_evidence(d, earlier, boss)
        # The earlier sort counts if every face-down hand card was in it.
        both = all(q[1 - sort] is not None for q in places if q[sort] is not None)
        p = g.hidden_posterior()
        probs, draw, _ = listed(sort, 0 if both else 1, places, shown, cards)
        want = np.array(probs, float)
        editions = any(q[3] is not None for q in places)
        assert np.allclose(np.concatenate([p["hand"], p["discard"]]), want, atol=1e-12), (boss, sort, both, editions)
        assert np.allclose(p["draw"], np.array(draw, float), atol=1e-12)
        kinds.update(["both sorts"] * both + ["editions"] * editions + ["both"] * (both and editions))
        discards += len(p["discard"])
        shown = {face(c) for c in d["hand"] if not is_hidden(c)}
        ties += bool(shown & {face(c) for c in d["deck"] + [c for c in d["hand"] if is_hidden(c)]})
        stones += want[:, 52].any()
        cases[boss] += 1
    assert min(cases[b] for b in BOSSES) >= 20 and min(discards, stones, ties) > 20, (cases, discards, stones, ties)
    assert min(kinds[k] for k in ("both sorts", "editions", "both")) >= 20, kinds
    return (f"listed {dict(cases)}, {dict(kinds)}, {discards} hidden discards, {stones} with Stone, "
            f"{ties} with a possible tie")


def test_a_second_sort_sharpens_the_posterior(o):
    """Sorting by suit after rank adds evidence, scored on the same cards."""
    for_boss = {boss: [0.0, 0.0, 0] for boss in BOSSES}
    for boss, sort, g in fixtures(o.seeds):
        if sort:
            continue
        for k in range(2):
            p, hand = g.hidden_posterior(), state(g)["hand"]
            truth = [face(hand[i]) for i in p["hand_slots"]]
            got = p["hand"][np.arange(len(truth)), truth]
            assert (got > 0).all(), "the true card was called impossible"
            for_boss[boss][k] -= np.log(got).sum()
            g.step("sort 1")
        for_boss[boss][2] += len(truth)
    assert all(two < 0.8 * one for one, two, _ in for_boss.values()), for_boss
    return "NLL " + ", ".join(f"{b[3:]} {one / n:.3f} to {two / n:.3f} ({n} cards)"
                              for b, (one, two, n) in for_boss.items())


def test_rare_editions_keep_legality(o):
    """A hand of editions the deck has few of, which rejection cannot redeal."""
    aura, n = SPECTRALS.index("c_aura"), 0
    for i in range(6):
        g = fixture(f"RARE{i}", "bl_house")
        d = state(g)
        for c in d["hand"][1:]:
            c["edition"] = "foil"
        g.load_state(json.dumps(d))
        g.step("sort 0")
        g.inject(f"inject_cons 2 {aura} 0")
        for k in range(20):
            w = g.clone()
            w.resample_hidden(f"R{k}")
            same_public(g, w)
            n += 1
    return f"{n} worlds"


def test_worlds_keep_both_sorts(o):
    """In a sampled world of a hand sorted both ways, its cards are sorted in
    the order each sort put the slots in."""
    n = 0
    for _boss, sort, g in fixtures(max(4, o.seeds // 3)):
        if sort:
            continue
        ids = [c["sort_id"] for c in state(g)["hand"]]
        g.step("sort 1")
        moved = [c["sort_id"] for c in state(g)["hand"]]
        for k in range(5):
            w = g.clone()
            w.resample_hidden(f"B{k}")
            hand = state(w)["hand"]
            for s, order in enumerate([[moved.index(i) for i in ids], range(len(hand))]):
                keys = [order_key(face(hand[i]), s) for i in order]
                assert keys == sorted(keys, reverse=True), s
            n += 1
    return f"{n} worlds"


def test_worlds_follow_the_posterior(o):
    """Sampled frequencies are the marginals, for hand, discards and next draw."""
    worst, cases = 0.0, 0
    for boss in BOSSES:
        for attempt in range(32):
            g = fixture(f"FR{boss[3:]}{attempt}", boss, "b_erratic")
            slots = [i for i, c in enumerate(state(g)["hand"]) if is_hidden(c)]
            if slots:
                break
        else:
            raise AssertionError(f"no face-down fixture: {boss}")
        i = slots[0]
        g.step(f"discard {1 << i}")
        p = g.hidden_posterior()
        want = np.concatenate([p["hand"], p["discard"], p["draw"][None]])
        assert len(p["discard"]) == 1
        got, n = np.zeros_like(want), 3000
        for k in range(n):
            w = g.clone()
            w.resample_hidden(f"F{k}")
            d = state(w)
            cards = [c for c in d["hand"] if is_hidden(c)]
            cards += [c for c in d["discard"] if c["ability"]["wheel_flipped"]] + [d["deck"][-1]]
            got[np.arange(len(cards)), [face(c) for c in cards]] += 1 / n
        z = np.abs(got - want) / np.sqrt(np.maximum(want * (1 - want), 1 / n) / n)
        worst, cases = max(worst, z.max()), cases + want.size
    assert worst < 5.5, worst
    return f"largest deviation {worst:.2f} sigma of {cases} cells"


def test_hidden_cards_do_not_leak(o):
    """Games that differ only in hidden identities predict and resample alike.

    A game's hidden cards are exchanged for others by resampling it, which
    keeps the evidence; predictions and worlds must not notice."""
    n = 0
    for _boss, _sort, g in fixtures(max(4, o.seeds // 3)):
        other = g.clone()
        other.resample_hidden("OTHER")
        a, b = g.hidden_posterior(), other.hidden_posterior()
        assert all(np.array_equal(a[k], b[k]) for k in a)
        x, y = g.hidden_play_outcomes("P", 3), other.hidden_play_outcomes("P", 3)
        assert all(np.array_equal(i, j) for i, j in zip(x, y, strict=True))
        g2, o2 = g.clone(), other.clone()
        g2.resample_hidden("SAME")
        o2.resample_hidden("SAME")
        assert g2.state_json() == o2.state_json()
        n += 1
    return f"{n} pairs"


def test_moves_keep_the_evidence(o):
    """A move is seen: the cards stay bounded by where the sort put them."""
    n = 0
    for boss, sort, g in fixtures(max(4, o.seeds // 3)):
        before = g.hidden_posterior()
        d = state(g)
        size = len(d["hand"])
        ids = [c["sort_id"] for c in d["hand"]]
        for k in range(3):
            g.step(f"move_hand {k} {size - 1 - k}")
        after = g.hidden_posterior()
        moved = [c["sort_id"] for c in state(g)["hand"]]
        for i, probs in zip(after["hand_slots"], after["hand"], strict=True):
            was = list(before["hand_slots"]).index(ids.index(moved[i]))
            assert np.allclose(probs, before["hand"][was])
        w = g.clone()
        w.resample_hidden("MOVED")
        same_public(g, w)
        w = state(w)
        # Back in the order the sort left, the world is sorted.
        w["hand"] = [w["hand"][moved.index(i)] for i in ids]
        check_world(d, w, boss, sort)
        g.step(f"sort {1 - sort}")
        assert g.hidden_posterior()["conditioned"]
        n += 1
    return f"{n} hands"


def test_falls_back_without_evidence(o):
    """A dump carries no evidence: the pool alone, until the next sort."""
    n = 0
    for _boss, sort, g in fixtures(max(4, o.seeds // 3)):
        g.load_state(g.state_json())
        p = g.hidden_posterior()
        assert not p["conditioned"] and np.allclose(p["hand"], p["draw"])
        g.step(f"sort {sort}")
        assert g.hidden_posterior()["conditioned"]
        n += 1
    return f"{n} dumps"


def test_mark_with_pareidolia(o):
    """Everything is dealt face down: nothing says a card is a face card."""
    g = fixture("PAR", "bl_mark", jokers=["j_pareidolia"])
    d = state(g)
    assert all(map(is_hidden, d["hand"]))
    p = g.hidden_posterior()
    assert p["hand"][:, ~FACE_CARDS].sum() > 1
    # Selling it later does not turn the cards into face cards.
    g.step("sell_joker 0")
    if g.phase == "round" and any(map(is_hidden, state(g)["hand"])):
        assert np.allclose(g.hidden_posterior()["hand"], p["hand"])
    q = fixture("PAR", "bl_mark").hidden_posterior()
    assert np.isclose(q["hand"][:, FACE_CARDS].sum(), len(q["hand"]))
    return "ok"


def test_eternal_jokers_and_aura_keep_legality(o):
    """Which face-down Joker can be sold, and which card Aura takes, show."""
    keys = [c[0] for c in sim.centers()]
    orders, auras = set(), 0
    g = fixture("ETERNAL", "bl_house")
    for i, j in enumerate(("j_joker", "j_jolly", "j_misprint", "j_banner")):
        g.inject(f"inject_joker {keys.index(j)} 0 {int(i % 2)}")
    d = state(g)
    assert sum(c["ability"]["eternal"] for c in d["jokers"]) == 2
    for c in d["jokers"]:
        c["facing"] = "back"
    g.load_state(json.dumps(d))
    for k in range(40):
        w = g.clone()
        w.resample_hidden(f"E{k}")
        same_public(g, w)
        orders.add(tuple(c["key"] for c in state(w)["jokers"]))
    assert len(orders) == 4
    spectrals = [k for k in keys if k in SPECTRALS]
    assert len(spectrals) == len(SPECTRALS)
    aura = SPECTRALS.index("c_aura")
    for i in range(12):
        g = fixture(f"AURA{i}", BOSSES[i % 4], edit=stones_and_editions)
        if g.phase != "round":
            continue
        g.inject(f"inject_cons 2 {aura} 0")
        hand = state(g)["hand"]
        assert any(c["key"] == "c_aura" for c in state(g)["consumables"])
        auras += any(is_hidden(c) and c["edition"] for c in hand)
        for k in range(10):
            w = g.clone()
            w.resample_hidden(f"A{k}")
            same_public(g, w)
    assert auras > 2
    return f"{len(orders)} joker orders, {auras} hands with a hidden edition"


SPECTRALS = ["c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura", "c_wraith", "c_sigil", "c_ouija",
             "c_ectoplasm", "c_immolate", "c_ankh", "c_deja_vu", "c_hex", "c_trance", "c_medium", "c_cryptid",
             "c_soul", "c_black_hole"]


def test_preview_is_the_worlds(o):
    """The batched preview is `resample_hidden` + `exact_play_outcomes`."""
    g = fixture("PREVIEW", "bl_wheel")
    masks, gains, clears = g.hidden_play_outcomes("Q", 5)
    for i in range(5):
        w = g.clone()
        w.resample_hidden(f"Q~{i}")
        one = w.exact_play_outcomes()
        assert [m for m, _, _ in one] == masks.tolist()
        assert [x for _, x, _ in one] == gains[i].tolist() and [x for _, _, x in one] == clears[i].tolist()
    assert g.hidden_play_outcomes("Q", 0)[1].shape == (0, 0)
    return f"{gains.size} plays"


def observation_buffers(n):
    return [np.zeros((n, sim.balatro_obs_layout()[1]), np.float32),
            np.zeros((n, 44), np.float32), np.zeros((n, len(sim.balatro_action_names())), np.uint8),
            np.zeros((n, 33, 3), np.int32), np.zeros((n, 32), np.int32)]


def computed_buffers(core, live):
    n = len(live)
    comp = [np.zeros((n, 34), np.float32), np.zeros((n, 78, 4), np.float32),
            np.zeros((n, 64), np.int32), np.zeros((n, 64, 2), np.float32)]
    core.computed(live, *comp)
    return comp


def raw_env(states, reseed=False, shared_seed=False):
    """Diagnostic raw starts, never certified as clean public history."""
    n = len(states)
    core, pool = sim.BalatroCoreVecEnv(n, 2, obs_hide_face_down=True), sim.StartPool()
    for i, state in enumerate(states):
        core.set_start(i, pool, pool.add_state(state, allow_history_loss=True), reseed)
    live, out = np.ones(n, np.uint8), observation_buffers(n)
    seeds = np.ones(n, np.uint64) if shared_seed else np.arange(n, dtype=np.uint64)
    core.reset_active(seeds, live, *out)
    return core, live, out


def test_public_copy_history(_opts):
    """Actual legal Death, play, clear, next draw: two visibly identical H_T copies."""
    game = sim.Game("DUPPLAY4", "b_red", 8, True)
    for _ in range(4):
        game.inject("inject_joker 60 0 0")
    game.inject("inject_cons 0 13 0")
    for action in ("select", "use 0 3", "play 1", "cash_out", "end_shop", "select"):
        game.step(action)
    a = json.loads(game.state_json())
    b = copy.deepcopy(a)
    hi = next(i for i, c in enumerate(a["hand"]) if c["card"] == "H_T")
    di = next(i for i, c in enumerate(a["deck"]) if c["card"] == "H_T")
    x, y = b["hand"][hi], b["deck"][di]
    assert x["times_played"] == 1 and y["times_played"] == 0
    assert x["ability"]["played_this_ante"] and not y["ability"]["played_this_ante"]
    x["times_played"], y["times_played"] = 0, 1
    x["ability"]["played_this_ante"], y["ability"]["played_this_ante"] = False, True

    def games(states):
        out = []
        for state in states:
            g = sim.Game("DUPPLAY4", "b_red", 8, True)
            g.load_state(json.dumps(state))
            out.append(g)
        return out

    def equivalent(states):
        core, live, out = raw_env([json.dumps(x) for x in states], shared_seed=True)
        computed = computed_buffers(core, live)
        assert all(np.array_equal(z[0], z[1]) for z in out + computed)
        public = np.asarray(core.public_copy_contexts_v1([0, 1]))
        assert public.shape == (2, 50) and np.array_equal(public[0], public[1])
        assert not public[:, 24:48].any(), "raw dump cannot claim remembered exact copy history"
        one, two = [g.encode(play_candidates=8, deck_tokens=True, build_previews=True, order_gain=True) for g in games(states)]
        assert all(np.array_equal(one[k], two[k]) for k in one)

    # Same preceding legal history, only an invisible physical copy assignment differs.
    equivalent([a, b])
    # The same public action history may have one or two distinct marked
    # copies after separate rounds; snapshot without history is unknown.
    c = copy.deepcopy(a)
    c["deck"][di]["ability"]["played_this_ante"] = True
    equivalent([a, c])
    observed = set()
    for i in range(16):
        worlds = games([a, c])
        for g in worlds:
            g.resample_hidden(f"COPY-HISTORY-PUBLIC-{i}")
        states = [json.loads(g.state_json()) for g in worlds]
        marks = [d["hand"][hi]["ability"]["played_this_ante"] for d in states]
        assert marks[0] == marks[1]
        observed.add(marks[0])
        for state in states:
            copies = [c for c in state["hand"] + state["deck"] if c["card"] == "H_T"]
            assert sum(c["ability"]["played_this_ante"] for c in copies) in (0, 1, 2)
        equivalent(states)
    assert observed == {False, True}
    # Hypothetical previews must not mutate actual native history counters.
    assert json.loads(game.state_json()) == a
    return "public actor/token parity, 16 common reseeds, unknown copied history sampled without latent distinct-count oracle"


def test_public_pillar_boundary(_opts):
    """Same public duplicate lineage, then legal Chariot makes one face unique."""
    seed = "DUPPLAY4"
    def game(state=None):
        g = sim.Game(seed, "b_red", 8, True)
        if state is not None:
            g.load_state(json.dumps(state))
        return g

    g = game()
    d = json.loads(g.state_json())
    d["blind_choices"]["Boss"] = "bl_pillar"
    g = game(d)
    for _ in range(4):
        g.inject("inject_joker 60 0 0")
    g.inject("inject_cons 0 13 0")  # Death
    g.inject("inject_cons 0 7 0")  # Chariot
    for action in ("select", "use 0 3", "play 1", "cash_out", "end_shop", "select"):
        g.step(action)
    a = json.loads(g.state_json())
    b = copy.deepcopy(a)
    hi = next(i for i, c in enumerate(a["hand"]) if c["card"] == "H_T")
    di = next(i for i, c in enumerate(a["deck"]) if c["card"] == "H_T")
    x, y = b["hand"][hi], b["deck"][di]
    x["times_played"], y["times_played"] = 0, 1
    x["ability"]["played_this_ante"], y["ability"]["played_this_ante"] = False, True
    states = []
    for state in (a, b):
        t = game(state)
        for action in (f"use 0 {1 << hi}", f"play {1 << (0 if hi != 0 else 1)}",
                       "cash_out", "end_shop", "select"):
            t.step(action)
        states.append(json.loads(t.state_json()))

    def target(state):
        return next(c for c in state["deck"] if c["card"] == "H_T" and c["key"] == "c_base")

    assert target(states[0])["debuff"] != target(states[1])["debuff"], "actual Pillar outcomes must stay distinct"
    def public_arrays(worlds):
        core, live, out = raw_env([json.dumps(x) for x in worlds], shared_seed=True)
        computed = computed_buffers(core, live)
        assert all(np.array_equal(z[0], z[1]) for z in out + computed)
        assert np.array_equal(*core.public_copy_contexts_v1([0, 1]))
        left, right = [game(s).encode(play_candidates=8, deck_tokens=True, build_previews=True,
                                     order_gain=True) for s in worlds]
        assert all(np.array_equal(left[k], right[k]) for k in left)
    public_arrays(states)
    draws = set()
    for i in range(24):
        worlds = []
        for state in states:
            t = game(state)
            shown = [(c["card"], c["debuff"]) for c in state["hand"]]
            t.resample_hidden(f"PILLAR-PUBLIC-{i}")
            world = json.loads(t.state_json())
            assert [(c["card"], c["debuff"]) for c in world["hand"]] == shown
            worlds.append(world)
        left, right = worlds
        assert [(c["card"], c["key"], c["debuff"]) for c in left["deck"]] == [
            (c["card"], c["key"], c["debuff"]) for c in right["deck"]]
        draws.add(target(left)["debuff"])
        public_arrays(worlds)
    assert draws == {False, True}
    return "24 common public worlds, all nine flat and computed actor buffers and token arrays equal, actual unseen truth distinct"


def test_unseen_discards(_opts):
    """The House deals the hand face down: the cards discarded from it stay unseen."""
    g = fixture("HOUSE", "bl_house")
    g.step("discard 31")
    core, live, out = raw_env([g.state_json()] * 24, reseed=True)
    assert len(set(core.policy_fingerprints(np.arange(24, dtype=np.int64), *out))) == 1
    comp = computed_buffers(core, live)
    assert (comp[0][:, 0] == 1).all(), "no play was previewed"
    assert all((a == a[:1]).all() for a in comp), "unseen discards alter public previews"


def test_stone_pips(_opts):
    """All actor arrays and token previews depend on visible Stone facts only."""
    def pair(d, zone, idx=0):
        worlds = []
        for rank, suit, card in ((2, "Spades", "S_2"), (14, "Diamonds", "D_A")):
            state = copy.deepcopy(d)
            state[zone][idx].update(
                key="m_stone", rank=rank, suit=suit, card=card,
                suit_nominal_original=0.004 if suit == "Spades" else 0.001,
            )
            g = sim.Game("STONEPY", "b_red", 1)
            g.load_state(json.dumps(state))
            worlds.append(g)
        return worlds

    def arrays(worlds):
        core, live, out = raw_env([g.state_json() for g in worlds])
        return out + computed_buffers(core, live)

    def alike(worlds, where):
        for i, a in enumerate(arrays(worlds)):
            assert np.array_equal(a[0], a[1]), f"{where}: actor buffer {i} reveals Stone pips"
        a, b = [g.encode(play_candidates=8, deck_tokens=True, build_previews=True, order_gain=True) for g in worlds]
        assert all(np.array_equal(a[k], b[k]) for k in a), f"{where}: token preview reveals Stone pips"

    for vampire in (False, True):
        base = sim.Game("STONEPY", "b_red", 1)
        if vampire:
            base.inject("inject_joker 67 0 0")
        base.step("select")
        d = json.loads(base.state_json())
        d["blind"]["chips"] = 100000
        for zone in ("hand", "deck"):
            worlds = pair(d, zone)
            alike(worlds, f"{zone} / Vampire={vampire}")
        # A non-Stone pips change is truly visible and must not be masked.
        worlds = pair(d, "hand")
        for g in worlds:
            state = json.loads(g.state_json())
            state["hand"][0]["key"] = "c_base"
            g.load_state(json.dumps(state))
        visible = arrays(worlds)
        assert not np.array_equal(visible[0][0], visible[0][1]), "visible non-Stone pips disappeared"

        worlds = pair(d, "hand")
        varied = set()
        for i in range(8):
            x, y = [g.clone() for g in worlds]
            for g in (x, y):
                g.resample_hidden(f"STONE-PUBLIC-{i}")
            a, b = [json.loads(g.state_json())["hand"][0] for g in (x, y)]
            assert (a["rank"], a["suit"]) == (b["rank"], b["suit"])
            varied.add((a["rank"], a["suit"]))
            alike([x, y], "common public Stone reseed")
        assert len(varied) > 1

        # A bought Stone can be offered with its concealed original pips.
        d["blind"]["chips"] = 1
        base.load_state(json.dumps(d))
        base.step("play 1")
        base.step("cash_out")
        shop = json.loads(base.state_json())
        assert shop["shop_open"] and shop["shop_jokers"]
        card = copy.deepcopy(d["hand"][0])
        card["sort_id"] = shop["shop_jokers"][0]["sort_id"]
        shop["shop_jokers"][0] = card
        alike(pair(shop, "shop_jokers"), f"offered Stone / Vampire={vampire}")


def test_public_history_context(_opts):
    """Public debug contexts distinguish remembered facts without changing actor shapes."""
    base = json.loads(sim.Game("HISTORYPY", "b_red", 8).state_json())

    def pair(a, b):
        core, live, out = raw_env([json.dumps(a), json.dumps(b)])
        return core, out + computed_buffers(core, live)

    # These distinguish facts not necessarily represented by flat scoring inputs.
    pairs = []
    a = copy.deepcopy(base)
    a["blind_tags"]["Small"] = "tag_orbital"
    a["orbital_choices"] = [{"ante": 1, "Small": "Pair", "Big": None, "Boss": None}]
    b = copy.deepcopy(a)
    b["orbital_choices"][0]["Small"] = "Flush"
    pairs.append(("orbital", a, b, 0, 2))
    for key, value in (("unused_discards", 15), ("ecto_minus", 3)):
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        b[key] = value
        pairs.append((key, a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a["planets_used"], b["planets_used"] = ["c_mercury"], ["c_venus"]
    pairs.append(("planet identities", a, b, 2, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    b["bosses_used"]["bl_hook"] += 1
    pairs.append(("announced bosses", a, b, 1, 0))
    for key, value in (("temp_handsize", 3), ("gros_michel_extinct", True)):
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        b[key] = value
        pairs.append((key, a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    b["consumeable_usage_total"]["tarot"] = 5
    pairs.append(("tarot usage", a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a["used_vouchers"] = b["used_vouchers"] = ["v_directors_cut"]
    a["dollars"] = b["dollars"] = 0
    b["boss_rerolled"] = True
    pairs.append(("unaffordable reroll", a, b, 1, 0))
    for name, a, b, history_count, tag_count in pairs:
        env, arrays = pair(a, b)
        assert all(np.array_equal(z[0], z[1]) for z in arrays), name
        history = env.public_history_contexts_v1([0, 1])
        tags = env.tag_contexts([0, 1])
        assert len(history[0]) == 48
        assert np.count_nonzero(np.asarray(history[0]) != history[1]) == history_count, name
        assert np.count_nonzero(np.asarray(tags[0]) != tags[1]) == tag_count, name

    g = sim.Game("MOREALIASES", "b_red", 8, True)
    g.step("select")
    g.step("discard 1")
    a = json.loads(g.state_json())
    b = copy.deepcopy(a)
    b["discard"][0].update(card="C_2", rank=2, suit="Clubs", suit_nominal_original=0.002)
    env, _ = pair(a, b)
    discard = env.public_discard_contexts_v1([0, 1])
    assert len(discard[0]) == 53 and sum(discard[0]) == sum(discard[1]) == 1
    assert np.count_nonzero(np.asarray(discard[0]) != discard[1]) == 2
    for d in (a, b):
        d["discard"][0]["ability"]["wheel_flipped"] = True
    env, _ = pair(a, b)
    assert not np.asarray(env.public_discard_contexts_v1([0, 1])).any()

    # Same remembered count: swapping the played marker of two identical
    # hidden deck copies must not reveal their latent physical identity.
    a = copy.deepcopy(base)
    a["blind_choices"]["Boss"] = "bl_pillar"
    a["deck"][1] = copy.deepcopy(a["deck"][0])
    a["deck"][0]["ability"]["played_this_ante"] = True
    b = copy.deepcopy(a)
    b["deck"][0]["ability"]["played_this_ante"] = False
    b["deck"][1]["ability"]["played_this_ante"] = True
    for i in range(8):
        states = []
        for state in (a, b):
            g = sim.Game("HISTORYPY", "b_red", 8)
            g.load_state(json.dumps(state))
            g.resample_hidden(f"PUBLIC-PILLAR-{i}")
            states.append(json.loads(g.state_json()))
        env, arrays = pair(*states)
        assert all(np.array_equal(z[0], z[1]) for z in arrays)
        assert np.array_equal(*env.public_history_contexts_v1([0, 1]))


def test_preview_cache_reset_isolation(_opts):
    """Cold reset paths must agree with an independent fresh lane/token encoder."""
    width = max(sim.balatro_selection_limits())
    live = np.ones(1, np.uint8)
    seed = np.array([85550114], np.uint64)

    def core():
        env = sim.BalatroCoreVecEnv(1, 1, max_steps=1, obs_hide_face_down=True)
        return env, observation_buffers(1)

    def observe(env, out):
        return [v.copy() for v in out] + computed_buffers(env, live)

    fresh, fo = core()
    fresh.set_deck(0, "b_plasma", 8)
    fresh.reset_active(seed, live, *fo)
    expected = observe(fresh, fo)
    for mode in ("active", "all", "automatic"):
        warm, wo = core()
        warm.set_deck(0, "b_yellow", 8)
        warm.reset_active(seed, live, *wo)
        prior = observe(warm, wo)
        assert not np.array_equal(prior[5], expected[5]), "fixture has no meaningful capacity difference"
        warm.set_deck(0, "b_plasma", 8)
        if mode == "active":
            warm.reset_active(seed, live, *wo)
        elif mode == "all":
            warm.reset_all(seed, *wo)
        else:
            info = warm.step_all(np.array([2], np.int32), np.full((1, width), -1, np.int32), seed, *wo)
            assert info["truncated"][0] and not info["illegal"][0]
        actual = observe(warm, wo)
        assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)), f"stale preview on {mode} reset"

    for raw in ("CACHE0", "CACHE1", "CACHE2"):
        yellow, plasma = sim.Game(raw, "b_yellow", 8), sim.Game(raw, "b_plasma", 8)
        yellow.encode()
        yellow.load_state(plasma.state_json())
        a, b = yellow.encode(), plasma.encode()
        assert all(np.array_equal(a[k], b[k]) for k in a), "stale token preview after load_state"


def main():
    global sim
    p = argparse.ArgumentParser()
    p.add_argument("site")
    p.add_argument("--seeds", type=int, default=24)
    p.add_argument("--only", nargs="*")
    o = p.parse_args()
    sys.path.insert(0, o.site)
    import antezero_sim

    assert antezero_sim.__file__.startswith(o.site), antezero_sim.__file__
    sim = antezero_sim
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not o.only or name in o.only):
            start = time.perf_counter()
            try:
                result = test(o)
            except Exception as e:  # noqa: BLE001 - report every test
                import traceback

                traceback.print_exc()
                failed, result = failed + 1, f"FAILED {type(e).__name__}"
            print(f"{name}: {result} ({time.perf_counter() - start:.1f}s)", flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
