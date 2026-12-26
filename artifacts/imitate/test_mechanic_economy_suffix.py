"""Pure public suffix proof/tamper checks; no native games or weights."""

from dataclasses import replace

import mechanic_economy_suffix as m
import numpy as np
import pytest
from mechanic_evidence import NAMES, exact
from mechanic_requirements import Stage
from test_mechanic_economy_evidence import phase, tags
from test_mechanic_event_evidence import IDS, cashout, group, put, state

PLAY = NAMES.index("PLAY"), (0,)
SELL = NAMES.index("SELL_JOKER_0"), ()
RECEIPT = "a" * 64


def root(arm, family="hand"):
    return dict(script="seed SUFFIX", ante=2, family=family, action=arm[0], picks=list(arm[1]))


def context(*, planets=0):
    c = np.zeros(exact.CONTEXT_SIZE, np.float32)
    exact.context_view(c[None], "source_availability")[0] = 1
    exact.context_view(c[None], "run_history")[0, 2 : 2 + planets] = 1
    return c


def chain(r, path, observations, scores, ctx):
    previous, out = "", []
    for i, (arm, before, after, score) in enumerate(
        zip(path, observations[:-1], observations[1:], scores, strict=True)
    ):
        step = m.bind_step(
            r,
            path[0],
            i,
            previous,
            before,
            ctx,
            m._digest((before, ctx)),
            arm,
            after,
            score=score,
            disposition="action-choice",
            world=m.event_world(r)[1],
        )
        out.append(step)
        previous = step.event.binding.hex()
    return tuple(out)


def evidence(r, arms, hold, sold):
    return m.measure(r, arms, hold, sold, RECEIPT, world=m.event_world(r)[1])


def round_pair(key, *, green=False, boss=False, rented=False, cash=25, changed_score=False, planets=0):
    o = state("hand")
    put(o, "jokers", key, "j_jolly")
    j = group(o, "jokers")
    j[0, 10] = 2 if not rented else 1
    j[1, 10] = 1
    if key == "j_rocket":
        j[0, 22] = 1
    if rented:
        j[0, [4, 12, 13]] = 4, 2, 1
    o[[12, 13, 14, 16, 17, 18, 20, 21, 24, 37, 38, 41]] = [
        cash,
        4,
        2,
        1,
        IDS["bl_hook" if boss else "bl_small"],
        int(boss),
        8,
        6 if rented else 5,
        25,
        8,
        m._BACKS.index("b_green" if green else "b_red") + 1,
        2 if key == "j_to_the_moon" else 1,
    ]
    if key == "j_cloud_9":
        group(o, "hand")[:2, 2] = 9
    sold = o.copy()
    put(sold, "jokers", "j_jolly")[0] = j[1]
    sold[12] += j[0, 10]
    sold[41] -= int(key == "j_to_the_moon")
    sold[21] -= int(rented)
    hp, sp = o.copy(), sold.copy()
    for t, score in ((hp, 80 if changed_score else 15), (sp, 15)):
        cashout(t)
        t[13] -= 1
        t[15] = score
        t[34] += 1
        t[44] += 1
        t[10] += int(boss)
    gain = {"j_cloud_9": 2, "j_rocket": 3 if boss else 1, "j_satellite": planets, "j_golden": 4}.get(key, 0)
    if key in ("j_cloud_9", "j_rocket", "j_satellite", "j_golden"):
        group(hp, "jokers")[0, 22] = gain
    if rented:
        hp[12] -= 3
        group(hp, "jokers")[0, [6, 12]] = 1, 1
    hf, sf = hp.copy(), sp.copy()
    for t, extra in ((hf, gain), (sf, 0)):
        phase(t, "shop")
        t[12] += 3 + (m._interest(t, t[12]) or 0) + extra
    r = root(PLAY)
    ctx = context(planets=planets)
    hold = chain(r, (PLAY, m.CASH), (o, hp, hf), (80 if changed_score else 15, 0), ctx)
    sale = chain(r, (SELL, PLAY, m.CASH), (o, sold, sp, sf), (0, 15, 0), ctx)
    return r, hold, sale, (o, sold, hp, sp, hf, sf), ctx


@pytest.mark.parametrize(
    "key,kw,expected",
    [
        ("j_to_the_moon", {}, 5),
        ("j_to_the_moon", {"green": True}, 0),
        ("j_cloud_9", {}, 2),
        ("j_rocket", {"boss": True}, 3),
        ("j_satellite", {"planets": 2}, 2),
        ("j_golden", {}, 4),
        ("j_joker", {"rented": True, "changed_score": True}, -3),
        ("j_joker", {"cash": 4, "changed_score": True}, -1),
    ],
)
def test_exact_matching_income_and_reserve(key, kw, expected):
    r, h, s, _, _ = round_pair(key, **kw)
    w = evidence(r, (PLAY, SELL), h, s)
    assert w.item == key and w.isolated_effect == expected and w.comparison is None
    assert w.hold == h and w.sold == s and w.root_key == m._root_key(r)
    if kw.get("boss"):
        assert w.hold[0].event.after == w.hold[1].before  # exact cross-ante chain
    if kw.get("rented"):
        assert w.kind == "rental" and w.scores == (80, 15)


def test_tamper_missing_suffix_or_unequal_hand_is_not_proof():
    r, h, s, obs, ctx = round_pair("j_to_the_moon")
    with pytest.raises(m.UnavailableEvent):
        evidence(r, (PLAY, SELL), h, s[:2])
    with pytest.raises(ValueError):
        evidence(r, (PLAY, SELL), h, (replace(s[0], score=5), *s[1:]))
    with pytest.raises(ValueError):
        m.measure(r, (PLAY, SELL), h, s, RECEIPT, world="wrong")
    o, sold, hp, sp, hf, sf = obs
    altered = sold.copy()
    group(altered, "hand")[0, 2] = 14
    bad = chain(r, (SELL, PLAY, m.CASH), (o, altered, sp, sf), (0, 15, 0), ctx)
    with pytest.raises(m.UnavailableEvent, match="diverged"):
        evidence(r, (PLAY, SELL), h, bad)
    wrong = sf.copy()
    wrong[12] += 1
    bad = chain(r, (SELL, PLAY, m.CASH), (o, sold, sp, wrong), (0, 15, 0), ctx)
    with pytest.raises(m.UnavailableEvent, match="confounded"):
        evidence(r, (PLAY, SELL), h, bad)
    changed = o.copy()
    changed[12] += 1
    bad = chain(r, (SELL, PLAY, m.CASH), (changed, sold, sp, sf), (0, 15, 0), ctx)
    with pytest.raises(ValueError, match="verified root"):
        evidence(r, (PLAY, SELL), h, bad)


def test_planet_history_unknown_explicitly_unavailable():
    r, h, s, obs, ctx = round_pair("j_satellite", planets=2)
    exact.context_view(ctx[None], "source_availability")[0, 1] = 0
    o, sold, hp, sp, hf, sf = obs
    h = chain(r, (PLAY, m.CASH), (o, hp, hf), (15, 0), ctx)
    s = chain(r, (SELL, PLAY, m.CASH), (o, sold, sp, sf), (0, 15, 0), ctx)
    with pytest.raises(m.UnavailableEvent, match="planet-use"):
        evidence(r, (PLAY, SELL), h, s)


def test_diet_cola_exact_common_skip_suffix_and_registry_role():
    o = state("blind")
    j = put(o, "jokers", "j_diet_cola", "j_jolly")
    j[0, 10] = 3
    o[[12, 26]] = 10, 1
    group(o, "blind_tags")[0, 0] = IDS["tag_skip"]
    sold = o.copy()
    put(sold, "jokers", "j_jolly")
    tags(sold, "tag_double")
    sold[12] = 13
    hp, sp = o.copy(), sold.copy()
    for t, cash in ((hp, 15), (sp, 23)):
        t[[12, 26, 33]] = cash, 2, 1
        tags(t)
    r = root(m.SKIP, "blind")
    h = chain(r, (m.SKIP,), (o, hp), (0,), context())
    s = chain(r, (SELL, m.SKIP), (o, sold, sp), (0, 0), context())
    w = evidence(r, (m.SKIP, SELL), h, s)
    assert w.kind == "double-skip" and w.isolated_effect == 5 and w.final_cash == (15, 23)
    assert w.comparison.first == SELL and w.comparison.second == m.SKIP
    assert w.comparison.evidence.stage == Stage.NOMINATED
