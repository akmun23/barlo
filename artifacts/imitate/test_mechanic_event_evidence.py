"""Pure synthetic flat observations. No native steps or coverage attestations."""

from dataclasses import replace
from hashlib import sha256

import mechanic_event_evidence as m
import numpy as np
import pytest
from mechanic_evidence import NAMES, exact, group, public_build_item
from mechanic_fixture_plan import PLANETS
from mechanic_requirements import Stage

IDS = {key: i for d in m.INV.values() for i, key in d.items()}


def put(o, zone, *keys):
    rows = group(o, zone)
    rows[:] = 0
    for i, key in enumerate(keys):
        rows[i, :2] = 1, IDS[key]
    group(o, "counts")[0, m._ZONES.index(zone)] = len(keys)
    return rows[: len(keys)]


def state(phase="hand", joker=None):
    o = np.zeros(m._SIZE, np.float32)
    o[m._PHASES.index(phase)] = 1
    o[10] = 2
    group(o, "hand_levels")[:, 0] = 1
    if phase == "hand":
        o[29] = 5
        h = put(o, "hand", *(["c_base"] * 5))
        h[:, 2] = h[:, 16] = np.arange(2, 7)
        h[:, 3] = [1, 2, 1, 2, 1]
    if joker:
        put(o, "jokers", joker)
    return o


def remove(t, picks):
    h = group(t, "hand")
    keep = [i for i in range(5) if i not in picks]
    h[: len(keep)] = h[keep]
    h[len(keep) :] = 0
    group(t, "counts")[0, 0] = len(keep)


def cashout(t):
    t[1], t[2] = 0, 1
    group(t, "deck")[:5] = group(t, "hand")[:5]
    group(t, "counts")[0, 7] = 5
    put(t, "hand")


def pair(o, x, y, left, right, mutate=None):
    arms = [(NAMES.index(name), p) for name, p in (left, right)]
    mask = np.zeros(exact.N_ACTIONS, np.uint8)
    spec = np.tile(np.array([0, -1, 0], np.int32), (exact.N_SELECTORS, 1))
    ctx = np.zeros(32, np.int32)
    counts = group(o, "counts")[0, :9].astype(np.int32)
    n = counts[0]
    ctx[:n] = group(o, "hand")[:n, 2].astype(int) | 1024
    ctx[24], ctx[28], ctx[29] = n, 1, n
    history = np.zeros(1, np.float32)
    legal, items = [], {}
    for a, p in sorted(dict(arms).items()):
        mask[a] = 1
        bounds = [1, 5, 31] if p else [0, -1, 0]
        if p:
            spec[exact.SEL_ACTIONS.index(a)] = bounds
        legal.append([a, *bounds])
        if key := public_build_item(o, a)[0]:
            items[str(a)] = key
    root = dict(
        script="seed synthetic",
        ante=2,
        family=m._PHASES[o[:10].argmax()],
        action=arms[0][0],
        picks=list(arms[0][1]),
        legal=legal,
        public_items=items,
        public_context_sha=sha256(history.tobytes()).hexdigest(),
        hctx=ctx.tolist(),
        zone_counts=counts.tolist(),
    )
    steps = [m.capture(root, o, a, t, world="synthetic") for a, t in zip(arms, (x, y))]
    if mutate:
        mutate(o, steps)
    rows = m.event_comparisons(root, o, mask, spec, ctx, counts, history, *steps)
    assert all(c.evidence.stage == Stage.NOMINATED and not c.evidence.weight and {c.first, c.second} == set(arms) for c in rows)
    return {(c.evidence.mechanic, c.evidence.item) for c in rows}


@pytest.mark.parametrize("item,hand", PLANETS.items())
def test_planet(item, hand):
    o = state("planet_pack", "j_constellation")
    put(o, "pack", item)
    group(o, "jokers")[0, [15, 22]] = 1
    x, y = o.copy(), o.copy()
    for t in (x, y):
        put(t, "pack")
        t[5], t[3] = 0, 1
    i = m._HANDS.index(hand)
    levels = group(x, "hand_levels")
    levels[i, 0] += 1
    args = o, x, y, ("PICK_0", ()), ("SKIP_PACK", ())
    assert not pair(*args)
    levels[i, 1:3] += m._GAINS[i]
    group(x, "jokers")[0, [15, 22]] = 1.1
    assert pair(*args) == {(item if item in m.RULES else "specialize", item), ("consumable_scaling", "j_constellation")}
    levels[(i + 1) % 12, 0] += 1
    assert not pair(*args)


@pytest.mark.parametrize(
    "item,effect",
    [("c_cryptid", "duplicate"), ("c_hanged_man", "destroy"), ("c_death", "death"), ("c_empress", "enhance"), ("c_medium", "purple_seal")],
)
def test_target(item, effect):
    o = state()
    put(o, "consumables", item)
    x, y = o.copy(), o.copy()
    for i, t in enumerate((x, y)):
        put(t, "consumables")
        h = group(t, "hand")
        if effect == "death":
            h[1 - i] = h[i]
        elif effect == "duplicate":
            h[5:7] = h[i]
            t[29] = group(t, "counts")[0, 0] = 7
        elif effect == "destroy":
            h[i:-1] = h[i + 1 :]
            t[29] = group(t, "counts")[0, 0] = 4
        elif effect == "enhance":
            h[i, 1] = IDS["m_mult"]
            h[i, 14] = 4
        else:
            h[i, 5] = 4
    arms = [("USE_CONS_0", (i, 1 - i) if effect == "death" else (i,)) for i in (0, 1)]
    assert pair(o, x, y, *arms) == {(effect, item)}
    assert not pair(o, y, x, *arms)
    with pytest.raises(ValueError):
        pair(o, x, y, *arms, lambda o, s: s.__setitem__(0, replace(s[0], after=s[1].after)))


def test_order_and_provenance():
    o = state()
    args = o, o.copy(), o.copy(), ("PLAY", (0, 1)), ("PLAY", (1, 0))
    for edit in (dict(arm=(0, (1, 2))), dict(world="other")):
        with pytest.raises(ValueError):
            pair(*args, lambda o, s: s.__setitem__(0, replace(s[0], **edit)))
    with pytest.raises(ValueError):
        pair(*args, lambda o, s: group(o, "hand").__setitem__((0, 2), 9))
    group(o, "hand")[0, 7] = 1
    with pytest.raises(ValueError):
        pair(*args)


@pytest.mark.parametrize("joker", ["j_green_joker", "j_runner", "j_burnt", "j_vampire", "j_trading", "j_hiker"])
def test_hand(joker):
    o = state(joker=joker)
    if joker == "j_vampire":
        group(o, "hand")[0, 1] = IDS["m_mult"]
        group(o, "jokers")[0, [15, 22]] = 1
    x, y = o.copy(), o.copy()
    a, b = ("PLAY", (0,)), ("PLAY", (1,))
    effect = "scaling"
    if joker == "j_green_joker":
        b = ("DISCARD", (1,))
        group(x, "jokers")[0, [14, 22]] = 1
    elif joker == "j_runner":
        a = ("PLAY", tuple(range(5)))
        group(x, "jokers")[0, [18, 22]] = 15
        group(x, "hand_levels")[7, 3] = 1
    elif joker == "j_vampire":
        group(x, "jokers")[0, [15, 22]] = 1.1
    elif joker == "j_hiker":
        for i, t in enumerate((x, y)):
            cashout(t)
            group(t, "deck")[i, 16] += 5
    else:
        effect = "discard_event"
        a = ("DISCARD", (0,))
        if joker == "j_burnt":
            group(x, "hand_levels")[11, :3] += [1, 10, 1]
        else:
            x[12], x[29] = 3, 4
    for t, arm in ((x, a), (y, b)):
        if t[1]:
            remove(t, arm[1])
        t[34 if arm[0] == "PLAY" else 35] = 1
    assert pair(o, x, y, a, b) == {(effect, joker)}
    assert not pair(o, o.copy(), y, a, b)
    group(x, "jokers")[0, 6] = 1
    assert not pair(o, x, y, a, b)


def test_skip_and_boss(monkeypatch):
    o = state("blind")
    o[26:28] = 1, IDS["bl_wall"]
    group(o, "blind_tags")[0, 0] = IDS["tag_economy"]
    o[12] = 60
    x, y = o.copy(), o.copy()
    x[26], x[33], x[12] = 2, 1, 100
    y[0], y[1], y[17] = 0, 1, IDS["bl_small"]
    args = o, x, y, ("SKIP_BLIND", ()), ("SELECT_BLIND", ())
    assert pair(*args) == {("tag_history_cash", "tag_economy")}
    x[12] = 120
    assert not pair(*args)
    o[26] = x[26] = 3
    y[17], y[18] = o[27], 1
    args = o, x, y, ("REROLL_BOSS", ()), ("SELECT_BLIND", ())
    assert not pair(*args)
    x[12], x[27] = 50, IDS["bl_water"]
    assert pair(*args) == {("boss_large_target", "bl_wall")}
    # Avoiding an offered boss is not proof of unrelated game effects.
    monkeypatch.setattr(m, "ITEM_EFFECTS", {**m.ITEM_EFFECTS, "bl_wall": ("boss_large_target", "scaling")})
    assert pair(*args) == {("boss_large_target", "bl_wall")}


@pytest.mark.parametrize("seal", ["Gold", "Red", "Blue", "Purple"])
def test_seal_payoff(seal):
    o = state(joker="j_hiker" if seal == "Red" else None)
    group(o, "hand")[int(seal == "Blue"), 5] = ["", "Gold", "Red", "Blue", "Purple"].index(seal)
    x, y = o.copy(), o.copy()
    verb = "DISCARD" if seal == "Purple" else "PLAY"
    for i, t in enumerate((x, y)):
        if seal in ("Gold", "Purple"):
            remove(t, (i,))
        t[35 if verb == "DISCARD" else 34] = 1
        if seal in ("Red", "Blue"):
            cashout(t)
            group(t, "hand_levels")[11, 3] = 1
    args = (o, x, y, (verb, (0,)), (verb, (1,)))
    assert not pair(*args)
    if seal == "Gold":
        x[12] = 3
    elif seal == "Red":
        group(x, "deck")[0, 16] += 10
        group(y, "deck")[1, 16] += 5
    else:
        put(x, "consumables", "c_pluto" if seal == "Blue" else "c_empress")
    assert pair(*args) == {("payoff_" + seal.lower(), "Seal::" + seal)}


def test_leaf_sale_requires_debuff_release():
    o = state(joker="j_golden")
    o[17], o[18] = IDS["bl_final_leaf"], 1
    group(o, "hand")[:5, 6] = 1
    x, y = o.copy(), o.copy()
    put(x, "jokers")
    x[19] = y[34] = 1
    args = o, x, y, ("SELL_JOKER_0", ()), ("PLAY", (0,))
    assert not pair(*args)
    group(x, "hand")[:, 6] = 0
    assert pair(*args) == {("bl_final_leaf", "bl_final_leaf")}


def test_native_event_route_is_gated_and_concealed_is_explicit_shortage():
    with pytest.raises(ValueError, match="not qualified"):
        m.checked_native_events(None, 0, (), {})
    o = state()
    x, y = o.copy(), o.copy()
    group(x, "hand")[0, 7] = 1
    with pytest.raises(m.UnavailableEvent, match="ambiguous or concealed"):
        pair(o, x, y, ("PLAY", (0,)), ("PLAY", (1,)))
