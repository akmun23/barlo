"""Pure staged contract tests. No native replay, outcomes or training claims."""

import mechanic_deck_evidence as d
import numpy as np
import pytest
from mechanic_requirements import RULES
from test_mechanic_economy_evidence import acquisition, flags, tags
from test_mechanic_event_evidence import IDS, group, put, state


def arm(name, *p):
    return d.NAMES.index(name), p


PLAY, DISCARD, END, SELECT, SKIP = [
    arm(n, 0) if n in ("PLAY", "DISCARD") else arm(n)
    for n in ("PLAY", "DISCARD", "END_SHOP", "SELECT_BLIND", "SKIP_BLIND")
]


def setup(deck, phase="hand", ante=1):
    o = state(phase)
    o[[10, 37, 38]] = ante, 8, d._BACKS.index(deck) + 1
    return o, dict(deck=deck, ante=ante, public_items={}, shop_in_ante=1)


def observe(root, o, arms, context=None, **kw):
    result = []
    d.deck_nominations(
        root, o, np.zeros(1, np.float32) if context is None else context, arms, lambda *row: result.append(row), **kw
    )
    assert all(
        r[1] == root["deck"] and r[0] in RULES and r[2] != r[3] and r[2] in arms and r[3] in arms for r in result
    )
    return result


def resources(monkeypatch, **kw):
    layout = (
        *(r for r in d.exact.CONTEXT_LAYOUT if r[0] != "resource_context"),
        ("resource_context", "public-resource-v1", 15),
    )
    monkeypatch.setattr(d.exact, "CONTEXT_LAYOUT", layout)
    monkeypatch.setattr(d.exact, "CONTEXT_SIZE", sum(w for _, _, w in layout))
    context = np.zeros((1, d.exact.CONTEXT_SIZE), np.float32)
    d.exact.context_view(context, "source_availability")[0, 1] = 1
    f = d.exact.context_view(context, "resource_context")[0]
    f[:2] = 4, 2
    for col, value in kw.items():
        f[int(col[1:])] = value
    return context[0]


@pytest.mark.parametrize(
    "deck,fields",
    [("b_red", {"c1": 3}), ("b_blue", {"c0": 5}), ("b_black", {"c0": 3}), ("b_green", {"c3": 2, "c4": 1})],
)
def test_configured_resource_routes_wait_for_exact_abi(monkeypatch, deck, fields):
    o, root = setup(deck)
    o[13:15] = 2, 1
    assert not observe(root, o, (PLAY, DISCARD))
    c = resources(monkeypatch, **fields)
    assert observe(root, o, (PLAY, DISCARD), c)
    assert not observe(root, o, (PLAY,), c)
    o[14] = 0
    assert not observe(root, o, (PLAY, DISCARD), c)
    o[14] = 1
    d.exact.context_view(c[None], "source_availability")[0, 1] = 0
    assert not observe(root, o, (PLAY, DISCARD), c)


def test_red_discards_blue_stake_reduction_not_red_stake(monkeypatch):
    o, r = setup("b_red")
    o[13:15] = 2, 1
    o[37] = 2
    c = resources(monkeypatch, c1=3)
    assert not observe(r, o, (PLAY, DISCARD), c)
    d.exact.context_view(c[None], "resource_context")[0, 1] = 4
    assert observe(r, o, (PLAY, DISCARD), c)
    o[37] = 5
    d.exact.context_view(c[None], "resource_context")[0, 1] = 3
    assert observe(r, o, (PLAY, DISCARD), c)


def test_magic_requires_exact_known_fool_history(monkeypatch):
    o, r = setup("b_magic", "blind")
    flags(o, "v_crystal_ball")
    put(o, "consumables", "c_fool", "c_fool")
    use = arm("USE_CONS_0")
    r["public_items"][str(use[0])] = "c_fool"
    assert not observe(r, o, (use, SELECT))
    c = resources(monkeypatch)
    assert not observe(r, o, (use, SELECT), c)
    assert d.deck_evidence_shortages(r, o, c) == ("last_tarot_planet",)
    assert not observe(r, o, (use, SELECT), c, fool_prior=None)
    assert not d.deck_evidence_shortages(r, o, c, fool_prior=None)
    prior = IDS["c_mercury"]
    assert observe(r, o, (use, SELECT), c, fool_prior=prior)
    assert not d.deck_evidence_shortages(r, o, c, fool_prior=prior)
    with pytest.raises(ValueError, match="canonical"):
        observe(r, o, (use, SELECT), c, fool_prior=IDS["c_hex"])
    x, y = o.copy(), o.copy()
    put(x, "consumables", "c_fool", "c_mercury")
    assert events(r, o, x, y, "USE_CONS_0", "SELECT_BLIND", "c_fool", c, fool_prior=prior)
    put(x, "consumables", "c_fool", "c_venus")
    assert not events(r, o, x, y, "USE_CONS_0", "SELECT_BLIND", "c_fool", c, fool_prior=prior)
    d.exact.context_view(c[None], "source_availability")[0, 1] = 0
    assert not observe(r, o, (use, SELECT), c, fool_prior=prior)
    assert d.deck_evidence_shortages(r, o, c, fool_prior=prior) == ("last_tarot_planet",)


def events(r, o, x, y, name, other, item, context=None, **kw):
    result = []
    d.deck_events(
        r,
        o,
        x,
        y,
        name,
        other,
        item,
        np.zeros(1, np.float32) if context is None else context,
        lambda *row: result.append(row),
        **kw,
    )
    assert all(k == r["deck"] and m in RULES for m, k in result)
    return result


def test_yellow_first_shop_exact_acquisition():
    o, x, y = acquisition(cash=19)
    _, r = setup("b_yellow", "shop")
    for t in (o, x, y):
        t[[10, 38]] = 1, d._BACKS.index("b_yellow") + 1
    a = arm("BUY_0")
    r["public_items"][str(a[0])] = "j_golden"
    assert observe(r, o, (a, END)) and events(r, o, x, y, "BUY_0", "END_SHOP", "j_golden")
    x[12] += 1
    assert not events(r, o, x, y, "BUY_0", "END_SHOP", "j_golden")
    r["shop_in_ante"] = 2
    assert not observe(r, o, (a, END))


def test_ghost_hex_actual_polychrome_not_generic_spectral():
    o, r = setup("b_ghost", "blind")
    put(o, "jokers", "j_joker")
    put(o, "consumables", "c_hex")
    a = arm("USE_CONS_0")
    r["public_items"][str(a[0])] = "c_hex"
    x, y = o.copy(), o.copy()
    put(x, "consumables")
    group(x, "jokers")[0, 4] = 3
    assert observe(r, o, (a, SELECT)) and events(r, o, x, y, "USE_CONS_0", "SELECT_BLIND", "c_hex")
    group(x, "jokers")[0, 4] = 2
    assert not events(r, o, x, y, "USE_CONS_0", "SELECT_BLIND", "c_hex")


def test_nebula_unique_favorite_and_actual_upgrade():
    o, r = setup("b_nebula", "planet_pack")
    flags(o, "v_telescope")
    put(o, "pack", "c_mercury", "c_venus")
    ix = d._HANDS.index("Pair")
    group(o, "hand_levels")[ix, 3] = 2
    a, b = arm("PICK_0"), arm("SKIP_PACK")
    r["public_items"][str(a[0])] = "c_mercury"
    assert observe(r, o, (a, b))
    x, y = o.copy(), o.copy()
    group(x, "hand_levels")[ix, :3] += (1, 15, 1)
    assert events(r, o, x, y, "PICK_0", "SKIP_PACK", "c_mercury")
    group(x, "hand_levels")[ix, 1] += 1
    assert not events(r, o, x, y, "PICK_0", "SKIP_PACK", "c_mercury")
    group(o, "hand_levels")[0, 3] = 2
    assert not observe(r, o, (a, b))


def test_zodiac_and_painted_actual_extra_capacity():
    o, r = setup("b_zodiac", "shop")
    flags(o, "v_tarot_merchant", "v_planet_merchant", "v_overstock_norm")
    put(o, "shop", "j_joker", "j_jolly", "c_mercury")
    a = arm("BUY_2")
    r["public_items"][str(a[0])] = "c_mercury"
    assert observe(r, o, (a, END))
    flags(o, "v_tarot_merchant", "v_planet_merchant")
    assert not observe(r, o, (a, END))
    o, r = setup("b_painted")
    h = put(o, "hand", *["c_base"] * 10)
    h[:, 2:4] = 2, 1
    o[20] = 10
    assert observe(r, o, (arm("PLAY", 9), PLAY))
    assert not observe(r, o, (arm("PLAY", 1), PLAY))


def test_anaglyph_visible_double_and_exact_stack_cash():
    o, r = setup("b_anaglyph", "blind", 2)
    tags(o, "tag_double")
    o[[12, 26]] = 6, 1
    group(o, "blind_tags")[0, 0] = IDS["tag_economy"]
    assert observe(r, o, (SKIP, SELECT))
    x, y = o.copy(), o.copy()
    tags(x)
    x[[12, 26, 33]] = 24, 2, 1
    y[[0, 1, 17]] = 0, 1, IDS["bl_small"]
    assert events(r, o, x, y, "SKIP_BLIND", "SELECT_BLIND", None)
    x[12] = 12
    assert not events(r, o, x, y, "SKIP_BLIND", "SELECT_BLIND", None)


def test_abandoned_and_erratic_composition_not_deck_presence():
    o, r = setup("b_abandoned")
    h = group(o, "hand")[:5]
    h[:, 2] = 2, 2, 4, 5, 6
    assert observe(r, o, (arm("PLAY", 0, 1), PLAY))
    h[4, 2] = 12
    assert not observe(r, o, (arm("PLAY", 0, 1), PLAY))
    o, r = setup("b_erratic")
    h = group(o, "hand")[:5]
    h[1, 2:4] = h[0, 2:4]
    assert observe(r, o, (PLAY, arm("PLAY", 2)))
    assert not observe(r, o, (PLAY, arm("PLAY", 1)))
    o[29] = 52
    assert not observe(r, o, (PLAY, arm("PLAY", 2)))


def score(t, name, chips, mult):
    t[44] += 1
    rc = group(t, "round_ctx")[0]
    rc[:3] = np.log1p([chips * mult, chips, mult])
    rc[4 + d._HANDS.index(name)] = 1


def test_checkered_and_plasma_actual_scoring_not_deck_only():
    o, r = setup("b_checkered")
    h = put(o, "hand", *["c_base"] * 6)
    h[:, 2] = [2, 3, 4, 7, 9, 10]
    h[:, 3] = [1, 1, 1, 1, 1, 2]
    o[29] = 6
    p, q = (0, 1, 2, 3, 4), (5,)
    assert observe(r, o, (arm("PLAY", *p), arm("PLAY", *q)))
    x, y = o.copy(), o.copy()
    score(x, "Flush", 60, 4)
    score(y, "HighCard", 15, 1)
    assert events(r, o, x, y, "PLAY", "PLAY", None, p=p, q=q)
    assert not events(r, o, x, y, "PLAY", "PLAY", None, p=q, q=p)
    o, r = setup("b_plasma")
    x, y = o.copy(), o.copy()
    score(x, "Pair", 20, 20)
    score(y, "HighCard", 10, 10)
    assert observe(r, o, (PLAY, arm("PLAY", 1))) and events(r, o, x, y, "PLAY", "PLAY", None, p=(0,), q=(1,))
    group(x, "round_ctx")[0, 2] = np.log1p(19)
    assert not events(r, o, x, y, "PLAY", "PLAY", None, p=(0,), q=(1,))
    o[38] = d._BACKS.index("b_red") + 1
    with pytest.raises(ValueError, match="identity"):
        observe(r, o, (PLAY, arm("PLAY", 1)))
