"""Same-deck context nominations and separate checked one-step effect witnesses.

Inputs are the caller's validated public root and exact ordered legal arms.
Neither function predicts which arm is better. Context-only candidates cannot
substitute for a verified effect or a terminal common-world receipt. Resource,
Resource and shop-rate fields require the pinned ABI. Fool history uses the
existing independently verified compact packet mapping; neither is guessed
from a deck name or a zero fill.
"""

from collections import Counter

import numpy as np
from antezero_agent.env import DECKS
from mechanic_coverage_audit import INV, SPECTRALS, family, group
from mechanic_evidence import NAMES, exact
from mechanic_requirements import PLANET_HANDS

_BACKS = tuple(sorted((*DECKS, "b_challenge")))
_VOUCHERS = tuple(sorted(k for k in INV["center"].values() if k.startswith("v_")))
_HANDS = tuple(h.replace(" ", "") for h in exact.NATIVE_HAND_NAMES)
_FACE_JOKERS = frozenset(
    ("j_scary_face", "j_smiley", "j_sock_and_buskin", "j_photograph", "j_business", "j_midas_mask")
)


def _deck(root, obs):
    deck = root.get("deck")
    if deck not in DECKS:
        return None
    if obs[38] != _BACKS.index(deck) + 1 or obs[10] != root["ante"]:
        raise ValueError("deck nomination root public identity differs")
    return deck


_MISSING_FOOL = object()


def _history_known(context):
    return (
        context.shape == (exact.CONTEXT_SIZE,) and exact.context_view(context[None], "source_availability")[0, 1] == 1
    )


def _fields(context):
    segment = ("resource_context", "public-resource-v1", 15)
    if segment not in exact.CONTEXT_LAYOUT or not _history_known(context):
        return None
    fields = exact.context_view(context[None], segment[0])[0]
    return fields if np.isfinite(fields).all() else None


def _fool_key(context, canonical):
    # The caller binds this canonical flat ID via public_fool_center(packet,
    # row). None with verified history is the genuine no-prior fact; an
    # omitted argument or unknown raw history cannot supply evidence.
    if not _history_known(context) or canonical is _MISSING_FOOL or canonical is None:
        return None
    if isinstance(canonical, (bool, np.bool_)) or not isinstance(canonical, (int, np.integer)):
        raise ValueError("invalid canonical public Fool history")
    key = INV["center"].get(canonical)
    if not key or not key.startswith("c_") or key in SPECTRALS or key == "c_base":
        raise ValueError("invalid canonical public Fool history")
    return key


def deck_evidence_shortages(root, obs, context, *, fool_prior=_MISSING_FOOL):
    """Explicit absent public fields, not missing gameplay or negative labels."""
    deck = _deck(root, obs)
    if deck is None:
        return ()
    if deck == "b_magic":
        _fool_key(context, fool_prior)
        return ("last_tarot_planet",) if fool_prior is _MISSING_FOOL or not _history_known(context) else ()
    if _fields(context) is not None:
        return ()
    missing = {
        "b_red": ("configured_discards",),
        "b_blue": ("configured_hands",),
        "b_black": ("configured_hands",),
        "b_green": ("unused_hand_payout", "unused_discard_payout", "effective_interest"),
        "b_ghost": ("spectral_shop_rate",),
        "b_zodiac": ("tarot_shop_rate", "planet_shop_rate", "market_capacity"),
    }
    return missing.get(deck, ())


def _rows(obs, zone):
    return [r for r in group(obs, zone) if r[0]]


def _keys(obs, zone):
    return [INV["center"].get(int(r[1])) if r[0] == 1 and not r[7] else None for r in _rows(obs, zone)]


def _vouchers(obs):
    flags = group(obs, "round_ctx")[0, 46 : 46 + len(_VOUCHERS)]
    if not np.isin(flags, (0, 1)).all():
        return set()
    return {k for k, v in zip(_VOUCHERS, flags, strict=True) if v}


def _tags(obs):
    return [INV["tag"].get(int(r[0])) for r in _rows(obs, "tags")]


def _census(obs, *, complete=False):
    rows = _rows(obs, "hand") + _rows(obs, "deck")
    # Unknown facedown slots may also appear in the unseen pool; do not
    # double count them or reconstruct their identities from the pile.
    if not rows or any(r[0] != 1 or r[7] or r[2] not in range(2, 15) or r[3] not in range(1, 5) for r in rows):
        return None
    if complete and len(rows) != obs[29]:
        return None
    return Counter((int(r[2]), int(r[3])) for r in rows)


def _selected(obs, arm):
    hand = _rows(obs, "hand")
    p = arm[1]
    if not p or any(i < 0 or i >= len(hand) or hand[i][0] != 1 or hand[i][7] for i in p):
        return ()
    return tuple(hand[i] for i in p)


def _flush(obs, arm):
    rows = _selected(obs, arm)
    return (
        len(rows) == 5
        and all(INV["center"].get(int(r[1])) == "c_base" and not r[6] for r in rows)
        and len({r[3] for r in rows}) == 1
    )


def _favorite_planet(obs):
    levels = group(obs, "hand_levels")[:, 3]
    # Telescope's fallback/tie-breaking is not inferred from arbitrary order.
    if levels.max() <= 0 or np.count_nonzero(levels == levels.max()) != 1:
        return None
    return next((k for k, h in PLANET_HANDS.items() if h == _HANDS[levels.argmax()]), None)


def _item(root, arm):
    return root.get("public_items", {}).get(str(arm[0]))


def deck_nominations(root, obs, context, arms, add, *, fool_prior=_MISSING_FOOL):
    """Offer at most one deck-specific comparison at an actual legal root.

    The enclosing structural checker validates ordered picks, STOP and root
    bindings first. The callback is nomination-only; not native event proof.
    """
    deck = _deck(root, obs)
    if deck is None:
        return
    fields = _fields(context)
    ordered = tuple(arms)

    def by(name):
        return tuple(a for a in ordered if NAMES[a[0]] == name)

    def verbs(name):
        return tuple(a for a in ordered if family(NAMES[a[0]]) == name)

    play, discard = verbs("PLAY"), by("DISCARD")
    buy, end = verbs("BUY"), by("END_SHOP")
    select, skip = by("SELECT_BLIND"), by("SKIP_BLIND")
    preserve = end + select + play + by("SKIP_PACK")

    def compare(first, second):
        for a in first:
            # Preserve the actual ordered representative; do not generate or
            # reorder targets outside the native candidate catalog.
            b = next((b for b in second if a != b), None)
            if b is not None:
                add("deck_" + deck[2:], deck, a, b)
                return True
        return False

    def item_is(candidates, keys):
        return tuple(a for a in candidates if _item(root, a) in keys)

    if deck in ("b_red", "b_blue", "b_green", "b_black") and fields is not None:
        # Configured resources, not just remaining counters after blind/Joker
        # penalties. Dynamic remaining counters still constrain each choice.
        changed = {
            "b_red": fields[1] > 3 - int(obs[37] >= 5),
            "b_blue": fields[0] > 4,
            "b_black": fields[0] < 4,
            "b_green": fields[3] > 1 and fields[4] > 0,
        }[deck]
        if changed and obs[13] > 0 and obs[14] > 0 and compare(play, discard):
            return
    if deck == "b_black" and obs[3] and obs[21] >= 6 and len(_rows(obs, "jokers")) == 5:
        if compare(item_is(buy, {k for k in INV["center"].values() if k.startswith("j_")}), end):
            return
    if deck == "b_yellow" and obs[3] and root["ante"] == 1 and root.get("shop_in_ante") == 1 and obs[12] >= 14:
        compare(buy + verbs("REDEEM"), end)
    elif deck == "b_magic" and "v_crystal_ball" in _vouchers(obs):
        prior = _fool_key(context, fool_prior)
        if prior and prior != "c_fool" and prior.startswith("c_"):
            compare(item_is(verbs("USE_CONS"), {"c_fool"}), preserve)
    elif deck == "b_ghost":
        jokers = _rows(obs, "jokers")
        if len(jokers) == 1 and jokers[0][0] == 1 and not any(jokers[0][[4, 6, 7]]):
            if compare(item_is(verbs("USE_CONS"), {"c_hex"}), preserve):
                return
        if fields is not None and fields[11] > 0:
            compare(item_is(buy + verbs("PICK"), SPECTRALS), end + by("SKIP_PACK"))
    elif deck == "b_nebula" and "v_telescope" in _vouchers(obs) and obs[5]:
        favorite = _favorite_planet(obs)
        if favorite:
            compare(item_is(verbs("PICK"), {favorite}), by("SKIP_PACK"))
    elif deck == "b_zodiac" and {"v_tarot_merchant", "v_planet_merchant", "v_overstock_norm"} <= _vouchers(obs):
        # Actual expanded visible market (rates themselves need the new ABI).
        if obs[3] and len(_rows(obs, "shop")) >= 3:
            richer = [
                a for a in buy if int(NAMES[a[0]].rsplit("_", 1)[1]) >= 2 and (_item(root, a) or "").startswith("c_")
            ]
            compare(richer, end + by("REROLL"))
    elif deck == "b_painted":
        if obs[20] >= 10 and len(_rows(obs, "hand")) > 8:
            if compare(
                tuple(a for a in play + discard if any(i >= 8 for i in a[1])),
                tuple(a for a in play + discard if all(i < 8 for i in a[1])),
            ):
                return
        if obs[3] and obs[21] == len(_rows(obs, "jokers")) == 4:
            compare(verbs("SELL_JOKER"), end)
    elif deck == "b_anaglyph" and obs[0] and obs[26] in (1, 2) and "tag_double" in _tags(obs):
        tag = INV["tag"].get(group(obs, "blind_tags")[0, int(obs[26]) - 1])
        if tag and tag != "tag_double":
            compare(skip, select)
    elif deck == "b_plasma":
        # Both routes score different public selected sets; actual balancing
        # must subsequently be witnessed rather than presumed from a name.
        for a in play:
            if _selected(obs, a) and compare(
                (a,), tuple(b for b in play if set(a[1]) != set(b[1]) and _selected(obs, b))
            ):
                return
    elif deck in ("b_abandoned", "b_checkered", "b_erratic"):
        census = _census(obs, complete=deck != "b_checkered")
        if census is None:
            return
        if deck == "b_abandoned" and not any(r in (11, 12, 13) for r, _ in census):
            if compare(item_is(buy, _FACE_JOKERS), end):
                return
            repeated = tuple(
                a for a in play if (cards := _selected(obs, a)) and len({r[2] for r in cards}) < len(cards)
            )
            compare(repeated, tuple(a for a in play if len(a[1]) == 1))
        elif deck == "b_checkered" and {s for _, s in census} == {1, 2}:
            compare(
                tuple(a for a in play if _flush(obs, a)),
                tuple(a for a in play if _selected(obs, a) and not _flush(obs, a)),
            )
        elif deck == "b_erratic" and max(census.values()) > 1:
            # Repeated actual remaining faces versus unique faces, not a
            # generic alternative merely because the chosen back is Erratic.
            def repeated(a):
                return any(census[int(r[2]), int(r[3])] > 1 for r in _selected(obs, a))

            compare(
                tuple(a for a in play + discard if repeated(a)),
                tuple(a for a in play + discard if _selected(obs, a) and not repeated(a)),
            )


def deck_events(root, obs, x, y, name, other, item, context, add, *, p=(), q=(), fool_prior=_MISSING_FOOL):
    """Specific independently checkable one-step effects; no terminal labels."""
    deck = _deck(root, obs)
    if deck is None or any(t[38] != obs[38] or t[37] != obs[37] for t in (x, y)):
        return

    def emit():
        return add("deck_" + deck[2:], deck)

    if (
        deck == "b_yellow"
        and obs[3]
        and obs[12] >= 14
        and root["ante"] == 1
        and root.get("shop_in_ante") == 1
        and other == "END_SHOP"
    ):
        from mechanic_economy_evidence import _acquire

        if _acquire(obs, x, y, name, item, _rows_array, _keys) is not None:
            emit()
    elif deck == "b_ghost" and item == "c_hex" and name.startswith("USE_CONS_"):
        owned = _keys(obs, "jokers")
        cons = _keys(obs, "consumables")
        i = int(name.rsplit("_", 1)[1])
        if (
            len(owned) == 1
            and None not in owned
            and i < len(cons)
            and cons[i] == item
            and _keys(x, "consumables") == cons[:i] + cons[i + 1 :]
            and _keys(y, "consumables") == cons
            and _keys(x, "jokers") == _keys(y, "jokers") == owned
            and not any(_rows(obs, "jokers")[0][[4, 6]])
            and _rows(x, "jokers")[0][4] == 3
            and _rows(y, "jokers")[0][4] == 0
        ):
            emit()
    elif deck == "b_magic" and "v_crystal_ball" in _vouchers(obs) and item == "c_fool" and name.startswith("USE_CONS_"):
        prior = _fool_key(context, fool_prior)
        cons = _keys(obs, "consumables")
        i = int(name.rsplit("_", 1)[1])
        if (
            prior
            and prior != item
            and prior.startswith("c_")
            and i < len(cons)
            and cons[i] == item
            and _keys(x, "consumables") == cons[:i] + cons[i + 1 :] + [prior]
            and _keys(y, "consumables") == cons
        ):
            emit()
    elif (
        deck == "b_nebula"
        and "v_telescope" in _vouchers(obs)
        and obs[5]
        and name.startswith("PICK_")
        and other == "SKIP_PACK"
        and item
        and item == _favorite_planet(obs)
    ):
        from mechanic_event_evidence import _upgrade

        if (
            _keys(obs, "pack")
            and _keys(obs, "pack")[0] == item
            and _upgrade(obs, x, PLANET_HANDS[item])
            and np.array_equal(group(obs, "hand_levels"), group(y, "hand_levels"))
        ):
            emit()
    elif (
        deck == "b_anaglyph"
        and name == "SKIP_BLIND"
        and other == "SELECT_BLIND"
        and obs[0]
        and obs[26] in (1, 2)
        and "tag_double" in _tags(obs)
    ):
        from mechanic_economy_evidence import economy_events

        tag = INV["tag"].get(group(obs, "blind_tags")[0, int(obs[26]) - 1])
        if tag and tag != "tag_double":
            witnessed = set()
            economy_events(
                obs, x, y, name, other, item, context, lambda effect, key, **kw: witnessed.add((effect, key))
            )
            if ("tag_stack", "tag_double") in witnessed and ("tag_history_cash", tag) in witnessed:
                emit()
    elif deck in ("b_checkered", "b_plasma") and family(name) == family(other) == "PLAY":
        if (
            not p
            or not q
            or set(p) == set(q)
            or not _selected(obs, (0, p))
            or not _selected(obs, (0, q))
            or obs[1] != 1
            or _rows(obs, "jokers")
            or any(k != "c_base" for k in _keys(obs, "hand"))
            or any(np.any(r[4:7]) for r in _rows(obs, "hand"))
            or x[44] != y[44]
            or x[44] != obs[44] + 1
        ):
            return
        a, b = [group(t, "round_ctx")[0] for t in (x, y)]
        if any(np.count_nonzero(t[4:16]) != 1 or t[0] <= 0 for t in (a, b)):
            return
        if deck == "b_checkered":
            census = _census(obs)
            flush = 4 + _HANDS.index("Flush")
            if (
                census is not None
                and {s for _, s in census} == {1, 2}
                and _flush(obs, (0, p))
                and not _flush(obs, (0, q))
                and a[flush] == 1
                and b[flush] == 0
                and a[0] != b[0]
            ):
                emit()
        elif a[1] == a[2] and b[1] == b[2] and a[1] > 0 and b[1] > 0 and a[0] != b[0]:
            # Actual public post-score chips==mult, distinct score; check
            # consistency of the log encoding without trying to recover exact
            # integer arithmetic from rounded observational float32 values.
            if all(np.isclose(np.expm1(t[0]), np.expm1(t[1]) ** 2, rtol=2e-6) for t in (a, b)):
                emit()


def _rows_array(obs, zone):
    rows = group(obs, zone)
    return rows[rows[:, 0] != 0]
