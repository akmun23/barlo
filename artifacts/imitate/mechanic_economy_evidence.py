"""Public one-step economy witnesses; called only inside validated event pairs.

Acquisition modifiers prove purchased identity, sticker/capacity and resources,
not long-term expiry, rent, scoring, or actual subsequent interest payout.
Those require native event/payment provenance or a longer verified contrast.
No hidden identity, guessed outcome, new registry role or training label.
"""

from math import floor

import numpy as np
from antezero_agent.env import DECKS
from mechanic_coverage_audit import INV, group
from mechanic_evidence import exact
from mechanic_requirements import RULES

_VOUCHERS = tuple(sorted(k for k in INV["center"].values() if k.startswith("v_")))
_BACKS = tuple(sorted((*DECKS, "b_challenge")))
_DISCOUNT = {"v_clearance_sale": (0, 25), "v_liquidation": (25, 50)}
_INTEREST = {"v_seed_money": (25, 50), "v_money_tree": (50, 100)}
_PREREQ = {"v_liquidation": "v_clearance_sale", "v_reroll_glut": "v_reroll_surplus", "v_money_tree": "v_seed_money"}


def _used(obs):
    flags = group(obs, "round_ctx")[0, 46 : 46 + len(_VOUCHERS)]
    return {key for key, n in zip(_VOUCHERS, flags, strict=True) if n == 1} if np.isin(flags, (0, 1)).all() else None


def _history(context, col):
    # Synthetic/older context must not silently supply a zero remembered fact.
    if context.shape != (exact.CONTEXT_SIZE,):
        return None
    data = context[None]
    return (
        exact.context_view(data, "run_history")[0, col]
        if exact.context_view(data, "source_availability")[0, 1] == 1
        else None
    )


def _tags(obs, rows):
    return [INV["tag"].get(row[0]) for row in rows(obs, "tags")]


def _acquire(obs, x, y, name, item, rows, keys):
    if not name.startswith("BUY_") or name.startswith("BUY_USE_") or not item or not x[3] or not y[0]:
        return None
    i = int(name.rsplit("_", 1)[1])
    market, owned = keys(obs, "shop"), keys(obs, "jokers")
    if item not in RULES["purchase_preserve"].items or i >= len(market) or market[i] != item or market.count(item) != 1:
        return None
    # Focus on unambiguous Joker acquisitions. Consumable/playing-card
    # purchases require other identity witnesses and cannot credit Jokers.
    if not item.startswith("j_") or item in owned or len(set(owned)) != len(owned):
        return None
    offer = rows(obs, "shop")[i]
    if (
        keys(x, "jokers") != owned + [item]
        or keys(y, "jokers") != owned
        or keys(x, "shop") != market[:i] + market[i + 1 :]
        or x[12] != obs[12] - offer[9]
        or y[12] != obs[12]
        or not np.array_equal(rows(x, "jokers")[-1, [4, 6, 11, 12, 13]], offer[[4, 6, 11, 12, 13]])
        or offer[6]
        or offer[11] not in (0, 1)
        or offer[13] not in (0, 1)
        or offer[12] < 0
        or offer[12] != int(offer[12])
        or offer[11]
        and offer[12]
    ):
        return None
    neg = offer[4] == 4
    if offer[4] not in range(5) or x[21] != obs[21] + int(neg) or y[21] != obs[21]:
        return None
    return offer, len(owned)


def _interest(obs, cash):
    # Gold-stake Green Deck has no base interest. Challenge runs are not
    # supported; no guessed modifiers for an unrecognized back.
    if (
        obs[38] != int(obs[38])
        or not 1 <= obs[38] <= len(_BACKS)
        or _BACKS[int(obs[38]) - 1] in ("b_green", "b_challenge")
        or obs[41] <= 0
        or obs[24] < 0
    ):
        return None
    return obs[41] * min(floor(max(cash, 0) / 5), floor(obs[24] / 5))


def _reroll(obs, x, y, rows, keys):
    if not x[3] or not y[0] or x[12] != obs[12] - obs[23] or y[12] != obs[12]:
        return False
    if keys(x, "jokers") != keys(obs, "jokers") or keys(y, "jokers") != keys(obs, "jokers"):
        return False
    # A paid/free reroll can coincidentally reproduce an identical offer.
    # Require an actual changed visible market for this effect witness.
    return not np.array_equal(rows(obs, "shop"), rows(x, "shop"))


def _redeem(obs, x, y, name, item, rows, keys, add):
    if not name.startswith("REDEEM_") or item not in _VOUCHERS or not x[3] or not y[0]:
        return
    i = int(name.rsplit("_", 1)[1])
    old = keys(obs, "vouchers")
    before, after, control = map(_used, (obs, x, y))
    if (
        before is None
        or after is None
        or control is None
        or item in before
        or (_PREREQ.get(item) is not None and _PREREQ[item] not in before)
        or i >= len(old)
        or old[i] != item
        or old.count(item) != 1
        or keys(x, "vouchers") != old[:i] + old[i + 1 :]
        or after != before | {item}
        or control != before
        or x[12] != obs[12] - rows(obs, "vouchers")[i, 9]
        or y[12] != obs[12]
    ):
        return
    if item in _DISCOUNT:
        a, b = _DISCOUNT[item]
        old_market, new_market = rows(obs, "shop"), rows(x, "shop")
        if (
            obs[40] == y[40] == a
            and x[40] == b
            and keys(x, "shop") == keys(obs, "shop")
            and np.all(new_market[:, 9] <= old_market[:, 9])
            and np.any(new_market[:, 9] < old_market[:, 9])
        ):
            add("voucher_discount", item)
    elif item in _INTEREST:
        a, b = _INTEREST[item]
        if obs[24] == y[24] == a and x[24] == b:
            add("voucher_interest", item)
    elif item in ("v_reroll_surplus", "v_reroll_glut"):
        # A free/d6 reroll masks the base cost. No effect claim until actual
        # paid cost is observable, or a separately bound base-cost witness.
        if obs[39] == x[39] == y[39] == 0 and obs[23] >= 2 and y[23] == obs[23] and x[23] == obs[23] - 2:
            add("voucher_reroll", item)


def _blind(obs, x, y, name, context, rows, add):
    if not y[1] or y[33] != obs[33]:
        return
    if name == "REROLL_BOSS":
        used = _used(obs)
        if (
            used is None
            or not x[0]
            or obs[26] != 3
            or x[26] != 3
            or x[27] == obs[27]
            or y[17] != obs[27]
            or not y[18]
            or y[19]
            or INV["blind"].get(x[27]) in (None, "bl_small", "bl_big")
        ):
            return
        if x[12] != obs[12] - 10 or y[12] != obs[12] or _used(x) != used or _used(y) != used:
            return
        if "v_directors_cut" in used and "v_retcon" not in used:
            add("boss_reroll", "v_directors_cut")
        elif "v_retcon" in used and "v_directors_cut" in used and _history(context, 45) == 1:
            add("boss_reroll", "v_retcon")
        return
    if name != "SKIP_BLIND" or obs[26] not in (1, 2):
        return
    shown = group(obs, "blind_tags")[0]
    tag = INV["tag"].get(shown[int(obs[26]) - 1])
    held = _tags(obs, rows)
    # Other held tags can change money/resources/phase on either action.
    if any(t != "tag_double" for t in held) or not x[0] or x[26] != obs[26] + 1 or x[33] != obs[33] + 1:
        return
    if INV["blind"].get(y[17]) != ("bl_small" if obs[26] == 1 else "bl_big") or y[12] != obs[12]:
        return
    if tag == "tag_double" and _tags(x, rows) == held + [tag] and _tags(y, rows) == held and x[12] == obs[12]:
        add("tag_stack", tag)
    elif held and not _tags(x, rows) and _tags(y, rows) == held:
        # Stack consumption plus exact replicated payout, not just skip.
        n = len(held) + 1
        amount = {"tag_skip": 5 * x[33], "tag_handy": obs[44], "tag_garbage": _history(context, 0)}.get(tag)
        gain = None if amount is None else n * amount
        if tag == "tag_economy":
            cash = obs[12]
            for _ in range(n):
                cash += min(40, max(0, cash))
            gain = cash - obs[12]
        if gain is not None and gain > 0 and x[12] - obs[12] == gain:
            add("tag_history_cash", tag)
            add("tag_stack", "tag_double")


def economy_events(obs, x, y, name, other, item, context, add):
    """Emit existing registry roles through the caller's validated Comparison builder."""
    # Lazy import: mechanic_event_evidence calls this inside its validated
    # orientation loop; share its public rows/keys without a circular import.
    from mechanic_event_evidence import _keys, _rows

    if other == "END_SHOP" and obs[3]:
        acquired = _acquire(obs, x, y, name, item, _rows, _keys)
        if acquired is not None:
            offer, count = acquired
            conditions = {
                "eternal": offer[11] == 1 and obs[37] >= 4,
                "perishable": offer[12] == 6 and obs[37] >= 7,
                "rental": offer[13] == 1 and obs[37] >= 8 and offer[9] in (0, 1),
                "negative": offer[4] == 4,
                "edition": offer[4] in (1, 2, 3),
                "full_row": offer[4] == 4 and count == obs[21],
                "interest": (_interest(obs, obs[12]) or 0) > (_interest(obs, x[12]) or 0),
            }
            for effect, ok in conditions.items():
                if ok and item in RULES[effect].items:
                    add(effect, item, modifier=effect)
        rerolled = name == "REROLL" and _reroll(obs, x, y, _rows, _keys)
        jokers = _keys(obs, "jokers")

        def active(key):
            return jokers.count(key) == 1 and not _rows(obs, "jokers")[jokers.index(key), 6]

        if rerolled and active("j_chaos") and obs[39] > 0 and obs[23] == 0 and x[39] == obs[39] - 1:
            add("reroll", "j_chaos")
        if (
            (acquired is not None or rerolled)
            and active("j_credit_card")
            and obs[31] == x[31] == y[31] == -20
            and obs[12] >= 0 > x[12] >= obs[31]
        ):
            add("debt", "j_credit_card")
        _redeem(obs, x, y, name, item, _rows, _keys, add)
    if other == "SELECT_BLIND" and obs[0]:
        _blind(obs, x, y, name, context, _rows, add)
