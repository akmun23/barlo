"""Public native Joker-order outcome features for a candidate next action.

No policy agreement target and no forced highest-score rule. Full permutations
through six visible Jokers; explicitly bounded single moves and copy placements
above that. The table retains raw and capped score, survival, resource changes,
and the public persistent Joker rows rather than conflating them.
"""

import itertools

import numpy as np
import review_plans as Q
from copy_order_review import METRICS, immediate
from successor_mechanic_candidates import _key, copy_orders, copy_targets, group

ORDER = Q.exact.JOKER_ACTION
EFFECT_SCHEMA = "public-joker-order-effect-v1"


def orders_for(obs):
    js = group(obs, "jokers")
    js = js[js[:, 0] > 0]
    keys = tuple(_key(row) for row in js)
    if any(key is None for key in keys):
        return (), False
    identity = tuple(range(len(js)))
    if len(js) <= 6:
        return tuple(itertools.permutations(identity)), True
    proposals = {identity: None}
    for i, j in itertools.permutations(identity, 2):
        order = list(identity)
        order.insert(j, order.pop(i))
        proposals[tuple(order)] = None
    proposals.update(dict.fromkeys(copy_orders(keys, tuple(bool(row[6]) for row in js))))
    return tuple(proposals), False


def snapshot(obs):
    """Public rows only. Slot-specific values, not inferred hidden identity."""
    js = group(obs, "jokers")
    cs = group(obs, "consumables")
    return {
        "jokers": js[js[:, 0] > 0].tolist(),
        "consumables": cs[cs[:, 0] > 0].tolist(),
        "hand_levels": group(obs, "hand_levels").tolist(),
        "deck_size": float(obs[29]),
    }


def table(lab, obs, action, worlds, *, allow_approximate=True):
    """Given one legal macro, evaluate each reachable order in shared worlds.

    Targeting a Joker slot after a reorder would require remapping that slot;
    such actions are deliberately outside this API. Each unsupported arm
    remains unknown even if another world succeeded.
    """
    verb = Q.N[action[0]]
    if not (verb.startswith(("PLAY", "OPEN_")) or verb in ("DISCARD", "SELECT_BLIND", "END_SHOP", "CASH_OUT")):
        raise ValueError("unsupported fixed next-action selector")
    orders, exhaustive = orders_for(obs)
    if not orders:
        return {"schema": EFFECT_SCHEMA, "status": "concealed_jokers", "orders": []}
    js = group(obs, "jokers")
    js = js[js[:, 0] > 0]
    identity = tuple(range(len(js)))
    keys = tuple(_key(row) for row in js)
    debuffed = tuple(bool(row[6]) for row in js)
    plans = [(action,) if order == identity else ((ORDER, order), action) for order in orders]
    detail = {}

    def capture(job, info, lane, after):
        detail[job] = {
            "raw_score": float(info["hand_score"][lane]),
            "money_earned": float(info["earned"][lane]),
            "dollars_after": int(info["dollars"][lane]),
            "blind_clear_exact": bool(info["blind_clear_prefix_exact"][lane]),
            "after": snapshot(after),
        }

    got = immediate(lab, plans, worlds, allow_approximate=allow_approximate, capture=capture)
    rows = []
    for order, plan in zip(orders, plans, strict=True):
        outcomes = [got[0, plan, w] for w in worlds]
        known = all(v is not None for v in outcomes)
        rows.append(
            {
                "order": order,
                "copy_targets": copy_targets(keys, debuffed, order),
                "known": known,
                "outcomes": outcomes if known else None,
                "details": [detail[0, plan, w] for w in worlds] if known else None,
            }
        )
    return {
        "schema": EFFECT_SCHEMA,
        "status": "complete" if rows[0]["known"] else "withheld_current",
        "exhaustive": exhaustive,
        "metrics": METRICS,
        "action": action,
        "worlds": list(worlds),
        "before": snapshot(obs),
        "orders": rows,
        "scope": "public_world_next_action_estimate_not_terminal",
    }


def features(row, baseline):
    """Separate fate, score and resources; model can learn their trade-off.

    No fabricated retrigger counter; actual retriggers already enter raw score
    and resource outcomes. Exact/approximate world status remains an input.
    """
    if not row["known"] or not baseline["known"]:
        return None
    values = np.asarray(row["outcomes"], dtype=np.float64)
    old = np.asarray(baseline["outcomes"], dtype=np.float64)
    raw = np.log1p([r["raw_score"] for r in row["details"]])
    oldraw = np.log1p([r["raw_score"] for r in baseline["details"]])
    earned = np.asarray([r["money_earned"] for r in row["details"]])
    oldearned = np.asarray([r["money_earned"] for r in baseline["details"]])
    d = values[:, :-1] - old[:, :-1]
    return np.r_[
        values.mean(0),
        d.mean(0),
        d.min(0),
        d.max(0),
        raw.mean(),
        (raw - oldraw).mean(),
        (raw - oldraw).min(),
        earned.mean(),
        (earned - oldearned).mean(),
    ].astype(np.float32)


def candidate_packet(result, index):
    """Fixed-size candidate tensors, with explicit visible input and outcome.

    Raw after rows cannot be matched to pre-action physical IDs when a Joker
    was created, destroyed or shuffled. Preserve their order separately.
    """
    row, base = result["orders"][index], result["orders"][0]
    numeric = features(row, base)
    if numeric is None:
        return None

    def padded(rows, n, width):
        out = np.zeros((n, width), np.float32)
        if len(rows) > n:
            raise ValueError("unrepresentable public outcome")
        if rows:
            out[: len(rows)] = np.asarray(rows, np.float32)
        return out

    before = result["before"]["jokers"]
    return {
        "numeric": numeric,
        "joker_order": padded([before[i] for i in row["order"]], 20, 39),
        "after_jokers": np.stack([padded(v["after"]["jokers"], 20, 39) for v in row["details"]]),
        "after_consumables": np.stack([padded(v["after"]["consumables"], 10, 39) for v in row["details"]]),
        "after_hand_levels": np.stack([np.asarray(v["after"]["hand_levels"], np.float32) for v in row["details"]]),
    }
