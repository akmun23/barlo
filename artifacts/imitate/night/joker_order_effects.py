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


def table(lab, obs, action, worlds, *, allow_approximate=True, include_state=True, selected_orders=None):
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
    if selected_orders is not None:
        orders = tuple(dict.fromkeys((identity, *(tuple(x) for x in selected_orders))))
        if any(tuple(sorted(o)) != identity for o in orders):
            raise ValueError("invalid physical order proposal")
        exhaustive = len(orders) == len(orders_for(obs)[0]) and exhaustive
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
            **({"after": snapshot(after)} if include_state else {}),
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
        "before": snapshot(obs) if include_state else None,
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


def next_hand_table(lab, obs, actions, worlds):
    """Public outcome features for play-as-discard, normal discard and play.

    After the proposed action, evaluate the new visible hand in each sampled
    public world. A clear/terminal action has no imaginary next hand; an
    unsupported successor remains unknown. Remaining hands and resources
    stay separate from the next draw's estimated best score/chance.
    """
    plans = [(m,) for m in dict.fromkeys(actions)]
    data = {}

    def after_batch(jobs, info, completed):
        active = np.zeros(lab.n, np.uint8)
        for k in completed:
            key = jobs[k]
            if info["blinds"][k] or info["terminated"][k]:
                data[key] = {
                    "cleared": bool(info["blinds"][k]),
                    "terminal": bool(info["terminated"][k]),
                    "next_hand": None,
                }
            elif lab.buf[0][k, 1]:
                active[k] = 1
            else:
                data[key] = None
        while active.any():
            try:
                on, _, packet = lab.input_rows(active, snapshot=False)
            except (Q.exact.UnsupportedPublicEvidence, Q.exact.CapacityOverflow) as e:
                for k in {int(x[0]) for x in e.details}:
                    data[jobs[k]] = None
                    active[k] = 0
                continue
            for k, masks, values in zip(on, packet.plays, packet.values, strict=True):
                valid = masks > 0
                v = values[valid]
                # Score share and clear chance may be different feasible
                # actions; retain the best pair separately to avoid confusion.
                best = v[np.lexsort((-v[:, 0], -v[:, 1]))[0]] if len(v) else (0.0, 0.0)
                data[jobs[k]] = {
                    "cleared": False,
                    "terminal": False,
                    "next_hand": [float(best[0]), float(best[1])],
                    "options": int(valid.sum()),
                }
            break

    got = immediate(lab, plans, worlds, allow_approximate=True, after_batch=after_batch)
    rows = []
    for plan in plans:
        effects = [got[0, plan, w] for w in worlds]
        nexts = [data.get((0, plan, w)) for w in worlds]
        known = all(x is not None for x in effects + nexts)
        rows.append(
            {
                "macro": plan[0],
                "known": known,
                "effects": effects if known else None,
                "next": nexts if known else None,
            }
        )
    return {
        "schema": "public-next-hand-effects-v1",
        "scope": "public_sampled_world_next_draw_not_terminal",
        "metrics": METRICS,
        "worlds": list(worlds),
        "root_hands": float(obs[13]),
        "root_discards": float(obs[14]),
        "actions": rows,
    }


def next_hand_features(row):
    """Model-ready continuation facts including the cost of a used hand."""
    if not row["known"]:
        return None
    effects = np.asarray(row["effects"], np.float64)
    nexts = row["next"]
    # Cleared states do not require a draw; terminal failures have zero
    # continuation clear chance. These indicators remain separate.
    chance = np.asarray(
        [1.0 if r["cleared"] else r["next_hand"][1] if r["next_hand"] is not None else 0.0 for r in nexts]
    )
    share = np.asarray(
        [1.0 if r["cleared"] else r["next_hand"][0] if r["next_hand"] is not None else 0.0 for r in nexts]
    )
    return np.r_[effects.mean(0), chance.mean(), chance.min(), share.mean(), share.min()].astype(np.float32)
