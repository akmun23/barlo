"""Research-only public next-action review for structurally inactive copy Jokers.

Only actual native effects of the same selected action are compared. A
compatible partner by itself is not a reason to reorder. Scoring, resources
and lifecycle effects are measured in matched public hypothetical worlds.
"""

import collections
import hashlib
import json
import time

import numpy as np
import review_plans as Q
import seed_ledger
from judge import copy_repairs
from successor_mechanic_candidates import _key, copy_orders, group

EXACT = Q.exact
ORDER = EXACT.JOKER_ACTION

METRICS = (
    "blind_clear",
    "capped_hand_score",
    "not_terminal_loss",
    "dollars",
    "hands",
    "discards",
    "hand_levels",
    "consumables",
    "deck_cards",
    "approximate_rng_order",
)


def immediate(lab, plans, worlds, *, allow_approximate=False, capture=None, after_batch=None):
    """The same actual next action, optionally preceded by reorder, in public paired worlds."""
    tasks = [(0, p, w) for p in plans for w in worlds]
    expected = lab.prefixes(tasks)
    res = {}
    for start in range(0, len(tasks), lab.n):
        jobs = tasks[start : start + lab.n]
        lanes = list(range(len(jobs)))
        bad = lab.redraw([(i, Q.L.world(lab.rows[i], w)) for i, _, w in jobs], lanes)
        live = np.zeros(lab.n, np.uint8)
        live[: len(jobs)] = 1
        live[bad] = 0
        for k in bad:
            res[jobs[k]] = None
        on = np.flatnonzero(live)
        if len(on) and not all(lab.verify(on, [jobs[k][0] for k in on])):
            raise ValueError("copy root differs")
        need = np.maximum(lab.buf[0][:, 16] - lab.buf[0][:, 15], 1)
        steps = np.zeros(lab.n, int)
        for _ in range(2):
            acts = np.full(lab.n, -1, np.int32)
            picks = np.full((lab.n, EXACT.WIDTH), -1, np.int32)
            lab.planned_moves(jobs, steps, live, expected, res, acts, picks)
            if not live.any():
                break
            info = lab.core.step_active(acts, picks, live, *lab.buf)
            completed = []
            for k in np.flatnonzero(live):
                steps[k] += 1
                if (
                    info["illegal"][k]
                    or any(info[b][k] for b in Q.L.BAD)
                    or (info["approximate_rng_order"][k] and not allow_approximate)
                ):
                    res[jobs[k]] = None
                    live[k] = 0
                    continue
                if steps[k] != len(jobs[k][1]):
                    continue
                o = lab.buf[0][k]
                clear = int(info["blinds"][k] > 0)
                score = min(1.0, float(info["hand_score"][k]) / float(need[k]))
                loss = int(info["terminated"][k] and not info["won"][k])
                res[jobs[k]] = [
                    clear,
                    score,
                    1 - loss,
                    float(o[12]),
                    float(o[13]),
                    float(o[14]),
                    float(group(o, "hand_levels")[:, 0].sum()),
                    int((group(o, "consumables")[:, 0] > 0).sum()),
                    float(o[29]),
                    int(info["approximate_rng_order"][k]),
                ]
                if capture is not None:
                    capture(jobs[k], info, k, o)
                if after_batch is not None:
                    completed.append(int(k))
                live[k] = 0
            if completed:
                after_batch(jobs, info, completed)
    return lab.complete_plans(res)


def best_immediate(plans, values):
    """Find a Pareto improvement, not a universal target or forced scoring rule."""
    if any(v is None for v in values[0]):
        return None
    old = np.asarray(values[0])[:, :-1]
    options = []
    for plan, v in zip(plans[1:], values[1:], strict=True):
        if any(x is None for x in v):
            continue
        diff = np.asarray(v)[:, :-1] - old
        if (diff >= -1e-6).all() and (diff > 1e-6).any():
            options.append((plan, diff))
    if not options:
        return None
    return max(options, key=lambda x: (x[1][:, 0].sum(), (x[1] > 1e-6).sum(), x[1][:, 1].sum()))


class CopyEffectReview:
    """Optional copy-target correction, qualified only by actual game evaluation."""

    def __init__(self, receipt, lo, hi, *, wide=False, trace=None, ranker=None):
        saved = seed_ledger.load()["runs"].get(str(lo))
        if (
            hi - lo < 10
            or saved is None
            or saved["seed_range"] != [lo, hi]
            or not saved["owner"].startswith("copy-effect-preview")
        ):
            raise ValueError("a dedicated copy-effect preview bank is required")
        self.lo, self.hi = lo, hi
        self.wide = wide
        self.trace = trace
        self.ranker = ranker
        if ranker is not None and trace is not None:
            raise ValueError("learned order evaluation cannot create factual training traces")
        self.native = receipt["native"]
        self.lab = Q.Plans(96, receipt, 2)
        self.counts = collections.Counter()
        self.preview_seconds = 0.0
        self.provenance = {
            "rule": "copy-compatibility+public-next-action-dominance-v1",
            "all_partner_orders": wide,
            "preview_bank": [lo, hi],
            "scope": "public-world estimate, not terminal proof",
        }
        if ranker is not None:
            self.provenance.update(
                rule="public-order-fact-ranker-screened-v2", ranker_sha=ranker.sha, exhaustive_through=6
            )

    def apply(self, b, packet, a, p, on, core, buf, decks, *, source_steps=None, source_seeds=None, source_actor=None):
        swaps = 0
        for j in range(len(a)):
            name = EXACT.CANONICAL_ACTIONS[int(a[j])]
            if (
                not (name.startswith(("PLAY", "OPEN_")) or name in ("DISCARD", "SELECT_BLIND", "END_SHOP"))
                or not b[2][j, ORDER]
            ):
                continue
            hand = group(b[0][j], "hand")
            if (hand[:, 0].astype(bool) & hand[:, 7].astype(bool)).any():
                continue
            if self.ranker is not None:
                from joker_order_effects import orders_for

                js = group(b[0][j], "jokers")
                js = js[js[:, 0] > 0]
                identity = tuple(range(len(js)))
                keys = tuple(_key(x) for x in js)
                if any(k is None for k in keys):
                    continue
                copies = copy_orders(keys, tuple(bool(x[6]) for x in js))
                native = (
                    [
                        tuple(int(x) for x in q if x >= 0)
                        for q, f, ok, selector in zip(
                            packet.order_picks[j],
                            packet.order_features[j],
                            packet.order_valid[j],
                            packet.order_selector[j],
                            strict=True,
                        )
                        if ok and selector == EXACT.JOKER_SELECTOR and np.abs(f).max() > 1e-6
                    ]
                    if name.startswith("PLAY")
                    else []
                )
                # Native public proposal is cheaply computed already. Re-evaluate
                # only material contexts; exhaustive catalogs remain available
                # offline and for small rows/critical last-hand positions.
                if copies or native:
                    full = len(js) <= 4 or (name.startswith("PLAY") and b[0][j, 13] <= 1)
                    orders = orders_for(b[0][j])[0][1:] if full else tuple(dict.fromkeys((*copies, *native)))
                    orders = tuple(o for o in orders if o != identity)
                else:
                    orders = ()
            elif self.wide:
                jokers = group(b[0][j], "jokers")
                jokers = jokers[jokers[:, 0] > 0]
                orders = copy_orders(tuple(_key(x) for x in jokers), tuple(bool(x[6]) for x in jokers))
            else:
                orders = copy_repairs(b[0][j])
            if not orders:
                continue
            self.counts["checked"] += 1
            t = time.monotonic()
            lane = int(on[j])
            script = core.recorded_scripts([lane])[0]
            fp = core.policy_fingerprints(np.asarray([lane], np.int64), *buf)[0]
            h = hashlib.sha256()
            for x in (*b, *packet.arrays()):
                h.update(np.ascontiguousarray(x[j]).tobytes())
            first = self.lo + int.from_bytes(h.digest()[:8], "little") % (self.hi - self.lo - 5)
            root = {
                "script": script,
                "at": Q.L._count(script),
                "fingerprint": [int(x) for x in fp],
                "deck": decks[j],
                "ante": int(b[0][j, 10]),
            }
            current = ((int(a[j]), tuple(int(x) for x in p[j] if x >= 0)),)
            plans = [current, *[((ORDER, o), *current) for o in orders]]
            old_world = Q.L.world
            try:
                self.lab.take([root])
                _, rb, rp = self.lab.input_rows(self.lab.reset([(0, 0)], False))
                if not all(
                    np.array_equal(x[j : j + 1], y)
                    for x, y in zip((*b, *packet.arrays()), (*rb, *rp.arrays()), strict=True)
                ):
                    raise ValueError("copy source public packet differs")
                Q.L.world = lambda _root, w: first + w
                worlds = list(range(1, 5))
                if self.ranker is not None:
                    from joker_order_effects import features, table

                    effects = table(self.lab, b[0][j], current[0], worlds, include_state=False, selected_orders=orders)
                    rows = effects["orders"]
                    choice = self.ranker.choose([features(row, rows[0]) for row in rows]) if rows else 0
                    best = (plans[choice], None) if choice else None
                else:
                    got = immediate(self.lab, plans, worlds, allow_approximate=True)
                    values = [[got[0, m, w] for w in worlds] for m in plans]
                    best = best_immediate(plans, values)
                if self.trace is not None:
                    adverse = []
                    if all(v is not None for v in values[0]):
                        old = np.asarray(values[0])[:, :-1]
                        for plan, v in zip(plans[1:], values[1:], strict=True):
                            if any(x is None for x in v):
                                continue
                            diff = np.asarray(v)[:, :-1] - old
                            if (diff <= 1e-6).all() and (diff < -1e-6).any():
                                adverse.append((plan, diff))
                    if best is not None or adverse:
                        if source_steps is None or source_seeds is None or not source_actor:
                            raise ValueError("a training trace requires exact source identity")
                        row = {
                            "root": root,
                            "seed": int(source_seeds[j]),
                            "source_step": int(source_steps[j]),
                            "source_actor": source_actor,
                            "source_native": self.native,
                            "scope": "public_next_action_factual_effect_estimate_not_terminal",
                            "current": current,
                            "worlds": [first + w for w in worlds],
                            "metrics": METRICS,
                            "effects": [{"plan": m, "outcomes": v} for m, v in zip(plans, values, strict=True)],
                            "executed": current[0] if best is None else best[0][0],
                            "status": "unqualified_pending_source_replay",
                        }
                        if best is not None:
                            row["better"] = {"plan": best[0], "delta": best[1].tolist()}
                        if adverse:
                            bad, diff = min(
                                adverse, key=lambda x: (x[1][:, 0].sum(), x[1][:, 1].sum(), -(x[1] < -1e-6).sum())
                            )
                            row["worse"] = {"plan": bad, "delta": diff.tolist()}
                        with self.trace.open("a") as f:
                            f.write(json.dumps(row, allow_nan=False) + "\n")
                if best is not None:
                    order = best[0][0]
                    a[j] = order[0]
                    p[j] = EXACT.pad_macro(*order)
                    swaps += 1
                    self.counts["applied"] += 1
                else:
                    self.counts["no_effect_gain"] += 1
            except (ValueError, RuntimeError, EXACT.UnsupportedPublicEvidence, EXACT.CapacityOverflow):
                self.counts["withheld"] += 1
            finally:
                Q.L.world = old_world
                self.preview_seconds += time.monotonic() - t
        return swaps
