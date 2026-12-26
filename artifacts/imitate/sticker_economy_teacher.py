"""Public Gold Stake carry costs and paired natural shop terminal curriculum.

Forecasts are conditional on retained Jokers, played vs skipped rounds and
supplied income. No future hidden identities, chance outcomes or fixed buy
rules. The real terminal teacher grades every legal nominated arm.
"""

from __future__ import annotations

import collections
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from antezero_agent.env import ACTIONS, DECKS, IDS
from label_journal import sha
from mechanic_coverage_audit import group, touched_item
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro

STEM = "sticker_economy_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
MOON = IDS["center"]["j_to_the_moon"] + 1
# Native flat back IDs alphabetize ALL_BACKS, including Challenge.
GREEN = sorted([*DECKS, "b_challenge"]).index("b_green") + 1
END = ACTIONS.index("END_SHOP")
JOKERS = {v + 1 for k, v in IDS["center"].items() if k.startswith("j_")}


def sticker_horizon(rows, played_before, rental_rate=3.0):
    """Eight public columns per flat Joker row; hidden identity is unknown.

    Known, perishable, remaining lifetime, expired before target round,
    rental, rent through target round, Eternal, locked Eternal rent.
    Skipped rounds do not count towards played_before.
    """
    r = np.asarray(rows)
    n = np.asarray(played_before)[..., None]
    if np.any(n < 0) or np.any(n != np.floor(n)):
        raise ValueError("played_before must be a nonnegative round count")
    known = (r[..., 0] == 1) & (r[..., 7] == 0)
    eternal, perish, rent = r[..., 11] == 1, r[..., 12] > 0, r[..., 13] == 1
    remaining = np.maximum(0, np.rint(r[..., 12]).astype(int) - 1 - n)
    owed = rent * rental_rate * (n + 1)
    return np.where(
        known[..., None],
        np.stack((known, perish, remaining, perish & (remaining == 0), rent, owed, eternal, owed * eternal), axis=-1),
        0,
    ).astype(np.float32)


@dataclass(frozen=True)
class Economy:
    cash: float
    cap: float
    rate: float
    rentals: int
    moon_expiry: tuple[int, ...]
    green: bool

    @classmethod
    def from_flat(cls, scalars, rows, cash_delta=0.0, moon_delta=0):
        """Actual legacy actor scalars and owned Joker rows, plus known action deltas."""
        owned = rows[:, 0] == 1
        if np.any(owned & (rows[:, 7] > 0)):
            return None
        moons = owned & (rows[:, 1] == MOON) & (rows[:, 6] == 0) & (rows[:, 12] > 1)
        green = scalars[38] == GREEN
        return cls(
            float(scalars[12]) + cash_delta,
            0.0 if green else float(scalars[24]),
            0.0 if green else float(scalars[41]) + moon_delta,
            int(np.count_nonzero(owned & (rows[:, 13] > 0))),
            tuple(sorted(int(x) - 1 for x in rows[moons, 12])),
            bool(green),
        )

    def project(self, rounds):
        """(played, other_cash_at_eval, unused_hands, unused_discards).

        Other cash is conditional, excluding rent, interest and unused-resource
        rewards. Cash earned during scoring before evaluation is not inferred.
        Rent is charged BEFORE interest; To the Moon expires BEFORE interest.
        """
        money, rate, played, out = self.cash, self.rate, 0, []
        for play, other, hands, discards in rounds:
            if not play:
                money += other
                out.append(dict(cash=money, interest=0.0, rent=0.0, unused=0.0))
                continue
            played += 1
            rent = 3 * self.rentals
            money -= rent
            rate = max(0.0, rate - self.moon_expiry.count(played))
            interest = 0.0 if self.green else rate * min(max(0, money // 5), self.cap / 5)
            unused = hands * (2 if self.green else 1) + discards * int(self.green)
            money += other + interest + unused
            out.append(dict(cash=money, interest=interest, rent=rent, unused=unused))
        return out


def source():
    covered = set()
    for path in BASE.glob("*.plan.json"):
        if path != PLAN:
            for e in json.loads(path.read_text()).get("roots", []):
                r = e.get("root", e)
                if "fingerprint" in r:
                    covered.add(tuple(r["fingerprint"]))
    # Bounded reservoir, balanced over deck/ante and incumbent family, rather
    # than retaining thousands of repeated decisions or full trajectories.
    rng = np.random.default_rng(8340)
    buckets = collections.defaultdict(list)
    counts = collections.Counter()
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        for r in ep["roots"]:
            act = ACTIONS[r["action"]]
            if r["family"] != "shop" or r["picks"] or tuple(r["fingerprint"]) in covered:
                continue
            kind = (
                "buy"
                if act.startswith("BUY_") and not act.startswith("BUY_USE_")
                else ("sell" if act.startswith("SELL_JOKER_") else ("leave" if act == "END_SHOP" else ""))
            )
            if not kind:
                continue
            key = (r["deck"], min(3, (r["ante"] - 1) // 2), kind)
            counts[key] += 1
            b = buckets[key]
            if len(b) < 4:
                b.append(r)
            else:
                i = int(rng.integers(counts[key]))
                if i < 4:
                    b[i] = r
    return [r for b in buckets.values() for r in b]


def arm_evidence(obs, mask):
    owned, shop = group(obs, "jokers"), group(obs, "shop")
    base = Economy.from_flat(obs, owned)
    if base is None or not mask[END]:
        return None
    evidence, focus = {}, set()
    for act in np.flatnonzero(mask):
        name = ACTIONS[act]
        row, buy, sell = None, False, False
        if name.startswith("BUY_") and not name.startswith("BUY_USE_"):
            row, buy = shop[int(name.split("_")[-1])], True
        elif name.startswith("SELL_JOKER_"):
            row, sell = owned[int(name.split("_")[-1])], True
        elif act != END:
            continue
        if row is not None and (not row[0] or row[7] or row[1] not in JOKERS):
            continue
        rows, delta, moon = owned.copy(), 0.0, 0
        if buy:
            delta = -float(row[9])
            rows = np.concatenate((rows, row[None, :]), axis=0)
        elif sell:
            delta = float(row[10])
            rows[int(name.split("_")[-1])] = 0
        if row is not None:
            moon = int(row[1] == MOON and row[6] == 0) * (1 if buy else -1)
            if row[13]:
                focus.add("rental_buy" if buy else "rental_sell")
            if row[12] > 0:
                focus.add("perishable_buy" if buy else "perishable_sell")
                if sell and row[12] <= 2:
                    focus.add("expiry_sell")
            if buy and row[11]:
                focus.add("eternal_rental_buy" if row[13] else "eternal_buy")
        forecast = Economy.from_flat(obs, rows, delta, moon)
        # No income assumed, not a forced spending rule. Known actual terminal
        # grading handles effects from Joker buys/sales, including stochastic
        # Invisible/Diet Cola, future purchases, actual hand income and interest.
        arm = macro(act, ())
        next3 = [(True, 0, 0, 0)] * 3
        evidence[arm] = dict(
            action=arm,
            item=touched_item(obs, act),
            sticker=sticker_horizon(row[None, :], 0)[0].tolist() if row is not None else None,
            cash_delta=delta,
            retained_rental_count=forecast.rentals,
            carry=forecast.project(next3),
            skip_wait=forecast.project([(False, 0, 0, 0), *next3[:2]]),
        )
    locked = int((sticker_horizon(owned, 0)[:, -1] > 0).sum())
    if locked:
        focus.add("eternal_rental_carry")
    if len(evidence) < 2 or not focus:
        return None
    return evidence, focus, base.cash


def check_forecasts(native, tasks):
    """Fail closed if a nominal public cash/sticker transition is not exact.

    Replaying the original state here is a mechanical check only; post-action
    hidden outcomes are never stored as actor features or terminal labels.
    """
    for at in range(0, len(tasks), native.n):
        batch = tasks[at : at + native.n]
        active = native.reset([(i, 0) for i, _, _ in batch], False)
        on = np.flatnonzero(active)
        if not all(native.verify(on, [i for i, _, _ in batch])):
            raise RuntimeError("sticker curriculum fingerprint mismatch")
        actions = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        for k, (_, _, e) in enumerate(batch):
            actions[k] = e["action"][0]
        info = native.core.step_active(actions, picks, active, *native.buf)
        for k, (i, cash, e) in enumerate(batch):
            o = native.buf[0][k]
            post = Economy.from_flat(o, group(o, "jokers"))
            if (
                info["illegal"][k]
                or post is None
                or post.cash != cash + e["cash_delta"]
                or post.rentals != e["retained_rental_count"]
                or post.project([(True, 0, 0, 0)] * 3) != e["carry"]
            ):
                raise RuntimeError(f"unsupported sticker cash transition at root {i}, action {e['action']}")
    return len(tasks)


def plan():
    rows = source()
    native = Native(rows, 32)
    eligible = []
    try:
        for i in range(0, len(rows), native.n):
            inds = list(range(i, min(i + native.n, len(rows))))
            on = np.flatnonzero(native.reset([(j, 0) for j in inds], False))
            for k, j in enumerate(inds):
                if not native.verify(on[k : k + 1], [j])[0]:
                    continue
                obs, mask = native.buf[0][on[k]], native.buf[2][on[k]]
                found = arm_evidence(obs, mask)
                if not found:
                    continue
                ev, focus, cash = found
                incumbent = macro(rows[j]["action"], ())
                if incumbent not in ev:
                    continue
                eligible.append((j, list(dict.fromkeys([incumbent, *ev])), focus, cash, ev))
        # Prefer underrepresented mechanics, both outcomes, early and late,
        # and varied decks. One natural source seed per selected root.
        picked, seen = [], set()
        c, strata, deck = collections.Counter(), collections.Counter(), collections.Counter()
        rng = np.random.default_rng(8341)
        remain = [eligible[k] for k in rng.permutation(len(eligible))]
        while remain and len(picked) < 60:
            item = min(
                remain,
                key=lambda x: (
                    min(c[f] for f in x[2]),
                    strata[rows[x[0]]["ante"] <= 4, rows[x[0]]["outcome"]["won"], x[3] < 15],
                    deck[rows[x[0]]["deck"]],
                ),
            )
            j, _, f, cash, _ = item
            picked.append(item)
            seen.add(rows[j]["seed"])
            c.update(f)
            strata[rows[j]["ante"] <= 4, rows[j]["outcome"]["won"], cash < 15] += 1
            deck[rows[j]["deck"]] += 1
            remain = [x for x in remain if rows[x[0]]["seed"] not in seen]
        checked = check_forecasts(native, [(j, cash, ev[a]) for j, cs, _, cash, ev in picked for a in cs])
        out = []
        for j, cs, f, cash, ev in picked:
            out.append(
                dict(
                    root=dict(rows[j], focus="+".join(sorted(f))),
                    actions=cs,
                    evidence=dict(cash=cash, focus=sorted(f), arms=[ev[a] for a in cs]),
                )
            )
    finally:
        native.close()
    report = dict(
        source_sha=sha(SOURCE),
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        roots=out,
        source_candidates=len(rows),
        eligible=len(eligible),
        checked_native_arms=checked,
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "roots"}
            | {"roots": len(out), "arms": sum(len(r["actions"]) for r in out)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        saved = json.loads(PLAN.read_text())
        if saved["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable sticker plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 81, n)
        mech.main()
