"""Own voucher curriculum: opportunity cost versus independently sampled terminal outcomes."""

from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from antezero_agent.env import ACTIONS
from capacity_budget import step_public
from label_journal import sha
from nebula_shop_teacher import PLANETS, encode, items
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro

STEM = "voucher_terminal_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
VOUCHERS = [n for n, _, _ in sorted(sim.centers(), key=lambda x: x[1]) if n.startswith("v_")]
BOSS = {"v_directors_cut", "v_retcon"}
FUNDAMENTAL = {
    "v_blank",
    "v_antimatter",
    "v_hieroglyph",
    "v_petroglyph",
    "v_observatory",
    "v_seed_money",
    "v_money_tree",
    "v_telescope",
    "v_reroll_surplus",
    "v_reroll_glut",
    "v_grabber",
    "v_nacho_tong",
    "v_wasteful",
    "v_recyclomancy",
    "v_paint_brush",
    "v_palette",
}


def facts(g):
    o = encode(g)
    f = o["glob_f"]
    # Native factored observation's scalar and redeemed-voucher fields.
    hf = o["tok_f"][o["tok_i"][:, 0] == 10]
    played = np.rint(np.expm1(hf[:, 3])).astype(int)
    favorite = int(np.argmax(played)) if played.sum() else -1
    return dict(
        ante=int(round(float(f[0]) * 8)),
        cash=float(g.dollars),
        hand_size=int(round(float(f[9]) * 10)),
        joker_slots=int(round(float(f[10]) * 5)),
        jokers=int(round(float(f[11]) * 5)),
        consumable_slots=int(round(float(f[12]) * 2)),
        consumables=int(round(float(f[13]) * 2)),
        reroll_cost=round(float(f[14]) * 5, 4),
        free_rerolls=int(round(float(f[15]))),
        interest_cap=round(float(f[16]) * 25, 4),
        interest_rate=round(float(f[36]), 4),
        hands=int(round(float(f[37]) * 4)),
        discards=int(round(float(f[38]) * 3)),
        shop_slots=int(round(float(f[41]) * 2)),
        owned=[v for v, bit in zip(VOUCHERS, f[48:80], strict=True) if bit > 0.5],
        held_planets=[n for n, _ in items(o, 3) if n in PLANETS],
        favorite=next((n for n, i in PLANETS.items() if i == favorite), None),
        hand_levels=np.rint(hf[:, 0] * 10).astype(int).tolist(),
        hand_play_count=played.tolist(),
    )


def visible_arms(g):
    o = encode(g)
    ev = facts(g)
    legal = set(g.legal_codes())
    offers = [
        (i, n, round(cost, 4)) for i, (n, cost) in enumerate(items(o, 5)) if f"redeem {i}" in legal and n not in BOSS
    ]
    extra = []
    if "v_observatory" in ev["owned"]:
        for i, (n, _) in enumerate(items(o, 3)):
            if n in PLANETS:
                for verb, prefix, suffix in (("use", "USE_CONS", " 0"), ("sell_consumable", "SELL_CONS", "")):
                    if f"{verb} {i}{suffix}" in legal:
                        extra.append(f"{prefix}_{i}")
    if not offers and not extra:
        return None
    keys = [f"REDEEM_{i}" for i, _, _ in offers] + extra + ["END_SHOP"]
    keys.extend(f"BUY_{i}" for i, _ in enumerate(items(o, 4)) if f"buy {i}" in legal)
    keys.extend(f"OPEN_{i}" for i, _ in enumerate(items(o, 6)) if f"open {i}" in legal)
    if "reroll" in legal:
        keys.append("REROLL")
    ev["offers"] = offers
    ev["observatory_choices"] = extra
    ev["shop_items"] = items(o, 4)
    # Only the deterministic public redeem consequence is recorded, never a
    # label for it. In particular Blank has no immediate score benefit.
    for i, name, cost in offers:
        h = g.clone()
        h.resample_hidden("VOUCHER_PUBLIC")
        step_public(h, f"redeem {i}")
        post = facts(h)
        if name not in post["owned"] or abs(post["cash"] - (ev["cash"] - cost)) > 1e-4:
            raise RuntimeError(f"voucher public transition mismatch: {name}")
        ev.setdefault("redeemed", {})[name] = post
    return [macro(ACTIONS.index(k), ()) for k in keys], ev


def source_rows():
    prior, seeds = set(), set()
    v4 = json.loads((BASE / "coverage_teacher.json").read_text())["roots"]
    covered = collections.Counter()
    for entry in v4:
        r = entry["root"]
        prior.add(tuple(r["fingerprint"]))
        seeds.add(r["seed"])
        names = {ACTIONS[a[0]] for a in entry["confirmation_actions"]}
        if any(n.startswith("REDEEM_") for n in names):
            covered["confirmed_redeem_roots"] += 1
    for p in BASE.glob("*.plan.json"):
        if p == PLAN:
            continue
        for entry in json.loads(p.read_text()).get("roots", []):
            r = entry.get("root", entry)
            if "fingerprint" in r:
                prior.add(tuple(r["fingerprint"]))
                seeds.add(r["seed"])
    rng = np.random.default_rng(8390)
    rows = []
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        eligible = []
        for r in ep["roots"]:
            if r["family"] != "shop":
                continue
            if "REDEEM" in r["opportunities"]:
                covered["harvest_redeem_roots"] += 1
                covered["harvest_chosen_redeem"] += ACTIONS[r["action"]].startswith("REDEEM_")
            elif "USE_CONS" not in r["opportunities"] and "SELL" not in r["opportunities"]:
                continue
            if r["seed"] not in seeds and tuple(r["fingerprint"]) not in prior:
                eligible.append(r)
        if eligible:
            rows.append(eligible[int(rng.integers(len(eligible)))])
    rng.shuffle(rows)
    return rows, covered


def plan():
    rows, covered = source_rows()
    eligible = []
    kinds = collections.Counter()
    for start in range(0, min(len(rows), 1536), 96):
        batch = rows[start : start + 96]
        native = Native(batch, 32)
        try:
            arms, evidence = {}, {}
            for i0 in range(0, len(batch), native.n):
                inds = list(range(i0, min(i0 + native.n, len(batch))))
                active = native.reset([(i, 0) for i in inds], False)
                on = np.flatnonzero(active)
                for i, valid in zip(inds, native.verify(on, inds), strict=True):
                    if not valid:
                        continue
                    result = visible_arms(mech.visible_game(native, i))
                    if result is None:
                        continue
                    others, ev = result
                    base = macro(batch[i]["action"], batch[i]["picks"])
                    cs = list(dict.fromkeys([base, *others]))
                    if len(cs) > 1:
                        arms[i], evidence[i] = cs, ev
            checked = mech.actor_check(native, arms)
            for i, cs in arms.items():
                ev = evidence[i]
                if any((i, a) not in checked for a in cs):
                    continue
                names = [name for _, name, _ in ev["offers"]]
                focus = "observatory_held" if ev["observatory_choices"] else names[0]
                if ev["observatory_choices"]:
                    names.append("observatory_held")
                kinds.update(names)
                eligible.append((batch[i], cs, ev, focus))
        finally:
            native.close()
        if (
            len(eligible) >= 220
            and len(kinds) >= 27
            and any(r["deck"] == "b_green" and k in {"v_seed_money", "v_money_tree"} for r, _, _, k in eligible)
            and kinds["observatory_held"] >= 3
        ):
            break
    # Spread the fixed budget across actual voucher families and both
    # near-term constrained and relaxed economic conditions.
    picked = []
    per_kind, strata, control = collections.Counter(), collections.Counter(), collections.Counter()

    def control_kind(item):
        r, _, _, k = item
        if k == "observatory_held":
            return "observatory_held"
        if r["deck"] == "b_green" and k in {"v_seed_money", "v_money_tree"}:
            return "green_interest"
        if r["deck"] == "b_black":
            return "black_budget"
        return "other"

    while eligible and len(picked) < 60:

        def priority(item):
            r, cs, e, k = item
            stratum = (
                k,
                r["ante"] <= 3,
                e["cash"] < 20,
                r["deck"] == "b_green",
                ACTIONS[cs[0][0]].startswith("REDEEM_"),
            )
            c = control_kind(item)
            if c != "other" and control[c] < 2:
                return (-1, control[c], strata[stratum])
            return (per_kind[k], 0 if k in FUNDAMENTAL or k == "observatory_held" else 1, strata[stratum])

        idx = min(range(len(eligible)), key=lambda j: priority(eligible[j]))
        r, cs, e, k = eligible.pop(idx)
        if any(x["root"]["seed"] == r["seed"] for x in picked):
            continue
        per_kind[k] += 1
        control[control_kind((r, cs, e, k))] += 1
        strata[
            (k, r["ante"] <= 3, e["cash"] < 20, r["deck"] == "b_green", ACTIONS[cs[0][0]].startswith("REDEEM_"))
        ] += 1
        picked.append(dict(root=dict(r, focus=k), actions=cs, evidence=e))
    report = dict(
        source_sha=sha(SOURCE),
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        roots=picked,
        coverage=covered,
        verified_kinds=kinds,
        selected_kinds=per_kind,
        selected_controls=control,
        source_candidates=len(rows),
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "roots"}
            | {"roots": len(picked), "arms": sum(len(r["actions"]) for r in picked)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        saved = json.loads(PLAN.read_text())
        if saved["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable voucher plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 120, n)
        mech.main()
