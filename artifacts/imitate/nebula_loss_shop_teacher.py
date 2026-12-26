"""Own early Nebula loss roots: independent terminal grading of economic alternatives."""

from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from antezero_agent.env import ACTIONS
from capacity_budget import round_rollout, step_public
from label_journal import sha
from nebula_shop_teacher import PLANETS, SOURCE, encode, items
from own_terminal_teacher import BASE, MODEL, Native, worlds
from own_unified_preferences import STEMS, seed_group
from train_blind_preferences import macro

STEM = "nebula_loss_shop_teacher"
PLAN = BASE / f"{STEM}.plan.json"


def old_groups():
    groups = set()
    for path in [*BASE.glob("*.plan.json"), *(BASE / f"{stem}.json" for stem in STEMS)]:
        if path == PLAN or not path.is_file():
            continue
        report = json.loads(path.read_text())
        for entry in report.get("roots", []) if isinstance(report, dict) else report:
            r = entry.get("root", entry)
            if "script" in r and "seed" in r:
                groups.update((seed_group(r), str(r["seed"])))
    return groups


def roots():
    used = old_groups()
    with gzip.open(SOURCE, "rt") as f:
        for line in f:
            ep = json.loads(line)
            end = ep["outcome"]
            if ep["deck"] != "b_nebula" or not end["terminated"] or end["truncated"] or end["won"]:
                continue
            for r in ep["roots"]:
                if (
                    r["family"] in ("shop", "planet_pack")
                    and 1 <= r["ante"] <= 4
                    and not {seed_group(r), str(r["seed"])} & used
                ):
                    yield dict(r, focus="nebula_loss_shop")


def visible(g, *, material=False):
    o = encode(g, True)
    hf = o["tok_f"][o["tok_i"][:, 0] == 10]
    played = np.rint(np.expm1(hf[:, 3])).astype(int)
    levels = np.rint(hf[:, 0] * 10).astype(int)
    goal = int(np.argmax(played)) if played.sum() else -1
    legal = set(g.legal_codes())
    held, shop, packs, offered = [items(o, z) for z in (3, 4, 6, 7)]
    candidates = {}
    if g.phase == "shop":
        if "end_shop" in legal:
            candidates["END_SHOP"] = ("hold", None)
        for i, (n, cost) in enumerate(held):
            if n in PLANETS:
                if f"use {i} 0" in legal:
                    candidates[f"USE_CONS_{i}"] = ("use", n)
                if f"sell_consumable {i}" in legal:
                    candidates[f"SELL_CONS_{i}"] = ("sell", n)
        for i, (n, cost) in enumerate(shop):
            if n in PLANETS or n.startswith("j_"):
                if f"buy {i}" in legal:
                    candidates[f"BUY_{i}"] = ("buy_planet" if n in PLANETS else "buy_joker", n)
                if n in PLANETS and f"buy_use {i} 0" in legal:
                    candidates[f"BUY_USE_{i}"] = ("buy_use", n)
        for i, (n, cost) in enumerate(packs):
            if n.startswith("p_celestial") and f"open {i}" in legal:
                candidates[f"OPEN_{i}"] = ("open", n)
        if material:
            for i, (n, _) in enumerate(items(o, 2)):
                if f"sell_joker {i}" in legal:
                    candidates[f"SELL_JOKER_{i}"] = ("sell_joker", n)
            for i, (n, _) in enumerate(items(o, 5)):
                if f"redeem {i}" in legal:
                    candidates[f"REDEEM_{i}"] = ("voucher", n)
            if "reroll" in legal:
                candidates["REROLL"] = ("reroll", None)
    elif g.phase == "pack" and any(n in PLANETS for n, _ in offered):
        if "skip_pack" in legal:
            candidates["SKIP_PACK"] = ("skip", None)
        for i, (n, cost) in enumerate(offered):
            if n in PLANETS and f"pick {i} 0" in legal:
                candidates[f"PICK_{i}"] = ("pick", n)
    meaningful = {"use", "sell", "buy_planet", "buy_use", "open", "pick"}
    if material:
        meaningful.update(("buy_joker", "sell_joker", "voucher", "reroll"))
    if not any(k in meaningful for k, _ in candidates.values()):
        return None
    return dict(
        candidates=candidates,
        played=played.tolist(),
        levels=levels.tolist(),
        goal=goal,
        cash=float(g.dollars),
        capacity=o["glob_f"][155:161].tolist(),
        held=held,
        shop=shop,
        packs=packs,
        offered=offered,
    )


def probe(g, arm, ev, world):
    h = g.clone()
    h.resample_hidden(world)
    try:
        # Exact candidate macro, not a reconstruction of a teacher's old label.
        name = ACTIONS[arm[0]]
        if name.startswith(("OPEN_", "REDEEM_")):
            verb, slot = name.lower().split("_", 1)
            commands = [f"{verb} {slot}"]
        elif name == "REROLL":
            commands = ["reroll"]
        else:
            commands = mech.commands(arm, 0)
        for code in commands:
            if code is None or code not in h.legal_codes():
                return None
            step_public(h, code)
        # For an opened celestial pack only, choose based on visible hand
        # strategy. Other unknown pack continuations remain unresolved.
        while h.phase == "pack":
            offered = items(encode(h), 7)
            choices = [
                (ev["played"][PLANETS[n]], ev["levels"][PLANETS[n]], -i)
                for i, (n, _) in enumerate(offered)
                if n in PLANETS and f"pick {i} 0" in h.legal_codes()
            ]
            if not choices:
                if not offered or not all(n in PLANETS for n, _ in offered) or "skip_pack" not in h.legal_codes():
                    return None
                step_public(h, "skip_pack")
            else:
                step_public(h, f"pick {-max(choices)[2]} 0")
        p = round_rollout(h, world + "R", lookahead=0)
        if p is None:
            return None
        return float(2 * p["clear"] + np.log1p(min(p["ratio"], 100)) + 0.02 * min(h.dollars, 25))
    except (ValueError, RuntimeError):
        return None


def nominate(g, root, ev, i):
    base = macro(root["action"], root["picks"])
    arms = [base, *(macro(ACTIONS.index(k), ()) for k in ev["candidates"])]
    arms = list(dict.fromkeys(arms))
    scores = {}
    for a in arms:
        p = [probe(g, a, ev, f"NBL{i:05}W{k}") for k in range(2)]
        if all(v is not None for v in p):
            scores[a] = float(np.mean(p))
    alt = [a for a in arms[1:] if a in scores]
    if not alt or base not in scores:
        return None
    kind = lambda a: ev["candidates"].get(ACTIONS[a[0]], ("baseline", None))[0]  # noqa: E731
    ranked = sorted(alt, key=lambda a: scores[a], reverse=True)
    strongest = ranked[0]
    # One distinct positive-looking direction plus a same-family control.
    # Retain opposite economic behavior even if the short probe ranks it low.
    out = [base, strongest]
    different = next((a for a in ranked if kind(a) != kind(strongest)), None)
    if different is not None:
        out.append(different)
    same_family = next((a for a in ranked if a not in out and kind(a) == kind(base)), None)
    control = same_family or next((a for a in reversed(ranked) if a not in out), None)
    if control is not None:
        out.append(control)
    return (
        out,
        scores[strongest] - scores[base],
        {
            "visible": ev,
            "short_probe": [[a, scores.get(a)] for a in arms],
            "short_probe_not_terminal_label": True,
        },
    )


def plan():
    rows = list(roots())
    native = Native(rows, 64)
    by_seed = collections.defaultdict(list)
    counts = collections.Counter()
    try:
        for start in range(0, len(rows), native.n):
            inds = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
            if not inds:
                continue
            active = native.reset([(i, 0) for i in inds], False)
            on = np.flatnonzero(active)
            for i, ok in zip(inds, native.verify(on, inds), strict=True):
                counts["verified" if ok else "mismatch"] += 1
                if not ok:
                    continue
                ev = visible(mech.visible_game(native, i))
                if ev is None:
                    continue
                kinds = {k for k, _ in ev["candidates"].values()}
                # Prefer actual nontrivial alternatives and economic opportunity
                # at the source, not hindsight from the eventual loss.
                priority = (len(kinds), rows[i]["ante"] in (2, 3), len(ev["candidates"]))
                by_seed[seed_group(rows[i])].append((priority, i, ev))
        selected = []
        for pool in by_seed.values():
            # At most two roots per lineage get cheap paired lookahead; only
            # one enters the terminal curriculum. Avoid exhaustive CPU scans.
            pool.sort(key=lambda t: t[0], reverse=True)
            nominees = []
            for _, i, ev in pool[:2]:
                choice = nominate(mech.visible_game(native, i), rows[i], ev, i)
                if choice is not None:
                    nominees.append((i, *choice))
            if nominees:
                selected.append(max(nominees, key=lambda x: x[2]))
        legal = mech.actor_check(native, {i: arms for i, arms, _, _ in selected})
        out = []
        for i, arms, gain, ev in sorted(selected, key=lambda x: x[2], reverse=True)[:100]:
            if all((i, a) in legal for a in arms) and len(arms) >= 2:
                out.append(dict(root=rows[i], actions=arms, evidence=ev | {"probe_delta": gain}))
    finally:
        native.close()
    assert len({seed_group(r["root"]) for r in out}) == len(out)
    used = old_groups()
    out = [r for r in out if not {seed_group(r["root"]), str(r["root"]["seed"])} & used]
    report = dict(
        source_sha=sha(SOURCE),
        source_path=SOURCE.name,
        stages=[8394, 8395],
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        roots=out,
        source_candidates=len(rows),
        eligible_seeds=len(by_seed),
        counts=dict(counts),
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {
                **counts,
                "source_candidates": len(rows),
                "eligible_seeds": len(by_seed),
                "selected": len(out),
                "arms": sum(len(r["actions"]) for r in out),
                "families": collections.Counter(r["root"]["family"] for r in out),
                "antes": collections.Counter(r["root"]["ante"] for r in out),
                "actions": collections.Counter(ACTIONS[a[0]].split("_")[0] for r in out for a in r["actions"]),
                "positive_short_probe": sum(r["evidence"]["probe_delta"] > 0 for r in out),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        saved = json.loads(PLAN.read_text())
        if saved["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable Nebula loss plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 124, n)
        mech.main()
