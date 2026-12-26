"""Paired own early-Nebula shop curriculum; not an unconditional planet-buy rule."""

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
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro

STEM = "nebula_shop_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
CENTERS = {i: n for n, i, _ in sim.centers()}
PLANETS = {
    x: i
    for i, x in enumerate(
        "c_eris c_ceres c_planet_x c_neptune c_mars c_earth c_jupiter c_saturn c_venus c_uranus c_mercury c_pluto".split()
    )
}


def recorded_roots():
    prior = set()
    for path in BASE.glob("*.plan.json"):
        if path == PLAN:
            continue
        data = json.loads(path.read_text())
        for entry in data.get("roots", []):
            root = entry.get("root", entry)
            if "fingerprint" in root:
                prior.add(tuple(root["fingerprint"]))
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if ep["deck"] != "b_nebula" or not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        for r in ep["roots"]:
            if r["family"] != "shop" or not 1 <= r["ante"] <= 3 or tuple(r["fingerprint"]) in prior:
                continue
            if not any(k in r["opportunities"] for k in ("OPEN", "USE_CONS", "SELL")):
                continue
            # Actual public recorded continuation within this shop (not an
            # alternative label, and no unrevealed identity/RNG is inspected).
            tail = ep["final_script"].splitlines()[len(r["script"].splitlines()) :]
            end = tail.index("end_shop") + 1 if "end_shop" in tail else len(tail)
            yield dict(r, focus="nebula_shop", recorded_shop=tail[:end])


def encode(g, preview=False):
    return g.encode(play_candidates=0, build_previews=preview, order_gain=False)


def items(o, zone):
    mask = o["tok_i"][:, 0] == zone
    return [
        (CENTERS.get(int(t[1]), "?"), float(f[2]) * 10) for t, f in zip(o["tok_i"][mask], o["tok_f"][mask], strict=True)
    ]


def visible_arms(g):
    o = encode(g, True)
    hf = o["tok_f"][o["tok_i"][:, 0] == 10]
    played = np.rint(np.expm1(hf[:, 3])).astype(int)
    favorite = int(np.argmax(played)) if played.sum() else -1
    legal = set(g.legal_codes())
    offers = {
        f"OPEN_{i}": (name, cost)
        for i, (name, cost) in enumerate(items(o, 6))
        if name.startswith("p_celestial") and f"open {i}" in legal
    }
    fav = {
        f"USE_CONS_{i}": (name, cost)
        for i, (name, cost) in enumerate(items(o, 3))
        if PLANETS.get(name, -2) == favorite and f"use {i} 0" in legal
    }
    if not offers and not fav:
        return None
    buys = {
        f"BUY_{i}": (name, cost)
        for i, (name, cost) in enumerate(items(o, 4))
        if name.startswith("j_") and f"buy {i}" in legal
    }
    arms = [macro(ACTIONS.index(k), ()) for k in [*offers, *fav, *buys, "END_SHOP"]]
    return dict(
        arms=arms,
        offers=offers,
        favorite_consumables=fav,
        jokers=buys,
        goal=favorite,
        level=int(round(float(hf[favorite, 0]) * 10)) if favorite >= 0 else None,
        played=played.tolist(),
        cash=float(g.dollars),
        capacity=o["glob_f"][155:161].tolist(),
        affordable_jokers=len(buys),
    )


def projection(g, arm, goal, world):
    """Separate short-horizon economic probe, not the terminal training label.

    The favorite-planet choice after an OPEN is explicit; if none is present
    it is unresolved rather than labeled a loss. The later terminal teacher
    uses the actual own policy for every choice in the pack and subsequent shop.
    """
    h = g.clone()
    h.resample_hidden(world)
    name = ACTIONS[arm[0]]
    if name.startswith("OPEN_"):
        slot = int(name.split("_")[-1])
        offered = items(encode(h), 6)
        if slot >= len(offered) or not offered[slot][0].startswith("p_celestial"):
            return None
        code = f"open {slot}"
    elif name.startswith("BUY_") and not name.startswith("BUY_USE_"):
        code = f"buy {name.split('_')[-1]}"
    elif name.startswith("USE_CONS_"):
        code = f"use {name.split('_')[-1]} 0"
    elif name == "END_SHOP":
        code = "end_shop"
    else:
        return None
    if code not in h.legal_codes():
        return None
    step_public(h, code)
    pack = []
    chosen = []
    while h.phase == "pack":
        available = [n for n, _ in items(encode(h), 7)]
        pack.append(available)
        possible = [
            i for i, n in enumerate(available) if PLANETS.get(n, -2) == goal and f"pick {i} 0" in h.legal_codes()
        ]
        if not possible:
            if not chosen or "skip_pack" not in h.legal_codes():
                return None
            step_public(h, "skip_pack")
            break
        chosen.append(available[possible[0]])
        step_public(h, f"pick {possible[0]} 0")
    result = round_rollout(h, world + "R", lookahead=1)
    return dict(cash=float(h.dollars), pack=pack, favorite_chosen=chosen, next_blind=result)


def plan():
    rows = list(recorded_roots())
    native = Native(rows, 64)
    eligible = []
    try:
        for start in range(0, len(rows), native.n):
            inds = list(range(start, min(start + native.n, len(rows))))
            active = native.reset([(i, 0) for i in inds], False)
            on = np.flatnonzero(active)
            checks = native.verify(on, inds)
            for k, i in enumerate(inds):
                if not checks[k]:
                    continue
                r = rows[i]
                g = mech.visible_game(native, i)
                ev = visible_arms(g)
                if ev is None:
                    continue
                base = macro(r["action"], r["picks"])
                cs = list(dict.fromkeys([base, *ev.pop("arms")]))
                if len(cs) < 2:
                    continue
                eligible.append((i, cs, ev))
        # Spread roots by ante, score sufficiency and opportunity cost, with
        # distinct source seeds and both actual buy/open and non-open decisions.
        rng = np.random.default_rng(591)
        buckets = collections.defaultdict(list)
        for k in rng.permutation(len(eligible)):
            i, cs, ev = eligible[k]
            key = (
                rows[i]["ante"],
                ev["capacity"][4] >= 1,
                ev["cash"] >= 10,
                ACTIONS[cs[0][0]].startswith("OPEN"),
                bool(ev["favorite_consumables"]),
            )
            buckets[key].append((i, cs, ev))
        selected, seen = [], set()
        keys = sorted(buckets)
        while len(selected) < 60 and keys:
            for key in list(keys):
                while buckets[key]:
                    i, cs, ev = buckets[key].pop()
                    if rows[i]["seed"] not in seen:
                        seen.add(rows[i]["seed"])
                        selected.append((i, cs, ev))
                        break
                else:
                    keys.remove(key)
                if len(selected) == 60:
                    break
        legal = mech.actor_check(native, {i: cs for i, cs, _ in selected})
        out = []
        for i, cs, ev in selected:
            cs = [a for a in cs if (i, a) in legal]
            if not cs or cs[0] != macro(rows[i]["action"], rows[i]["picks"]) or len(cs) < 2:
                continue
            g = mech.visible_game(native, i)
            ev["reference_worlds"] = [
                {"action": a, "worlds": [projection(g, a, ev["goal"], f"NEB{i:04}W{k}") for k in range(3)]} for a in cs
            ]
            out.append(dict(root=rows[i], actions=cs, evidence=ev))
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
            raise RuntimeError("immutable Nebula plan ranker changed")
        # Keep identical durable teacher protocol and independent stage namespace.
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 31, n)
        mech.main()
