"""Natural scaling-engine decisions, with public trigger checks and terminal labels only."""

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
from mechanic_coverage_audit import visible
from nebula_shop_teacher import CENTERS, PLANETS, encode
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro
from voucher_terminal_teacher import facts as budget

STEM = "scaling_terminal_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
HAND = {"j_green_joker", "j_ride_the_bus", "j_lucky_cat", "j_vampire", "j_obelisk"}
SHOP = {"j_constellation", "j_hologram", "j_red_card", "j_flash", "j_campfire"}
ALL = HAND | SHOP
ADDS = {"c_familiar", "c_grim", "c_incantation", "c_cryptid"}
PLAY, DISCARD = ACTIONS.index("PLAY"), ACTIONS.index("DISCARD")


def prior():
    seeds, fingerprints = set(), set()
    for path in [*BASE.glob("*.plan.json"), *BASE.glob("*teacher.json")]:
        if path == PLAN or path.stem == STEM:
            continue
        for entry in json.loads(path.read_text()).get("roots", []):
            if not isinstance(entry, dict):
                continue
            r = entry.get("root", entry)
            if "fingerprint" in r:
                fingerprints.add(tuple(r["fingerprint"]))
                seeds.add(r["seed"])
    return seeds, fingerprints


def source():
    seeds, fps = prior()
    rng = np.random.default_rng(8410)
    out = []
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"] or ep["deck"] == "b_nebula":
            continue
        buckets = collections.defaultdict(list)
        for r in ep["roots"]:
            if r["seed"] % 2 or r["seed"] in seeds or tuple(r["fingerprint"]) in fps:
                continue
            if r["family"] not in ("hand", "shop") and not r["family"].endswith("_pack"):
                continue
            key = "pack" if r["family"].endswith("_pack") else r["family"]
            if key == "shop":
                key = "early_shop" if r["ante"] <= 3 else "late_shop"
            buckets[key].append(r)
        # At most one root per decision family per episode, regardless of
        # recorded outcome; final plan has globally unique source seeds.
        for rows in buckets.values():
            out.append(rows[int(rng.integers(len(rows)))])
    rng.shuffle(out)
    return out


def tokens(o, zone):
    m = o["tok_i"][:, 0] == zone
    return [
        (int(t[7]), CENTERS.get(int(t[1]), "playing" if t[1] == 1 else "unknown"), t, f)
        for t, f in zip(o["tok_i"][m], o["tok_f"][m], strict=True)
        if not f[1]
    ]


def engine(g):
    o = encode(g)
    jokers = {
        name: dict(
            slot=slot,
            mult=float(np.expm1(f[4])),
            xmult=1 + float(np.expm1(f[5])),
            debuff=bool(f[0]),
            eternal=bool(f[15]),
            perishable=bool(f[16]),
            rental=bool(f[18]),
            cost=round(float(f[2]) * 10, 4),
            sell=round(float(f[3]) * 10, 4),
        )
        for slot, name, _, f in tokens(o, 2)
        if name in ALL
    }
    return dict(
        jokers=jokers,
        cash=float(g.dollars),
        cards=int(round(float(o["glob_f"][20]) * 52)),
        played=np.rint(np.expm1(o["tok_f"][o["tok_i"][:, 0] == 10, 3])).astype(int).tolist(),
    )


def shop_choices(g):
    o = encode(g)
    owned = set(engine(g)["jokers"])
    slot_maps = {z: {s: n for s, n, _, _ in tokens(o, z)} for z in (2, 3, 4, 6, 7)}
    choices = collections.defaultdict(list)
    controls = []
    for code in g.legal_codes():
        v, *args = code.split()
        slot = int(args[0]) if args else -1
        item = slot_maps.get(
            {"buy": 4, "buy_use": 4, "use": 3, "sell_consumable": 3, "sell_joker": 2, "open": 6, "pick": 7}.get(v), {}
        ).get(slot)
        arm = mech.from_native(code)
        if arm is None and v in ("open", "reroll", "skip_pack", "end_shop"):
            name = f"OPEN_{slot}" if v == "open" else v.upper()
            arm = macro(ACTIONS.index(name), ())
        if arm is None:
            continue
        if v in ("end_shop", "skip_pack") or (v in ("buy", "pick", "open") and not arm[1]):
            controls.append(arm)
        if item in ALL and v in ("buy", "pick", "sell_joker"):
            choices[f"build:{item}"].append(arm)
        if "j_constellation" in owned and item in PLANETS and v in ("use", "buy_use", "buy", "sell_consumable", "pick"):
            choices["j_constellation"].append(arm)
        if "j_hologram" in owned and (item == "playing" or item in ADDS or (item and item.startswith("p_standard"))):
            if v in ("use", "buy_use", "buy", "open", "pick"):
                choices["j_hologram"].append(arm)
        if "j_red_card" in owned and v == "skip_pack":
            choices["j_red_card"].append(arm)
        if "j_flash" in owned and v == "reroll":
            choices["j_flash"].append(arm)
        if "j_campfire" in owned and v in ("sell_joker", "sell_consumable") and item != "j_campfire":
            choices["j_campfire"].append(arm)
    return choices, list(dict.fromkeys(controls))


def hand_choices(g, base):
    o = encode(g)
    own = set(engine(g)["jokers"]) & HAND
    cards = tokens(o, 1)
    if len(cards) != o["n_hand"] or len(cards) > 10 or len(cards) < 2:
        return {}
    ranks = {s: int(t[3]) for s, _, t, _ in cards}
    enh = {s: int(t[4]) for s, _, t, _ in cards}
    h = g.clone()
    h.resample_hidden("SCALE-NOM")
    ranked = {}
    for bits, gain, clear in h.exact_play_outcomes():
        picks = tuple(s for s in ranks if bits & (1 << s))
        # These strata nominate diverse plays only. Actual triggering is later
        # checked with native transitions, not inferred from selected cards.
        flags = (
            len(picks),
            any(11 <= ranks[s] <= 13 for s in picks),
            any(enh[s] > 0 for s in picks),
            any(enh[s] == 8 for s in picks),
        )
        val = (bool(clear), float(gain))
        if flags not in ranked or val > ranked[flags][0]:
            ranked[flags] = val, macro(PLAY, picks)
    # Include the strongest play in every face/enhancement/lucky stratum,
    # even if it is nowhere near the globally best immediate score.
    best = [a for _, a in sorted(ranked.values(), reverse=True)]
    if not best:
        return {}
    arms = list(dict.fromkeys([base, *best]))
    if "j_green_joker" in own:
        ds = [mech.from_native(c) for c in g.legal_codes() if c.startswith("discard ")]
        if ds:
            arms.extend((min(ds, key=lambda a: (len(a[1]), a[1])), max(ds, key=lambda a: (len(a[1]), a[1]))))
    return {k: list(dict.fromkeys(arms)) for k in own}


def projection(g, a, world):
    h = g.clone()
    h.resample_hidden(world)
    name = ACTIONS[a[0]]
    if name.startswith("OPEN_"):
        cmds = [f"open {name.split('_')[-1]}"]
    elif name == "REROLL":
        cmds = ["reroll"]
    elif name.startswith("REDEEM_"):
        cmds = [f"redeem {name.split('_')[-1]}"]
    else:
        cmds = mech.commands(a, len(tokens(encode(h), 2)))
    try:
        for cmd in cmds:
            if cmd is None:
                return None
            step_public(h, cmd)
        return None if h.is_terminal() else engine(h)
    except (ValueError, RuntimeError):
        return None


def candidate(g, base):
    before = engine(g)
    joker_names = [name for _, name, _, _ in tokens(encode(g), 2) if name in ALL]
    if len(joker_names) != len(set(joker_names)):
        return []
    if g.phase == "round":
        groups = hand_choices(g, base)
        controls = []
    else:
        groups, controls = shop_choices(g)
    out = []
    cache = {}
    for k, trigger_arms in groups.items():
        arms = list(dict.fromkeys([base, *trigger_arms, *controls]))
        if g.phase != "round":
            # Keep all distinct triggering action families and two public
            # alternative purchases; exhaustive hand-target masks are not
            # required for the terminal comparison.
            arms = arms[:1] + list(dict.fromkeys(arms[1:]))[:12]
        if len(arms) < 2:
            continue
        for a in arms:
            if a not in cache:
                cache[a] = [projection(g, a, f"SCALING-W{k}") for k in range(2)]
        # Actual observed scaling (or removal) in paired public one-step
        # probes. Pack opening can create a future opportunity, not growth.
        name = k.removeprefix("build:")
        changes = {}
        for a in arms:
            b = before["jokers"].get(name)
            values = []
            for p in cache[a]:
                v = p["jokers"].get(name) if p else None
                values.append(
                    None
                    if p is None
                    else (
                        "removed"
                        if b and not v
                        else "added"
                        if v and not b
                        else round(v["mult"] + v["xmult"] - b["mult"] - b["xmult"], 4)
                        if v and b
                        else 0
                    )
                )
            changes[a] = tuple(values)
        distinct = {str(c) for c in changes.values() if all(v is not None for v in c)}
        direct = len(distinct) >= 2
        deferred = k == "j_hologram" and any(ACTIONS[a[0]].startswith("OPEN_") for a in trigger_arms)

        # For hand engines, count only the intended trigger comparison;
        # a play versus a non-scoring reorder is not evidence of competing
        # face, enhancement or hand-type decisions.
        def is_play(a):
            return ACTIONS[a[0]].startswith("PLAY")

        if k in HAND:
            vals = {a: c for a, c in changes.items() if all(isinstance(v, (int, float)) for v in c)}
            positive = [a for a, c in vals.items() if is_play(a) and max(c) > 0]
            negative = [
                a for a, c in vals.items() if (a[0] == DISCARD if k == "j_green_joker" else is_play(a)) and max(c) <= 0
            ]
            if not positive or not negative:
                continue
            trigger_arms = [positive[0], negative[0], *trigger_arms]
        if not direct and not deferred:
            continue
        # Keep distinct observed trigger outcomes with the baseline, and a
        # few adverse controls. Probe results are evidence, not labels.
        chosen = list(dict.fromkeys([base, *trigger_arms[:2]])) if k in HAND else [base]
        seen = {changes[a] for a in chosen}
        for a in arms[1:]:
            if changes[a] not in seen:
                chosen.append(a)
                seen.add(changes[a])
        for a in [*trigger_arms, *controls]:
            if a in changes and a not in chosen and len(chosen) < 7:
                chosen.append(a)
        if len(chosen) < 2:
            continue
        chosen = chosen[:8]
        out.append(
            (
                k,
                chosen,
                dict(
                    before=before,
                    budget=budget(g),
                    direct=direct,
                    deferred=deferred,
                    projections=[dict(action=a, change=changes[a], post=cache[a]) for a in chosen],
                ),
            )
        )
    return out


def plan():
    rows = source()
    possible = []
    seen_kinds = collections.Counter()
    for start in range(0, min(len(rows), 3600), 96):
        batch = rows[start : start + 96]
        n = Native(batch, 32)
        try:
            for i0 in range(0, len(batch), n.n):
                ii = list(range(i0, min(i0 + n.n, len(batch))))
                on = np.flatnonzero(n.reset([(i, 0) for i in ii], False))
                for lane, i, valid in zip(on, ii, n.verify(on, ii), strict=True):
                    if not valid:
                        continue
                    r = batch[i]
                    o = n.buf[0][lane]
                    relevant = set(visible(o, "jokers")) & ALL
                    if r["family"] != "hand":
                        relevant |= (set(visible(o, "shop")) | set(visible(o, "pack"))) & ALL
                    if not relevant:
                        continue
                    base = macro(r["action"], r["picks"])
                    for k, arms, ev in candidate(mech.visible_game(n, i), base):
                        seen_kinds[k] += 1
                        possible.append((r, k, arms, ev))
        finally:
            n.close()
        if len(possible) >= 180 and len(seen_kinds) >= 17 and set(HAND | SHOP) <= set(seen_kinds):
            break
    selected, used, per_kind, deck_counts = [], set(), collections.Counter(), collections.Counter()
    # Prefer actual owned mechanics, retain early buy/sell alternatives as
    # separate build groups. Do not select by original run success.
    while possible and len(selected) < 72:
        j = min(
            range(len(possible)),
            key=lambda j: (
                per_kind[possible[j][1]],
                possible[j][1].startswith("build:"),
                not possible[j][3]["direct"],
                deck_counts[possible[j][0]["deck"]],
            ),
        )
        r, k, arms, ev = possible.pop(j)
        if r["seed"] in used:
            continue
        selected.append(dict(root=dict(r, focus=k), actions=arms, evidence=ev))
        used.add(r["seed"])
        per_kind[k] += 1
        deck_counts[r["deck"]] += 1
    n = Native([e["root"] for e in selected], 32)
    out = []
    try:
        arms = {i: e["actions"] for i, e in enumerate(selected)}
        checked = mech.actor_check(n, arms)
        for i, e in enumerate(selected):
            if all((i, a) in checked for a in e["actions"]):
                out.append(e)
            if len(out) == 60:
                break
    finally:
        n.close()
    report = dict(
        source_path=SOURCE.name,
        stages=[8410, 8411],
        source_sha=sha(SOURCE),
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        roots=out,
        source_candidates=len(rows),
        eligible_kinds=seen_kinds,
        selected_kinds=collections.Counter(e["root"]["focus"] for e in out),
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "roots"}
            | {"roots": len(out), "arms": sum(len(e["actions"]) for e in out)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        if json.loads(PLAN.read_text())["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable scaling plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 140, n)
        mech.main()
