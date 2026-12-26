"""Own early Nebula loss roots: independent terminal grading of economic alternatives."""

from __future__ import annotations

import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from antezero_agent.env import ACTIONS
from capacity_budget import round_rollout, step_public
from label_journal import CLEAN_NATIVE, sha
from mechanic_coverage_audit import INV, SETS, SPECTRALS, family, group
from nebula_shop_teacher import PLANETS, SOURCE, encode, items
from own_action_teacher import allowed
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


# Dormant broad-build nomination for a separately reserved clean source. The
# existing approved main/opening plan code above is deliberately unchanged.
BROAD_BUILD_FAMILIES = frozenset(
    ("cashout", "shop", "buffoon_pack", "tarot_pack", "spectral_pack", "standard_pack", "planet_pack")
)
BUILD_ZONES = {
    "BUY": "shop",
    "BUY_USE": "shop",
    "SELL_JOKER": "jokers",
    "SELL_CONS": "consumables",
    "USE_CONS": "consumables",
    "REDEEM": "vouchers",
    "OPEN": "boosters",
    "PICK": "pack",
}
BUILD_EXITS = {"CASH_OUT", "END_SHOP", "SKIP_PACK"}
BUILD_SCALING = SETS["scaling_play"] | SETS["scaling_discard"] | SETS["scaling_shop"]


def public_build_item(obs, action):
    """Identity from the public flat slot, never a hidden sampled card."""
    name = ACTIONS[action]
    verb = family(name)
    zone = BUILD_ZONES.get(verb)
    if zone is None:
        return None, None
    row = group(obs, zone)[int(name.rsplit("_", 1)[1])]
    key = INV["center"].get(int(row[1]), "unknown") if row[0] and not row[7] else "unknown"
    return key, row


def build_selections(a, item, mask, spec, vmap, legal_shape=allowed):
    """Native non-hand selection: eligible bits and bounds, forced picks excluded.

    Death is directed; every other consumable collapses order to a mask.
    """
    vi = vmap[a]
    if vi < 0 or spec[vi, 1] < 0:
        return [()]
    lo, hi, bits = map(int, spec[vi])
    eligible = [p for p in range(24) if bits & (1 << p)]
    choices = itertools.permutations if item == "c_death" else itertools.combinations
    return [p for n in range(lo, min(hi, 5) + 1) for p in choices(eligible, n) if legal_shape(a, p, mask, spec, vmap)]


def broad_candidates(root, obs, mask, spec, vmap, packet=None, packet_row=0):
    """Public native-legal build actions, including every distinct target set."""
    if root["family"] not in BROAD_BUILD_FAMILIES or not 1 <= root["ante"] <= 4:
        return None
    from own_action_teacher import successor_legal_shape

    successor = "zone_counts" in root
    legal_shape = successor_legal_shape if successor else allowed
    base = macro(root["action"], root["picks"])
    if not legal_shape(*base, mask, spec, vmap):
        return None

    def describe(arm):
        name = ACTIONS[arm[0]]
        verb = family(name)
        zone = BUILD_ZONES.get(verb)
        key, row = public_build_item(obs, arm[0])
        price = float(row[10 if verb.startswith("SELL") else 9]) if row is not None and key != "unknown" else None
        if verb == "OPEN" and key and key.startswith("p_"):
            kind = key.split("_")[1]
        elif key in BUILD_SCALING:
            kind = "scaling-joker"
        elif key in SETS["economy"]:
            kind = "economy-joker"
        elif key in PLANETS:
            kind = "planet"
        elif key in SPECTRALS:
            kind = "spectral"
        elif key and key.startswith("j_"):
            kind = "joker"
        elif key and key.startswith("v_"):
            kind = "voucher"
        elif key and key.startswith("c_") and key != "c_base":
            kind = "tarot"
        elif key == "c_base" or key and key.startswith("m_"):
            kind = "playing-card"
        else:
            kind = "other"
        details = None
        if zone is not None and key != "unknown":
            details = dict(
                edition=int(row[4]),
                seal=int(row[5]),
                rank=int(row[2]),
                suit=int(row[3]),
                eternal=bool(row[11]),
                perishable=float(row[12]),
                rental=bool(row[13]),
                mult=float(row[14]),
                xmult=float(row[15]),
                extra=[float(row[17]), float(row[18])],
            )
        hand = group(obs, "hand")
        targets = (
            [
                dict(slot=p, visible=not bool(hand[p, 7]), card=hand[p, 1:8].tolist() if not hand[p, 7] else None)
                for p in arm[1]
            ]
            if verb in {"PICK", "USE_CONS", "BUY_USE"}
            else []
        )
        return dict(verb=verb, kind=kind, item=key, price=price, details=details, targets=targets)

    candidates = {base: describe(base)}
    for a in np.flatnonzero(mask):
        name = ACTIONS[a]
        if family(name) not in BUILD_ZONES and name not in BUILD_EXITS | {"REROLL"}:
            continue
        item = describe(macro(a, ()))["item"]
        for picks in build_selections(a, item, mask, spec, vmap,legal_shape):
            arm = macro(a, picks)
            if legal_shape(*arm, mask, spec, vmap):
                if a == base[0] and item != "c_death" and set(picks) == set(base[1]):
                    continue  # native bit-mask equivalent of the observed ordering
                candidates.setdefault(arm, describe(arm))
    # Reordering before a pack choice can matter (e.g. copy/edition/sticker
    # interactions). Reuse the existing native permutation candidate generator.
    for arm in (mech.successor_reorder_arms(mask,spec,vmap,packet,packet_row) if successor else mech.reorder_arms(obs, mask, spec, vmap)):
        candidates.setdefault(arm, describe(arm))
    facts = dict(
        cash=float(obs[12]),
        hands_left=float(obs[13]),
        discards_left=float(obs[14]),
        joker_limit=float(obs[21]),
        consumable_limit=float(obs[22]),
        joker_count=int(np.count_nonzero(group(obs, "jokers")[:, 0])),
        consumable_count=int(np.count_nonzero(group(obs, "consumables")[:, 0])),
        pack_picks=int(obs[30]),
        reroll_cost=float(obs[23]),
        interest_cap=float(obs[24]),
        hand_levels=group(obs, "hand_levels").tolist(),
        tags=group(obs, "tags").tolist(),
        blind_tags=group(obs, "blind_tags").tolist(),
        order_scope="bounded-full-order" if successor else "long-order-incomplete"
        if mask[ACTIONS.index("REORDER_JOKERS")] and np.count_nonzero(group(obs, "jokers")[:, 0]) > 5
        else "native-reorder-proposals",
    )
    return base, candidates, facts


def broad_world(root, stage, index):
    """Common public root/world identity, safely under the native RNG key limit."""
    identity = json.dumps([CLEAN_NATIVE, stage, seed_group(root), root["fingerprint"], index], separators=(",", ":"))
    return "BB" + hashlib.blake2b(identity.encode(), digest_size=12, person=b"barlo-build-v1").hexdigest()


def broad_probe(g, arm, world):
    """Optional first-blind ranking proxy; unresolved branches are not losses.

    No target order or subsequent pack/shop move is invented. Actual terminal
    grading uses the full frozen actor from the original paired native root.
    """
    name = ACTIONS[arm[0]]
    if arm[1] or family(name) not in BUILD_ZONES and name not in BUILD_EXITS | {"REROLL"}:
        return None  # ordered/targeted incumbent still goes to terminal grading
    h = g.clone()
    h.resample_hidden(world)
    if name.startswith(("OPEN_", "REDEEM_")):
        verb, slot = name.lower().split("_", 1)
        commands = [f"{verb} {slot}"]
    elif name == "REROLL":
        commands = ["reroll"]
    else:
        commands = mech.commands(arm, 0)
    try:
        for code in commands:
            if code is None or code not in h.legal_codes():
                return None
            step_public(h, code)
        if h.phase == "pack" or name == "REROLL":
            return None  # the newly revealed choices must be made by the real continuation
        result = round_rollout(h, world + "R", lookahead=0)
        if result is None:
            return None
        return float(2 * result["clear"] + np.log1p(min(result["ratio"], 100)) + 0.02 * min(h.dollars, 25))
    except (ValueError, RuntimeError):
        return None


def build_coverage(candidates, selected=()):
    """Catalog eligibility versus nomination; nothing is a label until grading."""
    rows = collections.defaultdict(lambda: dict(available=0, nominated=0, qualified=0, labeled=0))
    for arm, d in candidates.items():
        row = rows[(ACTIONS[arm[0]], d["verb"], d["kind"], d["item"] or "-", len(arm[1]))]
        row["available"] += 1
        row["nominated"] += int(arm in selected)
    return [
        dict(
            action=k[0],
            verb=k[1],
            kind=k[2],
            item=k[3],
            target_count=k[4],
            **v,
            reason="forced"
            if len(candidates) == 1
            else "await-native-preflight"
            if v["nominated"]
            else "not-nominated",
        )
        for k, v in rows.items()
    ]


def broad_nominate(g, root, obs, mask, spec, vmap, stage, audit=None, packet=None,packet_row=0):
    """Variable legal arms with matched common-world probes and comparator.

    A missing/partial proxy never removes the actual incumbent or becomes a
    zero. All distinct offered slots survive nomination.
    """
    proposal = broad_candidates(root, obs, mask, spec, vmap,packet,packet_row)
    if proposal is None:
        if audit is not None:
            audit.update(reason="no-legal-catalog", coverage=[])
        return None
    base, candidates, facts = proposal
    if len(candidates) < 2:
        if audit is not None:
            audit.update(reason="forced", coverage=build_coverage(candidates))
        return None  # forced choice: catalogued but not trainable
    from own_action_teacher import successor_legal_shape
    successor = "zone_counts" in root
    legal_shape = successor_legal_shape if successor else allowed
    worlds_ = [broad_world(root, stage, k) for k in range(2)]
    # Successor exact terminal labels, no historical token-preview fallback.
    values = {a: ([None]*len(worlds_) if successor else [broad_probe(g,a,w) for w in worlds_]) for a in candidates}
    scores = {a: float(np.mean(v)) for a, v in values.items() if all(x is not None and np.isfinite(x) for x in v)}
    alternatives = [a for a in candidates if a != base]

    # Deterministic root-specific order avoids treating low slot numbers as better.
    def tie(a):
        return hashlib.blake2b(repr((worlds_[0], a)).encode(), digest_size=8).digest()

    controls = [a for a in alternatives if ACTIONS[a[0]] in BUILD_EXITS]
    ranked = sorted((a for a in alternatives if a in scores), key=lambda a: (scores[a], tie(a)))
    if controls:
        control, control_reason = min(controls, key=tie), "legal-exit"
    elif ranked:
        control, control_reason = ranked[0], "lowest-scored-alternative"
    else:
        control, control_reason = min(alternatives, key=tie), "unscored-comparator"

    # Every actual offered slot and legal target count is represented. Distinct
    # target sets rotate by public root hash. Death's reverse is always paired.
    buckets = collections.defaultdict(list)
    for a in candidates:
        buckets[a[0], len(a[1])].append(a)
    arms = [base]
    for bucket in buckets.values():
        if successor and family(ACTIONS[bucket[0][0]])=="REORDER":
            arms.extend(a for a in bucket if a not in arms)
            continue
        if base in bucket:
            pick = base
        elif control in bucket:
            pick = control
        else:
            pick = min(bucket, key=lambda a: (a not in scores, -scores.get(a, 0.0), tie(a)))
        if pick not in arms:
            arms.append(pick)
        reverse = macro(pick[0], pick[1][::-1])
        if candidates[pick]["item"] == "c_death" and reverse in candidates and reverse not in arms:
            arms.append(reverse)
        # Same slot/count can still have multiple strategically distinct targets.
        options = [a for a in bucket if a not in arms]
        if options and pick[1] and candidates[pick]["item"] != "c_death":
            arms.append(min(options, key=tie))
    if control not in arms:
        arms.append(control)
    if len(arms) == 1:
        arms.append(min(alternatives, key=tie))
    # Explicit comparator stays last, even if it is also a nominated slot.
    if control != base:
        arms.remove(control)
        arms.append(control)
    assert 2 <= len(set(arms)) == len(arms) <= len(candidates) and all(legal_shape(*a, mask, spec, vmap) for a in arms)
    return dict(
        root=dict(root, focus="broad-build"),
        actions=arms,
        evidence=dict(
            visible=facts,
            alternatives=[dict(action=a, **candidates[a], proxy=values[a]) for a in candidates],
            proxy_worlds=worlds_,
            proxy_not_terminal_label=True,
            coverage=build_coverage(candidates, arms),
            unrepresented_legal={
                str(int(a)): "outside-current-build-catalog"
                for a in np.flatnonzero(mask)
                if not any(x[0] == a for x in candidates)
            },
            unresolved_order_reason=(
                "bounded full-row native order proposals, not exhaustive permutations" if successor
                else "bounded V19 five-prefix Joker proposals; full long orders require successor schema"
                if facts["order_scope"] == "long-order-incomplete"
                else None
            ),
            control=control,
            control_reason=control_reason,
            incumbent_proxy_available=base in scores,
        ),
    )


def broad_preflight(native, vmap, stage, audit=None):
    """For a future reserved source only: replay-prove roots and all selected actor arms."""
    from own_terminal_teacher import SuccessorNative

    successor = isinstance(native,SuccessorNative)
    used, selected = set(), []
    for start in range(0, len(native.rows), native.n):
        span = range(start, min(start + native.n, len(native.rows)))
        inds = [i for i in span if native.ids[i] >= 0]
        if audit is not None:
            audit.update({i: dict(reason="snapshot-unavailable") for i in span if native.ids[i] < 0})
        if not inds:
            continue
        on, b, comp = native.input_rows(native.reset([(i, 0) for i in inds], False))
        proposed = {}
        for j, (i, ok) in enumerate(zip(inds, native.verify(on, inds), strict=True)):
            root = native.rows[i]
            if successor and not ok:
                raise ValueError("successor candidate public fingerprint mismatch")
            if not ok or seed_group(root) in used:
                if audit is not None:
                    audit[i] = dict(reason="fingerprint-mismatch" if not ok else "lineage-already-selected")
                continue
            kwargs = {"audit": audit.setdefault(i, {})} if audit is not None else {}
            if successor:
                from harvest_coverage import v3_capture_native
                proof = dict(root)
                v3_capture_native(proof,native.core,native.buf,int(on[j]))
                if proof != root:
                    raise ValueError("successor candidate public source evidence differs")
                kwargs.update(packet=comp,packet_row=j)
            entry = broad_nominate(None if successor else mech.visible_game(native, i), root, b[0][j], b[2][j], b[3][j], vmap, stage, **kwargs)
            if entry is not None:
                proposed[i] = entry
                native.public_computed[i] = tuple(z[j].copy() for z in (comp.arrays() if successor else comp))
        arms = {i:e["actions"] for i,e in proposed.items()}
        verified = native.preflight_arms(arms) if successor else mech.actor_check(native,arms)
        for i, entry in proposed.items():
            lineage = seed_group(entry["root"])
            valid = all((i, a) in verified for a in entry["actions"])
            admitted = lineage not in used and valid
            matrix = entry.get("evidence", {}).get("coverage", [])
            for row in matrix:
                if admitted:
                    row["qualified"] = row["nominated"]
                    if row["qualified"]:
                        row["reason"] = "await-terminal-grade"
            if audit is not None:
                audit[i] = dict(
                    reason="native-rejected"
                    if not valid
                    else "lineage-already-selected"
                    if lineage in used
                    else "qualified",
                    coverage=matrix,
                    rejected=[a for a in entry["actions"] if (i, a) not in verified],
                )
            if admitted:
                entry["native_qualified"] = True
                selected.append(entry)
                used.add(lineage)
    return selected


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
