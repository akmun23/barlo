"""Corrected native opening nominations: separate public probes from terminal labels."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import load_policy
from label_journal import CLEAN_NATIVE, CLEAN_OPENING_STEM, CLEAN_STEM, sha
from last_blind_rescue_teacher import candidate_arms, nominate
from nebula_loss_shop_teacher import BROAD_BUILD_FAMILIES
from nebula_loss_shop_teacher import nominate as shop_nominate
from nebula_loss_shop_teacher import visible as shop_visible
from own_terminal_teacher import BASE, MODEL, Native
from own_unified_preferences import seed_group, split
from paired_fp32_eval import clean_seed_guard
from train_blind_preferences import macro

# Previously inspected discovery roots are not eligible to supply new labels.
DISCOVERY = {
    79900000000 + i
    for i in (
        424,
        1609,
        34,
        439,
        529,
        334,
        1421,
        641,
        1316,
        1106,
        866,
        806,
        1693,
        1723,
        1228,
        996,
        141,
        1686,
        21,
        1566,
        966,
        1094,
        74,
        389,
        1544,
        1019,
        1244,
    )
}
HAND = {"b_black", "b_erratic"}
BUILD = {"b_nebula", "b_plasma", "b_painted"}
# The fresh generation's source seed guard already excludes all historical
# auxiliary cohorts; only the current main plan is needed for disjoint roots.
EXCLUSIONS = (f"{CLEAN_STEM}.plan.json",)
SCHEMA = "clean-opening-terminal-plan-v1"


def exclusions(base=BASE):
    groups, seeds, fps = set(), set(DISCOVERY), set()
    hashes = {}
    for name in EXCLUSIONS:
        p = base / name
        hashes[name] = sha(p)
        for entry in json.loads(p.read_text())["roots"]:
            r = entry.get("root", entry)
            groups.add(seed_group(r))
            seeds.add(r["seed"])
            fps.add(tuple(r["fingerprint"]))
    return groups, seeds, fps, hashes


def validate_exclusion(plan, base=BASE):
    groups, seeds, fps, hashes = exclusions(base)
    if (
        plan.get("schema") != SCHEMA
        or plan.get("exclusion_sha") != hashes
        or set(plan.get("reserved_discovery", ())) != DISCOVERY
    ):
        raise ValueError("opening exclusion identity changed")
    for entry in plan["roots"]:
        r = entry["root"]
        if r["seed"] in seeds or seed_group(r) in groups or tuple(r["fingerprint"]) in fps:
            raise ValueError("opening root overlaps independent curricula or discovery")


def source_candidates(episodes, excluded):
    groups, seeds, fps = excluded[:3]
    buckets = collections.defaultdict(list)
    for ep in episodes:
        deck, outcome = ep["deck"], ep["outcome"]
        if deck not in HAND | BUILD or ep["seed"] in seeds:
            continue
        rows = [r for r in ep["roots"] if seed_group(r) not in groups and tuple(r["fingerprint"]) not in fps]
        if deck in HAND:
            rows = [
                r
                for r in rows
                if r["ante"] == 1
                and r["family"] == "hand"
                and (ACTIONS[r["action"]].startswith("PLAY") or ACTIONS[r["action"]] == "DISCARD")
                and sum(s in ("select", "skip") for s in r["script"].splitlines()) in (1, 2)
            ]
            mode = "opening-hand"
            # Include natural winner controls as well as opening losses.
            if not rows:
                continue
            root = min(rows, key=lambda r: len(r["script"]))
        else:
            if outcome["won"] or outcome["ante"] > 4:
                continue
            rows = [r for r in rows if r["ante"] <= 3 and r["family"] in ("shop", "planet_pack")]
            if not rows:
                continue
            mode = "opening-build"
            root = max(rows, key=lambda r: (len(r["opportunities"]), -r["ante"], -len(r["script"])))
        buckets[deck, split(root), outcome["won"]].append((mode, root))
    rng = np.random.default_rng(mech.PREPARED[CLEAN_OPENING_STEM][0])
    for xs in buckets.values():
        rng.shuffle(xs)
    keys = sorted(buckets)
    while keys:
        for k in list(keys):
            if buckets[k]:
                yield buckets[k].pop()
            else:
                keys.remove(k)


def broad_source_candidates(episodes, excluded_groups, excluded_fingerprints, stage):
    """Dormant source selector; caller must reserve a separately eligible cohort.

    Round-robin early build states by weak-deck priority, deck, phase and ante.
    Actual source outcome is retained as context, never a candidate label.
    A later plan builder must retain at most one accepted root per canonical lineage.
    """
    buckets = collections.defaultdict(list)
    for ep in episodes:
        outcome = ep["outcome"]
        if not outcome["terminated"] or outcome["truncated"]:
            continue
        distinct = {}
        for r in ep["roots"]:
            if (
                r["family"] not in BROAD_BUILD_FAMILIES
                or not 1 <= r["ante"] <= 4
                or seed_group(r) in excluded_groups
                or tuple(r["fingerprint"]) in excluded_fingerprints
            ):
                continue
            cell = (r["deck"], r["family"], r["ante"])
            priority = (len(r["opportunities"]), -len(r["script"]))
            if cell not in distinct or priority > distinct[cell][0]:
                distinct[cell] = (priority, r)
        for cell, (_, root) in distinct.items():
            buckets[cell].append(root)
    rng = np.random.default_rng(stage)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    weak = HAND | BUILD
    keys = sorted(buckets, key=lambda k: (k[0] not in weak, k[2], k[1], k[0]))
    while keys:
        for key in list(keys):
            if buckets[key]:
                yield buckets[key].pop()
            else:
                keys.remove(key)


def select(bank, limit=64):
    selected, used, decks, splits, signs = (
        [],
        set(),
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
    )
    bank = list(bank)
    targets = {"train": 0.7, "val": 0.15, "test": 0.15}
    while bank and len(selected) < limit:

        def priority(e):
            r, positive = e["root"], e["evidence"]["positive"]
            d = r["deck"]
            return (
                decks[d] / (1.3 if d in HAND else 1),
                signs[d, positive],
                splits[split(r)] / targets[split(r)],
                not positive,
                r["seed"],
            )

        item = min(bank, key=priority)
        bank.remove(item)
        r = item["root"]
        if seed_group(r) in used:
            continue
        selected.append(item)
        used.add(seed_group(r))
        decks[r["deck"]] += 1
        splits[split(r)] += 1
        signs[r["deck"], item["evidence"]["positive"]] += 1
    return selected, decks, splits, signs


def plan(manifest_path):
    native_hash = sha(next(Path(sim.__file__).parent.glob("*.so")))
    if native_hash != CLEAN_NATIVE:
        raise ValueError("opening curriculum requires corrected public wheel")
    model_hash, ranker_hash = sha(MODEL), sha(mech.RANKER)
    manifest_path = Path(manifest_path)
    manifest, source, journal = mech.clean_manifest(manifest_path, model_hash, ranker_hash, native_hash)
    excluded = exclusions()
    rows = list(source_candidates(mech.clean_episodes(manifest, source, journal), excluded))[:280]
    possible, checked = [], collections.Counter()
    vmap = None
    torch.set_num_threads(2)
    for start in range(0, len(rows), 24):
        batch = rows[start : start + 24]
        native = Native([r for _, r in batch], 24, threads=2)
        try:
            if vmap is None:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                vmap = model.sel_vmap.cpu().numpy().copy()
                del model
            inds = [i for i in range(len(batch)) if native.ids[i] >= 0]
            on, b, c = native.input_rows(native.reset([(i, 0) for i in inds], False))
            proposed = {}
            for j, i in enumerate(inds):
                if not native.verify(on[j : j + 1], [i])[0]:
                    continue
                checked["replayed"] += 1
                mode, root = batch[i]
                g = mech.visible_game(native, i)
                base = macro(root["action"], root["picks"])
                if mode == "opening-hand":
                    arms = candidate_arms(root, c[2][j], c[3][j], b[2][j], b[3][j], vmap)
                    q = (
                        nominate(g, arms, f"CLEAN-OPENING-{mech.PREPARED[CLEAN_OPENING_STEM][0]}-" + seed_group(root))
                        if len(arms) >= 2
                        else None
                    )
                    if q is None:
                        continue
                    arms, ev = q
                    positive = ev["proxy_positive"]
                    # No score-only ties forced into training as positive.
                    adverse = any(
                        sum(p[0] for p in v) < ev["proxy_before"][0]
                        or np.mean([min(p[1], 1.0) for p in v]) < ev["proxy_before"][1] - 0.15
                        for v in ev["proxies"][1:]
                    )
                else:
                    facts = shop_visible(g, material=True)
                    q = (
                        shop_nominate(g, root, facts, 100 * mech.PREPARED[CLEAN_OPENING_STEM][0] + start + i)
                        if facts
                        else None
                    )
                    if q is None:
                        continue
                    _, gain, ev = q
                    ev["probe_delta"] = gain
                    scores = {a: v for a, v in ev["short_probe"] if v is not None}
                    others = [a for a in scores if a != base]
                    arms = [base, max(others, key=scores.get), min(others, key=scores.get)]
                    positive = gain > 0.1
                    adverse = scores[arms[-1]] < scores[base] - 0.1
                # Preserve observed outcome as context only, not a branch label.
                if not (positive or adverse):
                    continue
                arms = list(dict.fromkeys(arms))[:3]
                if len(arms) >= 2 and arms[0] == base:
                    proposed[i] = dict(
                        root=dict(root, focus=mode),
                        actions=arms,
                        evidence=ev | dict(positive=bool(positive), adverse=bool(adverse)),
                    )
            legal = mech.actor_check(native, {i: e["actions"] for i, e in proposed.items()})
            possible.extend(e for i, e in proposed.items() if all((i, a) in legal for a in e["actions"]))
        finally:
            native.close()
        print(json.dumps(dict(checked=checked, eligible=len(possible))), flush=True)
        if len(possible) >= 110 and {e["root"]["deck"] for e in possible} == HAND | BUILD:
            break
    out, decks, splits, signs = select(possible)
    if len(out) < 48 or set(decks) != HAND | BUILD or min(splits["val"], splits["test"]) < 5:
        raise RuntimeError(f"insufficient independent opening candidates: {len(out)} {decks} {splits}")
    path = BASE / f"{CLEAN_OPENING_STEM}.plan.json"
    if path.exists():
        raise ValueError("opening immutable plan already exists")
    stages = mech.PREPARED[CLEAN_OPENING_STEM]
    roots = [e["root"] for e in out]
    mech.check_plan_collisions(path, roots, stages)
    clean_seed_guard({r["seed"] for r in roots}, own_harvest=source)
    result = dict(
        schema=SCHEMA,
        source_manifest=manifest_path.name,
        source_manifest_sha=sha(manifest_path),
        source_sha=manifest["source_sha"],
        source_path=source.name,
        stages=stages,
        model_sha=model_hash,
        ranker_sha=ranker_hash,
        wheel_sha=native_hash,
        exclusion_sha=excluded[3],
        reserved_discovery=sorted(DISCOVERY),
        roots=out,
        candidate_roots=len(rows),
        decks=decks,
        splits=splits,
        signs={f"{d}:{p}": n for (d, p), n in signs.items()},
    )
    validate_exclusion(result)
    mech.atomic(path, result)
    print(json.dumps({k: v for k, v in result.items() if k != "roots"}), flush=True)
