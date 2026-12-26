"""Nominate fresh corrected public typed action strata, never score-based winners."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from antezero_agent.env import ACTIONS, DECKS
from label_journal import sha, task_hash
from mechanic_coverage_audit import group, touched_item
from nebula_shop_teacher import encode, items
from own_terminal_teacher import BASE, MODEL, Native
from own_unified_preferences import seed_group, split
from paired_fp32_eval import clean_seed_guard
from train_blind_preferences import macro

SOURCE_NATIVE = "599cae91cb04e95876f68bea9d53f8adbfefa134ace349669389d797d18ddf8b"
TARGET_NATIVE = "35d2b2ed9ed40a28c7843714357adf79cf306d76244d8b56841641e1186243b2"
MANIFEST = BASE / "clean_coverage_599cae91cb04e958_79900000000.manifest.json"
MANIFEST_SHA = "802257b7a5f0ffdc936bcaff424997473f049cd1aa761ef1866c24585d519a8d"
SOURCE_SHA = "46f3f981dd5effa80d779fee32ddb89143522193159757c8191cbab00b85fe4e"
AUX = BASE / "typed_capacity_clean_v15.aux.json"
DB = BASE / "typed_capacity_clean_v15.sqlite3"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
STAGE = 8680
SCHEMA = "typed-capacity-clean-paired-v1"
QUOTA = {d: 6 for d in DECKS} | {"b_black": 14, "b_nebula": 14, "b_plasma": 14, "b_painted": 12}
WORLD_COUNT = 24


def clean_source():
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    if sha(wheel) != TARGET_NATIVE or sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("fresh typed bank needs exact V15 and clean1800 manifest")
    m, src, journal = mech.clean_manifest(MANIFEST, sha(MODEL), sha(RANKER), SOURCE_NATIVE)
    if m["source_sha"] != SOURCE_SHA:
        raise ValueError("clean public source hash changed")
    return m, src, journal


def reserved():
    groups, seeds, fps = set(), set(), set()
    # Only root identities from prior plan descriptors; labels are never
    # inspected or used for candidate nomination.
    for path in BASE.glob("*.plan.json"):
        meta = json.loads(path.read_text())
        stages = meta.get("stages", meta.get("config", {}).get("stages", ()))
        if isinstance(stages, (list, tuple)) and STAGE in stages:
            raise ValueError(f"fresh typed world namespace collides with {path.name}")
        for entry in meta.get("roots", []):
            r = entry.get("root", entry)
            if "script" in r:
                groups.add(seed_group(r))
            if "seed" in r:
                seeds.add(r["seed"])
            if "fingerprint" in r:
                fps.add(tuple(r["fingerprint"]))
    return groups, seeds, fps


def source_candidates(m, src, journal):
    banned_groups, banned_seeds, banned_fps = reserved()
    rng = np.random.default_rng(STAGE)
    out = []
    for ep in mech.clean_episodes(m, src, journal):
        buckets = collections.defaultdict(list)
        for r in ep["roots"]:
            if (
                r["ante"] > 4
                or r["seed"] in banned_seeds
                or seed_group(r) in banned_groups
                or tuple(r["fingerprint"]) in banned_fps
            ):
                continue
            family = r["family"]
            if family == "shop":
                buckets["shop"].append(r)
            elif family.endswith("_pack"):
                buckets["pack"].append(r)
            elif family == "hand" and "USE_CONS" in r["opportunities"]:
                buckets["hand"].append(r)
            if ACTIONS[r["action"]].startswith(("USE_CONS_", "PICK_")) and len(r["picks"]) == 2:
                buckets["ordered"].append(r)
        for rows in buckets.values():
            out.append(rows[int(rng.integers(len(rows)))])
    rng.shuffle(out)
    return out


def item_kind(item):
    if item is None:
        return "card"
    if item.startswith("j_"):
        return "joker"
    if item.startswith("p_"):
        return "pack"
    from mechanic_coverage_audit import PLANETS, SPECTRALS

    if item in PLANETS:
        return "planet"
    if item in SPECTRALS:
        return "spectral"
    return "tarot" if item.startswith("c_") else "card"


def nominations(g, obs, mask, root, rng):
    """Fixed visible transition families and directed Death pair; no scoring."""
    base = macro(root["action"], root["picks"])
    choices = collections.defaultdict(list)
    visible_items = {}
    boosters = dict(enumerate(items(encode(g), 6))) if root["family"] == "shop" else {}
    hand = group(obs, "hand")
    for code in g.legal_codes():
        verb = code.split()[0]
        if verb in ("end_shop", "skip_pack", "reroll", "open", "redeem"):
            prefix = {"open": "OPEN_", "redeem": "REDEEM_"}.get(verb)
            name = prefix + code.split()[1] if prefix else verb.upper()
            a = macro(ACTIONS.index(name), ())
        elif verb in ("buy", "buy_use", "sell_joker", "sell_consumable", "pick", "use"):
            a = mech.from_native(code)
        else:
            continue
        if a is None or not mask[a[0]] or len(a[1]) > 5:
            continue
        if a[1] and any(k >= len(hand) or not hand[k, 0] or hand[k, 7] for k in a[1]):
            continue
        item = touched_item(obs, a[0])
        if verb == "open":
            pack = boosters.get(int(code.split()[1]))
            item = pack[0] if pack else None
        key = f"{verb}:{item_kind(item)}"
        visible_items[a] = item
        choices[key].append(a)
        if item == "c_death" and verb in ("use", "pick") and len(a[1]) == 2:
            # Both directions are real actor macros. Choose a visible
            # materially distinct pair, not a sampled score or hidden rank.
            p, q = a[1]
            if not np.array_equal(hand[p, 2:8], hand[q, 2:8]):
                choices["death_order"].append((a, macro(a[0], a[1][::-1])))
    controls = [a for k, cs in choices.items() if k.startswith(("end_shop:", "skip_pack:")) for a in cs]
    result = []
    ordinary = [
        k
        for k in choices
        if k.startswith(("buy:", "buy_use:", "sell_joker:", "sell_consumable:", "pick:", "open:", "use:", "redeem:"))
    ]
    for k in ordinary:
        candidates = [a for a in dict.fromkeys(choices[k]) if a != base]
        if not candidates:
            continue
        a = candidates[int(rng.integers(len(candidates)))]
        alternatives = list(dict.fromkeys([base, a, *controls]))[:3]
        if len(alternatives) == 2:
            other = [x for q in ordinary if q != k for x in choices[q] if x not in alternatives]
            if other:
                alternatives.append(other[int(rng.integers(len(other)))])
        result.append((k, alternatives))
    if choices.get("death_order"):
        a, b = choices["death_order"][int(rng.integers(len(choices["death_order"])))]
        result.append(("death_order", list(dict.fromkeys([base, a, b]))))
    # Intentional structural control: no owned Jokers means reroll/end can
    # leave the same build despite cash changes. Do not select by observed
    # equality; measured raw differences remain untouched.
    if root["family"] == "shop" and not group(obs, "jokers")[:, 0].any():
        a, b = macro(ACTIONS.index("REROLL"), ()), macro(ACTIONS.index("END_SHOP"), ())
        if mask[a[0]] and mask[b[0]]:
            result.append(("structural_control", list(dict.fromkeys([base, a, b]))))
    return [
        (k, arms, dict(items=[visible_items.get(a) for a in arms], cash=float(obs[12]), focus=k))
        for k, arms in result
        if 2 <= len(arms) <= 3
    ]


def select(bank):
    selected, used, decks, antes, kinds, splits = (
        [],
        set(),
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
    )
    target_splits = {"train": 84, "val": 18, "test": 18}

    def available(x):
        r = x["root"]
        return (
            seed_group(r) not in used
            and decks[r["deck"]] < QUOTA[r["deck"]]
            and (x["evidence"]["focus"] != "structural_control" or kinds["structural_control"] < 18)
        )

    def take(x):
        r = x["root"]
        k = x["evidence"]["focus"]
        selected.append(x)
        used.add(seed_group(r))
        decks[r["deck"]] += 1
        antes[r["deck"], r["ante"]] += 1
        kinds[k] += 1
        splits[split(r)] += 1

    # Keep controls and paired Death directions at fixed public strata, then
    # distribute remaining cases over deck, ante, split and mechanic families.
    for k, count in [("structural_control", 18), ("death_order", 10)]:
        for _ in range(count):
            eligible = [x for x in bank if available(x) and x["evidence"]["focus"] == k]
            if not eligible:
                break
            take(
                min(
                    eligible,
                    key=lambda x: (
                        decks[x["root"]["deck"]] / QUOTA[x["root"]["deck"]],
                        antes[x["root"]["deck"], x["root"]["ante"]],
                        splits[split(x["root"])] / target_splits[split(x["root"])],
                    ),
                )
            )
    for deck in DECKS:
        for ante in range(1, 5):
            if antes[deck, ante]:
                continue
            eligible = [x for x in bank if available(x) and x["root"]["deck"] == deck and x["root"]["ante"] == ante]
            if eligible:
                take(
                    min(
                        eligible,
                        key=lambda x: (
                            kinds[x["evidence"]["focus"]],
                            splits[split(x["root"])] / target_splits[split(x["root"])],
                        ),
                    )
                )
    while len(selected) < sum(QUOTA.values()):
        eligible = [x for x in bank if available(x)]
        if not eligible:
            break
        take(
            min(
                eligible,
                key=lambda x: (
                    decks[x["root"]["deck"]] / QUOTA[x["root"]["deck"]],
                    kinds[x["evidence"]["focus"]],
                    antes[x["root"]["deck"], x["root"]["ante"]],
                    splits[split(x["root"])] / target_splits[split(x["root"])],
                ),
            )
        )
    return selected, decks, antes, kinds, splits


def prepare():
    if AUX.exists():
        raise ValueError("fresh typed auxiliary plan already exists")
    m, src, journal = clean_source()
    candidates = source_candidates(m, src, journal)
    possible = []
    rng = np.random.default_rng(STAGE + 1)
    checked = collections.Counter()
    scanned = 0
    for start in range(0, min(len(candidates), 3600), 96):
        batch = candidates[start : start + 96]
        n = Native(batch, 32, threads=1)
        try:
            proposed = collections.defaultdict(list)
            for i0 in range(0, len(batch), 32):
                ii = list(range(i0, min(i0 + 32, len(batch))))
                on = np.flatnonzero(n.reset([(i, 0) for i in ii], False))
                for lane, i, valid in zip(on, ii, n.verify(on, ii), strict=True):
                    if not valid:
                        continue
                    r = batch[i]
                    g = mech.visible_game(n, i)
                    for k, arms, ev in nominations(g, n.buf[0][lane], n.buf[2][lane], r, rng):
                        proposed[i].append((k, arms, ev))
            union = {i: list(dict.fromkeys(a for _, arms, _ in cs for a in arms)) for i, cs in proposed.items()}
            legal = mech.actor_check(n, union)
            for i, cs in proposed.items():
                for k, arms, ev in cs:
                    if all((i, a) in legal for a in arms):
                        r = batch[i]
                        checked[k] += 1
                        possible.append(
                            dict(root=r, actions=arms, evidence=ev | dict(source_group=seed_group(r), split=split(r)))
                        )
        finally:
            n.close()
        scanned += len(batch)
        if (
            len(possible) >= 850
            and checked["structural_control"] >= 24
            and checked["death_order"] >= 10
            and {e["root"]["deck"] for e in possible} == set(DECKS)
        ):
            selected, *_ = select(possible)
            if len(selected) == 120:
                break
    roots, decks, antes, kinds, splits = select(possible)
    if (
        len(roots) != 120
        or set(decks) != set(DECKS)
        or not 12 <= kinds["structural_control"] <= 24
        or min(splits["val"], splits["test"]) < 10
    ):
        raise RuntimeError(f"insufficient distinct fresh curriculum: {len(roots)}, {decks}, {kinds}, {splits}")
    groups = clean_seed_guard({e["root"]["seed"] for e in roots}, own_harvest=src)
    if any(groups[e["root"]["seed"]] != e["evidence"]["source_group"] for e in roots):
        raise RuntimeError("canonical lineage changed")
    plan = dict(
        schema=SCHEMA,
        stage=STAGE,
        worlds=WORLD_COUNT,
        source_manifest=MANIFEST.name,
        source_manifest_sha=MANIFEST_SHA,
        source_sha=SOURCE_SHA,
        source_path=src.name,
        source_native=SOURCE_NATIVE,
        target_native=TARGET_NATIVE,
        model_sha=sha(MODEL),
        ranker_sha=sha(RANKER),
        terminal_exclusion_sha=sha(BASE / "clean_terminal_teacher_599cae91.plan.json"),
        roots=roots,
        source_groups=len(roots),
        arms=sum(len(e["actions"]) for e in roots),
        decks=decks,
        antes=dict(collections.Counter(e["root"]["ante"] for e in roots)),
        strata=kinds,
        splits=splits,
        candidate_roots=scanned,
        derived_from_observed_gain=False,
    )
    mech.clean_plan_source(plan, sha(MODEL), sha(RANKER), SOURCE_NATIVE)
    mech.atomic(AUX, plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "roots"}, sort_keys=True), flush=True)


def fresh_tasks():
    m, src, journal = clean_source()
    plan = json.loads(AUX.read_text())
    if (
        plan.get("schema") != SCHEMA
        or plan.get("stage") != STAGE
        or plan.get("worlds") != WORLD_COUNT
        or plan.get("source_native") != SOURCE_NATIVE
        or plan.get("target_native") != TARGET_NATIVE
        or plan.get("terminal_exclusion_sha") != sha(BASE / "clean_terminal_teacher_599cae91.plan.json")
    ):
        raise ValueError("fresh typed auxiliary identity changed")
    if (
        plan.get("source_manifest_sha") != MANIFEST_SHA
        or plan.get("source_sha") != SOURCE_SHA
        or plan.get("model_sha") != sha(MODEL)
        or plan.get("ranker_sha") != sha(RANKER)
    ):
        raise ValueError("fresh typed source or actor changed")
    roots = plan["roots"]
    tasks = list(range(len(roots)))
    groups = {seed_group(e["root"]) for e in roots}
    seeds = {e["root"]["seed"] for e in roots}
    fps = {tuple(e["root"]["fingerprint"]) for e in roots}
    if not len(roots) == len(groups) == len(seeds):
        raise ValueError("duplicate clean typed group")
    if (
        len(roots) != 120
        or len(seeds) != 120
        or len(fps) != 120
        or any(
            e["evidence"]["source_group"] != seed_group(e["root"])
            or e["evidence"]["split"] != split(e["root"])
            or not 2 <= len(e["actions"]) <= 3
            or macro(*e["actions"][0]) != macro(e["root"]["action"], e["root"]["picks"])
            for e in roots
        )
    ):
        raise ValueError("fresh typed root identity or incumbent differs")
    banned_groups, banned_seeds, banned_fps = reserved()
    if groups & banned_groups or seeds & banned_seeds or fps & banned_fps:
        raise ValueError("fresh typed roots overlap a prior plan")
    counts = collections.Counter(e["root"]["deck"] for e in roots)
    strata = collections.Counter(e["evidence"]["focus"] for e in roots)
    splits = collections.Counter(e["evidence"]["split"] for e in roots)
    if (
        dict(counts) != QUOTA
        or dict(counts) != plan["decks"]
        or dict(strata) != plan["strata"]
        or dict(splits) != plan["splits"]
        or sum(len(e["actions"]) for e in roots) != plan["arms"]
        or plan["source_groups"] != len(roots)
        or not 12 <= strata["structural_control"] <= 24
        or plan.get("derived_from_observed_gain") is not False
    ):
        raise ValueError("fresh typed coverage metadata changed")
    for e in roots:
        if e["evidence"]["focus"] == "death_order":
            arms = [macro(*a) for a in e["actions"]]
            if not any(len(p) == 2 and (a, p[::-1]) in arms for a, p in arms):
                raise ValueError("ordered Death comparison lost a direction")
    if clean_seed_guard(seeds, own_harvest=src) != {e["root"]["seed"]: e["evidence"]["source_group"] for e in roots}:
        raise ValueError("fresh typed lineage overlaps earlier source")
    mech.clean_plan_source(plan, sha(MODEL), sha(RANKER), SOURCE_NATIVE)
    identity = {k: v for k, v in plan.items() if k != "roots"} | dict(
        aux_sha=sha(AUX),
        task_hash=task_hash(
            [(i, e["actions"], e["evidence"]) for i, e in enumerate(roots)], [e["root"] for e in roots]
        ),
        precision="cpu-fp32",
        test_usage="held raw coverage only",
    )
    return plan, tasks, identity
