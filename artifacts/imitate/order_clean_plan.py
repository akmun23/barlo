"""Independent exact ordered-action bank, not a terminal report or registered grader.

Train roots alone nominate short-score alternatives. Mutually held value and
preference groups reserve fixed structural alternatives without outcome probes.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import load_policy
from label_journal import CLEAN_NATIVE, CLEAN_OPENING_STEM, CLEAN_STEM, require_clean_native, sha
from mechanic_coverage_audit import SETS, group
from own_action_teacher import allowed
from own_curriculum import partition
from own_terminal_teacher import BASE, MODEL, Native
from own_unified_preferences import seed_group, split
from paired_fp32_eval import clean_seed_guard
from puzzle_order_compute import actor_hand_plan
from train_blind_preferences import macro

STEM = CLEAN_STEM + "-order"
STAGES = (8520, 8521)
SCHEMA = "clean-exact-order-short-probe-v1"
DISCOVERY = {
    80240000000 + i
    for i in (
        28,
        86,
        268,
        351,
        371,
        424,
        430,
        464,
        555,
        634,
        677,
        734,
        758,
        759,
        768,
        1068,
        1119,
        1146,
        1320,
        1321,
        1351,
        1430,
        1448,
        1475,
        1477,
        1495,
        1607,
        1677,
        1747,
        1767,
    )
}


def exclusions(base=BASE):
    groups, seeds, fps, hashes = set(), set(DISCOVERY), set(), {}
    for stem in (CLEAN_STEM, CLEAN_OPENING_STEM):
        p = base / f"{stem}.plan.json"
        plan = json.loads(p.read_text())
        if tuple(plan["stages"]) != mech.PREPARED[stem] or not plan["roots"]:
            raise ValueError(f"missing exact independent plan {stem}")
        hashes[p.name] = sha(p)
        for entry in plan["roots"]:
            r = entry["root"]
            groups.add(seed_group(r))
            seeds.add(r["seed"])
            fps.add(tuple(r["fingerprint"]))
    return groups, seeds, fps, hashes


def aligned(root):
    part = split(root)
    return (part == "train") == (partition(root["seed"]) >= 2)


def source_candidates(episodes, excluded):
    groups, seeds, fps = excluded[:3]
    buckets = collections.defaultdict(list)
    rng = np.random.default_rng(STAGES[0])
    for ep in episodes:
        rows = [
            r
            for r in ep["roots"]
            if r["family"] == "hand"
            and 3 <= r["ante"] <= 7
            and len(r["picks"]) >= 2
            and ACTIONS[r["action"]].startswith("PLAY")
            and "REORDER" in r["opportunities"]
            and aligned(r)
            and r["seed"] not in seeds
            and seed_group(r) not in groups
            and tuple(r["fingerprint"]) not in fps
        ]
        if rows:
            r = rows[int(rng.integers(len(rows)))]
            buckets[split(r), r["deck"]].append(r)
    for rows in buckets.values():
        rng.shuffle(rows)
    for part in ("train", "val", "test"):
        keys = sorted(k for k in buckets if k[0] == part)
        while keys:
            for k in list(keys):
                if buckets[k]:
                    yield buckets[k].pop()
                else:
                    keys.remove(k)


def useful(outcomes, need):
    """Four native outcomes stay intact; useful score is clipped at actual clear."""
    x = np.asarray(outcomes)
    return np.where(x[..., 1] > 0, need, np.clip(x[..., 0], 0, need)) / need - x[..., 3]


def target_arms(g, root, obs, mask, spec, vmap):
    d = json.loads(g.state_json())
    hand, jokers = d["hand"], d["jokers"]
    if any(c.get("facing") == "back" for c in hand + jokers):
        return None
    base = macro(root["action"], root["picks"])
    forced = tuple(int(i) for i in np.flatnonzero(group(obs, "hand")[:, 30]))
    hp = actor_hand_plan(base[1], forced)
    n = len(jokers)
    original_mask = sum(1 << p for p in (*forced, *base[1]))
    if f"play {original_mask}" not in g.legal_codes():
        return None
    # The V18 actor mask and exact native ordered scorer jointly define legal macros.
    jm = {base: []}
    finals = {base: tuple(range(n))}
    for arm in mech.reorder_arms(obs, mask, spec, vmap):
        moves, final = mech.ordered_moves(n, arm[1])
        if moves:
            jm[arm] = [tuple(map(int, s.split()[1:])) for s in moves]
            finals[arm] = final
    cards = {base: hp}
    for p in itertools.permutations(sorted(base[1])):
        arm = macro(base[0], p)
        if allowed(*arm, mask, spec, vmap):
            cards[arm] = actor_hand_plan(p, forced)
    names = [j["key"] for j in jokers]
    name_set = set(names)
    # Public ability/edition values are only a structural nomination aid, not labels.
    mult = [float(j.get("ability", {}).get("mult", 0) or 0) > 0 or j.get("edition") == "holo" for j in jokers]
    xmult = [float(j.get("ability", {}).get("x_mult", 1) or 1) > 1 or j.get("edition") == "polychrome" for j in jokers]
    focus = [k for k in ("copy", "held", "retrigger") if name_set & SETS[k]]
    if any(mult) and any(xmult):
        focus.append("flat-xmult")

    def copies(order):
        return tuple(
            order[0] if names[j] == "j_brainstorm" else order[k + 1] if k + 1 < n else -1
            for k, j in enumerate(order)
            if names[j] in SETS["copy"]
        )

    old_targets = copies(finals[base])

    def structural(arm):
        q = finals[arm]
        inversions = sum(xmult[u] and mult[v] for k, u in enumerate(q) for v in q[k + 1 :])
        return (copies(q) == old_targets if "copy" in focus else False, inversions, len(jm[arm]), arm)

    return base, jm, cards, structural, focus or ["other"]


def probe(g, base, jm, cards, root, stage, indexes):
    """Identical public root and redeal per arm. REORDER proxy includes the fixed original PLAY."""
    jp = list(jm)
    hp = list(cards)
    out = collections.defaultdict(list)
    for k in indexes:
        world = g.clone()
        world.resample_hidden(f"ORDER18-{stage}-{seed_group(root)}-{k}")
        a = world.exact_ordered_play_outcomes(list(jm.values()), [cards[base]], False)[:, 0]
        b = world.exact_ordered_play_outcomes([[]], list(cards.values()), False)[0]
        if not np.array_equal(a[0], b[0]):
            raise ValueError("different same-world baseline score")
        for arms, values in ((jp, a), (hp[1:], b[1:])):
            for arm, v in zip(arms, values, strict=True):
                out[arm].append(v.tolist())
    return out


def nominate(g, root, arms):
    base, jm, cards, structural, focus = arms
    need = max(1.0, g.blind_chips - g.chips)
    if split(root) != "train":
        # Frozen structural controls on held groups: no scoring, no discovery selection.
        options = list(jm)[1:]
        picks = list(cards)[1:]
        selected = list(
            dict.fromkeys(
                [
                    base,
                    *([min(options, key=structural), max(options, key=structural)] if options else []),
                    *([macro(base[0], base[1][::-1])] if macro(base[0], base[1][::-1]) in cards else picks[:1]),
                ]
            )
        )
        return selected, dict(focus=focus, need=need, short_probe=False, fixed_visible_alternatives=True)
    data = probe(g, base, jm, cards, root, "discovery", range(2))

    def rank(arm):
        v = np.asarray(data[arm])
        return (float(useful(v, need).mean()), float(v[:, 0].mean()))

    options = [a for a in data if a != base]
    jopts = [a for a in jm if a != base]
    hopts = [a for a in cards if a != base]
    if not options:
        return None
    selected = list(
        dict.fromkeys(
            [
                base,
                *([max(jopts, key=rank)] if jopts else []),
                *([max(hopts, key=rank)] if hopts else []),
                min(options, key=rank),
            ]
        )
    )
    base_val = rank(base)[0]
    positive = any(rank(a)[0] > base_val + 0.005 for a in selected[1:])
    adverse = any(rank(a)[0] < base_val - 0.005 for a in selected[1:])
    # Keep confirmation outcomes independently and unfiltered, including adverse/tied cases.
    jkeep = {a: jm[a] for a in selected if a in jm}
    hkeep = {a: cards[a] for a in selected if a in cards}
    confirmed = probe(g, base, jkeep, hkeep, root, "confirmation", range(4))
    return selected, dict(
        focus=focus,
        need=need,
        short_probe=True,
        positive=positive,
        adverse=adverse,
        score_probe_discovery=[data[a] for a in selected],
        score_probe_confirmation=[confirmed[a] for a in selected],
        continuation_play=base,
        world_stages=["ORDER18-discovery", "ORDER18-confirmation"],
    )


def select(bank, quota):
    bank = list(bank)
    out = []
    decks = collections.Counter()
    signs = collections.Counter()
    focus = collections.Counter()
    while bank and len(out) < quota:

        def priority(e):
            d = e["root"]["deck"]
            ev = e["evidence"]
            pos = ev.get("positive", False)
            f = ev["focus"]
            return (decks[d], signs[pos], min(focus[k] for k in f), not pos, e["root"]["seed"])

        x = min(bank, key=priority)
        bank.remove(x)
        out.append(x)
        decks[x["root"]["deck"]] += 1
        signs[x["evidence"].get("positive", False)] += 1
        focus.update(x["evidence"]["focus"])
    return out


def validate_plan(plan, base=BASE):
    groups, seeds, fps, hashes = exclusions(base)
    if (
        plan.get("schema") != SCHEMA
        or plan.get("wheel_sha") != CLEAN_NATIVE
        or plan.get("terminal_labels") != "none; independent terminal confirmation required"
        or tuple(plan.get("stages", ())) != STAGES
        or plan.get("exclusion_sha") != hashes
        or set(plan.get("reserved_discovery", ())) != DISCOVERY
    ):
        raise ValueError("order plan provenance changed")
    for e in plan["roots"]:
        r = e["root"]
        ev = e["evidence"]
        group = seed_group(r)
        if group in groups or r["seed"] in seeds or tuple(r["fingerprint"]) in fps or not aligned(r):
            raise ValueError("order group overlaps or split differs")
        groups.add(group)
        seeds.add(r["seed"])
        fps.add(tuple(r["fingerprint"]))
        arms = [macro(*a) for a in e["actions"]]
        if len(arms) < 2 or len(set(arms)) != len(arms) or arms[0] != macro(r["action"], r["picks"]):
            raise ValueError("order base action or alternatives differ")
        if not (ev.get("need", 0) > 0 and np.isfinite(ev["need"])):
            raise ValueError("invalid order target")
        if split(r) != "train":
            if ev.get("short_probe") is not False or any(k.startswith("score_probe") for k in ev):
                raise ValueError("held order root was score-probed")
        else:
            if ev.get("short_probe") is not True or macro(*ev["continuation_play"]) != arms[0]:
                raise ValueError("order probe continuation differs")
            for k, count in (("score_probe_discovery", 2), ("score_probe_confirmation", 4)):
                x = np.asarray(ev[k], dtype=float)
                if (
                    x.shape != (len(arms), count, 4)
                    or not np.isfinite(x).all()
                    or not np.isin(x[..., [1, 3]], (0, 1)).all()
                ):
                    raise ValueError("invalid paired ordered outcomes")


def plan(manifest_path):
    native_sha = sha(next(Path(sim.__file__).parent.glob("*.so")))
    require_clean_native(native_sha)
    model_sha, ranker_sha = sha(MODEL), sha(mech.RANKER)
    manifest_path = Path(manifest_path)
    manifest, source, journal = mech.clean_manifest(manifest_path, model_sha, ranker_sha, native_sha)
    excluded = exclusions()
    buckets = collections.defaultdict(list)
    for r in source_candidates(mech.clean_episodes(manifest, source, journal), excluded):
        buckets[split(r)].append(r)
    bank = collections.defaultdict(list)
    counts = collections.Counter()
    torch.set_num_threads(2)
    vmap = None
    for part, limit in (("train", 180), ("val", 30), ("test", 30)):
        rows = buckets[part][:limit]
        for start in range(0, len(rows), 24):
            batch = rows[start : start + 24]
            native = Native(batch, 24, threads=2)
            try:
                if vmap is None:
                    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                    vmap = model.sel_vmap.cpu().numpy().copy()
                    del model
                inds = [i for i in range(len(batch)) if native.ids[i] >= 0]
                on, b, _ = native.input_rows(native.reset([(i, 0) for i in inds], False))
                proposed = {}
                for j, i in enumerate(inds):
                    if not native.verify(on[j : j + 1], [i])[0]:
                        continue
                    counts[part] += 1
                    root = batch[i]
                    g = mech.visible_game(native, i)
                    arms = target_arms(g, root, b[0][j], b[2][j], b[3][j], vmap)
                    if arms is None:
                        continue
                    try:
                        q = nominate(g, root, arms)
                    except (ValueError, RuntimeError):
                        continue
                    if q is None or len(q[0]) < 2:
                        continue
                    actions, ev = q
                    proposed[i] = dict(root=dict(root, focus="exact-order"), actions=actions, evidence=ev)
                legal = mech.actor_check(native, {i: e["actions"] for i, e in proposed.items()})
                bank[part].extend(e for i, e in proposed.items() if all((i, a) in legal for a in e["actions"]))
            finally:
                native.close()
            if part == "train" and len(bank[part]) >= 80 and sum(e["evidence"]["positive"] for e in bank[part]) >= 24:
                break
        print(json.dumps(dict(part=part, replayed=counts[part], eligible=len(bank[part]))), flush=True)
    out = [x for part, n in (("train", 48), ("val", 12), ("test", 12)) for x in select(bank[part], n)]
    if len(out) < 48 or min(sum(split(x["root"]) == p for x in out) for p in ("val", "test")) < 8:
        raise ValueError("insufficient independent order roots")
    path = BASE / f"{STEM}.plan.json"
    roots = [e["root"] for e in out]
    if path.exists():
        raise ValueError("order bank already exists")
    mech.check_plan_collisions(path, roots, STAGES)
    clean_seed_guard({r["seed"] for r in roots}, own_harvest=source)
    result = dict(
        schema=SCHEMA,
        stages=STAGES,
        source_manifest=manifest_path.name,
        source_manifest_sha=sha(manifest_path),
        source_path=source.name,
        source_sha=manifest["source_sha"],
        model_sha=model_sha,
        ranker_sha=ranker_sha,
        wheel_sha=native_sha,
        exclusion_sha=excluded[3],
        reserved_discovery=sorted(DISCOVERY),
        roots=out,
        terminal_labels="none; independent terminal confirmation required",
        splits=collections.Counter(split(r) for r in roots),
        decks=collections.Counter(r["deck"] for r in roots),
        checked=counts,
    )
    validate_plan(result)
    mech.clean_plan_source(result, model_sha, ranker_sha, native_sha)
    mech.atomic(path, result)
    print(json.dumps({k: v for k, v in result.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("manifest")
    plan(q.parse_args().manifest)
