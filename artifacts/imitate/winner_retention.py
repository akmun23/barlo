"""Balanced natural own-winner retention controls, independent of teacher roots."""

from __future__ import annotations

import collections
import gzip
import json
import sqlite3
from pathlib import Path

import antezero_sim as sim
import experiment_multihorizon as mh
import numpy as np
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv
from label_journal import sha
from mechanic_terminal_teacher import atomic
from own_terminal_teacher import BASE, MODEL, Native
from train_blind_preferences import macro

PLAN = BASE / "winner_retention.plan.json"
V8 = "9f66efff043f38844f8f8c009b3bce8c9e888c8df2abdd65be89510eeaa3ebfe"
V4 = "117bb53cfcaa180d434290ca0d2ba0898b8f92a781282cae3001e347e1d31ff5"


def manifest_for(native_sha):
    if native_sha == V8:
        return PLAN
    if native_sha == V4:
        return BASE / f"winner_retention.{native_sha}.plan.json"
    return None


SOURCES = (
    "overnight_coverage.jsonl.gz",
    "own_risk_harvest_extended.jsonl.gz",
    "own_risk_harvest.jsonl.gz",
    "own_risk_harvest_weak.jsonl.gz",
    "rescue_disagreement.jsonl.gz",
    "own_harvest_69000.jsonl.gz",
)


def game_keys(root):
    from own_unified_preferences import seed_group

    return {seed_group(root), str(root["seed"])}


def winner(ep):
    end = ep.get("outcome", {})
    return end.get("terminated") is True and end.get("won") is True and not end.get("truncated", False)


def family(action):
    name = ACTIONS[action]
    if name.startswith(("REORDER", "SORT")):
        return "order"
    if name.startswith(("USE_CONS", "BUY_USE")):
        return "use"
    if name.startswith(("PLAY", "DISCARD")):
        return "hand"
    if name in ("SELECT_BLIND", "SKIP_BLIND", "REROLL_BOSS"):
        return "blind"
    if name.startswith("PICK_") or name == "SKIP_PACK":
        return "pack"
    if name.startswith(("BUY_", "OPEN_", "SELL_", "REDEEM_")) or name in ("END_SHOP", "REROLL"):
        return "shop"
    return None


def held_groups():
    """Only panel identities, never evaluated wins/losses or policy results."""
    meta = []
    for path in [*BASE.glob("fresh_*.json"), *BASE.glob("paired_fp32_*.json")]:
        d = json.loads(path.read_text()).get("meta")
        if d and "seed_base" in d and "games" in d:
            meta.append(d)
    db = BASE / "paired_fp32_eval.sqlite3"
    if db.is_file():
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            meta.extend(json.loads(row[0]) for row in conn.execute("select metadata from panels"))
    seeds = set()
    for d in meta:
        decks = len(d.get("decks", DECKS)) if not d.get("deck") else 1
        seeds.update(range(d["seed_base"], d["seed_base"] + (d["games"] + decks - 1) // decks))
    # Ask the frozen native actor for the public seed header, not a guessed
    # mapping or hidden state. This catches canonical aliases across indices.
    groups = {str(seed) for seed in seeds}
    env = BalatroVecEnv(64, threads=2, **{**mh.options(), "record": True})
    try:
        values = sorted(seeds)
        buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
        for start in range(0, len(values), 64):
            batch = values[start : start + 64]
            ns = len(batch)
            active = np.zeros(64, np.uint8)
            ix = np.zeros(64, np.uint64)
            active[:ns] = 1
            ix[:ns] = batch
            env._core.reset_active(ix, active, *buf)
            groups.update(x.splitlines()[0].split()[1] for x in env._core.recorded_scripts(list(range(ns))))
    finally:
        env.close()
    return groups


def excluded_groups(manifest=PLAN):
    from own_unified_preferences import STEMS

    groups = held_groups()
    for path in [*BASE.glob("*.plan.json"), *(BASE / f"{stem}.json" for stem in STEMS)]:
        if path == manifest or not path.is_file():
            continue
        data = json.loads(path.read_text())
        for entry in data.get("roots", []) if isinstance(data, dict) else data:
            r = entry.get("root", entry)
            if "script" in r and "seed" in r:
                groups.update(game_keys(r))
    return groups


def catalog(excluded):
    from own_unified_preferences import seed_group, split

    seen = set()
    for name in SOURCES:
        path = BASE / name
        if not path.is_file():
            continue
        with gzip.open(path, "rt") as f:
            for ep_idx, line in enumerate(f):
                ep = json.loads(line)
                if not winner(ep):
                    continue
                for j, r in enumerate(ep.get("roots", [])):
                    if not all(k in r for k in ("script", "fingerprint", "deck", "seed", "ante", "action", "picks")):
                        continue
                    kind = family(r["action"])
                    keys = game_keys(r)
                    if kind is None or keys & excluded or not 1 <= r["ante"] <= 8:
                        continue
                    # A cheap locator, rather than retaining tens of thousands
                    # of large public scripts in RAM.
                    group = seed_group(r)
                    identity = (group, r["deck"], r["ante"], kind)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    yield dict(
                        source=name,
                        episode=ep_idx,
                        index=j,
                        group=group,
                        number=str(r["seed"]),
                        deck=r["deck"],
                        ante=r["ante"],
                        family=kind,
                        part=split(r),
                        phase=r.get("family", "?"),
                        action=ACTIONS[r["action"]],
                    )


def balanced(catalogue, quotas):
    """Fixed source-seed splits, balanced marginal deck/ante/action coverage."""
    chosen, used = [], set()
    for part, quota in quotas.items():
        buckets = collections.defaultdict(collections.deque)
        for e in catalogue:
            if e["part"] == part:
                buckets[e["deck"], e["ante"], e["family"]].append(e)
        counts = collections.Counter()
        for _ in range(quota):
            for k, entries in list(buckets.items()):
                while entries and {entries[0]["group"], entries[0]["number"]} & used:
                    entries.popleft()
                if not entries:
                    del buckets[k]
            if not buckets:
                break

            def priority(k):
                d, a, f = k
                return (counts["deck", d], counts["family", f], counts["ante", a], counts[k], len(buckets[k]), k)

            key = min(buckets, key=priority)
            e = buckets[key].popleft()
            chosen.append(e)
            used.update((e["group"], e["number"]))
            counts["deck", key[0]] += 1
            counts["ante", key[1]] += 1
            counts["family", key[2]] += 1
            counts[key] += 1
    return chosen


def materialize(entries):
    """Reconstruct exact recorded actions from hashed natural winner sources."""
    by_file = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in entries:
        if e["source"] not in SOURCES:
            raise ValueError("unapproved control source")
        by_file[e["source"]][e["episode"]].append(e)
    count = 0
    for name, requested in by_file.items():
        with gzip.open(BASE / name, "rt") as f:
            for i, line in enumerate(f):
                if i not in requested:
                    continue
                ep = json.loads(line)
                if not winner(ep):
                    raise ValueError("retention source is not a recorded complete winner")
                for e in requested[i]:
                    r = ep["roots"][e["index"]]
                    if "root" in e and e["root"] != r:
                        raise ValueError("retention root differs from its natural source")
                    if (
                        r["deck"] != e["deck"]
                        or r["ante"] != e["ante"]
                        or str(r["seed"]) != e["number"]
                        or e["group"] not in game_keys(r)
                        or family(r["action"]) != e["family"]
                        or ACTIONS[r["action"]] != e["action"]
                        or ep.get("final_script")
                        and not ep["final_script"].startswith(r["script"])
                    ):
                        raise ValueError("retention locator identity mismatch")
                    e["root"] = r
                    e["full_script_recorded"] = bool(ep.get("final_script"))
                    count += 1
                if count == len(entries):
                    break
    if count != len(entries):
        raise ValueError("missing own source controls")


def native_valid(entries):
    native = Native([e["root"] for e in entries], 64)
    good = []
    rejected = collections.Counter()
    try:
        for start in range(0, len(entries), native.n):
            inds = [i for i in range(start, min(start + native.n, len(entries))) if native.ids[i] >= 0]
            rejected["unreplayable"] += min(native.n, len(entries) - start) - len(inds)
            if not inds:
                continue
            active = native.reset([(i, 0) for i in inds], False)
            on, _, c = native.input_rows(active)
            checked = native.verify(on, inds)
            active = native.reset([(i, 98_200_000_000 + i) for i in inds], True)
            on, b, cc = native.input_rows(active)
            checked2 = native.verify(on, inds)
            act = np.full(native.n, -1, np.int32)
            picks = np.full((native.n, 5), -1, np.int32)
            for k, i in enumerate(inds):
                r = entries[i]["root"]
                a, p = macro(r["action"], r["picks"])
                reason = (
                    "fingerprint_mismatch"
                    if not checked[k]
                    else "reseed_fingerprint_mismatch"
                    if not checked2[k]
                    else "masked_actor"
                    if not b[2][k, a]
                    else "reseed_feature_mismatch"
                    if not all(np.array_equal(x[k], y[k]) for x, y in zip(c, cc, strict=True))
                    else None
                )
                if reason is not None:
                    rejected[reason] += 1
                    active[k] = 0
                    continue
                act[k] = a
                picks[k, : len(p)] = p
            info = native.core.step_active(act, picks, active, *native.buf)
            rejected["illegal_actor"] += int(np.sum(active & info["illegal"]))
            good.extend(entries[inds[k]] for k in np.flatnonzero(active & ~info["illegal"]))
    finally:
        native.close()
    assert len(good) + sum(rejected.values()) == len(entries)
    return good, dict(rejected)


def summary(entries):
    return dict(
        roots=len(entries),
        splits=dict(collections.Counter(e["part"] for e in entries)),
        decks=dict(collections.Counter(e["deck"] for e in entries)),
        antes=dict(collections.Counter(e["ante"] for e in entries)),
        families=dict(collections.Counter(e["family"] for e in entries)),
        phases=dict(collections.Counter(e["phase"] for e in entries)),
        sources=dict(collections.Counter(e["source"] for e in entries)),
        full_script_recorded=sum(e["full_script_recorded"] for e in entries),
        by_split={
            p: dict(collections.Counter(e["family"] for e in entries if e["part"] == p))
            for p in ("train", "val", "test")
        },
    )


def load_verified_controls(model_sha, native_sha, excluded=frozenset()):
    from own_unified_preferences import seed_group, split

    manifest = manifest_for(native_sha)
    if manifest is None or sha(next(Path(sim.__file__).parent.glob("*.so"))) != native_sha:
        return [], {"status": "different_model_or_native"}
    if not manifest.is_file():
        return [], {"status": "missing"}
    plan = json.loads(manifest.read_text())
    if plan["model_sha"] != model_sha or plan["wheel_sha"] != native_sha:
        return [], {"status": "different_model_or_native"}
    for source, digest in plan["source_sha"].items():
        if source not in SOURCES or sha(BASE / source) != digest:
            raise RuntimeError("retention source changed")
    used = set()
    entries = []
    excluded = set(excluded) | excluded_groups(manifest)
    for e in plan["roots"]:
        r = e["root"]
        keys = game_keys(r)
        if e["group"] != seed_group(r) or e["part"] != split(r) or keys & used:
            raise RuntimeError("retention seed split or duplicate invalid")
        used.update(keys)
        if not keys & excluded:
            entries.append(e)
    materialize(entries)
    return [e["root"] for e in entries], summary(entries) | {"status": "verified", "manifest_sha": sha(manifest)}


def plan():
    wheel_sha = sha(next(Path(sim.__file__).parent.glob("*.so")))
    manifest = manifest_for(wheel_sha)
    if manifest is None:
        raise ValueError("unqualified retention native wheel")
    if manifest.exists():
        raise FileExistsError("immutable retention control plan already exists")
    catalogue = list(catalog(excluded_groups(manifest)))
    candidates = balanced(catalogue, {"train": 378, "val": 81, "test": 81})
    materialize(candidates)
    verified, rejected = native_valid(candidates)
    prior = excluded_groups(manifest)
    still_valid = [e for e in verified if not game_keys(e["root"]) & prior]
    selected = balanced(still_valid, {"train": 315, "val": 68, "test": 67})
    report = dict(
        roots=selected,
        source_sha={s: sha(BASE / s) for s in sorted({e["source"] for e in selected})},
        model_sha=sha(MODEL),
        wheel_sha=wheel_sha,
        catalogue=len(catalogue),
        attempted=len(candidates),
        native_verified=len(verified),
        native_rejections=rejected,
        new_overlap=len(verified) - len(still_valid),
    )
    coverage = summary(selected)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"} | coverage), flush=True)
    # A sparse exact-native bank is not a substitute for balanced retention.
    if (
        len(coverage["decks"]) < 15
        or len(coverage["antes"]) < 8
        or any(
            min(coverage["by_split"][part].get(f, 0) for f in ("shop", "pack", "order", "use", "hand", "blind")) < 5
            for part in ("train", "val", "test")
        )
    ):
        raise RuntimeError("insufficient independent exact-native retention coverage")
    atomic(manifest, report)


if __name__ == "__main__":
    plan()
