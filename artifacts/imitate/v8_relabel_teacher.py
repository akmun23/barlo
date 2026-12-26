"""Regrade old own-policy nominations on exact V8 public roots, never old labels."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
from label_journal import sha
from own_terminal_teacher import BASE, MODEL, Native, worlds
from own_unified_preferences import Provenance, arm, paired, seed_group, terminal
from train_blind_preferences import canonical

STEM = "v8_relabel_teacher"
PLAN = BASE / f"{STEM}.plan.json"
OLD = {
    "coverage_teacher": "117bb53cfcaa180d434290ca0d2ba0898b8f92a781282cae3001e347e1d31ff5",
    "consumable_terminal_teacher": "94e900c2035d948be0ca34be4e2b5799a512f1262b6d12067ffadc49ca96211e",
}
WEAK = ("b_black", "b_nebula", "b_plasma", "b_painted")


def prior_roots():
    seeds, fingerprints = set(), set()
    for path in BASE.glob("*.plan.json"):
        if path in {PLAN, *(BASE / f"{stem}.plan.json" for stem in OLD)}:
            continue
        for entry in json.loads(path.read_text()).get("roots", []):
            root = entry.get("root", entry)
            if "fingerprint" in root and "script" in root:
                seeds.add(seed_group(root))
                fingerprints.add(tuple(root["fingerprint"]))
                seeds.add(str(root["seed"]))
    return seeds, fingerprints


def nominations():
    seeds_seen, fps_seen = prior_roots()
    proof = Provenance(sha(MODEL), "", sha(mech.RANKER), OLD.values())
    counts = collections.Counter()
    rows, arms = [], {}
    old_worlds = set()
    try:
        for stem, old_sha in OLD.items():
            report = json.loads((BASE / f"{stem}.json").read_text())
            for r in report["roots"]:
                root = r["root"]
                actions, vals, seeds = terminal(stem, r)
                old_worlds.update(seeds or ())
                old_worlds.update(r.get("seeds", ()))
                if not seeds or set(seeds) & set(r.get("seeds", ())):
                    counts["nonindependent"] += 1
                    continue
                tag = proof.label(stem, report, r, actions, vals, seeds)
                if not tag.startswith("verified:") or not tag.endswith(old_sha):
                    counts["unverified"] += 1
                    continue
                if (
                    seed_group(root) in seeds_seen
                    or str(root["seed"]) in seeds_seen
                    or tuple(root["fingerprint"]) in fps_seen
                ):
                    counts["prior_overlap"] += 1
                    continue
                base = arm(actions[0])
                if base != arm([root["action"], root["picks"]]):
                    counts["base_mismatch"] += 1
                    continue
                candidates = []
                for action, v in zip(actions[1:], vals[1:], strict=True):
                    alt = arm(action)
                    stat = paired(vals[0], v)
                    if stat is None or canonical(base) == canonical(alt):
                        continue
                    g, h, n, w = stat
                    if w >= 0.07 and abs(g - h) >= 3:
                        kind = "positive" if g > h else "adverse"
                    elif g == h:
                        kind = "tie"
                    else:
                        continue
                    candidates.append((kind, w, alt, g, h, n))
                if not candidates:
                    counts["no_nomination"] += 1
                    continue
                i = len(rows)
                rows.append(dict(root, focus="cross_version_relabel"))
                arms[i] = (base, candidates, stem, old_sha)
                counts["nominated_roots"] += 1
    finally:
        proof.close()
    return rows, arms, old_worlds, counts


def select(rows, choices, limit=56):
    # Explicit controls, weak deck/ante priority, round-robin family diversity.
    # A source RNG lineage may appear once even across different decks.
    out, used = [], set()
    buckets = collections.defaultdict(list)
    for i, base, candidate, stem, old_sha in choices:
        kind, w, alt, g, h, n = candidate
        r = rows[i]
        key = (kind, r["deck"], r["ante"], r["family"])
        buckets[key].append((i, base, candidate, stem, old_sha))
    for bucket in buckets.values():
        bucket.sort(key=lambda x: (x[2][1], -x[0]), reverse=True)
    for kind, quota in (("positive", 36), ("adverse", 12), ("tie", 8)):
        keys = sorted(
            (k for k in buckets if k[0] == kind),
            key=lambda k: (k[1] not in WEAK, k[2] not in (3, 4, 5, 6), k[1:]),
        )
        added = 0
        while keys and added < quota and len(out) < limit:
            for k in list(keys):
                while buckets[k]:
                    choice = buckets[k].pop(0)
                    r = rows[choice[0]]
                    identities = {seed_group(r), str(r["seed"])}
                    if identities & used:
                        continue
                    used.update(identities)
                    out.append(choice)
                    added += 1
                    break
                else:
                    keys.remove(k)
                if added == quota or len(out) == limit:
                    break
    return out


def plan():
    rows, arms, old_worlds, counts = nominations()
    native = Native(rows, 64)
    try:
        qualified = []
        for start in range(0, len(rows), native.n):
            inds = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
            if not inds:
                continue
            active = native.reset([(i, 0) for i in inds], False)
            on = np.flatnonzero(active)
            for i, valid in zip(inds, native.verify(on, inds), strict=True):
                counts["fingerprint_verified" if valid else "fingerprint_mismatch"] += 1
                if valid:
                    qualified.append(i)
        counts["unreplayable"] = len(rows) - counts["fingerprint_verified"] - counts["fingerprint_mismatch"]
        good = mech.actor_check(
            native,
            {i: list(dict.fromkeys([arms[i][0], *(c[2] for c in arms[i][1])])) for i in qualified},
        )
        choices = [
            (i, base, c, stem, old_sha)
            for i in qualified
            for base, candidates, stem, old_sha in [arms[i]]
            for c in candidates
            if (i, base) in good and (i, c[2]) in good
        ]
        counts["eligible_roots"] = len({c[0] for c in choices})
        selected = select(rows, choices)
        out = []
        for i, base, c, stem, old_sha in selected:
            kind, _, alt, g, h, n = c
            out.append(
                dict(
                    root=rows[i],
                    actions=[base, alt],
                    evidence=dict(
                        source=stem,
                        source_native=old_sha,
                        nomination=kind,
                        old_paired_counts=[g, h, n],
                        old_counts_not_labels=True,
                    ),
                )
            )
        for i, root in enumerate(out):
            actual_worlds = set(worlds(i, 8380, 100)) | set(worlds(i, 8381, 100))
            if actual_worlds & (old_worlds | {root["root"]["seed"]}):
                raise RuntimeError("nonindependent new worlds")
    finally:
        native.close()
    report = dict(
        source_sha={s: sha(BASE / f"{s}.json") for s in OLD},
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        counts=dict(counts),
        roots=out,
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {
                **counts,
                "roots": len(out),
                "arms": 2 * len(out),
                "nomination": collections.Counter(r["evidence"]["nomination"] for r in out),
                "decks": collections.Counter(r["root"]["deck"] for r in out),
                "antes": collections.Counter(r["root"]["ante"] for r in out),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        saved = json.loads(PLAN.read_text())
        if saved["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable relabel plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 110, n)
        mech.main()
