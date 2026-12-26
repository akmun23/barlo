"""Own Anaglyph accumulated-tag decisions; paired terminal labels, no fixed skip rule."""

from __future__ import annotations

import collections
import gzip
import json

import antezero_sim as sim
import numpy as np
import skip_terminal_teacher as skip
from antezero_agent.env import ACTIONS, IDS
from black_opening_teacher import shop_projection
from label_journal import sha
from opus_strategic_ranker import CASH, ON_DECK, SKIP_TAGS
from own_terminal_teacher import BASE, Native, worlds

STEM = "anaglyph_tag_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
SELECT, SKIP = [ACTIONS.index(x) for x in ("SELECT_BLIND", "SKIP_BLIND")]
TAGS = {v + 1: k for k, v in IDS["tag"].items()}
# public_tag_context uses native ALL_TAGS order, unlike the alphabetically
# indexed legacy flat skip-tag IDs. data_gen.rs::TagKind::Double = 17.
DOUBLE = 17


def source():
    covered = set()
    for path in BASE.glob("*.plan.json"):
        if path == PLAN:
            continue
        for e in json.loads(path.read_text()).get("roots", []):
            root = e.get("root", e)
            if "fingerprint" in root:
                covered.add(tuple(root["fingerprint"]))
    games, rows = [], []
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if ep["deck"] == "b_anaglyph" and ep["outcome"]["terminated"] and not ep["outcome"]["truncated"]:
            games.append(ep["outcome"])
            rows.extend(r for r in ep["roots"] if r["family"] == "blind")
    return games, rows, covered


def select(rows, n):
    """Balanced discovery of delayed spend vs accumulate, especially many copies."""
    cards = collections.Counter()
    strata = collections.Counter()
    used = set()
    selected = []
    rng = np.random.default_rng(8320)
    remaining = [rows[i] for i in rng.permutation(len(rows))]
    while len(selected) < n and remaining:
        r = min(
            remaining,
            key=lambda r: (
                strata[r["ante"] <= 4, r["outcome"]["won"], r["action"], r["double_count"] >= 3],
                cards[r["skip_tag"]],
                -r["double_count"],
            ),
        )
        selected.append(r)
        used.add(r["seed"])
        cards[r["skip_tag"]] += 1
        strata[r["ante"] <= 4, r["outcome"]["won"], r["action"], r["double_count"] >= 3] += 1
        remaining = [x for x in remaining if x["seed"] not in used]
    return selected


def audit(rows):
    report = {}
    for won in (True, False):
        group = [r for r in rows if r["outcome"]["won"] == won]
        report[str(won)] = {
            "roots": len(group),
            "held_double_hist": dict(collections.Counter(r["double_count"] for r in group)),
            "covered_roots": sum(r["prior_plan"] for r in group),
            "ante": {
                a: {
                    "n": len(xs),
                    "skips": sum(r["action"] == SKIP for r in xs),
                    "median_cash": float(np.median([r["cash"] for r in xs])),
                    "mean_double": float(np.mean([r["double_count"] for r in xs])),
                }
                for a in range(1, 9)
                if (xs := [r for r in group if r["ante"] == a])
            },
            "tag_with_held_double": {
                tag: {
                    "n": len(xs),
                    "skips": sum(r["action"] == SKIP for r in xs),
                    "mean_double": float(np.mean([r["double_count"] for r in xs])),
                }
                for tag in TAGS.values()
                if (xs := [r for r in group if r["tag_name"] == tag and r["double_count"]])
            },
        }
    return report


def plan(args, meta):
    games, rows, covered = source()
    native = Native(rows, args.slots)
    valid = []
    try:
        for i in range(0, len(rows), native.n):
            inds = list(range(i, min(i + native.n, len(rows))))
            on = np.flatnonzero(native.reset([(j, 0) for j in inds], False))
            checks = native.verify(on, inds)
            obs, _, mask, _, _ = (a[on] for a in native.buf)
            tc = np.asarray(native.core.tag_contexts(on.tolist()))
            if tc.shape != (len(on), 96):
                raise RuntimeError("native tag contract changed")
            for k, j in enumerate(inds):
                if not checks[k]:
                    raise RuntimeError(f"own recorded root {j} no longer verifies")
                if not mask[k, [SELECT, SKIP]].all() or rows[j]["action"] not in (SELECT, SKIP):
                    continue
                blind = int(obs[k, ON_DECK]) - 1
                tag = int(obs[k, SKIP_TAGS + blind])
                double = int(tc[k, 24 + DOUBLE])
                flat_double = int((obs[k, 7830:7854:2] == IDS["tag"]["tag_double"] + 1).sum())
                held = int(tc[k, 24:72].sum())
                if held <= 12 and flat_double != double + int(tc[k, 48 + DOUBLE]):
                    raise RuntimeError("native Double Tag sidecar disagrees with public flat tags")
                if blind not in (0, 1) or tag not in TAGS:
                    raise RuntimeError("invalid native skip root")
                valid.append(
                    dict(
                        rows[j],
                        skip_tag=tag,
                        skip_blind=blind,
                        tag_name=TAGS[tag],
                        double_count=double,
                        cash=float(obs[k, CASH]),
                        tag_context=tc[k].tolist(),
                        prior_plan=tuple(rows[j]["fingerprint"]) in covered,
                    )
                )
    finally:
        native.close()
    selected = select([r for r in valid if r["double_count"] and not r["prior_plan"]], args.roots)
    native = Native(selected, args.slots)
    try:
        for i in range(0, len(selected), native.n):
            inds = list(range(i, min(i + native.n, len(selected))))
            on = np.flatnonzero(native.reset([(j, 0) for j in inds], False))
            if not all(native.verify(on, inds)):
                raise RuntimeError("selected root mismatch")
            caps = native.core.budget_previews(on.tolist(), [[["select"], ["skip"]] for _ in on], 8)
            for k, j in enumerate(inds):
                g = sim.Game("TAGPLAN", "b_anaglyph", 8)
                g.load_state(native.pool._p.state_json(native.ids[j]))
                selected[j]["budget"] = caps[k]
                selected[j]["shop_projection"] = shop_projection(g, j + 1000, args.shop_worlds)
    finally:
        native.close()
    report = dict(
        config=meta,
        source_run={"source": SOURCE.name, "sha256": sha(SOURCE)},
        games=len(games),
        wins=sum(g["won"] for g in games),
        verified_blind_roots=len(rows),
        eligible_skip_roots=len(valid),
        summary=audit(valid),
        roots=selected,
        unique_seeds=len({r["seed"] for r in selected}),
    )
    skip.atomic_json(PLAN, report)
    return report


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--roots", type=int, default=72)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--shop-worlds", type=int, default=3)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    args.seed = 8320
    meta = dict(skip.config(args), source_sha=sha(SOURCE), shop_worlds=args.shop_worlds, stages=[8321, 8322])
    if PLAN.exists():
        report = json.loads(PLAN.read_text())
        if report["config"] != meta:
            raise RuntimeError("immutable Anaglyph plan mismatch")
    else:
        report = plan(args, meta)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"}), flush=True)
    if args.run:
        skip.STEM = STEM
        skip.worlds = lambda i, stage, n: worlds(i, stage + 41, n)
        skip.label(args, report, args.device)


if __name__ == "__main__":
    main()
