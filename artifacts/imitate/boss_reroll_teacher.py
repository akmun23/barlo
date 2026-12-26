"""Naturally legal own boss-reroll decisions with paired terminal credit."""

from __future__ import annotations

import argparse
import collections
import gzip
import json

import numpy as np
import skip_terminal_teacher as pair_teacher
import torch
from antezero_agent.env import ACTIONS, IDS
from label_journal import sha
from opus_strategic_ranker import CASH, ON_DECK
from own_terminal_teacher import BASE, Native

STEM = "boss_reroll_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
PAIR = (ACTIONS.index("SELECT_BLIND"), ACTIONS.index("REROLL_BOSS"))
STAGES = (8331, 8332)
BOSSES = {v + 1: k for k, v in IDS["blind"].items()}


def source():
    covered = set()
    for path in BASE.glob("*.plan.json"):
        if path == PLAN:
            continue
        for entry in json.loads(path.read_text()).get("roots", []):
            root = entry.get("root", entry)
            if "fingerprint" in root:
                covered.add(tuple(root["fingerprint"]))
    rows = collections.defaultdict(list)
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        for r in ep["roots"]:
            if (
                r["family"] == "blind"
                and "REROLL" in r["opportunities"]
                and r["action"] in PAIR
                and not r["picks"]
                and tuple(r["fingerprint"]) not in covered
            ):
                rows[r["seed"]].append(r)
    # Prefer the actually observed spend where available, but retain one
    # independent source seed and every deck. No outcome-based filtering.
    rng = np.random.default_rng(8330)
    return [
        max((rs[i] for i in rng.permutation(len(rs))), key=lambda r: r["action"] == PAIR[1]) for rs in rows.values()
    ]


def plan(args, meta):
    rows = source()
    valid = []
    # Bound memory; the GPU and other teacher processes stay untouched.
    for start in range(0, len(rows), 64):
        chunk = rows[start : start + 64]
        native = Native(chunk, 64)
        try:
            inds = list(range(len(chunk)))
            on = np.flatnonzero(native.reset([(j, 0) for j in inds], False))
            ok = native.verify(on, inds)
            obs, _, mask, _, _ = (a[on] for a in native.buf)
            for k, j in enumerate(inds):
                if not ok[k]:
                    raise RuntimeError("immutable root no longer verifies")
                if not mask[k, list(PAIR)].all():
                    continue
                if int(obs[k, 27]) not in BOSSES:
                    raise RuntimeError("unknown displayed boss")
                valid.append(
                    dict(chunk[j], boss=BOSSES[int(obs[k, 27])], on_deck=int(obs[k, ON_DECK]), cash=float(obs[k, CASH]))
                )
        finally:
            native.close()
    rng = np.random.default_rng(8331)
    unseen = [valid[i] for i in rng.permutation(len(valid))]
    chosen = []
    strata, deck, bosses = collections.Counter(), collections.Counter(), collections.Counter()
    while unseen and len(chosen) < args.roots:
        x = min(
            unseen,
            key=lambda r: (
                deck[r["deck"]],
                strata[r["action"], r["on_deck"] == 3, r["ante"] >= 5],
                bosses[r["boss"]],
                r["on_deck"] != 3,
            ),
        )
        unseen.remove(x)
        chosen.append(x)
        strata[x["action"], x["on_deck"] == 3, x["ante"] >= 5] += 1
        deck[x["deck"]] += 1
        bosses[x["boss"]] += 1
    # Compare actual terminal outcomes for both arms; deliberately no cheap
    # capacity gate that could discard long-term economic counterexamples.
    native = Native(chosen, args.slots)
    try:
        arms = pair_teacher.prepare(native, PAIR)
        if len(arms) != len(chosen):
            raise RuntimeError("paired legality missing")
    finally:
        native.close()
    report = dict(
        config=meta,
        source_run={"source": SOURCE.name, "sha256": sha(SOURCE)},
        source_seeds=len(rows),
        verified_legal=len(valid),
        roots=chosen,
        decks=dict(deck),
        bosses=dict(bosses),
        boss_next=sum(r["on_deck"] == 3 for r in chosen),
        incumbent=dict(collections.Counter(ACTIONS[r["action"]] for r in chosen)),
        unique_seeds=len({r["seed"] for r in chosen}),
    )
    pair_teacher.atomic_json(PLAN, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", type=int, default=96)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    args.seed = 8330
    torch.set_num_threads(2)
    meta = dict(pair_teacher.config(args), source_sha=sha(SOURCE), stages=list(STAGES), pair=list(PAIR))
    if PLAN.exists():
        report = json.loads(PLAN.read_text())
        if report["config"] != meta:
            raise RuntimeError("immutable boss reroll plan mismatch")
    else:
        report = plan(args, meta)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"}), flush=True)
    if args.run:
        pair_teacher.label(args, report, args.device, pair=PAIR, stem=STEM, stage_ids=STAGES)


if __name__ == "__main__":
    main()
