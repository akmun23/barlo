"""Natural public Blue and Purple Seal choices with independent terminal evidence."""

from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import load_policy
from label_journal import sha
from mechanic_coverage_audit import group, visible
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro

STEM = "seal_terminal_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
PLAY, DISCARD = [ACTIONS.index(x) for x in ("PLAY", "DISCARD")]
BLUE, PURPLE = 3, 4


def source(limit):
    covered = set()
    for path in BASE.glob("*.plan.json"):
        if path != PLAN:
            for e in json.loads(path.read_text()).get("roots", []):
                r = e.get("root", e)
                if "fingerprint" in r:
                    covered.add(tuple(r["fingerprint"]))
    rng = np.random.default_rng(8350)
    buckets, counts = collections.defaultdict(list), collections.Counter()
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        for r in ep["roots"]:
            if r["family"] != "hand" or tuple(r["fingerprint"]) in covered:
                continue
            if not (ACTIONS[r["action"]].startswith("PLAY") or r["action"] == DISCARD):
                continue
            key = (r["deck"], (r["ante"] - 1) // 2, r["outcome"]["won"])
            counts[key] += 1
            b = buckets[key]
            if len(b) < limit:
                b.append(r)
            else:
                j = int(rng.integers(counts[key]))
                if j < limit:
                    b[j] = r
    return [r for b in buckets.values() for r in b], sum(counts.values())


def seals(obs):
    hand = group(obs, "hand")
    return {s: {k for k, c in enumerate(hand) if c[0] and not c[7] and c[5] == s} for s in (BLUE, PURPLE)}


def nominate(native, row, j, obs, mask, spec, vmap):
    seen = seals(obs)
    if not any(seen.values()):
        return None
    # Do not infer the contents of hidden cards from the recorded state.
    if any(c[0] and c[7] for c in group(obs, "hand")):
        return None
    base = macro(row["action"], row["picks"])
    if not allowed(*base, mask, spec, vmap):
        return None
    g = mech.visible_game(native, j)
    # Native score comparisons use independent resampled worlds, not the
    # original future. The nomination score is NOT the terminal target.
    values = collections.defaultdict(list)
    for k in range(2):
        h = g.clone()
        h.resample_hidden(f"SEAL-NOM-{row['seed']}-{k}")
        for bits, gain, clear in h.exact_play_outcomes():
            picks = tuple(x for x in range(24) if bits & (1 << x))
            if allowed(PLAY, picks, mask, spec, vmap):
                values[picks].append((float(gain), bool(clear)))
    best = {}
    for picks, val in values.items():
        if len(val) != 2:
            continue
        # Preserve both behaviors even if immediate scores disagree.
        for s, slots in seen.items():
            if not slots:
                continue
            key = (s, bool(slots.intersection(picks)))
            score = (sum(x[1] for x in val), sum(x[0] for x in val), -len(picks))
            if key not in best or score > best[key][0]:
                best[key] = (score, (PLAY, picks))
    arms = [base, *(v[1] for v in best.values())]
    if seen[PURPLE] and mask[DISCARD]:
        for k, c in enumerate(group(obs, "hand")):
            if c[0] and allowed(DISCARD, (k,), mask, spec, vmap):
                arms.append((DISCARD, (k,)))
    # Discard both target and non-target controls; one representative of each
    # is enough, plus the incumbent and both score-maximizing play categories.
    out, used, discards = [], set(), set()
    for a in arms:
        key = mech.canonical(a)
        if key in used:
            continue
        if a != base and a[0] == DISCARD:
            kind = (bool(seen[BLUE].intersection(a[1])), bool(seen[PURPLE].intersection(a[1])))
            if kind in discards:
                continue
            discards.add(kind)
        used.add(key)
        out.append(a)
    return (out, seen) if len(out) > 1 else None


def check(native, rows, selected):
    tasks = [(i, a, w) for i, arms, _ in selected for a in arms for w in worlds(i, 8353, 2)]
    evidence = collections.defaultdict(list)
    for start in range(0, len(tasks), native.n):
        batch = tasks[start : start + native.n]
        active = native.reset([(i, w) for i, _, w in batch], True)
        on = np.flatnonzero(active)
        if not all(native.verify(on, [i for i, _, _ in batch])):
            raise RuntimeError("seal resampling changed public root")
        before = [collections.Counter(visible(native.buf[0][j], "consumables")) for j in on]
        capacities = [int(native.buf[0][j, 22]) for j in on]
        act = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        for j, (_, a, _) in enumerate(batch):
            act[j] = a[0]
            picks[j, : len(a[1])] = a[1]
        info = native.core.step_active(act, picks, active, *native.buf)
        for j, (i, a, w) in enumerate(batch):
            after = collections.Counter(visible(native.buf[0][j], "consumables"))
            evidence[i, a].append(
                dict(
                    world=w,
                    illegal=bool(info["illegal"][j]),
                    minted=None
                    if info["terminated"][j] or info["truncated"][j]
                    else list((after - before[j]).elements()),
                    clear=bool(info["blinds"][j]),
                    hand_score=float(info["hand_score"][j]),
                    capacity=capacities[j],
                    held=sum(before[j].values()),
                    phase=int(np.argmax(native.buf[0][j, :10])),
                    terminated=bool(info["terminated"][j]),
                    won=bool(info["won"][j]),
                )
            )
    return evidence


def plan(args):
    rows, seen = source(args.reservoir)
    scanned = len(rows)
    eligible = []
    # Only small groups of replays are retained at once; no whole-source pool.
    model = None
    for start in range(0, len(rows), args.slots):
        part = rows[start : start + args.slots]
        native = Native(part, args.slots)
        try:
            if model is None:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                vmap = model.sel_vmap.cpu().numpy()
            inds = list(range(len(part)))
            on = np.flatnonzero(native.reset([(i, 0) for i in inds], False))
            if not all(native.verify(on, inds)):
                raise RuntimeError("recorded seal root mismatch")
            for j, r in enumerate(part):
                found = nominate(native, r, j, native.buf[0][j], native.buf[2][j], native.buf[3][j], vmap)
                if found:
                    arms, ss = found
                    obs = native.buf[0][j]
                    hand = group(obs, "hand")
                    public = dict(
                        full=len(visible(obs, "consumables")) >= int(obs[22]),
                        debuffed=any(hand[z, 6] for v in ss.values() for z in v),
                        mime="j_mime" in visible(obs, "jokers"),
                    )
                    eligible.append((r, arms, ss, public))
        finally:
            native.close()
    picked, used = [], set()
    counts, decks, strata = collections.Counter(), collections.Counter(), collections.Counter()
    remain = list(eligible)
    while remain and len(picked) < args.roots:
        r, arms, ss, facts = min(
            remain,
            key=lambda x: (
                min(counts[s] for s, v in x[2].items() if v),
                min((counts[k] for k, v in x[3].items() if v), default=1000),
                decks[x[0]["deck"]],
                strata[x[0]["ante"] <= 4, x[0]["outcome"]["won"]],
            ),
        )
        picked.append((r, arms, ss, facts))
        counts.update(k for k, v in facts.items() if v)
        used.add(r["seed"])
        counts.update(s for s, v in ss.items() if v)
        decks[r["deck"]] += 1
        strata[r["ante"] <= 4, r["outcome"]["won"]] += 1
        remain = [x for x in remain if x[0]["seed"] not in used]
    rows = [r for r, _, _, _ in picked]
    native = Native(rows, args.slots)
    try:
        ev = check(native, rows, [(i, a, s) for i, (_, a, s, _) in enumerate(picked)])
        out = []
        for i, (r, arms, ss, facts) in enumerate(picked):
            good = [a for a in arms if len(ev[i, a]) == 2 and not any(x["illegal"] for x in ev[i, a])]
            if arms[0] not in good or len(good) < 2:
                continue
            out.append(
                dict(
                    root=dict(r, focus="+".join({BLUE: "blue", PURPLE: "purple"}[s] for s, v in ss.items() if v)),
                    actions=good,
                    evidence=dict(
                        seals={s: sorted(v) for s, v in ss.items()}, public=facts, arms=[ev[i, a] for a in good]
                    ),
                )
            )
    finally:
        native.close()
    report = dict(
        source_sha=sha(SOURCE),
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        roots=out,
        source_candidates=seen,
        sampled=len(eligible),
        scanned=scanned,
        selected_seals=counts,
        selected_decks=decks,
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
    if PLAN.exists():
        saved = json.loads(PLAN.read_text())
        if saved["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable seal plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 84, n)
        mech.main()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--slots", type=int, default=16)
        p.add_argument("--reservoir", type=int, default=8)
        p.add_argument("--roots", type=int, default=60)
        args = p.parse_args()
        torch.set_num_threads(1)
        plan(args)
