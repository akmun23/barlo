"""Teach conditional public shop decisions, not credit for a nominated plan's first move.

Input is the frozen short-horizon two-action audit, one JSON object per line.
Its next-blind projections are diagnostic only. Every disagreeing intermediate
root receives both actual incumbent and intended follow-up terminal labels.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from blind_ranker import BlindRanker
from computed import load_policy
from label_journal import run_batched, sha
from mechanic_terminal_teacher import actor_check, atomic, from_native
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from train_blind_preferences import canonical, macro

STEM = "shop_joint_followup_teacher"
PLAN = BASE / f"{STEM}.plan.json"
NOMINATIONS = BASE / f"{STEM}.nominations.jsonl"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
STAGES = (8370, 8371)


def actor_arm(code):
    p = code.split()
    arm = macro(ACTIONS.index(f"REDEEM_{p[1]}"), ()) if p[0] == "redeem" else from_native(code)
    if arm is None:
        raise ValueError(f"unsupported deterministic macro: {code}")
    return arm


def append_action(root, code, fp):
    words = code.split()
    if words[0] == "sell_consumable":
        words[0] = "sell_cons"
    if words[0] in ("use", "buy_use", "pick"):
        mask = int(words.pop())
        words.extend(str(i) for i in range(24) if mask & (1 << i))
    return dict(root, script=root["script"].rstrip() + "\n" + " ".join(words) + "\n", fingerprint=list(map(int, fp)))


def meta():
    return dict(
        source_sha=sha(SOURCE),
        nominations_sha=sha(NOMINATIONS),
        model_sha=sha(MODEL),
        ranker_sha=sha(RANKER),
        wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
        stages=list(STAGES),
        mode="cpu-fp32",
    )


def source_rows(nominations):
    keys = [(x["seed"], x["deck"], x["ante"]) for x in nominations]
    if len(set(keys)) != len(keys) or len({k[0] for k in keys}) != len(keys):
        raise ValueError("duplicate source game in nominations")
    requested = set(keys)
    bank = {}
    with gzip.open(SOURCE, "rt") as f:
        for line in f:
            ep = json.loads(line)
            if ep["outcome"]["won"] or not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
                continue
            for row in ep["roots"]:
                key = (row["seed"], row["deck"], row["ante"])
                if key in requested and row["family"] == "shop":
                    # The audit nominated the first natural shop root per ante.
                    bank.setdefault(key, row)
    return [bank[k] for k in keys]


def digest(rows):
    h = hashlib.sha256()
    for arr in rows:
        a = np.ascontiguousarray(arr)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_actor(native):
    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
    model.eval_fp32 = True
    model.eval()
    return model, BlindRanker(str(RANKER))


@torch.no_grad()
def build(nominations):
    rows = source_rows(nominations)
    n = len(rows)
    native = Native(rows, n)
    try:
        model, ranker = load_actor(native)
        vmap = model.sel_vmap.cpu().numpy()
        live = native.reset([(i, 0) for i in range(n)], False)
        on, b, _ = native.input_rows(live)
        if not all(native.verify(on, list(range(n)))):
            raise RuntimeError("original root fingerprint mismatch")
        first = [actor_arm(x["plan"][0]) for x in nominations]
        second = [actor_arm(x["plan"][1]) for x in nominations]
        acts = np.full(n, -1, np.int32)
        picks = np.full((n, 5), -1, np.int32)
        for i, a in enumerate(first):
            if not allowed(*a, b[2][i], b[3][i], vmap):
                raise RuntimeError("first macro illegal")
            acts[i] = a[0]
            picks[i, : len(a[1])] = a[1]
        result = native.core.step_active(acts, picks, live, *native.buf)
        if np.any(result["illegal"] | result["terminated"] | result["truncated"]):
            raise RuntimeError("first macro did not produce live intermediate root")
        on, b, c = native.input_rows(live)
        fps = native.core.policy_fingerprints(on.astype(np.int64), *native.buf)
        decks = [DECKS.index(rows[i]["deck"]) for i in on]
        aa, pp = ranker.act(model, torch.device("cpu"), *b, c, decks)
        records = []
        for j, i in enumerate(on):
            base, intended = macro(aa[j], pp[j][pp[j] >= 0]), second[i]
            if not all(allowed(*a, b[2][j], b[3][j], vmap) for a in (base, intended)):
                raise RuntimeError("follow-up macro illegal")
            root = append_action(rows[i], nominations[i]["plan"][0], fps[j])
            root.update(action=base[0], picks=list(base[1]), focus="joint_shop_followup")
            records.append(
                dict(
                    root=root,
                    actions=[base, intended],
                    source_fingerprint=rows[i]["fingerprint"],
                    public_sha=digest(z[j] for z in [*b, *c]),
                    diagnostic=nominations[i],
                )
            )
    finally:
        native.close()
    # Even agreeing controls must replay exactly before exclusion.
    checked = Native([r["root"] for r in records], n)
    try:
        validate(checked, records, model)
    finally:
        checked.close()
    disagreeing = [r for r in records if canonical(r["actions"][0]) != canonical(r["actions"][1])]
    return dict(config=meta(), examined=n, agreeing=n - len(disagreeing), roots=disagreeing)


def validate(native, records, model):
    arms = {}
    for start in range(0, len(records), native.n):
        inds = list(range(start, min(start + native.n, len(records))))
        live = native.reset([(i, 0) for i in inds], False)
        on, b, c = native.input_rows(live)
        if not all(native.verify(on, inds)):
            raise RuntimeError("intermediate root fingerprint mismatch")
        for j, i in enumerate(inds):
            if digest(z[j] for z in [*b, *c]) != records[i]["public_sha"]:
                raise RuntimeError("intermediate computed replay mismatch")
            native.public_computed[i] = tuple(z[j].copy() for z in c)
            arms[i] = list(dict.fromkeys(macro(*a) for a in records[i]["actions"]))
    if actor_check(native, arms) != {(i, a) for i, cs in arms.items() for a in cs}:
        raise RuntimeError("native macro execution mismatch")
    return arms


def grade(native, model, records, arms, args):
    dev = torch.device("cpu")
    results = []
    for suffix, stage, count in zip(("discovery", "confirm"), STAGES, (args.discovery, args.confirm), strict=True):
        values = run_batched(
            STEM + "-" + suffix,
            native,
            model,
            dev,
            [(i, a, w) for i, cs in arms.items() for w in worlds(i, stage, count) for a in cs],
            "grade",
            MODEL,
            RANKER,
        )
        results.append({i: [score(values, i, a, worlds(i, stage, count)) for a in cs] for i, cs in arms.items()})
    reports = [
        dict(
            root_index=i,
            root=r["root"],
            actions=arms[i],
            discovery=results[0][i],
            seeds=worlds(i, STAGES[0], args.discovery),
            confirmation_actions=arms[i],
            confirmation=results[1][i],
            confirmation_seeds=worlds(i, STAGES[1], args.confirm),
        )
        for i, r in enumerate(records)
    ]
    atomic(BASE / f"{STEM}.json", dict(config=meta(), plan_sha=sha(PLAN), roots=reports))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=24)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--run", action="store_true", help="execute CPU FP32 terminal labels; default only verifies plan")
    args = p.parse_args()
    if min(args.slots, args.discovery, args.confirm) < 1 or max(args.discovery, args.confirm) > 99:
        p.error("positive slots and 1–99 worlds per stage required")
    torch.set_num_threads(2)
    if not PLAN.exists():
        plan = build([json.loads(line) for line in NOMINATIONS.read_text().splitlines() if line.strip()])
        atomic(PLAN, plan)
    plan = json.loads(PLAN.read_text())
    if plan["config"] != meta():
        raise RuntimeError("immutable plan has different source, actor, ranker, or native wheel")
    records = plan["roots"]
    native = Native([r["root"] for r in records], args.slots)
    try:
        model, native.ranker = load_actor(native)
        arms = validate(native, records, model)
        print(
            json.dumps(
                dict(
                    examined=plan["examined"],
                    agreeing=plan["agreeing"],
                    eligible=len(records),
                    arms=sum(map(len, arms.values())),
                    plan_sha=sha(PLAN),
                )
            ),
            flush=True,
        )
        if args.run:
            grade(native, model, records, arms, args)
    finally:
        native.close()


if __name__ == "__main__":
    main()
