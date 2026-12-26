"""Resumable own terminal teacher for under-covered observable mechanics.

Every nomination starts from a fingerprint-verified own root. Enumerate
all distinct Joker orders when <=5, all first/second placements otherwise;
enumerate legal spectral target masks and one-card discards. Short native
paired score/cash/build probes nominate candidates and adverse controls;
only independent full-game native terminal outcomes become labels.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import hashlib
import itertools
import json
import math
import sqlite3
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from blind_ranker import BlindRanker
from computed import greedy, load_policy
from imitate import cool
from label_journal import JOURNAL, encode, journal_version, run_batched, sha, signature
from mechanic_coverage_audit import SPECTRALS, family, group, touched_item
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from puzzle_order_compute import hand_plan
from train_blind_preferences import canonical, macro

STEM = "mechanic_terminal_teacher"
PLAN = BASE / f"{STEM}.plan.json"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
SOURCE = BASE / "mechanic_coverage_audit.json"
REORDER = ACTIONS.index("REORDER_JOKERS")
DISCARD = ACTIONS.index("DISCARD")


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def ordered_moves(n, picks):
    current = list(range(n))
    seq = []
    for to, slot in enumerate(picks):
        at = current.index(slot)
        if at != to:
            seq.append(f"move_joker {at} {to}")
            current.insert(to, current.pop(at))
    return seq, tuple(current)


def reorder_arms(obs, mask, spec, vmap):
    if not mask[REORDER]:
        return []
    lo, hi, bits = map(int, spec[vmap[REORDER]])
    cards = [i for i in range(20) if bits & (1 << i)]
    n = len(cards)
    if n < 2:
        return []
    # In the common <=5 case, every permutation of the whole visible row
    # is achievable by its shortest legal prefix. For long rows enumerate
    # all legal one/two-front placements and all full reversal controls.
    sizes = range(max(1, lo), min(hi, n, 5) + 1) if n <= 5 else range(max(1, lo), min(hi, 2) + 1)
    # If min picks is >2 on a long row, retain each pair then fill remaining
    # selected prefixes in visible order; still enumerate every first pair.
    if n > 5 and lo > 2:
        orders = (p + tuple(x for x in cards if x not in p)[: lo - 2] for p in itertools.permutations(cards, 2))
    else:
        orders = (p for k in sizes for p in itertools.permutations(cards, k))
    seen = set()
    out = []
    for p in orders:
        if not allowed(REORDER, p, mask, spec, vmap):
            continue
        _, final = ordered_moves(int(obs[7855]), p)
        if final not in seen:
            seen.add(final)
            out.append((REORDER, p))
    rev = tuple(reversed(cards))[: min(hi, 5)]
    if allowed(REORDER, rev, mask, spec, vmap) and ordered_moves(int(obs[7855]), rev)[1] not in seen:
        out.append((REORDER, rev))
    return out


def from_native(code):
    p = code.split()
    cmd = p[0]
    if cmd == "discard":
        return macro(DISCARD, tuple(i for i in range(24) if int(p[1]) & (1 << i)))
    if cmd in ("use", "buy", "buy_use", "pick", "sell_consumable", "sell_joker"):
        prefix = {
            "use": "USE_CONS",
            "buy": "BUY",
            "buy_use": "BUY_USE",
            "pick": "PICK",
            "sell_consumable": "SELL_CONS",
            "sell_joker": "SELL_JOKER",
        }[cmd]
        name = f"{prefix}_{p[1]}"
        if name not in ACTIONS:
            return None
        bits = int(p[2]) if len(p) > 2 else 0
        return macro(ACTIONS.index(name), tuple(i for i in range(24) if bits & (1 << i)))
    return None


def commands(arm, n):
    act, picks = arm
    name = ACTIONS[act]
    if family(name) == "REORDER":
        return ordered_moves(n, picks)[0]
    if name.startswith("PLAY"):
        hm, mask = hand_plan(picks)
        return [*(f"move_hand {a} {b}" for a, b in hm), f"play {mask}"]
    if name == "DISCARD":
        return [f"discard {sum(1 << x for x in picks)}"]
    for prefix, verb in (
        ("USE_CONS_", "use"),
        ("PICK_", "pick"),
        ("BUY_USE_", "buy_use"),
        ("BUY_", "buy"),
        ("SELL_CONS_", "sell_consumable"),
        ("SELL_JOKER_", "sell_joker"),
    ):
        if name.startswith(prefix):
            slot = int(name[len(prefix) :])
            if verb in ("use", "pick", "buy_use"):
                return [f"{verb} {slot} {sum(1 << x for x in picks)}"]
            return [f"{verb} {slot}"]
    return [
        {
            "SELECT_BLIND": "select",
            "SKIP_BLIND": "skip",
            "END_SHOP": "end_shop",
            "SKIP_PACK": "skip_pack",
            "CASH_OUT": "cash_out",
        }.get(name)
    ]


def visible_game(native, i):
    # The opaque state is passed only into the native simulator, never opened
    # or inspected. Candidate generation is from verified public observations.
    g = sim.Game("CURR", native.rows[i]["deck"], 8)
    g.load_state(native.pool._p.state_json(native.ids[i]))
    return g


def nominate(g, arm, n, world):
    h = g.clone()
    h.resample_hidden(world)
    try:
        for code in commands(arm, n):
            if code is None:
                return None
            h.step(code)
        # Pack/shop nominations test the same first encountered blind; this
        # deliberately ignores future shop choices and is NOT the final label.
        for _ in range(6):
            if h.phase == "round" or h.is_terminal():
                break
            legal = set(h.legal_codes())
            cmd = next((c for c in ("skip_pack", "cash_out", "end_shop", "select") if c in legal), None)
            if cmd is None:
                break
            h.step(cmd)
        if h.is_terminal():
            return -100.0 if not h.run_won else 100.0
        val = 0.0
        if h.phase == "round":
            obs = h.encode(play_candidates=sim.MAX_CANDIDATES, build_previews=False, order_gain=False)
            if obs["n_hand"] <= 10:
                masks = [int(c.split()[1]) for c in h.legal_codes() if c.startswith("play ")]
            else:
                masks = [int(op[4]) for op in obs["ops"][: obs["n_ops"]] if op[0] == sim.OP_PLAY_TOP]
            if masks:
                a = h.exact_ordered_play_outcomes([[]], [([], m) for m in masks], False)
                val = math.log1p(max(0.0, float(a[0, :, 0].max())) / max(1.0, h.blind_chips))
        return val + 0.005 * float(h.dollars)
    except (ValueError, RuntimeError):
        return None


def candidates(g, obs, mask, spec, vmap, base, focus):
    out = []
    if focus in ("copy", "order", "retrigger"):
        out += reorder_arms(obs, mask, spec, vmap)
        if ACTIONS[base[0]].startswith("PLAY") and len(base[1]) > 1 and not any(row[30] for row in group(obs, "hand")):
            out += [macro(base[0], p) for p in itertools.permutations(base[1])]
    if focus == "scaling_discard":
        out += [(DISCARD, (i,)) for i in range(24)]
    if focus in ("spectral", "retrigger"):
        for code in g.legal_codes():
            a = from_native(code)
            if a is None:
                continue
            n = ACTIONS[a[0]]
            item = touched_item(obs, a[0])
            if (focus == "spectral" and item in SPECTRALS) or (
                focus == "retrigger" and family(n) in ("BUY", "PICK", "SELL_JOKER")
            ):
                out.append(a)
    out = list(dict.fromkeys(a for a in out if allowed(*a, mask, spec, vmap)))
    return out


def actor_check(native, arms):
    good = set()
    tasks = [(i, a) for i, cs in arms.items() for a in cs]
    for at in range(0, len(tasks), native.n):
        batch = tasks[at : at + native.n]
        active = native.reset([(i, 0) for i, _ in batch], False)
        act = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        for k, (_, a) in enumerate(batch):
            act[k] = a[0]
            picks[k, : len(a[1])] = a[1]
        info = native.core.step_active(act, picks, active, *native.buf)
        good.update(t for k, t in enumerate(batch) if not info["illegal"][k])
    return good


def preflight(native, model):
    vmap = model.sel_vmap.cpu().numpy()
    arms, evidence = {}, {}
    for start in range(0, len(native.rows), native.n):
        inds = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, b, comp = native.input_rows(active)
        valid = native.verify(on, inds)
        obs, _, mask, spec, _ = b
        advancing = np.array(
            [a.startswith("PLAY") or a in ("DISCARD", "SELECT_BLIND", "END_SHOP", "SKIP_PACK") for a in ACTIONS]
        )
        decline = mask * advancing
        ix = np.flatnonzero(decline.any(1))
        decline_arms = {}
        if len(ix):
            bb = [z[ix] for z in b]
            bb[2] = decline[ix]
            aa, pp = greedy([model], torch.device("cpu"), *bb, [z[ix] for z in comp])
            decline_arms = {int(j): macro(a, [v for v in p if v >= 0]) for j, a, p in zip(ix, aa, pp, strict=True)}
        for j, i in enumerate(inds):
            if not valid[j]:
                continue
            row = native.rows[i]
            base = macro(row["action"], row["picks"])
            if not allowed(*base, mask[j], spec[j], vmap):
                continue
            g = visible_game(native, i)
            cs = candidates(g, obs[j], mask[j], spec[j], vmap, base, row["focus"])
            if not cs:
                continue
            n = int(obs[j, 7855])
            # All legal single-card discards receive labels, rather than
            # ranking away the only action that grows some Jokers.
            if row["focus"] == "scaling_discard":
                selected = cs
                ranked = []
            else:
                ranked = []
                for a in cs:
                    vals = [nominate(g, a, n, f"MEC{i:04}W{k}") for k in range(2)]
                    if all(v is not None for v in vals):
                        ranked.append((float(np.mean(vals)), a))
                ranked.sort(reverse=True)
                selected = [a for _, a in ranked[:2]] + [a for _, a in ranked[-1:]]
            offered = [base, *selected]
            if j in decline_arms:
                offered.append(decline_arms[j])
            # Keep all distinct picks in actual order, not a sorted card set.
            unique = dict((canonical(a), a) for a in reversed(offered) if allowed(*a, mask[j], spec[j], vmap))
            out = list(dict.fromkeys([base, *unique.values()]))
            if len(out) > 1:
                arms[i] = out
                evidence[i] = dict(
                    enumerated=len(cs),
                    scored=len(ranked),
                    focused=row["focus"],
                    ranked_best=ranked[:2],
                    ranked_worst=ranked[-1:],
                )
                native.public_computed[i] = tuple(z[j].copy() for z in comp)
    good = actor_check(native, arms)
    ret = {}
    for i, cs in arms.items():
        valid = [a for a in cs if (i, a) in good]
        if cs[0] in valid and len(valid) > 1:
            ret[i] = valid
    return ret, evidence


# Prepared curricula use explicit owned world namespaces. Legacy wrappers keep
# their historical seed function and journal version unchanged.
PREPARED = {
    "nebula_loss_shop_teacher": (8394, 8395),
    "scaling_terminal_teacher": (8410, 8411),
    "chance_consumable_teacher": (8420, 8421),
    "last_blind_rescue_teacher": (8430, 8431),
}


def stage_tasks(arms, stage, count, seed_fn=worlds):
    return [(i, a, w) for i, cs in arms.items() for w in seed_fn(i, stage, count) for a in cs]


def validate_typed_auxiliary(path, meta, terminal_rows):
    """Recognize only the isolated typed-target schema, never terminal labels."""
    from own_unified_preferences import seed_group, split

    if path.name != "typed_capacity_targets.plan.json" or meta.get("schema") != "typed-target-plan-v1":
        return False
    columns = {
        "schema",
        "source_path",
        "source_sha",
        "wheel_sha",
        "model_sha",
        "ranker_sha",
        "selector_seed",
        "source_plans",
        "held_eval_panels",
        "source_groups",
        "roots",
        "arms",
        "decks",
        "antes",
        "phases",
        "source_splits",
        "source_result",
        "plan_roots",
        "qualified",
    }
    # The auxiliary exporter has its own typed_capacity_targets.sqlite3 and
    # TYPED-WORLD namespace. Any terminal stages/config/evidence are invalid
    # under this narrowly recognized schema, even if they do not intersect.
    if set(meta) - columns or meta.get("source_path") != "overnight_coverage.jsonl.gz":
        raise ValueError("invalid typed auxiliary schema or terminal namespace")
    if meta.get("source_sha") != sha(path.parent / meta["source_path"]):
        raise ValueError("typed auxiliary source changed")
    for key in ("wheel_sha", "model_sha", "ranker_sha"):
        digest = meta.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid typed auxiliary identity")
    linked = {}
    for stem, digest in meta["source_plans"].items():
        if Path(stem).name != stem or not stem.endswith(".plan") or stem == path.stem:
            raise ValueError("invalid typed auxiliary source plan reference")
        source = path.parent / (stem + ".json")
        if sha(source) != digest:
            raise ValueError("typed auxiliary source plan changed")
        linked[stem] = {
            (seed_group(e["root"]), str(e["root"]["seed"]), tuple(e["root"]["fingerprint"]))
            for e in json.loads(source.read_text())["roots"]
        }
    groups, seeds, fps = set(), set(), set()
    counts = collections.Counter()
    byseed = {str(r["seed"]): seed_group(r) for r in terminal_rows}
    byfp = {tuple(r["fingerprint"]): seed_group(r) for r in terminal_rows}
    for e in meta["roots"]:
        if set(e) != {"root", "actions", "evidence"}:
            raise ValueError("typed auxiliary cannot contain terminal records")
        r, evidence = e["root"], e["evidence"]
        if set(evidence) != {"source_plan", "source_group", "split", "source_outcome"}:
            raise ValueError("invalid typed auxiliary evidence schema")
        group, part, seed, fp = seed_group(r), split(r), str(r["seed"]), tuple(r["fingerprint"])
        if (
            evidence["source_group"] != group
            or evidence["split"] != part
            or group in groups
            or seed in seeds
            or fp in fps
            or len(fp) != 2
            or byseed.get(seed, group) != group
            or byfp.get(fp, group) != group
        ):
            raise ValueError("typed auxiliary seed-group/split identity mismatch")
        origin = evidence["source_plan"]
        if origin is not None and (origin not in linked or (group, seed, fp) not in linked[origin]):
            raise ValueError("typed auxiliary source root changed")
        groups.add(group)
        seeds.add(seed)
        fps.add(fp)
        counts[part] += 1
    if not groups or meta.get("source_groups") != len(groups) or meta.get("source_splits") != dict(counts):
        raise ValueError("typed auxiliary group support mismatch")
    return True


def check_plan_collisions(path, rows, stages):
    from own_unified_preferences import seed_group

    seed_ids = {str(r["seed"]) for r in rows}
    fingerprints = {tuple(r["fingerprint"]) for r in rows}
    groups = {seed_group(r) for r in rows}
    for other in path.parent.glob("*.plan.json"):
        if other == path:
            continue
        meta = json.loads(other.read_text())
        reserved = meta.get("stages", meta.get("config", {}).get("stages", ()))
        if isinstance(reserved, (list, tuple)) and set(stages).intersection(reserved):
            raise ValueError(f"world namespace collision with {other.name}")
        if validate_typed_auxiliary(other, meta, rows):
            continue
        for entry in meta.get("roots", []):
            root = entry.get("root", entry)
            if (
                str(root.get("seed")) in seed_ids
                or tuple(root.get("fingerprint", ())) in fingerprints
                or ("script" in root and seed_group(root) in groups)
            ):
                raise ValueError(f"root identity collision with {other.name}")


def prepared_plan(stem, args):
    if stem not in PREPARED:
        raise ValueError(f"unknown prepared curriculum {stem}")
    if args.slots is None or args.slots <= 0 or not (0 < args.discovery <= 100 and 0 < args.confirm <= 100):
        raise ValueError("prepared curricula require explicit positive slots and 1..100 worlds per stage")
    path = BASE / f"{stem}.plan.json"
    raw = path.read_bytes()
    plan = json.loads(raw)
    stages = PREPARED[stem]
    if tuple(plan.get("stages", ())) != stages:
        raise ValueError("prepared plan has absent or conflicting world namespace")
    source = "overnight_coverage.jsonl.gz"
    if plan.get("source_path", source) != source:
        raise ValueError("prepared plan has unexpected source")
    for key, file in (
        ("source_sha", BASE / source),
        ("model_sha", MODEL),
        ("ranker_sha", RANKER),
        ("wheel_sha", next(Path(sim.__file__).parent.glob("*.so"))),
    ):
        if plan.get(key) != sha(file):
            raise ValueError(f"prepared plan has absent or changed {key}")
    rows = [r["root"] for r in plan["roots"]]
    check_plan_collisions(path, rows, stages)
    arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
    if (
        not rows
        or len(rows) >= 1_000_000
        or len({r["seed"] for r in rows}) != len(rows)
        or len({tuple(r["fingerprint"]) for r in rows}) != len(rows)
    ):
        raise ValueError("prepared plan has missing or duplicate root identity")
    for i, r in enumerate(rows):
        cs = arms[i]
        if (
            len(r["fingerprint"]) != 2
            or not r["script"]
            or not r["deck"]
            or len(cs) < 2
            or len(set(cs)) != len(cs)
            or cs[0] != macro(r["action"], r["picks"])
            or any(
                not 0 <= a < len(ACTIONS)
                or len(p) > 5
                or len(set(p)) != len(p)
                or any(not 0 <= slot < 24 for slot in p)
                for a, p in cs
            )
        ):
            raise ValueError(f"invalid immutable root/actions at {i}")
    # Bind grouping/precision and counts to the complete plan, including source
    # provenance, rather than allowing a changed restart to form a new panel.
    digest = hashlib.sha256(raw).hexdigest()
    device = getattr(args, "device", "cuda")
    precision = {"cuda": "cuda-bf16", "cpu": "cpu-fp32"}.get(device)
    if precision is None:
        raise ValueError("unsupported prepared device")
    version = f"prepared-1:{precision}:{args.slots}:{args.discovery}:{args.confirm}:{digest}:{torch.__version__}"
    return plan, rows, arms, stages, version


def resume_guard(name, native, tasks, version, journal=None, dev="cuda"):
    """Reject incompatible restart and partial/non-prefix batch checkpoints."""
    journal = JOURNAL if journal is None else journal
    if not journal.exists():
        return
    meta = signature(tasks, native.rows, MODEL, RANKER, "grade", journal_version(version, dev))
    with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db:
        matches = [(n, m) for n, m in db.execute("SELECT name,metadata FROM runs") if n.startswith(name + ":")]
        if not matches:
            return
        if len(matches) != 1 or matches[0][1] != meta:
            raise ValueError(f"incompatible prepared journal for {name}")
        saved = {k for (k,) in db.execute("SELECT task FROM results WHERE name=?", (matches[0][0],))}
    count = len(saved)
    if count > len(tasks) or (count != len(tasks) and count % native.n) or saved != {encode(t) for t in tasks[:count]}:
        raise ValueError(f"incomplete or non-prefix prepared checkpoint for {name}")


def prepared_generation_guard(stem, version, journal=None):
    """Check BOTH stage identities before writing either stage."""
    journal = JOURNAL if journal is None else journal
    found = []
    if journal.exists():
        with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db:
            found = [
                (name, json.loads(meta))
                for name, meta in db.execute("SELECT name,metadata FROM runs")
                if name.startswith((f"{stem}-discovery:", f"{stem}-confirm:"))
            ]
    expected = json.loads(signature([], [], MODEL, RANKER, "grade", version))
    expected.pop("tasks")
    phases = {}
    for phase in ("discovery", "confirm"):
        runs = [(name, m) for name, m in found if name.startswith(f"{stem}-{phase}:")]
        if len(runs) > 1 or any(
            {k: v for k, v in m.items() if k != "tasks"} != expected
            or not isinstance(m.get("tasks"), str)
            or name != f"{stem}-{phase}:" + hashlib.sha256(encode(m).encode()).hexdigest()[:20]
            for name, m in runs
        ):
            raise ValueError(f"incompatible prepared generation for {stem}-{phase}")
        phases[phase] = bool(runs)
    if phases["confirm"] and not phases["discovery"]:
        raise ValueError("prepared confirmation exists without discovery generation")
    if not found and any((BASE / f"{stem}{suffix}").exists() for suffix in (".json", ".discovery.json")):
        raise ValueError("prepared report exists without matching journal generation")


def execute_plan(stem, rows, arms, native, model, args, stages, seed_fn, version=1):
    dev = torch.device(getattr(args, "device", "cuda") if version != 1 else "cuda")
    if version != 1:
        journal_version(version, dev)
        prepared_generation_guard(stem, version)
        if dev.type == "cpu":
            model.float()
            model.eval_fp32 = True
            torch.set_float32_matmul_precision("highest")

    def grade(phase, tasks):
        name = f"{stem}-{phase}"
        if version != 1:
            resume_guard(name, native, tasks, version, dev=dev)
        return run_batched(name, native, model, dev, tasks, "grade", MODEL, RANKER, version=version)

    for start in range(0, len(rows), native.n):
        inds = list(range(start, min(start + native.n, len(rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, _, comp = native.input_rows(active)
        if not all(native.verify(on, inds)):
            raise RuntimeError("immutable plan fingerprint mismatch")
        for j, i in enumerate(inds):
            native.public_computed[i] = tuple(z[j].copy() for z in comp)
    native.ranker = BlindRanker(str(RANKER))
    d = grade("discovery", stage_tasks(arms, stages[0], args.discovery, seed_fn))
    finals = {}
    records = []
    for i, cs in arms.items():
        w = seed_fn(i, stages[0], args.discovery)
        vals = [score(d, i, a, w) for a in cs]
        valid = [j for j in range(len(cs)) if all(x is not None for x in vals[j])]
        if 0 not in valid or len(valid) < 2:
            continue
        # Every nominated arm is retained for independent confirmation,
        # including worst and tied controls, not only discovery winners.
        finals[i] = [cs[j] for j in valid]
        records.append(dict(root_index=i, root=rows[i], actions=cs, discovery=vals, seeds=w))
    atomic(BASE / f"{stem}.discovery.json", records)
    c = grade("confirm", stage_tasks(finals, stages[1], args.confirm, seed_fn))
    gains = harms = 0
    for r in records:
        i = r["root_index"]
        w = seed_fn(i, stages[1], args.confirm)
        vals = [score(c, i, a, w) for a in finals[i]]
        r.update(confirmation_actions=finals[i], confirmation=vals, confirmation_seeds=w)
        for y in vals[1:]:
            good = [(a, b) for a, b in zip(vals[0], y, strict=True) if a is not None and b is not None]
            gains += sum(b[0] and not a[0] for a, b in good)
            harms += sum(a[0] and not b[0] for a, b in good)
    report = dict(roots=records, eligible=len(arms), gains=gains, harms=harms)
    if version != 1 and dev.type == "cpu":
        report["prepared_receipt"] = {"version": version}
    atomic(BASE / f"{stem}.json", report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int)
    p.add_argument("--prepared", choices=tuple(PREPARED), help="execute an existing SHA-bound plan with explicit slots")
    p.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="prepared execution precision: CUDA BF16 or CPU FP32"
    )
    p.add_argument("--run", action="store_true")
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    args = p.parse_args()
    if args.device == "cpu" and not args.prepared:
        raise ValueError("CPU FP32 is supported only for explicit prepared curriculums")
    if args.prepared:
        plan, rows, arms, stages, version = prepared_plan(args.prepared, args)
        print(
            json.dumps(
                dict(
                    prepared=args.prepared,
                    roots=len(rows),
                    arms=sum(map(len, arms.values())),
                    stages=stages,
                    slots=args.slots,
                    version=version,
                )
            ),
            flush=True,
        )
        if not args.run:
            return
        with (BASE / f"{args.prepared}.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"prepared curriculum already running: {args.prepared}") from exc
            torch.set_num_threads(2)
            if args.device == "cuda":
                cool()
            native = Native(rows, args.slots, threads=2 if args.device == "cpu" else 6)
            try:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                model.eval()
                execute_plan(args.prepared, rows, arms, native, model, args, stages, worlds, version)
            finally:
                native.close()
        return
    args.slots = 48 if args.slots is None else args.slots
    torch.set_num_threads(2)
    if args.run:
        cool()
    if PLAN.exists():
        plan = json.loads(PLAN.read_text())
        rows = [r["root"] for r in plan["roots"]]
    else:
        source = json.loads(SOURCE.read_text())["curriculum"]
        rows = [dict(x["root"], focus=x["focus"]) for x in source]
        plan = None
    native = Native(rows, args.slots)
    try:
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        if plan is None:
            arms, evidence = preflight(native, model)
            plan = dict(
                source_sha=sha(SOURCE),
                model_sha=sha(MODEL),
                wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
                roots=[dict(root=rows[i], actions=cs, evidence=evidence[i]) for i, cs in arms.items()],
            )
            atomic(PLAN, plan)
            print(
                json.dumps(
                    dict(
                        eligible=len(arms),
                        arms=sum(map(len, arms.values())),
                        focus=collections.Counter(rows[i]["focus"] for i in arms),
                    )
                ),
                flush=True,
            )
            return
        if not args.run:
            print(
                json.dumps(
                    dict(
                        eligible=len(rows),
                        arms=sum(len(r["actions"]) for r in plan["roots"]),
                        focus=collections.Counter(r["focus"] for r in rows),
                    )
                ),
                flush=True,
            )
            return
        if plan["model_sha"] != sha(MODEL) or plan["wheel_sha"] != sha(next(Path(sim.__file__).parent.glob("*.so"))):
            raise RuntimeError("immutable plan was qualified for different model or simulator")
        arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
        execute_plan(STEM, rows, arms, native, model, args, (8270, 8271), worlds)
    finally:
        native.close()


if __name__ == "__main__":
    main()
