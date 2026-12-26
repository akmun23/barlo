"""CPU-only typed first-hand targets after observable native pack continuation.

This research target uses a separate seed and provenance namespace. The
frozen own actor resolves legal public pack decisions; shop/selection exit
only follows the existing no-further-shopping reference. No deploy changes.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import sqlite3
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from blind_ranker import BlindRanker
from computed import load_policy
from label_journal import PAUSE, Journal, encode, sha, task_hash
from own_terminal_teacher import BASE, MODEL, Native, worlds
from train_blind_preferences import macro

STAGE = 8640
WORLD_COUNT = 24
SCHEMA = "typed-capacity-current-pack-v2"
PLAN = BASE / "typed_capacity_targets.plan.json"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
SOURCE_DB = BASE / "typed_capacity_targets.sqlite3"
TARGET_DB = BASE / "typed_capacity_pack_v14.sqlite3"
MIN_RAM_KIB = 2_621_440


class PublicParityError(RuntimeError):
    """An alternate hidden source did not preserve the exact actor context."""


PACK_ALLOWED = np.array(
    [a.startswith(("PICK_", "USE_CONS_", "SELL_")) or a in ("SKIP_PACK", "REORDER_JOKERS") for a in ACTIONS]
)


def aggregate_current(samples):
    """Merge raw per-world native maxima before float32 clipping, as V13 does."""
    v = np.asarray(samples, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 15 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("bad typed current sample matrix")
    valid = v[:, 0] == 1
    if not np.all(np.isin(v[:, 0], [0, 1])) or np.any(v[~valid] != 0) or np.any(v[valid, 1:3] < 0):
        raise ValueError("invalid typed current status or resources")
    if np.any((v[valid, 3:] < 0) & (v[valid, 3:] != -1)):
        raise ValueError("invalid typed current unavailable sentinel")
    out = np.zeros(63, np.float64)
    out[0] = valid.mean()
    if valid.any():
        v = v[valid]
        out[1:3] = v[:, 1:3].mean(axis=0)
        n = len(v)
        for i, ratios in enumerate(v[:, 3:].T):
            available = ratios >= 0
            present = ratios[available]
            total = present.sum()
            scores = np.maximum(ratios, 0)
            out[3 + i * 5 : 8 + i * 5] = [
                available.mean(),
                total / max(1, len(present)),
                total / n,
                np.sort(scores)[(n - 1) // 10],
                (present >= 1).sum() / n,
            ]
    return np.clip(out, 0, 1e6).astype(np.float32)


def provenance(plan_path=PLAN):
    m = json.loads(plan_path.read_text())
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    source = m.get("source_path", "overnight_coverage.jsonl.gz")
    if Path(source).name != source or sha(BASE / source) != m["source_sha"]:
        raise ValueError("immutable typed plan source changed")
    if sha(MODEL) != m["model_sha"] or sha(RANKER) != m["ranker_sha"]:
        raise ValueError("immutable typed plan actor/ranker changed")
    return dict(
        schema=SCHEMA,
        stage=STAGE,
        worlds=WORLD_COUNT,
        plan_sha=sha(plan_path),
        source_sha=m["source_sha"],
        plan_native=m["wheel_sha"],
        target_native=sha(wheel),
        model=sha(MODEL),
        ranker=sha(RANKER),
        continuation_sha=sha(Path(__file__)),
        source_path=source,
        precision="cpu-fp32",
    )


def fingerprints(native, lanes):
    return tuple(
        tuple(map(int, fp)) for fp in native.core.policy_fingerprints(np.asarray(lanes, np.int64), *native.buf)
    )


def references(native):
    """Bind every candidate to original public actor inputs, not latent state."""
    refs = {}
    for start in range(0, len(native.rows), native.n):
        ii = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in ii], False)
        on, _, comp = native.input_rows(active)
        if not all(native.verify(on, ii)):
            raise RuntimeError("initial own public fingerprint mismatch")
        refs.update({i: tuple(a[k].copy() for a in comp) for k, i in enumerate(ii)})
    return refs


@torch.no_grad()
def continue_batch(native, model, ranker, tasks, refs, max_decisions=64):
    """Execute real ordered actor macros in preseeded lanes; no oracle or fallback.

    Return a raw 15-column native sample, outcome status and public trace per
    task. Explicitly invalid cases stay zero samples, never simulated losses.
    """
    if not hasattr(native.core, "typed_current"):
        raise RuntimeError("isolated typed_current wheel required")
    if max_decisions < 1:
        raise ValueError("positive continuation safety bound required")
    if len(tasks) > native.n:
        raise ValueError("too many lane tasks")
    live = native.reset([(i, w) for i, _, w in tasks], True)
    on, _, comp = native.input_rows(live)
    if not all(native.verify(on, [i for i, _, _ in tasks])):
        raise PublicParityError("hidden resample changed initial public fingerprint")
    for k, (i, _, _) in enumerate(tasks):
        if not all(np.array_equal(a[k], b) for a, b in zip(comp, refs[i], strict=True)):
            raise PublicParityError("hidden resample changed computed actor inputs")
    result = {}
    trace = collections.defaultdict(list)
    seen = collections.defaultdict(set)

    def finish(lane, status, raw=None):
        result[tasks[lane]] = dict(status=status, sample=[0.0] * 15 if raw is None else list(raw), trace=trace[lane])
        live[lane] = 0

    def step(arms):
        mask = np.zeros(native.n, np.uint8)
        act = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        lanes = list(arms)
        for lane, fp in zip(lanes, fingerprints(native, lanes), strict=True):
            a, p = arms[lane]
            marker = (fp, a, p)
            if marker in seen[lane]:
                finish(lane, "public_cycle")
                continue
            if not native.buf[2][lane, a] or len(p) > 5:
                finish(lane, "illegal_macro")
                continue
            seen[lane].add(marker)
            trace[lane].append(marker)
            act[lane], picks[lane, : len(p)], mask[lane] = a, p, 1
        if mask.any():
            info = native.core.step_active(act, picks, mask, *native.buf)
            for lane in np.flatnonzero(mask):
                lane = int(lane)
                if info["illegal"][lane]:
                    finish(lane, "illegal_macro")
                elif info["terminated"][lane] or info["truncated"][lane]:
                    finish(lane, "terminal_before_capacity")

    # The first decision is exactly the candidate's ordered actor macro,
    # including Death/PICK direction; never translate it to a bit mask here.
    step({k: macro(*a) for k, (_, a, _) in enumerate(tasks)})
    for _ in range(max_decisions):
        if not live.any():
            break
        on = np.flatnonzero(live)
        phase = np.argmax(native.buf[0][on, :10], axis=1)
        if not np.all(native.buf[0][on, :10].sum(axis=1) == 1):
            raise RuntimeError("unknown public phase encoding")
        ready = on[phase == 1]
        if len(ready):
            raw = native.core.typed_current(ready.tolist())
            for lane, row in zip(ready, raw, strict=True):
                finish(int(lane), "valid" if row[0] == 1 else "concealed_or_nonrepresentable", row)
        arms = {}
        for lane, ph in zip(on, phase, strict=True):
            lane = int(lane)
            if ph == 3:
                arms[lane] = macro(ACTIONS.index("END_SHOP"), ())
            elif ph == 0:
                arms[lane] = macro(ACTIONS.index("SELECT_BLIND"), ())
            elif ph not in (1, 4, 5, 6, 7, 8):
                finish(lane, "unsupported_phase")
        packs = on[(phase >= 4) & (phase <= 8)]
        if len(packs):
            mask = native.buf[2][packs].copy()
            mask[:, ~PACK_ALLOWED] = 0
            allowed = mask.any(axis=1)
            for lane in packs[~allowed]:
                finish(int(lane), "no_legal_pack_continuation")
            packs, mask = packs[allowed], mask[allowed]
            if len(packs):
                active = np.zeros(native.n, np.uint8)
                active[packs] = 1
                comp = native.computed.rows(active, packs)
                obs, sel, _, spec, hctx = [a[packs] for a in native.buf]
                decks = [DECKS.index(native.rows[tasks[int(lane)][0]]["deck"]) for lane in packs]
                a, p = ranker.act(model, torch.device("cpu"), obs, sel, mask, spec, hctx, comp, decks)
                for lane, verb, picks in zip(packs, a, p, strict=True):
                    if not PACK_ALLOWED[verb]:
                        raise RuntimeError("pack continuation attempted a new shopping decision")
                    arms[int(lane)] = macro(verb, [k for k in picks if k >= 0])
        if arms:
            step(arms)
    for lane in np.flatnonzero(live):
        finish(int(lane), "continuation_bound")
    return result


def panels(native, model, ranker, entries, indices, count=WORLD_COUNT):
    """Small CPU-only panel; checks identical traces and raw targets after source redeal."""
    if len(entries) != len(indices) or len(set(indices)) != len(indices) or not 1 <= count <= 99:
        raise ValueError("explicit distinct immutable plan indices and bounded world count required")
    if [e["root"] for e in entries] != native.rows:
        raise ValueError("typed panel root identity mismatch")
    refs = references(native)
    tasks = [
        (i, macro(*a), w)
        for i, entry in enumerate(entries)
        for a in entry["actions"]
        for w in worlds(indices[i], STAGE, count)
    ]

    def run():
        result = {}
        for start in range(0, len(tasks), native.n):
            result.update(continue_batch(native, model, ranker, tasks[start : start + native.n], refs))
        return result

    first = run()
    # Clone complete start points natively: serialization can lose public
    # last-hand fields and actor gates. Neither hidden state nor RNG is read.
    original = native.ids.copy()
    try:
        for i in range(len(native.rows)):
            native.ids[i] = native.pool._p.with_hidden_redeal(original[i], f"TYPED-ALT-SOURCE-{indices[i]}")
        if first != run():
            raise PublicParityError("public continuation or typed score changed with hidden source")
    finally:
        native.ids[:] = original
    out = []
    for i, entry in enumerate(entries):
        for a in entry["actions"]:
            a = macro(*a)
            ids = worlds(indices[i], STAGE, count)
            values = [first[i, a, w] for w in ids]
            aggregate = aggregate_current([v["sample"] for v in values])
            out.append(
                dict(
                    root_index=indices[i],
                    deck=native.rows[i]["deck"],
                    seed=native.rows[i]["seed"],
                    fingerprint=native.rows[i]["fingerprint"],
                    action=a,
                    world_ids=ids,
                    samples=[v["sample"] for v in values],
                    sample_status=[v["status"] for v in values],
                    public_trace=[v["trace"] for v in values],
                    source_hidden_parity=True,
                    status="valid" if aggregate[0] == 1 else "invalid_worlds",
                    values=aggregate.tolist(),
                    reasons=collections.Counter(v["status"] for v in values),
                    decisions=sum(len(v["trace"]) for v in values),
                )
            )
    return out


def original_tasks():
    """Read frozen V13 evidence, never writing or checkpointing its database."""
    manifest = json.loads(PLAN.read_text())
    identity = provenance()
    old_sha = sha(SOURCE_DB)
    wal = Path(str(SOURCE_DB) + "-wal")
    if wal.exists() and wal.stat().st_size != 0:
        raise ValueError("original typed DB has an uncheckpointed WAL")
    with contextlib.closing(sqlite3.connect(f"file:{SOURCE_DB}?mode=ro&immutable=1", uri=True)) as db:
        runs = list(db.execute("select name,metadata from runs"))
        if len(runs) != 1:
            raise ValueError("expected one immutable V13 typed run")
        name, raw = runs[0]
        old_meta = json.loads(raw)
        for k, v in dict(
            schema="typed-capacity-v1",
            plan_sha=identity["plan_sha"],
            source_sha=identity["source_sha"],
            plan_model=identity["model"],
            plan_ranker=identity["ranker"],
            plan_native=identity["plan_native"],
            worlds=WORLD_COUNT,
        ).items():
            if old_meta.get(k) != v:
                raise ValueError(f"original typed DB metadata differs: {k}")
        records = {
            int(json.loads(i)): json.loads(v)
            for i, v in db.execute("select task,value from results where name=?", (name,))
        }
    if sha(SOURCE_DB) != old_sha or (wal.exists() and wal.stat().st_size != 0):
        raise ValueError("original DB changed while reading")
    if set(records) != set(range(len(manifest["roots"]))):
        raise ValueError("original typed DB is not a complete plan")
    affected, seen_groups = [], set()
    for i, e in enumerate(manifest["roots"]):
        root, old, source = e["root"], records[i], e["evidence"]
        if len(old) != len(e["actions"]) or [r["action"] for r in old] != e["actions"]:
            raise ValueError("original typed candidate ordering changed")
        if any(
            r["root_index"] != i
            or r["fingerprint"] != root["fingerprint"]
            or r["deck"] != root["deck"]
            or r["seed"] != root["seed"]
            for r in old
        ):
            raise ValueError("original typed root identity changed")
        if source["source_group"] in seen_groups or source["split"] not in ("train", "val", "test"):
            raise ValueError("original source-group split invalid")
        seen_groups.add(source["source_group"])
        if any(r["values"] is not None and r["values"][0] == 0 for r in old):
            affected.append(i)
    if len(affected) != 129 or sum(len(records[i]) for i in affected) != 636:
        raise ValueError("expected exact original 129 affected roots and 636 paired siblings")
    identity.update(
        original_db_sha=old_sha,
        original_run=name,
        original_native=old_meta["target_native"],
        original_task_hash=old_meta["task_hash"],
        task_hash=task_hash(
            [
                (
                    i,
                    manifest["roots"][i]["actions"],
                    manifest["roots"][i]["evidence"]["source_group"],
                    manifest["roots"][i]["evidence"]["split"],
                )
                for i in affected
            ],
            [manifest["roots"][i]["root"] for i in affected],
        ),
        roots=len(affected),
        arms=636,
        test_usage="coverage-only",
    )
    return manifest, records, affected, identity


def memory_available():
    return next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )


def validate_record(i, result, entry, old):
    if [macro(*r["action"]) for r in result] != [macro(*a) for a in entry["actions"]]:
        raise ValueError("V14 candidate ordering changed")
    root, evidence = entry["root"], entry["evidence"]
    for r, prev in zip(result, old, strict=True):
        if (
            r["root_index"] != i
            or r["fingerprint"] != root["fingerprint"]
            or r["seed"] != root["seed"]
            or r["deck"] != root["deck"]
            or r["source_group"] != evidence["source_group"]
            or r["split"] != evidence["split"]
            or r["world_ids"] != worlds(i, STAGE, WORLD_COUNT)
            or r["old_valid_fraction"] != prev["values"][0]
        ):
            raise ValueError("V14 resume identity changed")
        if r["source_hidden_parity"]:
            if not all(len(r[k]) == WORLD_COUNT for k in ("samples", "sample_status", "public_trace")):
                raise ValueError("missing per-world V14 evidence")
            if not np.array_equal(aggregate_current(r["samples"]), np.asarray(r["values"], np.float32)):
                raise ValueError("V14 resumed aggregate differs from raw evidence")
            for sample, status, trace in zip(r["samples"], r["sample_status"], r["public_trace"], strict=True):
                if (sample[0] == 1) != (status == "valid") or (sample[0] == 1 and not trace):
                    raise ValueError("V14 per-world validity/trace mismatch")
                if trace and (
                    tuple(trace[0][0]) != tuple(root["fingerprint"]) or macro(*trace[0][1:]) != macro(*r["action"])
                ):
                    raise ValueError("V14 trace candidate or source fingerprint changed")
            if (r["values"][0] == 1) != (r["status"] == "valid"):
                raise ValueError("V14 status differs from validity")
        elif r["status"] != "source_parity_invalid" or r["values"] is not None:
            raise ValueError("invalid source parity received a typed target")


def coverage(done):
    status, by_split, recovered = collections.Counter(), collections.defaultdict(collections.Counter), 0
    for rr in done.values():
        for r in rr:
            s = r["status"]
            status[s] += 1
            by_split[r["split"]][s] += 1
            if s == "valid" and r["old_valid_fraction"] == 0:
                recovered += 1
    return dict(completed_roots=len(done), status=status, split_coverage=by_split, recovered_zero_world_arms=recovered)


def checkpoint(path, identity):
    meta = encode(identity)
    if path.exists():
        with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            if [m for (m,) in db.execute("select metadata from runs")] != [meta]:
                raise ValueError("V14 DB manifest mismatch")
    return Journal(path, SCHEMA, meta)


def run_targets(qualified_wheel_sha, max_roots=None):
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("V14 target generation needs one CPU affinity")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if (
        json.loads(PLAN.read_text()).get("wheel_sha")
        == "9f66efff043f38844f8f8c009b3bce8c9e888c8df2abdd65be89510eeaa3ebfe"
    ):
        raise RuntimeError(
            "Historical typed source retired after voucher visibility correction; use newly harvested public roots"
        )
    manifest, old, tasks, identity = original_tasks()
    # Deliberately refuse the pre-visibility-fix research wheel even if a
    # caller passes its hash. An independently qualified corrected wheel must
    # be selected explicitly before this creates any target journal.
    if (
        qualified_wheel_sha != identity["target_native"]
        or qualified_wheel_sha == "dd83c004e18721dcc02071effac71d6d00ed45e8073070582f902f2934a5fb01"
    ):
        raise RuntimeError("V14 regrade requires the qualified corrected visibility wheel")
    if TARGET_DB.resolve() == SOURCE_DB.resolve():
        raise RuntimeError("V14 output must not overwrite V13")
    if memory_available() < MIN_RAM_KIB or PAUSE.exists():
        print(encode(dict(paused=True, reason="insufficient RAM or requested pause")), flush=True)
        return
    j = checkpoint(TARGET_DB, identity)
    try:
        done = j.load(tasks)
        for i, rr in done.items():
            validate_record(i, rr, manifest["roots"][i], old[i])
        pending = [i for i in tasks if i not in done]
        if max_roots is not None:
            pending = pending[:max_roots]
        print(encode(dict(identity=identity, resumed=len(done), pending=len(pending), **coverage(done))), flush=True)
        model, ranker = None, None

        def qualify(indices):
            nonlocal model, ranker
            entries = [manifest["roots"][i] for i in indices]
            native = Native([e["root"] for e in entries], 24, threads=1)
            try:
                if model is None:
                    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                    model.eval_fp32 = True
                    model.eval()
                    ranker = BlindRanker(str(RANKER))
                return panels(native, model, ranker, entries, indices, WORLD_COUNT)
            finally:
                native.close()

        for start in range(0, len(pending), 4):
            mem = memory_available()
            if mem < MIN_RAM_KIB or PAUSE.exists():
                print(encode(dict(paused=True, mem_kib=mem, **coverage(done))), flush=True)
                return
            ids = pending[start : start + 4]
            try:
                rows = qualify(ids)
            except PublicParityError:
                # Isolate a genuinely non-invariant source root; never turn a
                # failed source comparison into a trainable zero target.
                rows = []
                for i in ids:
                    if memory_available() < MIN_RAM_KIB or PAUSE.exists():
                        print(encode(dict(paused=True, **coverage(done))), flush=True)
                        return
                    try:
                        rows.extend(qualify([i]))
                    except PublicParityError as exc:
                        e = manifest["roots"][i]
                        rows.extend(
                            dict(
                                root_index=i,
                                deck=e["root"]["deck"],
                                seed=e["root"]["seed"],
                                fingerprint=e["root"]["fingerprint"],
                                action=macro(*a),
                                world_ids=worlds(i, STAGE, WORLD_COUNT),
                                values=None,
                                source_hidden_parity=False,
                                status="source_parity_invalid",
                                error=str(exc),
                            )
                            for a in e["actions"]
                        )
            by_root = collections.defaultdict(list)
            for r in rows:
                by_root[r["root_index"]].append(r)
            for i in ids:
                entry = manifest["roots"][i]
                for r, prev in zip(by_root[i], old[i], strict=True):
                    r.update(
                        source_group=entry["evidence"]["source_group"],
                        split=entry["evidence"]["split"],
                        old_valid_fraction=prev["values"][0],
                    )
                validate_record(i, by_root[i], entry, old[i])
                j.write([i], {i: by_root[i]})
                done[i] = by_root[i]
            print(encode(coverage(done)), flush=True)
        if sha(SOURCE_DB) != identity["original_db_sha"]:
            raise RuntimeError("original DB changed during V14 run")
    finally:
        j.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--max-roots", type=int, default=None, help="stop after this many additional complete root transactions"
    )
    p.add_argument(
        "--qualified-wheel-sha",
        required=True,
        help="exact corrected simulator native binary SHA after visibility qualification",
    )
    args = p.parse_args()
    if args.max_roots is not None and args.max_roots < 1:
        p.error("positive root limit required")
    run_targets(args.qualified_wheel_sha, args.max_roots)
