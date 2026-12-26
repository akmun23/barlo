"""CPU-only typed first-hand targets after observable native pack continuation.

This research target uses a separate seed and provenance namespace. The
frozen own actor resolves legal public pack decisions; shop/selection exit
only follows the existing no-further-shopping reference. No deploy changes.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from label_journal import sha
from own_terminal_teacher import BASE, MODEL, worlds
from train_blind_preferences import macro

STAGE = 8640
WORLD_COUNT = 24
SCHEMA = "typed-capacity-current-pack-v2"
PLAN = BASE / "typed_capacity_targets.plan.json"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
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
        raise RuntimeError("hidden resample changed initial public fingerprint")
    for k, (i, _, _) in enumerate(tasks):
        if not all(np.array_equal(a[k], b) for a, b in zip(comp, refs[i], strict=True)):
            raise RuntimeError("hidden resample changed computed actor inputs")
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
            raise RuntimeError("public continuation or typed score changed with hidden source")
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
                    values=aggregate.tolist(),
                    reasons=collections.Counter(v["status"] for v in values),
                    decisions=sum(len(v["trace"]) for v in values),
                )
            )
    return out
