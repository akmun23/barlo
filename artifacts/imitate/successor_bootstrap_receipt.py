"""Dormant distinct native-bootstrap source/policy and decision trace receipts.

Pure structural verification only. The shared writer must still prove the
actual source export/journal, exact native public actor and aggregate mechanic
qualification before any real continuation or admission. No model checkpoint
identity is manufactured for a heuristic policy.
"""

import json
import math
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from label_journal import encode, sha
from successor_bootstrap_teacher import KIND, Config, Decision, validate_identity
from successor_journal import digest, ordered_arm, terminal_value, writer_source_digest

SCHEMA = "successor-terminal-v3-native-bootstrap-v1"
SOURCE_SCHEMA = "clean-public-harvest-v3-native-bootstrap-v1"
KIND_V2="native-bootstrap-v2"
SCHEMA_V2="successor-terminal-v3-native-bootstrap-v2"
SOURCE_SCHEMA_V2="clean-public-harvest-v3-native-bootstrap-v2"
TERMINAL_SCHEMAS={KIND:SCHEMA,KIND_V2:SCHEMA_V2}
SOURCE_SCHEMAS={KIND:SOURCE_SCHEMA,KIND_V2:SOURCE_SCHEMA_V2}


def policy_module(kind):
    """Explicit policy implementation, never silently interpret V2 via V1."""
    if kind==KIND:
        import successor_bootstrap_teacher as module
    elif kind==KIND_V2:
        import successor_bootstrap_v2 as module
    else:
        raise ValueError("unsupported bootstrap policy identity")
    if module.KIND!=kind:
        raise ValueError("bootstrap policy descriptor differs")
    return module
# Proposed separate namespace; actual admission requires explicit reservation
# of these stages and a new disjoint clean harvest cohort before execution.
STAGES = {"fatal": (8580, 8581), "build": (8582, 8583)}
PILOT_STAGES = {"fatal": (8584, 8585), "build": (8586, 8587)}
SMOKE_STAGES = {"fatal": (8588, 8589), "build": (8588, 8589)}


def stages_for(purpose,kind=KIND):
    if kind==KIND_V2:
        if purpose=="qualification-pilot-incomplete":
            return {"fatal":(8590,8591),"build":(8592,8593)}
        raise ValueError("v2 only admits independently qualified incomplete pilot purpose")
    if kind!=KIND:
        raise ValueError("unsupported bootstrap stage policy identity")
    if purpose == "production-labels":
        return STAGES
    if purpose in ("qualification-pilot", "qualification-pilot-incomplete"):
        return PILOT_STAGES
    if purpose == "qualification-smoke":
        return SMOKE_STAGES
    raise ValueError("bootstrap immutable label purpose differs")


def _sha(value):
    if type(value) is not str or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("bootstrap SHA identity malformed")
    return value


def _policy(native_sha, receipt):
    if type(receipt) is not dict or type(receipt.get("configuration")) is not dict:
        raise ValueError("bootstrap policy receipt missing")
    try:
        config = Config(**receipt["configuration"])
    except (TypeError, ValueError) as exc:
        raise ValueError("bootstrap policy configuration differs") from exc
    validate_identity(native_sha, config, receipt)
    return receipt["policy_sha"]


def source_stem(native_sha, source_policy_sha, base):
    _sha(native_sha), _sha(source_policy_sha)
    if type(base) is not int or base < 0:
        raise ValueError("bootstrap source cohort seed malformed")
    return f"clean_coverage_bootstrap_{native_sha[:16]}_{source_policy_sha[:16]}_{base}"


def terminal_stem(identity):
    if (
        identity.get("policy_kind") not in TERMINAL_SCHEMAS
        or identity.get("schema") != TERMINAL_SCHEMAS.get(identity.get("policy_kind"))
        or any(k in identity for k in ("model", "model_sha"))
    ):
        raise ValueError("not a bootstrap terminal generation")
    source_stem(identity["native"], identity["source_policy_sha"], identity["source_base"])
    stages = stages_for(identity.get("purpose"),identity.get("policy_kind"))
    if identity.get("role") not in stages or tuple(identity.get("stages", ())) != stages[identity["role"]]:
        raise ValueError("bootstrap terminal role/stage differs")
    return (
        f"successor_v3_bootstrap_{_sha(identity['native'])[:16]}_"
        f"{_sha(identity['policy_sha'])[:16]}_{identity['source_policy_sha'][:16]}_"
        f"{identity['source_base']}_{identity['purpose']}_{identity['role']}"
    )


def require_production_identity(identity):
    terminal_stem(identity)
    if identity.get("purpose") != "production-labels":
        raise ValueError("bootstrap qualification diagnostic is never learner/production evidence")


def generation_identity(plan_bytes, actor_receipt, *, native_sha, policy_receipt, slots):
    """Strict standalone policy-kind identity, no learned model/hash fallback."""
    from harvest_coverage import coverage_v3_partition, coverage_v3_schema
    from mechanic_terminal_teacher import DECKS, v3_role_root
    from successor_actor import native_receipt_fields
    from successor_journal import _ordered_plan_arms

    plan = json.loads(plan_bytes)
    if type(plan) is not dict:
        raise ValueError("bootstrap terminal plan malformed")
    if plan.get("purpose") in ("qualification-smoke","qualification-pilot-incomplete"):
        raise ValueError("bootstrap smoke requires dedicated actual diagnostic identity, never source/production generation")
    stages = stages_for(plan.get("purpose"))
    if (
        type(plan) is not dict
        or plan.get("coverage_version") != 3
        or plan.get("continuation") != KIND
        or "model_sha" in plan
        or "model" in plan
        or "ranker_sha" not in plan
        or plan["ranker_sha"] is not None
        or plan.get("policy_receipt") != policy_receipt
        or plan.get("wheel_sha") != native_sha
        or tuple(plan.get("stages", ())) != stages.get(plan.get("source_role"))
        or type(slots) is not int
        or slots <= 0
    ):
        raise ValueError("bootstrap terminal plan/continuation identity differs")
    policy_sha = _policy(_sha(native_sha), policy_receipt)
    source_policy_sha = _policy(native_sha, plan.get("source_policy_receipt"))
    if plan.get("policy_sha") != policy_sha or plan.get("source_policy_sha") != source_policy_sha:
        raise ValueError("bootstrap exact source/continuation policy hash differs")
    rows, _ = _ordered_plan_arms(plan)
    actor_schema = coverage_v3_schema()
    if (
        type(actor_receipt) is not dict
        or actor_receipt != native_receipt_fields(native_sha)
        or plan.get("actor_schema") != actor_schema
    ):
        raise ValueError("bootstrap exact actor/native schema differs")
    base, games = plan.get("source_base"), plan.get("source_games")
    stem = source_stem(native_sha, source_policy_sha, base)
    if (
        type(games) is not int
        or games <= 0
        or games % len(DECKS)
        or plan.get("source_manifest") != stem + ".manifest.json"
        or plan.get("source_path") != stem + ".jsonl.gz"
    ):
        raise ValueError("bootstrap source cohort/manifest identity differs")
    seeds = set()
    for root in rows:
        part = coverage_v3_partition(root["script"])
        seed = root.get("seed")
        if (
            part["role"] != plan["source_role"]
            or not v3_role_root(part, root)
            or type(seed) is not int
            or not base <= seed < base + games
            or seed in seeds
            or root.get("deck") != DECKS[(seed - base) % len(DECKS)]
            or any(k in root and root[k] != part[k] for k in ("source_group", "role", "split", "horizon"))
        ):
            raise ValueError("bootstrap source deck/seed/role/split/horizon differs")
        seeds.add(seed)
    return dict(
        schema=SCHEMA,
        purpose=plan["purpose"],
        policy_kind=KIND,
        policy_sha=policy_sha,
        source_policy_sha=source_policy_sha,
        policy_receipt_sha=digest(policy_receipt),
        source_policy_receipt_sha=digest(plan["source_policy_receipt"]),
        plan_sha=sha256(plan_bytes).hexdigest(),
        roots_sha=digest(rows),
        source_base=base,
        source_games=games,
        source_manifest_sha=_sha(plan.get("source_manifest_sha")),
        source_sha=_sha(plan.get("source_sha")),
        native=native_sha,
        ranker=None,
        actor_receipt_sha=digest(actor_receipt),
        actor_schema=actor_schema,
        writer_sha=writer_source_digest(),
        bootstrap_adapter_sha=sha(Path(__file__)),
        role=plan["source_role"],
        stages=plan["stages"],
        discovery=8,
        confirmation=24,
        precision="cpu-public-fp32",
        slots=slots,
        torch_threads=2,
        native_threads=2,
    )


def verify_source_manifest(manifest_bytes, identity, source_policy_receipt):
    """Check policy-kind and exact source metadata; durable journal proof follows."""
    from harvest_coverage import V3_PARTITION
    from mechanic_requirements import HORIZONS
    from mechanic_terminal_teacher import DECKS
    from successor_actor import native_receipt_fields

    terminal_stem(identity)  # deliberate schema discriminator, not a path lookup
    if identity.get("purpose") in ("qualification-smoke","qualification-pilot-incomplete"):
        raise ValueError("bootstrap smoke has no production/pilot source manifest admission")
    manifest = json.loads(manifest_bytes)
    meta = manifest.get("meta", {})
    stem = source_stem(identity["native"], identity["source_policy_sha"], identity["source_base"])
    expected = dict(
        schema=SOURCE_SCHEMA,
        coverage_version=3,
        policy_kind=KIND,
        policy_receipt=source_policy_receipt,
        native=identity["native"],
        actor_receipt=native_receipt_fields(identity["native"]),
        rng_order="actual-fresh-no-reseed",
        ranker=None,
        base=identity["source_base"],
        games=identity["source_games"],
        actor_schema=identity["actor_schema"],
        source_partition=V3_PARTITION,
        device="cpu",
        precision="FP32",
        stake=8,
        torch_threads=2,
        native_threads=2,
        terminal_labels="none; only newly harvested public own roots",
    )
    if (
        sha256(manifest_bytes).hexdigest() != identity["source_manifest_sha"]
        or _policy(identity["native"], source_policy_receipt) != identity["source_policy_sha"]
        or digest(source_policy_receipt) != identity["source_policy_receipt_sha"]
        or digest(meta.get("actor_receipt")) != identity["actor_receipt_sha"]
        or any(k in meta or k in manifest for k in ("model", "model_sha"))
        or any(meta.get(k) != v or k not in meta for k, v in expected.items())
        or manifest.get("source_path") != stem + ".jsonl.gz"
        or manifest.get("source_sha") != identity["source_sha"]
        or manifest.get("source_groups") != identity["source_games"]
        or manifest.get("deck_games") != dict.fromkeys(DECKS, identity["source_games"] // len(DECKS))
        or not manifest.get("role_groups")
    ):
        raise ValueError("bootstrap source manifest policy/cohort differs")
    role_groups = manifest["role_groups"]
    if type(role_groups) is not dict:
        raise ValueError("bootstrap source role groups malformed")
    by_deck = defaultdict(int)
    for key, count in role_groups.items():
        parts = key.split("|")
        if (
            len(parts) != 4
            or parts[0] not in DECKS
            or parts[1] not in STAGES
            or parts[2] not in ("train", "val", "test")
            or parts[3] not in HORIZONS
            or type(count) is not int
            or count <= 0
        ):
            raise ValueError("bootstrap source role/split/horizon counts malformed")
        by_deck[parts[0]] += count
    if dict(by_deck) != manifest["deck_games"]:
        raise ValueError("bootstrap source role/deck counts differ")
    return manifest


def decision_receipt(batch, trace, evidence, outcomes, *, approximate, progress=None):
    """Bind every actual ordered continuation decision and uncertainty to its task.

    This is metadata to persist atomically with the shared Journal's terminal
    values, not a training target or an authorization to generate labels.
    """
    if not batch or len(set(batch)) != len(batch) or set(outcomes) != set(batch):
        raise ValueError("bootstrap incomplete/duplicate task batch")
    if (
        type(approximate) is not dict
        or set(approximate) != set(batch)
        or any(type(v) is not bool for v in approximate.values())
    ):
        raise ValueError("bootstrap exact per-world approximation status missing/malformed")
    if progress is not None and (type(progress) is not dict or set(progress)!=set(batch)):
        raise ValueError("pilot exact progress task coverage differs")
    actions, details = defaultdict(list), defaultdict(list)
    for task, a, p in trace:
        if task not in outcomes:
            raise ValueError("bootstrap trace foreign task")
        actions[task].append(ordered_arm((a, p)))
    for task, d in evidence:
        if task not in outcomes or not isinstance(d, Decision):
            raise ValueError("bootstrap evidence foreign task or type")
        arm = ordered_arm(d.arm)
        tied, unknown = tuple(map(ordered_arm, d.tied)), tuple(map(ordered_arm, d.unknown))
        deterministic = d.evidence == "deterministic-native-only"
        uncertain = d.evidence == "behavior-only-public-uncertain"
        shortage=d.shortage
        if shortage is not None:
            if (not uncertain or type(shortage) is not dict or set(shortage)!={"kind","action","item","requested","limit","lower_bound"}
                    or shortage["kind"] not in ("CandidateTargetShortage","CandidatePhysicalSlotShortage")
                    or any(type(shortage[k]) is not str for k in ("action","item"))
                    or any(type(shortage[k]) is not int for k in ("requested","limit"))
                    or not 0<shortage["limit"]<shortage["requested"] or type(shortage["lower_bound"]) is not bool
                    or shortage["lower_bound"]!=(shortage["kind"]=="CandidatePhysicalSlotShortage")):
                raise ValueError("bootstrap typed behavior-only shortage differs")
        if (
            arm not in tied
            or len(set(tied)) != len(tied)
            or len(set(unknown)) != len(unknown)
            or (shortage is not None and d.candidates is not None)
            or (shortage is None and (type(d.candidates) is not int or d.candidates<len(set(tied)|set(unknown))))
            or not isinstance(d.evidence, str)
            or not d.evidence
            or (deterministic and (d.proxy_score is not None or d.candidates != 1 or shortage is not None))
            or (uncertain and (d.proxy_score is not None or tied!=(arm,) or arm not in unknown
                               or (shortage is None and len(unknown)!=d.candidates)))
            or (
                not deterministic and not uncertain
                and (
                    type(d.proxy_score) not in (int, float)
                    or not math.isfinite(d.proxy_score)
                    or set(tied) & set(unknown)
                )
            )
        ):
            raise ValueError("bootstrap decision evidence inconsistent")
        details[task].append(asdict(d))
    result = []
    for task in batch:
        moves, ds = actions[task], details[task]
        if not moves or moves[0] != ordered_arm(task[1]) or moves[1:] != [ordered_arm(d["arm"]) for d in ds]:
            raise ValueError("bootstrap ordered continuation trace incomplete or mismatched")
        row=dict(
                task=task,
                moves=moves,
                decisions=ds,
                outcome=terminal_value(outcomes[task]),
                approximate_rng_order=approximate[task],
            )
        if progress is not None:
            from successor_pilot import canonical_progress
            p=progress[task]
            if canonical_progress(p["start"],p["events"],moves=moves,outcome=outcomes[task])!=p:
                raise ValueError("pilot independently reduced progress differs")
            row["progress"]=p
        result.append(row)
    return json.loads(encode(result))


def verify_persisted_decision_receipt(receipt, task, outcome, *, approximate, progress_required=False):
    """Re-derive one durable row; shared generation owns source/policy identity."""
    fields={"task", "moves", "decisions", "outcome", "approximate_rng_order"}
    if progress_required:
        fields.add("progress")
    if type(receipt) is not dict or set(receipt) != fields:
        raise ValueError("bootstrap persisted decision receipt fields differ")
    if (
        type(approximate) is not bool
        or type(receipt["approximate_rng_order"]) is not bool
        or receipt["approximate_rng_order"] != approximate
    ):
        raise ValueError("bootstrap persisted approximation status differs")
    if encode(receipt["task"]) != encode(task) or encode(receipt["outcome"]) != encode(terminal_value(outcome)):
        raise ValueError("bootstrap persisted decision task/outcome differs")
    if type(receipt["moves"]) is not list or type(receipt["decisions"]) is not list:
        raise ValueError("bootstrap persisted decision sequences differ")
    try:
        trace = [(task, *ordered_arm(m)) for m in receipt["moves"]]
        evidence = []
        for row in receipt["decisions"]:
            if type(row) is not dict or set(row) != {"arm", "proxy_score", "evidence", "tied", "unknown", "candidates", "shortage"}:
                raise ValueError("bootstrap persisted decision fields differ")
            if type(row["tied"]) is not list or type(row["unknown"]) is not list:
                raise ValueError("bootstrap persisted decision alternatives differ")
            d = Decision(
                ordered_arm(row["arm"]),
                row["proxy_score"],
                row["evidence"],
                tuple(map(ordered_arm, row["tied"])),
                tuple(map(ordered_arm, row["unknown"])),
                row["candidates"],
                row["shortage"],
            )
            evidence.append((task, d))
        canonical = decision_receipt([task], trace, evidence, {task: outcome}, approximate={task: approximate},progress={task:receipt["progress"]} if progress_required else None)[0]
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("bootstrap persisted decision sequence invalid") from exc
    if encode(canonical) != encode(receipt):
        raise ValueError("bootstrap persisted decision canonical receipt differs")
    return canonical
