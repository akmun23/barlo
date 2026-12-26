"""Pure bootstrap policy/manifest/trace identity checks; no games or corpus."""

from dataclasses import replace
from hashlib import sha256

import pytest
from harvest_coverage import V3_ACTIONS, V3_PARTITION, V3_SELECTORS, WIDTH, coverage_v3_partition, v3_horizon
from label_journal import encode
from mechanic_terminal_teacher import DECKS
from successor_actor import ACTION_TABLE_SHA, LIMITS, VERSION
from successor_bootstrap_receipt import (
    SCHEMA,
    SOURCE_SCHEMA,
    STAGES,
    decision_receipt,
    generation_identity,
    source_stem,
    terminal_stem,
    verify_source_manifest,
)
from successor_bootstrap_teacher import KIND, Config, Decision, identity

NATIVE = "a" * 64
BASE = 90100000000  # fixture only, NOT a reserved production cohort
GAMES = 30


def fixture():
    p = identity(NATIVE)
    sp = identity(NATIVE, Config(reserve=30))
    schema = sha256(
        encode(["complete-native-trace-ledger-v3", V3_ACTIONS, V3_SELECTORS, WIDTH, list(LIMITS)]).encode()
    ).hexdigest()
    stem = source_stem(NATIVE, sp["policy_sha"], BASE)
    root = None
    for i in range(100):
        script = f"seed TEST{i}"
        part = coverage_v3_partition(script)
        if part["role"] == "fatal":
            root = dict(
                script=script,
                seed=BASE,
                deck=DECKS[0],
                fingerprint=[1, 2],
                action=0,
                picks=[1, 0],
                family="hand",
                ante=next(a for a in range(1, 9) if v3_horizon(a) == part["horizon"]),
                **part,
            )
            break
    assert root is not None
    meta = dict(
        schema=SOURCE_SCHEMA,
        coverage_version=3,
        policy_kind=KIND,
        policy_receipt=sp,
        native=NATIVE,
        ranker=None,
        base=BASE,
        games=GAMES,
        actor_schema=schema,
        source_partition=V3_PARTITION,
        device="cpu",
        precision="FP32",
        stake=8,
        torch_threads=2,
        native_threads=2,
        terminal_labels="none; only newly harvested public own roots",
    )
    manifest = dict(
        meta=meta,
        source_path=stem + ".jsonl.gz",
        source_sha="b" * 64,
        source_groups=GAMES,
        deck_games=dict.fromkeys(DECKS, GAMES // len(DECKS)),
        role_groups={f"{deck}|fatal|train|early": GAMES // len(DECKS) for deck in DECKS},
    )
    raw = encode(manifest).encode()
    plan = dict(
        coverage_version=3,
        continuation=KIND,
        policy_receipt=p,
        policy_sha=p["policy_sha"],
        source_policy_receipt=sp,
        source_policy_sha=sp["policy_sha"],
        ranker_sha=None,
        wheel_sha=NATIVE,
        stages=list(STAGES["fatal"]),
        source_role="fatal",
        actor_schema=schema,
        source_base=BASE,
        source_games=GAMES,
        source_manifest=stem + ".manifest.json",
        source_manifest_sha=sha256(raw).hexdigest(),
        source_path=manifest["source_path"],
        source_sha=manifest["source_sha"],
        roots=[dict(root=root, actions=[(0, (1, 0)), (0, (0, 1))])],
    )
    actor = dict(version=VERSION, native=NATIVE, action_table_sha=ACTION_TABLE_SHA, picks=24, flags=6)
    return plan, actor, p, sp, raw


def generation(plan, actor, p):
    return generation_identity(encode(plan).encode(), actor, native_sha=NATIVE, policy_receipt=p, slots=2)


def test_exact_distinct_bootstrap_policy_manifest_and_namespace():
    plan, actor, p, sp, raw = fixture()
    g = generation(plan, actor, p)
    assert g["schema"] == SCHEMA and "model" not in g and g["source_policy_sha"] != g["policy_sha"]
    assert g["stages"] == [8580, 8581] and g["discovery"] == 8 and g["confirmation"] == 24
    assert str(BASE) in terminal_stem(g) and sp["policy_sha"][:16] in terminal_stem(g)
    assert verify_source_manifest(raw, g, sp)["source_groups"] == GAMES
    assert generation(plan, actor, p) == g


@pytest.mark.parametrize(
    "bad", ["model", "ranker", "stage", "source_policy", "source_sha", "deck", "split", "root_order"]
)
def test_generation_fail_closed(bad):
    plan, actor, p, sp, _ = fixture()
    if bad == "model":
        plan["model_sha"] = "a" * 64
    elif bad == "ranker":
        del plan["ranker_sha"]
    elif bad == "stage":
        plan["stages"] = [8560, 8561]
    elif bad == "source_policy":
        plan["source_policy_sha"] = p["policy_sha"]
    elif bad == "source_sha":
        plan["source_sha"] = "missing"
    elif bad == "deck":
        plan["roots"][0]["root"]["deck"] = DECKS[1]
    elif bad == "split":
        plan["roots"][0]["root"]["split"] = "fake"
    else:
        plan["roots"][0]["actions"].reverse()
    with pytest.raises(ValueError):
        generation(plan, actor, p)


def test_manifest_not_accepted_by_forged_hash_or_learned_model():
    import json

    plan, actor, p, sp, raw = fixture()
    g = generation(plan, actor, p)
    meta = json.loads(raw)
    meta["meta"]["model"] = "a" * 64
    changed = encode(meta).encode()
    wrong = dict(g, source_manifest_sha=sha256(changed).hexdigest())
    with pytest.raises(ValueError, match="manifest policy"):
        verify_source_manifest(changed, wrong, sp)
    with pytest.raises(ValueError):
        verify_source_manifest(raw, g, p)


def test_trace_preserves_directed_actions_and_unknown_without_fake_quality():
    first = (0, (1, 0))
    second = (0, (0, 1))
    a, b = (0, first, 10), (0, second, 10)
    chosen = (140, tuple(reversed(range(7))))
    unknown = (140, tuple(range(7)))
    decision = Decision(chosen, 0.4, "heuristic", (chosen,), (unknown,), 2)
    batch = [a, b]
    trace = [(a, *first), (b, *second), (a, *chosen)]
    evidence = [(a, decision)]
    outcomes = {a: [False, 5], b: [False, 2]}
    rows = decision_receipt(batch, trace, evidence, outcomes)
    assert rows[0]["moves"][1] == [140, list(chosen[1])] and rows[0]["decisions"][0]["unknown"] == [
        [140, list(unknown[1])]
    ]
    assert rows[0]["outcome"] == [False, 5] and rows[1]["decisions"] == []
    with pytest.raises(ValueError, match="trace incomplete"):
        decision_receipt(batch, trace, [], outcomes)
    with pytest.raises(ValueError, match="trace incomplete"):
        decision_receipt(
            batch, trace, [(a, replace(decision, arm=unknown, tied=(unknown,), unknown=(chosen,)))], outcomes
        )
    with pytest.raises(ValueError, match="inconsistent"):
        decision_receipt(batch, trace, [(a, replace(decision, proxy_score=float("nan")))], outcomes)
