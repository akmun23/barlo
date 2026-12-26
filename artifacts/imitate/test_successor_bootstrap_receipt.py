"""Pure bootstrap policy/manifest/trace identity checks; no games or corpus."""

from dataclasses import replace
from hashlib import sha256

import pytest
from harvest_coverage import V3_PARTITION, coverage_v3_partition, coverage_v3_schema, v3_horizon
from label_journal import encode
from mechanic_terminal_teacher import DECKS
from successor_actor import native_receipt_fields
from successor_bootstrap_receipt import (
    PILOT_STAGES,
    SCHEMA,
    SMOKE_STAGES,
    SOURCE_SCHEMA,
    STAGES,
    decision_receipt,
    generation_identity,
    require_production_identity,
    source_stem,
    terminal_stem,
    verify_persisted_decision_receipt,
    verify_source_manifest,
)
from successor_bootstrap_teacher import KIND, Config, Decision, identity

NATIVE = "a" * 64
BASE = 90100000000  # fixture only, NOT a reserved production cohort
GAMES = 30


def fixture():
    p = identity(NATIVE)
    sp = identity(NATIVE, Config(reserve=30))
    schema = coverage_v3_schema()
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
        actor_receipt=native_receipt_fields(NATIVE),
        rng_order="actual-fresh-no-reseed",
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
        purpose="production-labels",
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
    actor = native_receipt_fields(NATIVE)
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
    meta = json.loads(raw)
    meta["meta"]["rng_order"] = "hypothetical-approximate"
    changed = encode(meta).encode()
    with pytest.raises(ValueError, match="manifest policy"):
        verify_source_manifest(changed, dict(g, source_manifest_sha=sha256(changed).hexdigest()), sp)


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
    approximate = {a: True, b: False}
    rows = decision_receipt(batch, trace, evidence, outcomes, approximate=approximate)
    assert rows[0]["moves"][1] == [140, list(chosen[1])] and rows[0]["decisions"][0]["unknown"] == [
        [140, list(unknown[1])]
    ]
    assert rows[0]["outcome"] == [False, 5] and rows[1]["decisions"] == []
    with pytest.raises(ValueError, match="trace incomplete"):
        decision_receipt(batch, trace, [], outcomes, approximate=approximate)
    with pytest.raises(ValueError, match="trace incomplete"):
        decision_receipt(
            batch,
            trace,
            [(a, replace(decision, arm=unknown, tied=(unknown,), unknown=(chosen,)))],
            outcomes,
            approximate=approximate,
        )
    with pytest.raises(ValueError, match="inconsistent"):
        decision_receipt(
            batch, trace, [(a, replace(decision, proxy_score=float("nan")))], outcomes, approximate=approximate
        )


def test_persisted_decision_receipt_exact_resume_and_tamper():
    from copy import deepcopy

    from successor_bootstrap_receipt import verify_persisted_decision_receipt

    arm = (0, (1, 0))
    chosen = (140, tuple(reversed(range(7))))
    other = (140, tuple(range(7)))
    task = (0, arm, 858000000001)
    outcome = [False, 4]
    d = Decision(chosen, 0.4, "heuristic", (chosen,), (other,), 2)
    row = decision_receipt(
        [task], [(task, *arm), (task, *chosen)], [(task, d)], {task: outcome}, approximate={task: True}
    )[0]
    assert verify_persisted_decision_receipt(row, task, outcome, approximate=True) == row
    immediate = decision_receipt([task], [(task, *arm)], [], {task: outcome}, approximate={task: False})[0]
    assert verify_persisted_decision_receipt(immediate, task, outcome, approximate=False) == immediate
    assert row["approximate_rng_order"] is True and immediate["approximate_rng_order"] is False
    with pytest.raises(ValueError, match="approximation status differs"):
        verify_persisted_decision_receipt(row, task, outcome, approximate=False)
    for wrong in ({}, {task: 0}, {task: True, (1, arm, 1): False}):
        with pytest.raises(ValueError, match="approximation status"):
            decision_receipt([task], [(task, *arm)], [], {task: outcome}, approximate=wrong)
    for field in ("task", "outcome", "moves", "decisions", "approximate_rng_order"):
        bad = deepcopy(row)
        del bad[field]
        with pytest.raises(ValueError):
            verify_persisted_decision_receipt(bad, task, outcome, approximate=True)
    bad = deepcopy(row)
    bad["task"][2] += 1
    with pytest.raises(ValueError):
        verify_persisted_decision_receipt(bad, task, outcome, approximate=True)
    bad = deepcopy(row)
    bad["moves"][0][1].reverse()
    with pytest.raises(ValueError):
        verify_persisted_decision_receipt(bad, task, outcome, approximate=True)
    bad = deepcopy(row)
    bad["decisions"][0]["unknown"] = [bad["decisions"][0]["arm"]]
    with pytest.raises(ValueError):
        verify_persisted_decision_receipt(bad, task, outcome, approximate=True)
    bad = deepcopy(row)
    bad["decisions"][0]["proxy_score"] = float("nan")
    with pytest.raises(ValueError):
        verify_persisted_decision_receipt(bad, task, outcome, approximate=True)
    with pytest.raises(ValueError):
        verify_persisted_decision_receipt(row, task, [True, 9], approximate=True)


def test_immutable_pilot_production_purpose_and_disjoint_world_stages():
    plan, actor, p, _, _ = fixture()
    prod = generation(plan, actor, p)
    require_production_identity(prod)
    pilot_plan = dict(plan, purpose="qualification-pilot", stages=list(PILOT_STAGES["fatal"]))
    pilot = generation(pilot_plan, actor, p)
    assert pilot["purpose"] == "qualification-pilot" and terminal_stem(pilot) != terminal_stem(prod)
    assert set(pilot["stages"]).isdisjoint(prod["stages"])
    assert set(sum((list(v) for v in PILOT_STAGES.values()), [])).isdisjoint(
        sum((list(v) for v in STAGES.values()), [])
    )
    with pytest.raises(ValueError, match="never learner"):
        require_production_identity(pilot)
    with pytest.raises(ValueError):
        generation(dict(plan, purpose="qualification-pilot"), actor, p)
    with pytest.raises(ValueError):
        generation({k: v for k, v in plan.items() if k != "purpose"}, actor, p)
    with pytest.raises(ValueError):
        terminal_stem(dict(pilot, purpose="production-labels"))


def test_smoke_stage_only_dedicated_nonreusable_identity():
    plan, actor, p, sp, raw = fixture()
    prod = generation(plan, actor, p)
    smoke = dict(prod, purpose="qualification-smoke", stages=list(SMOKE_STAGES["fatal"]))
    assert "qualification-smoke" in terminal_stem(smoke)
    assert set(smoke["stages"]).isdisjoint(prod["stages"]) and set(smoke["stages"]).isdisjoint(PILOT_STAGES["fatal"])
    with pytest.raises(ValueError, match="dedicated actual diagnostic"):
        generation(dict(plan, purpose="qualification-smoke", stages=list(SMOKE_STAGES["fatal"])), actor, p)
    with pytest.raises(ValueError, match="no production/pilot source"):
        verify_source_manifest(raw, smoke, sp)
    with pytest.raises(ValueError, match="never learner"):
        require_production_identity(smoke)


def test_uncertain_behavior_shortage_receipt_never_false_proxy():
    arm = (0, (0,))
    task = (0, arm, 858800001)
    chosen = (0, (1,))
    unknown = (0, (2,))
    outcome = [False, 1]
    for d in (
        Decision(chosen, None, "behavior-only-public-uncertain", (chosen,), (chosen, unknown), 2),
        Decision(
            chosen,
            None,
            "behavior-only-public-uncertain",
            (chosen,),
            (chosen,),
            None,
            dict(
                kind="CandidatePhysicalSlotShortage",
                action="PLAY",
                item="physical-slot",
                requested=101,
                limit=100,
                lower_bound=True,
            ),
        ),
    ):
        row = decision_receipt(
            [task], [(task, *arm), (task, *chosen)], [(task, d)], {task: outcome}, approximate={task: False}
        )[0]
        assert verify_persisted_decision_receipt(row, task, outcome, approximate=False) == row
        assert row["decisions"][0]["proxy_score"] is None
        with pytest.raises(ValueError):
            decision_receipt(
                [task],
                [(task, *arm), (task, *chosen)],
                [(task, replace(d, proxy_score=1.0))],
                {task: outcome},
                approximate={task: False},
            )


def test_actual_progress_reducer_and_no_win_harm():
    from successor_bootstrap_receipt import require_production_identity
    from successor_pilot import canonical_progress, paired_progress_labels

    moves=[(0,(0,)),(0,(1,))]
    progress=canonical_progress([2,True],[[1,1,2,True,1.2],[0,0,1,False,None]],moves=moves,outcome=[False,1])
    assert progress["summary"]==dict(blinds=1,bosses=1,highest_ante=2,current_blind_clear=True,current_blind_score_ratio=1.2)
    with pytest.raises(ValueError,match="terminal/progress"):
        canonical_progress([2,True],progress["events"],moves=moves,outcome=[False,3])
    p=progress["summary"]
    q=dict(p,bosses=2,highest_ante=3)
    row=dict(confirmation_actions=[(0,(0,)),(0,(1,))],confirmation=[[False,1]]*48,confirmation_progress=[[p]*24,[q]*24])
    row["confirmation"]=[[[False,1]]*24,[[False,3]]*24]
    result=paired_progress_labels(row)[0]
    assert result["tier"]=="progress-aux" and result["progress_aux"]["g"]==24
    row["confirmation_progress"][1][0]=dict(q,bosses=None)
    incomplete=paired_progress_labels(row)[0]
    assert incomplete["tier"]=="control" and not incomplete["progress_aux"]["complete"]
    row["confirmation_progress"][1][0]=q
    row["confirmation"][0][0]=[True,9]
    result=paired_progress_labels(row)[0]
    assert result["progress_aux"] is None and result["wins_h"]==1
    row["confirmation"]=[[[False,1]]*24,[[False,1]]*24]
    row["confirmation_progress"]=[[p]*24,[p]*24]
    assert paired_progress_labels(row)[0]["tier"]=="control"
    with pytest.raises(ValueError,match="never learner"):
        require_production_identity(dict(schema=SCHEMA,policy_kind=KIND,purpose="qualification-pilot-incomplete",role="fatal",stages=[8584,8585],native="a"*64,policy_sha="b"*64,source_policy_sha="b"*64,source_base=80400000600))


def test_v2_policy_dispatch_and_distinct_stage_namespace():
    from successor_bootstrap_receipt import KIND_V2, SCHEMA_V2, SOURCE_SCHEMAS, policy_module, stages_for, terminal_stem
    from successor_journal import _bootstrap, require_active_bootstrap_policy

    assert policy_module(KIND_V2).KIND==KIND_V2
    assert SOURCE_SCHEMAS[KIND_V2]!=SOURCE_SCHEMA
    stages=stages_for("qualification-pilot-incomplete",KIND_V2)
    assert stages=={"fatal":(8590,8591),"build":(8592,8593)}
    v2=dict(schema=SCHEMA_V2,policy_kind=KIND_V2,purpose="qualification-pilot-incomplete",role="fatal",stages=list(stages["fatal"]),native="a"*64,policy_sha="b"*64,source_policy_sha="b"*64,source_base=80400001200)
    assert _bootstrap(v2) and "80400001200_qualification-pilot-incomplete_fatal" in terminal_stem(v2)
    with pytest.raises(ValueError,match="schema"):
        _bootstrap(dict(v2,schema=SCHEMA))
    with pytest.raises(ValueError,match="role/stage"):
        terminal_stem(dict(v2,stages=[8584,8585]))
    with pytest.raises(ValueError,match="policy identity"):
        policy_module("native-bootstrap-unknown")
    with pytest.raises(ValueError,match="not independently qualified"):
        require_active_bootstrap_policy(KIND_V2)
    with pytest.raises(ValueError,match="not independently qualified"):
        require_active_bootstrap_policy(KIND)
