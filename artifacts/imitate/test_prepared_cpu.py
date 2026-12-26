"""Prepared CPU and CUDA evidence identities must never mix."""

import hashlib
import json
import sqlite3
from types import SimpleNamespace

import label_journal as journal
import mechanic_terminal_teacher as teacher
import own_unified_preferences as trainer
import pytest
import torch


def test_prepared_cpu_mock_journal_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "JOURNAL", tmp_path / "labels.sqlite")
    real_sha = journal.sha
    monkeypatch.setattr(journal, "sha", lambda p: "historical" if str(p).endswith(".so") else real_sha(p))
    monkeypatch.setattr(journal, "PAUSE", tmp_path / "pause")
    monkeypatch.setattr(teacher, "BASE", tmp_path)
    monkeypatch.setattr(teacher, "JOURNAL", journal.JOURNAL)
    model_path, ranker_path = tmp_path / "model", tmp_path / "ranker"
    model_path.write_bytes(b"fixture")
    ranker_path.write_bytes(b"ranker")
    monkeypatch.setattr(teacher, "MODEL", model_path)
    monkeypatch.setattr(teacher, "RANKER", ranker_path)
    monkeypatch.setattr(journal, "gpu", lambda: pytest.fail("CPU acquired GPU lock"))
    model = torch.nn.Linear(2, 2)
    model.eval_fp32 = True
    torch.set_float32_matmul_precision("highest")
    version = "prepared-1:cpu-fp32:2:2:2:digest:fixture"
    cuda = "prepared-1:cuda-bf16:2:2:2:digest:fixture"
    rows = [{"deck": "b_red", "seed": 1, "fingerprint": [1, 2], "script": "seed X"}]
    tasks = [(0, (0, ()), 1), (0, (1, ()), 1)]
    calls = []

    def grade(model, dev, batch):
        assert dev.type == "cpu" and model.eval_fp32
        assert model(torch.ones(1, 2)).dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        calls.append(batch)
        return {t: [True, 9] for t in batch}

    native = SimpleNamespace(rows=rows, n=2, grade=grade)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = journal.run_batched(
            "fixture-discovery",
            native,
            model,
            torch.device("cpu"),
            tasks,
            "grade",
            model_path,
            ranker_path,
            version=version,
        )
    assert len(out) == 2 and len(calls) == 1
    teacher.prepared_generation_guard("fixture", version)
    teacher.resume_guard("fixture-discovery", native, tasks, version, dev="cpu")
    with pytest.raises(ValueError, match="generation"):
        teacher.prepared_generation_guard("fixture", cuda)
    with pytest.raises(ValueError, match="precision mismatch"):
        journal.run_batched(
            "fixture-discovery",
            native,
            model,
            torch.device("cpu"),
            tasks,
            "grade",
            model_path,
            ranker_path,
            version=cuda,
        )
    with pytest.raises(ValueError, match="incompatible"):
        teacher.resume_guard("fixture-discovery", native, tasks[::-1], version, dev="cpu")
    assert (
        journal.run_batched(
            "fixture-discovery",
            native,
            model,
            torch.device("cpu"),
            tasks,
            "grade",
            model_path,
            ranker_path,
            version=version,
        )
        == out
    )
    assert len(calls) == 1
    with sqlite3.connect(journal.JOURNAL) as db:
        name, meta = db.execute("select name,metadata from runs").fetchone()
        assert json.loads(meta)["version"] == version
        assert name == "fixture-discovery:" + hashlib.sha256(meta.encode()).hexdigest()[:20]
    assert journal.journal_version(1, "cpu") == "1:cpu-fp32"
    assert journal.journal_version(1, "cuda") == 1
    assert journal.journal_version(cuda, "cuda") == cuda
    model.eval_fp32 = False
    with pytest.raises(ValueError, match="explicit FP32"):
        journal.run_batched(
            "fixture-discovery",
            native,
            model,
            torch.device("cpu"),
            tasks,
            "grade",
            model_path,
            ranker_path,
            version=version,
        )


@pytest.mark.parametrize("mode", ["cpu-fp32", "cuda-bf16"])
def test_strict_prepared_receipt_mode_and_tamper(mode, tmp_path, monkeypatch):
    stem = "last_blind_rescue_teacher"
    monkeypatch.setattr(trainer, "BASE", tmp_path)
    source = tmp_path / "overnight_coverage.jsonl.gz"
    source.write_bytes(b"fixture")
    r = {"deck": "b_red", "seed": 1, "script": "seed X", "fingerprint": [1, 2]}
    cs = [(0, ()), (1, ())]
    stages = teacher.PREPARED[stem]
    plan = {
        "stages": stages,
        "model_sha": "m",
        "ranker_sha": "r",
        "wheel_sha": "n",
        "source_sha": journal.sha(source),
        "roots": [{"root": r, "actions": cs}],
    }
    path = tmp_path / f"{stem}.plan.json"
    path.write_text(journal.encode(plan))
    digest = journal.sha(path)
    version = f"prepared-1:{mode}:2:2:2:{digest}:fixture"
    p = trainer.Provenance.__new__(trainer.Provenance)
    p.model, p.ranker, p.native = "m", "r", "n"
    p.runs = []
    p.cache = {}
    p.prepared_cache = {}
    for phase, stage in zip(("discovery", "confirm"), stages, strict=True):
        tasks = teacher.stage_tasks({0: cs}, stage, 2)
        meta = {
            "tasks": journal.task_hash(tasks, [r]), "model": "m", "ranker": "r", "native": "n", "method": "grade", "version": version
        }
        name = f"{stem}-{phase}:" + hashlib.sha256(journal.encode(meta).encode()).hexdigest()[:20]
        p.runs.append((name, meta))
        p.cache[name] = {journal.encode(t): [True, 9] if t[1] == cs[0] else [False, 3] for t in tasks}
    row = {
        "root_index": 0,
        "root": r,
        "actions": cs,
        "discovery": [[[True, 9]] * 2, [[False, 3]] * 2],
        "seeds": trainer.worlds(0, stages[0], 2),
        "confirmation_actions": cs,
        "confirmation": [[[True, 9]] * 2, [[False, 3]] * 2],
        "confirmation_seeds": trainer.worlds(0, stages[1], 2),
    }
    report = json.loads(journal.encode({"roots": [row]}))
    if mode == "cpu-fp32":
        report["prepared_receipt"] = {"version": version}
    assert p.prepared(stem, report, plan, digest)
    row = report["roots"][0]
    assert (
        p.prepared_label(stem, report, row, *trainer.terminal(stem, row))
        == f"verified:{'cpu-fp32' if mode == 'cpu-fp32' else 'gpu'}:n"
    )
    assert not p.prepared(stem, dict(report, prepared_receipt={"version": "tampered"}), plan, digest)
    if mode == "cpu-fp32":
        assert not p.prepared(stem, {"roots": report["roots"]}, plan, digest)
    name, meta = p.runs[1]
    other = "cuda-bf16" if mode == "cpu-fp32" else "cpu-fp32"
    p.runs[1] = (name, dict(meta, version=version.replace(mode, other)))
    assert not p.prepared(stem, report, plan, digest)


def test_typed_auxiliary_overlap_requires_exact_canonical_split(tmp_path):
    source = tmp_path / "overnight_coverage.jsonl.gz"
    source.write_bytes(b"fixture")
    terminal_path = tmp_path / "last_blind_rescue_teacher.plan.json"
    root = {"deck": "b_red", "seed": 1, "script": "seed X", "fingerprint": [1, 2]}
    terminal_path.write_text(json.dumps({"roots": [{"root": root}], "stages": [8430, 8431]}))
    typed_path = tmp_path / "typed_capacity_targets.plan.json"
    part = trainer.split(root)
    evidence = {
        "source_plan": terminal_path.stem,
        "source_group": trainer.seed_group(root),
        "split": part,
        "source_outcome": "loss",
    }
    aux = {
        "schema": "typed-target-plan-v1",
        "source_path": source.name,
        "source_sha": journal.sha(source),
        "model_sha": "a" * 64,
        "wheel_sha": "b" * 64,
        "ranker_sha": "c" * 64,
        "source_plans": {terminal_path.stem: journal.sha(terminal_path)},
        "source_groups": 1,
        "source_splits": {part: 1},
        "roots": [{"root": root, "actions": [[0, []]], "evidence": evidence}],
    }
    typed_path.write_text(json.dumps(aux))
    teacher.check_plan_collisions(terminal_path, [root], (8430, 8431))
    # Exact same seed is allowed ONLY for this verified auxiliary modality.
    clone = tmp_path / "some_other_terminal.plan.json"
    clone.write_text(json.dumps({"roots": [{"root": dict(root, seed=2, fingerprint=[4, 5])}]}))
    with pytest.raises(ValueError, match="root identity collision"):
        teacher.check_plan_collisions(terminal_path, [root], (8430, 8431))
    clone.unlink()
    aux["roots"][0]["evidence"]["split"] = "test" if part != "test" else "train"
    typed_path.write_text(json.dumps(aux))
    with pytest.raises(ValueError, match="split identity mismatch"):
        teacher.check_plan_collisions(terminal_path, [root], (8430, 8431))
    evidence["split"] = part
    aux["stages"] = [9990, 9991]  # terminal namespace must be absent, even disjoint
    typed_path.write_text(json.dumps(aux))
    with pytest.raises(ValueError, match="schema or terminal namespace"):
        teacher.check_plan_collisions(terminal_path, [root], (8430, 8431))
    del aux["stages"]
    evidence["source_group"] = "wrong"
    typed_path.write_text(json.dumps(aux))
    with pytest.raises(ValueError, match="split identity mismatch"):
        teacher.check_plan_collisions(terminal_path, [root], (8430, 8431))
    proof = trainer.Provenance.__new__(trainer.Provenance)
    assert proof.label("typed_capacity_targets", {}, {}, [], [], []) == "auxiliary_not_terminal"


def test_clean_manifest_source_and_receiver(tmp_path, monkeypatch):
    import gzip
    import zlib

    import paired_fp32_eval as evaluate
    from antezero_agent.env import DECKS
    from paired_fp32_eval import CLEAN_HARVEST_SEED

    monkeypatch.setattr(teacher, "BASE", tmp_path)
    monkeypatch.setattr(trainer, "BASE", tmp_path)
    monkeypatch.setattr(evaluate, "CLEAN_HARVEST_COHORTS", {CLEAN_HARVEST_SEED: 15})
    model, ranker = tmp_path / "model", tmp_path / "ranker"
    model.write_bytes(b"actor")
    ranker.write_bytes(b"ranker")
    monkeypatch.setattr(teacher, "MODEL", model)
    monkeypatch.setattr(teacher, "RANKER", ranker)
    native = journal.CLEAN_NATIVE
    stem = journal.CLEAN_STEM
    prefix = f"clean_coverage_{native[:16]}"
    source, dbpath, manifest_path = (tmp_path / f"{prefix}{suffix}" for suffix in (".jsonl.gz", ".sqlite3", ".manifest.json"))
    meta = {
        "base": CLEAN_HARVEST_SEED, "games": 15, "model": journal.sha(model), "ranker": journal.sha(ranker), "native": native,
        "schema": "clean-public-harvest-v1", "coverage_version": 2, "precision": "FP32", "device": "cpu", "stake": 8,
        "torch_threads": 2, "native_threads": 2, "terminal_labels": "none; only newly harvested public own roots",
        "torch": "fixture", "shard": 15,
    }
    generation = json.dumps(meta, sort_keys=True)
    records = []
    with gzip.open(source, "wb") as stream, sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE clean_generation(metadata TEXT)")
        db.execute("INSERT INTO clean_generation VALUES (?)", (generation,))
        db.execute("CREATE TABLE games(run TEXT,deck TEXT,seed INTEGER,payload BLOB)")
        for i, deck in enumerate(DECKS):
            seed = CLEAN_HARVEST_SEED + i
            outcome = {"won": False, "ante": 5, "terminated": True, "truncated": False}
            script = f"seed G{i} deck {deck} stake 8"
            r = {"deck": deck, "seed": seed, "script": script, "fingerprint": [i, 1], "action": 6, "picks": [],
                     "ante": 2, "family": "shop", "outcome": outcome, "opportunities": ["BUY"]}
            ep = {"deck": deck, "seed": seed, "final_script": script, "outcome": outcome, "roots": [r]}
            raw = json.dumps(ep).encode()
            stream.write(raw + b"\n")
            db.execute("INSERT INTO games VALUES (?,?,?,?)", (generation, deck, seed, zlib.compress(raw)))
            records.append(r)
    manifest = {"meta": meta, "source_path": source.name, "source_sha": journal.sha(source), "source_groups": 15,
                    "deck_games": dict.fromkeys(DECKS, 1)}
    manifest_path.write_text(json.dumps(manifest))
    plan = {"source_manifest": manifest_path.name, "source_manifest_sha": journal.sha(manifest_path),
                "source_path": source.name, "source_sha": manifest["source_sha"], "model_sha": journal.sha(model),
                "ranker_sha": journal.sha(ranker), "wheel_sha": native, "stages": list(teacher.PREPARED[stem]),
                "roots": [{"root": dict(records[0], focus="build"), "actions": [[6, []], [7, []]]}]}
    path = tmp_path / f"{stem}.plan.json"
    path.write_text(journal.encode(plan))
    verified = teacher.clean_plan_source(plan, journal.sha(model), journal.sha(ranker), native)
    assert len(list(teacher.clean_episodes(*verified))) == 15
    proof = trainer.Provenance.__new__(trainer.Provenance)
    proof.native, proof.model, proof.ranker = native, journal.sha(model), journal.sha(ranker)
    proof.qualified = {native}
    row = plan["roots"][0]["root"]
    cs = [(6, ()), (7, ())]
    for mode in ("cpu-fp32", "cuda-fp32"):
        proof.runs, proof.cache, proof.prepared_cache = [], {}, {}
        digest = journal.sha(path)
        v = f"prepared-2:{mode}:2:2:2:{digest}:fixture:2:{2 if mode.startswith('cpu') else 6}"
        for phase, stage in zip(("discovery", "confirm"), teacher.PREPARED[stem], strict=True):
            tasks = teacher.stage_tasks({0: cs}, stage, 2)
            m = {"tasks": journal.task_hash(tasks, [row]), "model": proof.model, "ranker": proof.ranker,
                 "native": native, "method": "grade", "version": v}
            name = f"{stem}-{phase}:" + hashlib.sha256(journal.encode(m).encode()).hexdigest()[:20]
            proof.runs.append((name, m))
            proof.cache[name] = {journal.encode(x): [True, 9] if x[1] == cs[0] else [False, 3] for x in tasks}
        report = json.loads(journal.encode({"prepared_receipt": {"version": v}, "roots": [{
            "root_index": 0, "root": row, "actions": cs, "discovery": [[[True, 9]] * 2, [[False, 3]] * 2],
            "seeds": trainer.worlds(0, teacher.PREPARED[stem][0], 2), "confirmation_actions": cs,
            "confirmation": [[[True, 9]] * 2, [[False, 3]] * 2],
            "confirmation_seeds": trainer.worlds(0, teacher.PREPARED[stem][1], 2),
        }]}))
        assert proof.prepared(stem, report, plan, digest)
        assert proof.prepared_label(stem, report, report["roots"][0], *trainer.terminal(stem, report["roots"][0])).startswith("verified:")
        assert not proof.prepared(stem, {"roots": report["roots"]}, plan, digest)
        name, m = proof.runs[1]
        proof.runs[1] = (name, dict(m, version=v.replace(mode, "cuda-bf16")))
        assert not proof.prepared(stem, report, plan, digest)

    with pytest.raises(ValueError, match="manifest"):
        teacher.clean_plan_source(dict(plan, source_manifest="overnight_coverage.manifest.json"),
                                  journal.sha(model), journal.sha(ranker), native)
    with pytest.raises(ValueError, match="verbatim"):
        teacher.clean_plan_source(dict(plan, roots=[{"root": dict(records[0], action=7), "actions": [[7, []], [6, []]]}]),
                                  journal.sha(model), journal.sha(ranker), native)
    # Stale/modified manifest and incomplete durable DB fail closed.
    with pytest.raises(ValueError, match="hash changed"):
        teacher.clean_plan_source(dict(plan, source_manifest_sha="bad"), journal.sha(model), journal.sha(ranker), native)
    with sqlite3.connect(dbpath) as db:
        db.execute("DELETE FROM games WHERE seed=?", (records[0]["seed"],))
    with pytest.raises(ValueError, match="incomplete"):
        teacher.clean_plan_source(plan, journal.sha(model), journal.sha(ranker), native)
    proof = trainer.Provenance.__new__(trainer.Provenance)
    proof.native = native
    with pytest.raises(ValueError, match="only its own"):
        trainer.load(["last_blind_rescue_teacher"], proof, False)
    proof.native = "old"
    with pytest.raises(ValueError, match="corrected"):
        trainer.load([stem], proof, False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_clean_prepared_exact_modality_journal(device, tmp_path, monkeypatch):
    import contextlib

    monkeypatch.setattr(journal, "require_clean_native", lambda _: None)
    monkeypatch.setattr(journal, "ROOT", tmp_path)
    old = tmp_path / "historical.sqlite3"
    old.write_bytes(b"do not open")
    monkeypatch.setattr(journal, "JOURNAL", old)
    monkeypatch.setattr(journal, "gpu", contextlib.nullcontext)
    monkeypatch.setattr(journal.torch.cuda, "empty_cache", lambda: None)
    model_path, ranker_path = tmp_path / "model", tmp_path / "ranker"
    model_path.write_bytes(b"actor")
    ranker_path.write_bytes(b"ranker")
    real_sha = journal.sha
    monkeypatch.setattr(journal, "sha", lambda p: journal.CLEAN_NATIVE if str(p).endswith(".so") else real_sha(p))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = torch.nn.Linear(2, 2).eval()
    model.eval_fp32 = True
    monkeypatch.setattr(model, "to", lambda _: model)
    stem = journal.CLEAN_STEM
    precision = f"{device}-fp32"
    version = f"prepared-2:{precision}:2:2:2:digest:fixture:2:{2 if device == 'cpu' else 6}"
    rows = [{"deck": "b_red", "seed": 1, "script": "seed X", "fingerprint": [1, 2]}]
    tasks = [(0, (0, ()), 1), (0, (1, ()), 1)]

    def grade(model, dev, batch):
        assert torch.device(dev).type == device and model.eval_fp32
        assert not torch.is_autocast_enabled(torch.device(dev).type)
        return {t: [True, 9] for t in batch}

    native = SimpleNamespace(rows=rows, n=2, grade=grade)
    assert len(journal.run_batched(stem+"-discovery", native, model, device, tasks, "grade", model_path, ranker_path, version=version)) == 2
    assert old.read_bytes() == b"do not open"
    monkeypatch.setattr(teacher, "BASE", tmp_path)
    monkeypatch.setattr(teacher, "MODEL", model_path)
    monkeypatch.setattr(teacher, "RANKER", ranker_path)
    teacher.prepared_generation_guard(stem, version)
    teacher.resume_guard(stem+"-discovery", native, tasks, version, dev=device)
    other = f"prepared-2:{'cuda-fp32' if device == 'cpu' else 'cpu-fp32'}:2:2:2:digest:fixture:2:{6 if device == 'cpu' else 2}"
    with pytest.raises(ValueError, match="generation"):
        teacher.prepared_generation_guard(stem, other)

    with sqlite3.connect(journal.journal_path(stem)) as db:
        _, raw = db.execute("SELECT name,metadata FROM runs").fetchone()
        assert json.loads(raw)["version"] == version
    with pytest.raises(ValueError, match="precision"):
        journal.journal_version(version, "cuda" if device == "cpu" else "cpu")
    with pytest.raises(ValueError, match="identity"):
        journal.run_batched(stem+"-discovery", native, model, device, tasks, "grade", model_path, ranker_path, version=1)
    with pytest.raises(ValueError, match="identity"):
        journal.run_batched("historical", native, model, device, tasks, "grade", model_path, ranker_path, version=version)
    with pytest.raises(ValueError, match="thread"):
        journal.journal_version(version.rsplit(":", 1)[0]+":7", device)


def test_clean_selection_keeps_independent_source_groups():
    from antezero_agent.env import DECKS

    rows = []
    for i in range(150):
        deck = DECKS[i % len(DECKS)]
        for mode in ("build", "rescue"):
            r = {"seed": i, "deck": deck, "ante": 6 if mode == "rescue" else 2, "script": f"seed G{i}", "focus": mode}
            rows.append({"root": r, "evidence": {"proxy_positive": i % 2 == 0}})
    out, decks, splits, modes = teacher.select_clean_curriculum(rows)
    assert len(out) == 96
    assert len({trainer.seed_group(e["root"]) for e in out}) == 96
    assert set(decks) == set(DECKS) and min(splits["val"], splits["test"]) >= 8
    assert min(modes.values()) >= 20


def test_opening_clean_namespace_and_exclusions(tmp_path):
    import opening_clean_plan as opening

    stem = journal.CLEAN_OPENING_STEM
    assert teacher.PREPARED[stem] == journal.SELECTED_CLEAN.opening_stages
    assert journal.journal_path(stem) == journal.journal_path(journal.CLEAN_STEM)
    assert journal.pause_path(stem + "-confirm") == journal.pause_path(journal.CLEAN_STEM)
    assert not journal.is_clean_stage(journal.CLEAN_STEM + "-unknown")
    assert stem in trainer.STEMS
    assert trainer.journal_prefix(stem, {}) == stem + "-confirm"
    prior = dict(seed=123, script="seed OLD deck b_black stake 8\n", fingerprint=[1, 2])
    for i, name in enumerate(opening.EXCLUSIONS):
        data = dict(roots=[dict(root=dict(prior, seed=123 + i, fingerprint=[1 + i, 2 + i]))])
        (tmp_path / name).write_text(json.dumps(data))
    _, _, _, hashes = opening.exclusions(tmp_path)
    root = dict(seed=456, script="seed NEW deck b_black stake 8\n", fingerprint=[7, 8])
    plan = dict(
        schema=opening.SCHEMA,
        exclusion_sha=hashes,
        reserved_discovery=sorted(opening.DISCOVERY),
        roots=[dict(root=root)],
    )
    opening.validate_exclusion(plan, tmp_path)
    for conflict in (
        dict(root, seed=123),
        dict(root, script=prior["script"]),
        dict(root, fingerprint=prior["fingerprint"]),
        dict(root, seed=min(opening.DISCOVERY)),
    ):
        with pytest.raises(ValueError, match="overlaps"):
            opening.validate_exclusion(dict(plan, roots=[dict(root=conflict)]), tmp_path)
    (tmp_path / opening.EXCLUSIONS[0]).write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        opening.validate_exclusion(plan, tmp_path)


def test_exact_order_held_no_score_and_useful_target(monkeypatch):
    import numpy as np
    import order_clean_plan as order

    assert np.array_equal(order.useful([[500, 0, 0, 0], [1, 1, 0, 0], [15, 0, 0, 1]], 100), [1., 1., -.85])
    base, swap, hand = (0, (0, 1)), (teacher.REORDER, (1, 0)), (0, (1, 0))
    arms = (base, {base: [], swap: [(1, 0)]}, {base: ([], 3), hand: ([(1, 0)], 3)}, lambda a: a, ["copy"])
    monkeypatch.setattr(order, "split", lambda r: "test")
    monkeypatch.setattr(order, "probe", lambda *a: pytest.fail("held score probe"))
    got, ev = order.nominate(SimpleNamespace(blind_chips=100, chips=0), {}, arms)
    assert got == [base, swap, hand]
    assert not ev["short_probe"] and not any(k.startswith("score_probe") for k in ev)


def test_exact_order_train_freezes_discovery_nomination(monkeypatch):
    import order_clean_plan as order

    monkeypatch.setattr(order, "split", lambda r: "train")
    base, good, bad = (0, (0, 1)), (teacher.REORDER, (1, 0)), (teacher.REORDER, (0, 1))
    arms = (base, {base: [], good: [(1, 0)], bad: [(0, 1)]}, {base: ([], 3)}, lambda a: a, ["flat-xmult"])
    calls=[]
    def probe(g, base, jm, cards, root, stage, indexes):
        calls.append((stage, tuple(indexes)))
        scores = {base: 10, good: 50, bad: 2} if stage == "discovery" else {base: 10, good: 1, bad: 70}
        return {a: [[scores[a], 0, 0, 0] for _ in indexes] for a in jm}
    monkeypatch.setattr(order, "probe", probe)
    chosen, ev = order.nominate(SimpleNamespace(blind_chips=100, chips=0), {}, arms)
    assert chosen == [base, good, bad]
    assert calls == [("discovery", (0, 1)), ("confirmation", (0, 1, 2, 3))]
    assert ev["positive"] and ev["adverse"]
    assert ev["score_probe_confirmation"][1][0][0] == 1


def test_short_order_target_ties_and_adverse():
    import fit_order_clean as fit

    ref = torch.tensor([-1., -2., -3.])
    target = fit.teacher_target(ref, [.2, .2, .2])
    assert torch.allclose(target,ref.softmax(0))
    changed=fit.teacher_target(ref,[.2,.7,-.3])
    assert changed[1]/changed[0]>target[1]/target[0]
    assert changed[2]/changed[0]<target[2]/target[0]
    assert fit.reward([[20,0,0,0],[1,1,0,0],[20,0,0,1]],100).tolist()==[.2,1.25,-.8]


def test_short_order_epoch_gate_preserves_zero_baseline():
    import fit_order_clean as fit

    good=dict(informative=3,conditional_gain=.02,actual_macro_gain=.001,worst_retention_rms=.1,quality=.01)
    assert fit.admissible(good)
    for key,value in (("informative",1),("conditional_gain",0),("actual_macro_gain",0),("worst_retention_rms",.31),("quality",0)):
        assert not fit.admissible(good|{key:value})


def test_short_order_metrics_json_receipt(monkeypatch):
    import fit_order_clean as fit
    import numpy as np

    ids = np.array([0, 1], dtype=np.int64)
    labels = [np.array([0., .5]), np.array([0., .2])]
    ref = [torch.tensor([-2., -3.]), torch.tensor([-3., -2.])]
    rc = torch.tensor([-2., -3.])
    controls = [(0, (0, (0,))), (1, (0, (1,)))]
    monkeypatch.setattr(fit, "lps", lambda *a: ref)
    monkeypatch.setattr(fit, "rc_lps", lambda *a: rc)
    baseline = fit.metrics(None, None, None, controls, labels, ref, rc, ids, ids)
    logged = json.loads(json.dumps(dict(epoch=0, **baseline)))
    assert type(logged["informative"]) is int and logged["informative"] == 2
    assert logged["conditional_gain"] == logged["actual_macro_gain"] == 0.
    assert json.loads(json.dumps(dict(baseline=baseline))) == dict(baseline=baseline)


def test_order_proposal_ordered_prefix_unknown_stop_and_zero_adapter():
    import order_proposal_features as op

    proposals = torch.tensor([[[0, 1, 2, -1, -1], [1, 0, 2, -1, -1], [0, 2, 1, -1, -1]]])
    f = torch.tensor([[[.3, .1, 0., 0., 0., 0.], [.7, .2, 0., 0., 0., 0.], [.1, 0., 0., 0., 0., 0.]]])
    valid = torch.tensor([[True, True, False]])
    p = op.prefix_features(proposals, f, valid, torch.tensor([[0, 1]]))
    q = op.prefix_features(proposals, f, valid, torch.tensor([[1, 0]]))
    assert p[0, 2, 0] == f[0, 0, 0] and q[0, 2, 0] == f[0, 1, 0]
    assert p[0, 2, -1] == q[0, 2, -1] == 1 and not p[0, 4].any()
    stop = op.prefix_features(proposals, f, valid, torch.tensor([[0, 1, 2]]))
    assert stop[0, op.MAX_HAND, -1] == 1
    assert not op.prefix_features(proposals, f, valid, torch.tensor([[0, 2]])).any()
    assert not op.prefix_features(proposals, f, valid, torch.tensor([[0, -1]])).any()
    assert not op.gate_features(f[:, :0], valid[:, :0]).any()
    adapter = op.OrderProposalResidual()
    baseline = torch.randn(1, op.MAX_HAND + 1)
    assert torch.equal(baseline, baseline + adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]])))
    gate = torch.randn(1)
    assert torch.equal(gate, gate + adapter.gate_delta(f, valid))
    with torch.no_grad():
        adapter.pick.weight[0, 0] = 1.
    a = adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]]))
    b = adapter.pick_delta(proposals, f, valid, torch.tensor([[1, 0]]))
    assert a[0, 2] != b[0, 2] and a[0, 4] == b[0, 4] == 0


def test_refill_scheduler_matches_fixed_task_identity_trace_and_outcomes(monkeypatch):
    import collections

    import numpy as np
    import own_terminal_teacher as teacher_native

    def fixture(cold=True):
        n = teacher_native.Native.__new__(teacher_native.Native)
        n.n = 2
        n.rows = [{"deck": "b_red"}]
        n.buf = (np.zeros((2, 1)), np.zeros((2, 1)), np.ones((2, 4), bool), np.zeros((2, 1)), np.zeros((2, 1)))
        n.public_computed = {0: (np.array([1.0]),)}
        seed, turn = np.zeros(2, int), np.zeros(2, int)
        # Deliberately hidden-dependent synthetic preview: a warm state-only
        # cache masks the seed-dependent change, a cold reset reveals it.
        cache = {}
        def computed(_, on):
            return (np.asarray([[cache.setdefault(int(j), 2.0 if seed[j] == 5 else 1.0)] for j in on]),)
        n.computed = SimpleNamespace(rows=computed)
        calls = []

        def reset(requests, reseed, lanes=None):
            assert reseed
            lanes = list(range(len(requests))) if lanes is None else list(lanes)
            mask = np.zeros(2, np.uint8)
            for k, (_, s) in zip(lanes, requests, strict=True):
                seed[k], turn[k], mask[k] = s, 0, 1
                if cold:
                    cache.pop(k, None)
            return mask

        def step(act, picks, active, *_):
            calls.append(tuple(seed[np.flatnonzero(active)]))
            turn[active.astype(bool)] += 1
            return dict(
                illegal=active.astype(bool) & (seed == 6) & (turn == 1),
                terminated=active.astype(bool) & (turn >= seed) & (seed != 7),
                truncated=active.astype(bool) & (turn >= seed) & (seed == 7),
                won=seed % 2 == 0,
                ante=np.minimum(seed, 8),
            )

        n.reset = reset
        n.verify = lambda on, _: [seed[j] != 4 for j in on]
        n.core = SimpleNamespace(step_active=step)
        return n, calls

    def greedy(_m, _dev, obs, *_):
        return np.ones(len(obs), np.int32), np.tile(np.array([2, 1, -1, -1, -1], np.int32), (len(obs), 1))

    monkeypatch.setattr(teacher_native, "greedy", greedy)
    tasks = [(0, (0, (3, 0)), s) for s in (1, 8, 2, 7, 3, 6, 4, 5)]
    fixed, fixed_steps = fixture()
    refill, refill_steps = fixture()
    a, b = collections.defaultdict(list), collections.defaultdict(list)
    old = fixed.grade(None, "cpu", tasks, trace=lambda t, x, p: a[t].append((x, p)))
    new = refill.grade_refill(None, "cpu", tasks, trace=lambda t, x, p: b[t].append((x, p)))
    assert old == new and a == b and len(refill_steps) < len(fixed_steps)
    assert new[tasks[3]] is None and new[tasks[5]] is None and new[tasks[6]] is None
    assert tasks[6] not in b and tasks[7] not in b and all(x[0] == (0, (3, 0)) for x in b.values())
    # The intentionally wrong warm-reset fixture demonstrates why a same-lane
    # cache is not proof of hidden invariance: it accepts the known bad world.
    warm, _ = fixture(cold=False)
    warm_trace = collections.defaultdict(list)
    c = warm.grade(None, "cpu", tasks, trace=lambda t, x, p: warm_trace[t].append((x, p)))
    assert c[tasks[7]] is not None and tasks[7] in warm_trace
    assert old[tasks[7]] is None and tasks[7] not in a
    with pytest.raises(ValueError, match="invalid refill"):
        refill.grade_refill(None, "cpu", tasks + tasks[:1])


def test_refill_journal_atomic_window_resume_and_quarantine(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "require_clean_native", lambda _: None)
    monkeypatch.setattr(journal, "ROOT", tmp_path)
    monkeypatch.setattr(journal.time, "sleep", lambda _: None)
    model_path, ranker_path = tmp_path / "model", tmp_path / "ranker"
    model_path.write_bytes(b"actor")
    ranker_path.write_bytes(b"ranker")
    real_sha = journal.sha
    monkeypatch.setattr(journal, "sha", lambda p: journal.CLEAN_NATIVE if str(p).endswith(".so") else real_sha(p))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = torch.nn.Linear(2, 2).eval()
    model.eval_fp32 = True
    stem = journal.CLEAN_STEM
    version = "prepared-3:cpu-fp32:2:2:2:digest:fixture:2:2"
    tasks = [(0, (0, ()), i) for i in range(10)]
    rows = [{"deck": "b_red", "seed": 1, "script": "seed X", "fingerprint": [1, 2]}]
    calls = []
    fail = True

    def grade(model, dev, window):
        calls.append(window)
        if fail and len(calls) == 2:
            raise KeyboardInterrupt
        return {t: [True, 8] for t in window}

    native = SimpleNamespace(rows=rows, n=2, grade_refill=grade)
    args = (stem + "-discovery", native, model, "cpu", tasks, "grade", model_path, ranker_path)
    monkeypatch.setattr(journal, "REFILL_NATIVE_SHA", None)
    with pytest.raises(ValueError, match="not qualified"):
        journal.run_batched(*args, version=version)
    assert not journal.journal_path(stem).exists()
    monkeypatch.setattr(journal, "REFILL_NATIVE_SHA", journal.CLEAN_NATIVE)
    with pytest.raises(KeyboardInterrupt):
        journal.run_batched(*args, version=version)
    with sqlite3.connect(journal.journal_path(stem)) as db:
        assert db.execute("select count(*) from results").fetchone()[0] == 8
    fail = False
    assert len(journal.run_batched(*args, version=version)) == 10
    assert calls == [tasks[:8], tasks[8:], tasks[8:]]
    with sqlite3.connect(journal.journal_path(stem)) as db:
        db.execute("delete from results where task=?", (journal.encode(tasks[0]),))
    with pytest.raises(ValueError, match="non-prefix"):
        journal.run_batched(*args, version=version)


def test_order_adapter_shared_macro_routes_and_legal_masks(monkeypatch):
    import computed as comp
    import numpy as np
    import order_proposal_features as op
    from puzzle_rollout_compute import action_logp
    from torch import nn

    n = 2
    data = op.pack_table([
        [([1, 0, -1, -1, -1], 1, [1., 0., 0., 0., 0., 0.]),
         ([4, 0, -1, -1, -1], 1, [2., 0., 0., 0., 0., 0.])],
        [([1, 0, -1, -1, -1], 1, [1., 0., 0., 0., 0., 0.])],
    ])
    c = {"order": tuple(torch.from_numpy(a) for a in data)}
    with pytest.raises(ValueError, match="invalid order proposal"):
        op.pack_table([[([1, 1, -1, -1, -1], 1, [0.] * op.ORDER_FEATURES)]])
    state = SimpleNamespace(step=lambda *a: torch.zeros(n, 1, op.MAX_HAND + 1))
    m = SimpleNamespace(
        actions=["REORDER_JOKERS", "PLAY_HIGH_CARD", "JOKER_FRONT_0"], computed=state,
        jmove_mask=torch.tensor([False, False, True]), jmove_gate=lambda r: torch.zeros(n, 1),
        d=1, sel_verb_reorder_jokers=0, sel_ht=torch.full((2,), -1),
        sel_q=lambda q: q[:, :1] * 0, sel_verb=nn.Embedding(2, 1), hand_emb=nn.Embedding(13, 1),
        sel_k=nn.Identity(), sel_cond=nn.Identity(), sel_he=torch.zeros(2), sel_stop=torch.zeros(1),
        _prep_hand_info=lambda info: None, _eval_hand=lambda chosen, prep: torch.full((n,), 12),
        enc=nn.Identity(), card_off=0, card_rows=1, cf=1,
    )
    ro = torch.zeros(n, 1)
    outputs = (torch.zeros(n, 3), None, torch.zeros(n, op.MAX_HAND, 1), ro,
               (torch.zeros(n, 1), torch.zeros(n, 1)), torch.zeros(n, 20, 1))
    m._rows = lambda *a: outputs
    monkeypatch.setattr(comp, "host_token_lengths", lambda *a: np.ones(n, int))
    monkeypatch.setattr(comp, "WithTokens", lambda *a: SimpleNamespace(configure=lambda *a: None))
    monkeypatch.setattr(comp.hs, "HandMasker", lambda *a, **k: SimpleNamespace(
        active=torch.zeros(n, dtype=torch.bool),
        card_stop=lambda chosen: (torch.zeros_like(chosen), torch.zeros(n, dtype=torch.bool)),
    ))
    legal = torch.tensor([[True, True, False], [False, True, True]])
    def actions():
        out = comp.forward(m, ro, ro.numpy(), c, amp=False)
        return action_logp(m, out[0], out[3], legal)

    args = ([m], [1.], [outputs], c, torch.arange(n), torch.tensor([0, 1]), torch.tensor([0, 1]),
            torch.full((n,), 2), torch.full((n,), 2), torch.full((n,), 7), torch.zeros(n, 1), None)
    def routes():
        greedy = comp.choose(*args)
        torch.manual_seed(234)
        sample, lp = comp.choose(*args, sample=True)
        forced, ent = comp.choose(*args, order=sample)
        return greedy, sample, lp, forced, ent

    base_actions, base = actions(), routes()
    m.computed.order_proposal = op.OrderProposalResidual()
    assert torch.equal(actions(), base_actions)
    assert all(torch.equal(a, b) for a, b in zip(base, routes(), strict=True))
    with torch.no_grad():
        m.computed.order_proposal.gate.weight[0, 0] = 3.
        m.computed.order_proposal.pick.weight[0, 0] = 10.
    a = actions()
    assert a[0, 0] > base_actions[0, 0] and torch.equal(a[1], base_actions[1])
    assert torch.equal(a[~legal], base_actions[~legal])
    greedy, sample, lp, forced, _ = routes()
    assert greedy[0, :2].tolist() == [1, 0] and torch.equal(greedy[1], base[0][1])
    assert ((greedy == -1) | (greedy < 3)).all() and ((sample == -1) | (sample < 3)).all()
    assert torch.allclose(lp, forced, atol=1e-6, rtol=0.)
    unknown = torch.tensor([[2, 0, -1, -1, -1], [0, 1, -1, -1, -1]])
    assert torch.isfinite(comp.choose(*args, order=unknown)[0]).all()



def test_coverage_v3_keeps_first_and_rolling_fatal_last_per_blind():
    from harvest_coverage import ACTIONS, CoverageV3

    def root(script, action, family, fp):
        return dict(script=script, action=ACTIONS.index(action), family=family, fingerprint=[fp, 0], picks=[])

    c = CoverageV3()
    prefix = "seed G deck b_red stake 8\nselect\n"
    first = root(prefix, "PLAY", "hand", 1)
    middle = root(prefix + "play 0\n", "DISCARD", "hand", 2)
    last = root(prefix + "play 0\ndiscard 1\n", "PLAY_PAIR", "hand", 3)
    shop = root(last["script"] + "play 0 1\ncash_out\n", "BUY_0", "shop", 4)
    pack = root(shop["script"] + "buy 0\nopen 0\n", "PICK_0", "tarot_pack", 5)
    second = root(pack["script"] + "pick 0\nend_shop\nselect\n", "PLAY", "hand", 6)
    for r in (first, middle, last, shop, pack, pack.copy(), second):
        if CoverageV3.relevant(r["family"], r["action"]):
            c.add(r)
    rows = c.finish([first, shop])
    assert [r["fingerprint"][0] for r in rows] == [1, 3, 4, 5, 6]
    assert [r["blind_ordinal"] for r in rows] == [1, 1, 1, 1, 2]
    assert rows[-1]["shop_visit"] == rows[-1]["pack_open"] == 1


def test_recovery_requests_and_ordered_inverse_skip_internal_and_auto_actions():
    from harvest_coverage import ACTIONS, recover_episode, recovery_picks, recovery_requests

    script = "\n".join(("seed G deck b_red stake 8", "select", "play 0", "cash_out", "buy 0", "open 0", "pick 0",
                        "end_shop", "skip", "select", "discard 0", "move_hand 1 4", "move_hand 0 2", "play 2 4")) + "\n"
    ep = dict(final_script=script, outcome={"won": False})
    requests = recovery_requests(ep, build=True)
    assert [ACTIONS[r["action"]] for r in requests] == ["BUY_0", "OPEN_0", "PICK_0", "END_SHOP", "DISCARD", "PLAY"]
    last = requests[-1]
    assert last["start"] == 11 and last["line"] == 13
    assert recovery_picks(script.splitlines()[11:13], last["targets"], set()) == [(0, 1), (1, 0)]
    assert recovery_picks(script.splitlines()[11:13], last["targets"], {0}) == [(1,)]
    assert recovery_picks(["move_hand 24 0"], (0,), set()) == []
    assert [ACTIONS[r["action"]] for r in recovery_requests(dict(ep, outcome={"won": True}))] == []
    with pytest.raises(ValueError, match="source hashes"):
        recover_episode(ep, requests, source_sha="bad", source_manifest_sha="bad", probe_seeds=[1, 2])
    with pytest.raises(ValueError, match="two independent"):
        recover_episode(ep, requests, source_sha="a"*64, source_manifest_sha="b"*64, probe_seeds=[1, 1])


def test_coverage_v3_native_capture_and_dormant_reservation(monkeypatch):
    import zlib

    import harvest_coverage as harvest
    import numpy as np
    from paired_fp32_eval import V3_HARVEST_GAMES, V3_HARVEST_SEED, all_clean_reserved_seeds

    assert set(range(V3_HARVEST_SEED, V3_HARVEST_SEED + V3_HARVEST_GAMES)) <= all_clean_reserved_seeds()
    monkeypatch.setattr(harvest, "V3_HARVEST_NATIVE", None)
    with pytest.raises(ValueError, match="qualified native"):
        harvest.require_coverage_v3("native", V3_HARVEST_SEED, V3_HARVEST_GAMES)
    monkeypatch.setattr(harvest, "V3_HARVEST_NATIVE", "native")
    with pytest.raises(ValueError, match="overflow contract"):
        harvest.require_coverage_v3("native", V3_HARVEST_SEED, V3_HARVEST_GAMES)
    monkeypatch.setattr(harvest, "require_v3_actor_contract", lambda: None)
    harvest.require_coverage_v3("native", V3_HARVEST_SEED, V3_HARVEST_GAMES)
    with pytest.raises(ValueError, match="exact reserved cohort"):
        harvest.require_coverage_v3("native", V3_HARVEST_SEED + 1, V3_HARVEST_GAMES)

    with pytest.raises(ValueError, match="occupancy contract absent"):
        harvest.v3_capture_native({}, object(), (), 0)
    # This fixture tests legacy capture chronology only, not successor eligibility.
    monkeypatch.setattr(harvest, "v3_capture_native", lambda *args: None)
    monkeypatch.setattr(harvest, "v3_transition_check", lambda *args: None)

    class Ranker:
        def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
            acts = np.zeros(len(obs), np.int32)
            picks = np.full((len(obs), 5), -1, np.int32)
            for i, row in enumerate(mask):
                acts[i] = next(j for j in map(harvest.ACTIONS.index, ("SELECT_BLIND", "PLAY", "END_SHOP")) if row[j])
                if harvest.ACTIONS[acts[i]] == "PLAY":
                    picks[i, 0] = 0
            return acts, picks

    model = torch.nn.Identity()
    with sqlite3.connect(":memory:") as con:
        con.execute("CREATE TABLE games(run TEXT,deck TEXT,seed INTEGER,payload BLOB,PRIMARY KEY(run,deck,seed))")
        group = json.dumps(dict(schema="clean-public-harvest-v3", coverage_version=3))
        assert harvest.record_shard([("b_black", 85550099)], con, group, model, Ranker(), 1, "cpu") == 1
        ep = json.loads(zlib.decompress(con.execute("SELECT payload FROM games").fetchone()[0]))
    assert ep["outcome"] == dict(won=False, ante=1, terminated=True, truncated=False)
    partition = harvest.coverage_v3_partition(ep["final_script"])
    assert all(ep[k] == v for k, v in partition.items())
    hand = [r for r in ep["roots"] if r["family"] == "hand"]
    assert len(hand) == 2 and all(r["blind_ordinal"] == 1 for r in hand)
    assert hand[-1]["script"] + "play 0\n" == ep["final_script"]
    assert all(r["action"] == harvest.ACTIONS.index("PLAY") and r["picks"] == [0] for r in hand)


def test_coverage_v3_role_and_complete_world_graph():
    from harvest_coverage import ACTIONS, coverage_v3_partition
    from mechanic_terminal_teacher import v3_complete_graph, v3_role_root

    script = "seed G deck b_red stake 8\nselect\nplay 0\ncash_out\nend_shop\nselect\nplay 0\n"
    partition = coverage_v3_partition(script)
    assert partition == coverage_v3_partition(script + "play 1\n")
    ep = dict(final_script=script, role="fatal", outcome={"won": True})
    r = dict(ante=1, family="hand", action=ACTIONS.index("PLAY"), blind_ordinal=2)
    assert v3_role_root(ep, r) and v3_role_root(dict(ep, outcome={"won": False}), r)
    assert not v3_role_root(ep, dict(r, blind_ordinal=1))
    assert v3_role_root(ep, dict(r, family="blind", blind_ordinal=0))
    assert not v3_role_root(dict(ep, role="build"), r)
    assert v3_role_root(dict(ep, role="build"), dict(r, family="spectral_pack"))
    a, b = (ACTIONS.index("PICK_0"), (0, 1)), (ACTIONS.index("PICK_0"), (1, 0))
    arms = [a, b]
    rec = dict(actions=arms, discovery=[[[False, 3]] * 8, [[True, 9]] * 8], seeds=list(range(8)),
               confirmation_actions=arms, confirmation=[[[False, 4]] * 24, [[True, 9]] * 24], confirmation_seeds=list(range(8, 32)))
    assert v3_complete_graph(arms, rec) == ("complete", set(arms), set(arms))
    assert v3_complete_graph(arms, dict(rec, confirmation_seeds=list(range(24))))[0] == "invalid-confirmation-panel"
    missing = dict(rec, confirmation_actions=[a], confirmation=[rec["confirmation"][0]])
    assert v3_complete_graph(arms, missing) == ("incomplete-confirmation-graph", set(arms), {a})
    assert v3_complete_graph(arms, dict(rec, confirmation=[rec["confirmation"][0], [None] * 24]))[0] == "incomplete-confirmation-graph"


def test_coverage_v3_catalog_and_missing_mechanic_gate():
    from harvest_coverage import ACTIONS, coverage_v3_partition, coverage_v3_schema
    from mechanic_terminal_teacher import v3_catalog, validate_v3_plan

    action, skip = ACTIONS.index("PICK_0"), ACTIONS.index("SKIP_PACK")
    for i in range(100):
        script = f"seed G{i} deck b_red stake 8\nselect\nplay 0\ncash_out\nopen 0\n"
        if coverage_v3_partition(script)["role"] == "build":
            break
    root = dict(script=script, seed=i, deck="b_red", ante=1, family="tarot_pack", fingerprint=[1, 2],
                action=action, picks=[0, 1], pack_shape=[3, 1, 1], disposition="action-choice", public_items={str(action): "c_death"}, legal=sorted([[action, 2, 2, 3], [skip, 0, -1, 0]]))
    arm, reverse, exit_ = [action, [0, 1]], [action, [1, 0]], [skip, []]
    entry = dict(root=root, actions=[arm, reverse, exit_], native_qualified=True,
                 evidence=dict(alternatives=[dict(action=arm, item="c_death"), dict(action=reverse, item="c_death"), dict(action=exit_, item=None)]))
    assert len(v3_catalog(entry)[1]) == 3
    with pytest.raises(ValueError, match="reverse"):
        v3_catalog(dict(entry, actions=[arm, exit_]))
    for wrong in (None, "c_strength"):
        bad = dict(entry, evidence=dict(alternatives=[dict(action=arm,item=wrong), dict(action=reverse,item=wrong), dict(action=exit_,item=None)]))
        with pytest.raises(ValueError, match="native public slot"):
            v3_catalog(bad)
    with pytest.raises(ValueError, match="offered pack slot"):
        v3_catalog(dict(entry, actions=[arm, reverse]))
    schema = coverage_v3_schema()
    plan = dict(coverage_version=3, actor_schema=schema, source_role="build", stages=[9990, 9991], screening={teacher.v3_root_key(root): "qualified"}, pack_requirements=[], roots=[entry])
    manifest = {"meta": {"actor_schema": schema}}
    m = validate_v3_plan(plan, manifest, raise_on_failure=False)
    assert not m["complete"] and any("buffoon_pack" in x for x in m["missing"])
    part = coverage_v3_partition(script)["split"]
    assert m["matrix"][f"{part}|phase|tarot_pack"]["native-qualified"] == 3
    with pytest.raises(ValueError, match="gate incomplete"):
        validate_v3_plan(plan, manifest)
    with pytest.raises(ValueError, match="cross-role"):
        validate_v3_plan(dict(plan, source_role="fatal"), manifest)


def test_successor_material_round_arms_and_action_command_roundtrip():
    import numpy as np
    from antezero_agent.env import ACTIONS
    from last_blind_rescue_teacher import PLAY, successor_candidate_arms
    from mechanic_coverage_audit import GROUPS, INV, group

    for name, code in (("REROLL_BOSS", "reroll_boss"), ("REROLL", "reroll"), ("REDEEM_0", "redeem 0"),
                       ("OPEN_1", "open 1"), ("SELL_JOKER_0", "sell_joker 0")):
        arm = (ACTIONS.index(name), ())
        assert teacher.from_native(code) == arm and teacher.commands(arm, 0) == [code]
    obs = np.zeros(max(off + n * c for off, n, c in GROUPS.values()), np.float32)
    scalars = group(obs, "scalars")[0]
    scalars[17] = next(k for k, v in INV["blind"].items() if v == "bl_psychic")
    scalars[18] = 1
    jokers = group(obs, "jokers")
    j = next(k for k, v in INV["center"].items() if v == "j_luchador")
    jokers[:4, 0] = 1
    jokers[[0, 2, 3], 1] = j
    jokers[1, 7] = 1  # hidden sale candidate, not an inferred identity
    jokers[3, 6] = 1  # visible debuffed Luchador cannot disable
    sell = [ACTIONS.index(f"SELL_JOKER_{i}") for i in range(4)]
    mask = np.zeros(len(ACTIONS), np.uint8)
    mask[[PLAY, sell[0], sell[1], sell[3]]] = 1
    vmap = np.full(len(ACTIONS), -1, np.int32)
    vmap[PLAY] = 0
    spec = np.array([[1, 5, 31]], np.int32)
    root = dict(action=PLAY, picks=[0, 1, 2, 3, 4])
    def arms():
        return successor_candidate_arms(root, obs, np.array([31]), np.array([[.9, 0.]]), mask, spec, vmap)
    a = arms()
    assert a[0] == (PLAY, (0, 1, 2, 3, 4))
    assert (sell[0], ()) in a and (sell[1], ()) in a
    assert (sell[2], ()) not in a and (sell[3], ()) not in a
    assert all((PLAY, (i,)) in a for i in range(5))
    spec[0, 0] = 5  # old native mask cannot produce the new legal short actions
    assert all(len(p) == 5 for k, p in arms() if k == PLAY)
    scalars[19] = 1
    assert all(k not in sell for k, _ in arms())


def test_coverage_v3_end_to_end_native_pack_and_provenance(tmp_path, monkeypatch):
    import gzip
    import zlib

    import harvest_coverage as harvest
    import nebula_loss_shop_teacher as build
    import numpy as np
    from antezero_agent.env import ACTIONS, SEL_VERBS
    from own_terminal_teacher import Native

    # One new controlled native game (no held/source bank, no learned model).
    # The fixture alone narrows deck/cohort and quota requirements; production
    # remains blocked until exact successor occupancy + full-order qualification.
    seed = 85550102  # canonical HSPZBH22, predeclared build partition
    native = journal.CLEAN_NATIVE
    monkeypatch.setattr(teacher, "BASE", tmp_path)
    monkeypatch.setattr(trainer, "BASE", tmp_path)
    monkeypatch.setattr(teacher, "DECKS", ["b_red"])
    monkeypatch.setattr(harvest, "V3_HARVEST_NATIVE", native)
    monkeypatch.setattr(harvest, "V3_HARVEST_SEED", seed)
    monkeypatch.setattr(harvest, "V3_HARVEST_GAMES", 1)
    monkeypatch.setattr(harvest, "require_v3_actor_contract", lambda: None)
    model, ranker = tmp_path / "model", tmp_path / "ranker"
    model.write_bytes(b"controlled actor fixture")
    ranker.write_bytes(b"controlled ranker fixture")
    model_sha, ranker_sha = journal.sha(model), journal.sha(ranker)
    stem = journal.CLEAN_STEM + "-v3-build"
    stages = teacher.V3_ROLE_STAGES["build"]
    monkeypatch.setattr(trainer, "CLEAN_STEMS", (*trainer.CLEAN_STEMS, stem))
    monkeypatch.setattr(trainer, "require_clean_native", lambda _: None)  # synthetic receipt only, no qualified model
    monkeypatch.setitem(teacher.PREPARED, stem, stages)
    prefix = f"clean_coverage_{native[:16]}_{seed}"
    source, dbpath, manifest_path = (tmp_path / f"{prefix}{s}" for s in (".jsonl.gz", ".sqlite3", ".manifest.json"))
    schema = harvest.coverage_v3_schema()
    meta = dict(base=seed, games=1, model=model_sha, ranker=ranker_sha, native=native,
                schema="clean-public-harvest-v3", coverage_version=3, precision="FP32", device="cpu", stake=8,
                torch_threads=2, native_threads=2, terminal_labels="none; only newly harvested public own roots",
                source_partition="coverage-v3-role:blake2b64%2;own-preference-v1:blake2b64%20", actor_schema=schema)
    generation = json.dumps(meta, sort_keys=True)

    # Old native fixture is intentionally not a qualified successor packet.
    # Its controlled capture proves source/label identity only. Exact successor
    # disposition is tested separately below with full native-shaped arrays.
    def fixture_evidence(root, core, buf, lane):
        root["disposition"] = "action-choice" if len(root["legal"]) > 1 else "deterministic-action"
        if root["family"].endswith("_pack"):
            count = sum(ACTIONS[a].startswith("PICK_") for a, *_ in root["legal"])
            root["pack_current"] = [count, int(buf[0][lane, 30])]
    monkeypatch.setattr(harvest, "v3_capture_native", fixture_evidence)
    monkeypatch.setattr(harvest, "v3_transition_check", lambda *args: None)
    monkeypatch.setattr(harvest, "validate_v3_evidence", lambda root: None)

    class Ranker:
        opened = False

        def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
            acts = np.zeros(len(obs), np.int32)
            picks = np.full((len(obs), 5), -1, np.int32)
            for i, row in enumerate(mask):
                options = ("SELECT_BLIND", "PLAY", "SKIP_PACK", "END_SHOP") if self.opened else (
                    "SELECT_BLIND", "PLAY", "OPEN_0", "OPEN_1", "OPEN_2", "OPEN_3", "SKIP_PACK", "END_SHOP")
                acts[i] = next(j for j in map(ACTIONS.index, options) if row[j])
                name = ACTIONS[acts[i]]
                if name.startswith("OPEN_"):
                    self.opened = True
                if name == "PLAY":
                    if self.opened:
                        picks[i, 0] = 0
                    else:
                        k = max(np.flatnonzero(comp[2][i] > 0), key=lambda k: (comp[3][i, k, 1], comp[3][i, k, 0]))
                        cards = [j for j in range(24) if int(comp[2][i, k]) & (1 << j)]
                        picks[i, :len(cards)] = cards
            return acts, picks

    with sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE clean_generation(metadata TEXT)")
        db.execute("INSERT INTO clean_generation VALUES (?)", (generation,))
        db.execute("CREATE TABLE games(run TEXT,deck TEXT,seed INTEGER,payload BLOB,PRIMARY KEY(run,deck,seed))")
        assert harvest.record_shard([("b_red", seed)], db, generation, torch.nn.Identity(), Ranker(), 1, "cpu") == 1
        raw = zlib.decompress(db.execute("SELECT payload FROM games").fetchone()[0])
    with gzip.open(source, "wb") as stream:
        stream.write(raw + b"\n")
    ep = json.loads(raw)
    assert ep["role"] == "build" and ep["source_group"] == "HSPZBH22"
    manifest = dict(meta=meta, source_path=source.name, source_sha=journal.sha(source), source_groups=1,
                    deck_games={"b_red": 1}, role_groups={f"b_red|build|{ep['split']}": 1})
    manifest_path.write_text(journal.encode(manifest))
    verified = teacher.clean_manifest(manifest_path, model_sha, ranker_sha, native, allow_v3=True)
    assert list(teacher.clean_episodes(*verified)) == [ep]
    # Native no-model replay reconstructs all required roots, so a deleted
    # initial pack decision or an empty source ledger cannot remove quotas.
    replay = harvest.BalatroVecEnv(1, threads=1, **{**harvest.mh.options(), "record": True})
    try:
        for forged in (dict(ep, roots=[]), dict(ep, roots=[q for q in ep["roots"] if q["family"] != "buffoon_pack"]), dict(ep, decision_trace=ep["decision_trace"][:-1])):
            with pytest.raises(ValueError, match="coverage-v3"):
                harvest.v3_replay_episode(replay, forged)
    finally:
        replay.close()
    with pytest.raises(ValueError, match="dedicated role"):
        teacher.clean_manifest(manifest_path, model_sha, ranker_sha, native)
    # Use outcome-independent broad source roots, exact native public replay,
    # actual legal macros, then stub only expensive terminal continuations.
    r = next(r for r in ep["roots"] if r["family"] == "buffoon_pack")
    assert teacher.v3_role_root(ep, r)
    vmap = np.array([SEL_VERBS.index(a) if a in SEL_VERBS else -1 for a in ACTIONS])
    n = Native([r], 1, threads=1)
    monkeypatch.setattr(build, "broad_probe", lambda *a: None)
    try:
        active = n.reset([(0, 0)], False)
        on, b, _ = n.input_rows(active)
        assert n.verify(on, [0]) == [True]
        assert harvest.coverage_v3_legal(b[2][0], b[3][0]) == r["legal"]
        audit = {}
        entries = build.broad_preflight(n, vmap, stages[0], audit)
        assert len(entries) == 1 and audit[0]["reason"] == "qualified"
    finally:
        n.close()
    entry = entries[0]
    entry["native_qualified"] = True  # actual actor_check just succeeded
    assert len(entry["actions"]) == 3 and {ACTIONS[a] for a, _ in entry["actions"]} == {"PICK_0", "PICK_1", "SKIP_PACK"}
    selected = {teacher.v3_root_key(r)}
    screening = {teacher.v3_root_key(q): ("outside-role" if not teacher.v3_role_root(ep,q) else q["disposition"] if q["disposition"].startswith("deterministic-") else "qualified" if teacher.v3_root_key(q) in selected else "quota-not-selected") for q in ep["roots"]}
    requirements = sorted(map(list, teacher.v3_screening([ep], "build", screening, selected)))
    plan = dict(coverage_version=3, actor_schema=schema, source_role="build", source_manifest=manifest_path.name,
                source_manifest_sha=journal.sha(manifest_path), source_path=source.name, source_sha=manifest["source_sha"],
                wheel_sha=native, model_sha=model_sha, ranker_sha=ranker_sha, stages=stages,
                screening=screening, pack_requirements=requirements, roots=[entry])
    path = tmp_path / f"{stem}.plan.json"
    path.write_text(journal.encode(plan))
    plan = json.loads(path.read_text())
    with pytest.raises(ValueError, match="gate incomplete"):
        teacher.clean_plan_source(plan, model_sha, ranker_sha, native)
    # Fixture-only subset of real quota contract. No production switch and no
    # relaxing the independently seeded 8+24 common-world terminal requirement.
    monkeypatch.setattr(teacher, "v3_requirements", lambda role: [(ep["split"], "phase", "buffoon_pack")])
    all_cells = teacher.v3_pack_cells
    monkeypatch.setattr(teacher, "v3_pack_cells", lambda root, a, picks: () if root["family"] == "shop" else all_cells(root, a, picks))
    plan["pack_requirements"] = sorted(map(list, teacher.v3_screening([ep], "build", screening, selected)))
    path.write_text(journal.encode(plan))
    teacher.clean_plan_source(plan, model_sha, ranker_sha, native)
    arms = [trainer.macro(*a) for a in plan["roots"][0]["actions"]]
    row = plan["roots"][0]["root"]
    v = f"prepared-2:cpu-fp32:1:8:24:{journal.sha(path)}:fixture:2:2"
    labeldb = tmp_path / "labels.sqlite3"
    monkeypatch.setattr(trainer, "journal_path", lambda _: labeldb)
    for phase, stage, count in zip(("discovery", "confirm"), stages, (8, 24), strict=True):
        tasks = teacher.stage_tasks({0: arms}, stage, count)
        data = {t: [t[1] == arms[1], 9 if t[1] == arms[1] else 2] for t in tasks}
        signature = journal.encode(dict(tasks=journal.task_hash(tasks, [row]), model=model_sha, ranker=ranker_sha,
                                        native=native, method="grade", version=v))
        j = journal.Journal(labeldb, f"{stem}-{phase}", signature)
        try:
            j.write(tasks, data)
        finally:
            j.close()
    report = json.loads(journal.encode(dict(prepared_receipt={"version": v}, roots=[dict(root_index=0, root=row,
        actions=arms, discovery=[[[a == arms[1], 9 if a == arms[1] else 2]] * 8 for a in arms], seeds=teacher.worlds(0, stages[0], 8),
        confirmation_actions=arms, confirmation=[[[a == arms[1], 9 if a == arms[1] else 2]] * 24 for a in arms], confirmation_seeds=teacher.worlds(0, stages[1], 24))])))
    report["coverage_v3_receipt"] = teacher.validate_v3_plan(plan, manifest, report)
    proof = trainer.Provenance(model_sha, native, ranker_sha)
    def label(rep):
        rr = rep["roots"][0]
        return proof.label(stem, rep, rr, *trainer.terminal(stem, rr))
    try:
        assert label(report) == f"verified:cpu-fp32:{native}"
        assert label(dict(report, coverage_v3_receipt={"complete": True})) == "unverified"
        broken = json.loads(journal.encode(report))
        broken["roots"][0]["confirmation"][1][0] = None
        assert label(broken) == "unverified"
        broken = json.loads(journal.encode(report))
        broken["roots"][0]["confirmation_seeds"][0] += 1
        assert label(broken) == "unverified"
        # A journal row removal also fails, even with the intact report.
        proof.cache.clear()
        proof.prepared_cache.clear()
        with sqlite3.connect(labeldb) as db:
            db.execute("DELETE FROM results WHERE rowid=(SELECT max(rowid) FROM results)")
        assert label(report) == "unverified"
    finally:
        proof.db.close()


def test_v3_ledger_disposition_and_pack_shape():
    import numpy as np
    from harvest_coverage import v3_capture_evidence, validate_v3_evidence
    from successor_actor import WIDTH

    pick = teacher.ACTIONS.index("PICK_0")
    root = dict(script="seed X deck b_red stake 8\n", deck="b_red", seed=1, ante=1, family="tarot_pack", fingerprint=[1, 2],
                action=pick, picks=[0,1], legal=[[pick, 2, 2, 3]], pack_shape=[5,2,1])
    # Two ordered targets with two eligible slots: sole action, but branching.
    hctx = np.zeros(32, np.int32)
    counts = [2,0,0,0,0,0,4,0,0]
    assert WIDTH == 24
    v3_capture_evidence(root, hctx, counts, 1)
    assert root["disposition"] == "pointer-choice"
    validate_v3_evidence(root)
    with pytest.raises(ValueError, match="disposition"):
        validate_v3_evidence(dict(root, disposition="deterministic-action"))
    ep = dict(role="build", split="train", roots=[root])
    key = teacher.v3_root_key(root)
    required = teacher.v3_screening([ep], "build", {key:"qualified"}, {key})
    assert required == {("train", "pack-decision", "tarot_pack:5:2:1:PICK_0:2")}
    with pytest.raises(ValueError, match="screening differs"):
        teacher.v3_screening([ep], "build", {}, {key})
    with pytest.raises(ValueError, match="screening differs"):
        teacher.v3_screening([ep], "build", {key:"deterministic-action"}, set())


def test_v3_joint_shop_pack_quota_from_reachable_source():
    action = teacher.ACTIONS.index("BUY_0")
    pick = teacher.ACTIONS.index("PICK_0")
    root = dict(script="seed X deck b_red stake 8\n", deck="b_red", seed=1, ante=1, family="shop", fingerprint=[1, 2],
                action=action, picks=[], legal=[[action,0,-1,0]], disposition="action-choice", shop_visit=1, shop_in_ante=1)
    late = dict(root, fingerprint=[2,2], shop_visit=2, shop_in_ante=2)
    first_pack = dict(root, fingerprint=[3,2], family="tarot_pack", pack_shape=[5,2,2], action=pick, legal=[[pick,2,2,3]], picks=[0,1])
    last_pack = dict(first_pack, fingerprint=[4,2], pack_shape=[5,2,1])
    roots = [root,late,first_pack,last_pack]
    ledger = {teacher.v3_root_key(q): "quota-not-selected" for q in roots}
    ep = dict(role="build", split="train", roots=roots)
    assert teacher.v3_screening([ep], "build", ledger, set()) == {
        ("train", "shop-decision", "1:1:BUY_0:0"), ("train", "shop-decision", "1:2:BUY_0:0"),
        ("train", "pack-decision", "tarot_pack:5:2:2:PICK_0:2"), ("train", "pack-decision", "tarot_pack:5:2:1:PICK_0:2")}
    with pytest.raises(ValueError, match="screening differs"):
        teacher.v3_screening([ep], "build", {k:v for k,v in ledger.items() if k != teacher.v3_root_key(first_pack)}, set())


@pytest.mark.parametrize("case", ["first_pack", "directed_death"])
def test_v3_successor_qualification_canary(case):
    """Real isolated successor ABI only; intentionally cannot qualify full V3.

    No model weights, training labels, real corpus, or production gate bypass.
    """
    from pathlib import Path

    import antezero_sim as sim
    import harvest_coverage as harvest
    import nebula_loss_shop_teacher as build
    import numpy as np
    from successor_actor import (
        CANONICAL_ACTIONS,
        CANONICAL_SELECTORS,
        LIMITS,
        NATIVE_SELECTOR_MAP,
        WIDTH,
        Buffers,
        exact_options,
        pad_macro,
    )

    if tuple(sim.balatro_selection_limits()) != LIMITS:
        pytest.skip("qualification canary requires isolated successor native")
    if case == "directed_death":
        pytest.skip("no naturally offered Death found in 32 controlled Zodiac first-shop Arcana seeds; exact successor replay fixture pending")
    assert tuple(harvest.ACTIONS) == CANONICAL_ACTIONS and tuple(harvest.SEL_VERBS) == CANONICAL_SELECTORS
    assert tuple(map(tuple, sim.balatro_action_selection_map())) == NATIVE_SELECTOR_MAP
    assert harvest.V3_HARVEST_NATIVE is None
    with pytest.raises(ValueError, match="qualified native"):
        harvest.require_coverage_v3(journal.sha(next(Path(sim.__file__).parent.glob('*.so'))), harvest.V3_HARVEST_SEED, harvest.V3_HARVEST_GAMES)
    opts = exact_options({**harvest.mh.options(), "record": True})
    active = np.ones(1, np.uint8)
    env = harvest.BalatroVecEnv(1, threads=1, **opts)
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    assert env._cards.shape == (1, WIDTH)
    computed = Buffers(core, 1)
    vmap = np.asarray([harvest.SEL_VERBS.index(a) if a in harvest.SEL_VERBS else -1 for a in harvest.ACTIONS])
    names = harvest.ACTIONS

    def reset(deck, seed):
        env.set_deck(0, deck, 8)
        core.reset_active(np.asarray([seed], np.uint64), active, *buf)

    def step(action, ordered):
        info = core.step_active(np.asarray([action], np.int32), np.asarray([pad_macro(action, ordered)], np.int32), active, *buf)
        if "unsupported_public_evidence" not in info:
            with pytest.raises(ValueError,match="unsupported_public_evidence"):
                harvest.v3_transition_check(info,active)
            pytest.skip("preliminary native lacks new mandatory unsupported-evidence transition flag")
        harvest.v3_transition_check(info, active)
        assert not info["illegal"][0] and not info["truncated"][0]
        return info

    def controlled(deck, seed):
        reset(deck, seed)
        capture = harvest.CoverageV3()
        pack = None
        opened = False
        for _ in range(80):
            phase = harvest.PHASES[int(np.argmax(buf[0][0,:10]))]
            mask, spec = buf[2][0], buf[3][0]
            legal = np.flatnonzero(mask)
            if phase == "blind":
                action, ordered = names.index("SELECT_BLIND"), []
            elif phase == "cashout":
                action, ordered = names.index("CASH_OUT"), []
            elif phase == "hand":
                action = names.index("PLAY")
                if not opened:
                    packet = computed.rows(active, [0])
                    choices = [k for k,m in enumerate(packet.plays[0]) if m > 0]
                    k = max(choices, key=lambda k: (packet.values[0,k,1], packet.values[0,k,0]))
                    ordered = [i for i in range(WIDTH) if int(packet.plays[0,k]) & (1 << i)]
                else:
                    ordered = [next(i for i in range(WIDTH) if int(spec[0,2]) & (1 << i))]
            elif phase == "shop":
                choices = [int(a) for a in legal if names[a].startswith("OPEN_")]
                if not opened and not choices:
                    return None
                action = choices[0] if not opened else names.index("END_SHOP")
                opened = True
                ordered = []
            elif phase.endswith("_pack"):
                action, ordered = names.index("SKIP_PACK"), []
            else:
                raise AssertionError(f"unknown controlled phase {phase}")
            assert mask[action], (phase,names[action],list(map(int,legal)))
            capture.capture(core, buf, 0, deck, seed, action, ordered)
            if phase.endswith("_pack") and pack is None:
                pack = (capture.material[-1], buf[0][0].copy(), mask.copy(), spec.copy())
            info = step(action, ordered)
            if info["terminated"][0]:
                if pack is None:
                    return None
                outcome = dict(won=bool(info["won"][0]), ante=int(info["ante"][0]), terminated=True, truncated=False)
                roots = capture.finish(capture.legacy)
                for r in roots:
                    r["outcome"] = outcome
                ep = dict(deck=deck, seed=seed, roots=roots, final_script=core.recorded_scripts([0])[0], outcome=outcome,
                          decision_trace=capture.trace, native_steps=int(info["steps"][0]))
                ep.update(harvest.coverage_v3_partition(ep["final_script"]))
                return ep, pack
        raise AssertionError("controlled canary exceeded 80 native actor decisions")

    def qualify(ep, packet):
        root, obs, mask, spec = packet
        harvest.v3_replay_episode(env, ep)
        for malformed in (dict(ep, roots=[]), dict(ep, roots=[r for r in ep["roots"] if r != root]), dict(ep, decision_trace=ep["decision_trace"][:-1])):
            with pytest.raises(ValueError, match="coverage-v3"):
                harvest.v3_replay_episode(env, malformed)
        base, catalog, facts = build.broad_candidates(root, obs, mask, spec, vmap)
        arms = [base]
        for a,picks in catalog:
            if not any(a==b and len(picks)==len(q) for b,q in arms):
                arms.append((a,picks))
        for a,picks in list(arms):
            if root["public_items"].get(str(a)) == "c_death" and (a,picks[::-1]) not in arms:
                arms.append((a,picks[::-1]))
        for a,picks in arms:
            reset(ep["deck"],ep["seed"])
            for previous, ordered in ep["decision_trace"][:root["decision_index"]]:
                step(previous, ordered)
            assert list(map(int,core.policy_fingerprints(np.asarray([0],np.int64),*buf)[0])) == root["fingerprint"]
            proof = dict(root)
            harvest.v3_capture_native(proof, core, buf, 0)
            assert proof == root
            step(a,picks)
        entry = dict(root=root, actions=arms, native_qualified=True, evidence=dict(visible=facts,
                     alternatives=[dict(action=a,**d) for a,d in catalog.items()],
                     unrepresented_legal={str(a):"outside-canary-catalog" for a,*_ in root["legal"] if not any(a==b for b,_ in catalog)}))
        teacher.v3_catalog(entry)
        if root["public_items"].get(str(base[0])) == "c_death":
            bad = dict(entry, evidence=dict(entry["evidence"], alternatives=[dict(d,item="c_strength") if d["action"][0]==base[0] else d for d in entry["evidence"]["alternatives"]]))
            with pytest.raises(ValueError, match="native public slot"):
                teacher.v3_catalog(bad)
        return entry

    try:
        first = controlled("b_red", 85550102)
        assert first is not None, "controlled first shop/pack unavailable"
        ep, pack = first
        entry = qualify(ep,pack)
        assert ep["role"] == "build"
        root = entry["root"]
        selected = {teacher.v3_root_key(root)}
        ledger = {teacher.v3_root_key(r): ("outside-role" if not teacher.v3_role_root(ep,r) else r["disposition"] if r["disposition"].startswith("deterministic-") else "qualified" if teacher.v3_root_key(r) in selected else "quota-not-selected") for r in ep["roots"]}
        req = sorted(map(list,teacher.v3_screening([ep],"build",ledger,selected)))
        plan = dict(coverage_version=3, actor_schema=harvest.coverage_v3_schema(), source_role="build", stages=teacher.V3_ROLE_STAGES["build"], screening=ledger, pack_requirements=req, roots=[entry])
        manifest = {"meta":{"actor_schema":plan["actor_schema"]}}
        gate = teacher.validate_v3_plan(plan,manifest,raise_on_failure=False)
        assert not gate["complete"] and gate["missing"]
        assert not teacher.validate_v3_plan(plan,manifest,{"roots":[]},raise_on_failure=False)["complete"]
        print(json.dumps({"first_seed":ep["seed"],"first_native_steps":ep["native_steps"],"first_roots":len(ep["roots"]),"first_preflight_arms":len(entry["actions"]),"first_forced_roots":sum(r["disposition"].startswith("deterministic-") for r in ep["roots"]),"full_quota_missing":len(gate["missing"]),"terminal_labels":0}))

    finally:
        env.close()


def test_v3_successor_long_order_and_terminal_status():
    import numpy as np
    from own_action_teacher import successor_legal_shape
    from own_terminal_teacher import SuccessorNative, successor_terminal_status
    from successor_actor import (
        HAND_ACTION,
        HAND_SELECTOR,
        JOKER_ACTION,
        JOKER_SELECTOR,
        N_ACTIONS,
        N_SELECTORS,
        SEL_ACTIONS,
        WIDTH,
        pad_macro,
    )

    m=np.zeros((2,N_ACTIONS),np.uint8)
    sp=np.zeros((2,N_SELECTORS,3),np.int32)
    sp[:,:,1]=-1
    m[0,JOKER_ACTION]=m[1,HAND_ACTION]=1
    sp[0,JOKER_SELECTOR]=[7,7,127]
    sp[1,HAND_SELECTOR]=[8,8,255]
    vm=np.full(N_ACTIONS,-1,np.int32)
    vm[list(SEL_ACTIONS)]=np.arange(N_SELECTORS)
    for row,a,n in ((0,JOKER_ACTION,7),(1,HAND_ACTION,8)):
        arms=teacher.successor_reorder_arms(m[row],sp[row],vm)
        assert (a,tuple(reversed(range(n)))) in arms
        assert all(len(p)==n and successor_legal_shape(a,p,m[row],sp[row],vm) for a,p in arms)
        assert not successor_legal_shape(a,tuple(range(5)),m[row],sp[row],vm)
    active=np.ones(2,np.uint8)
    info=dict(illegal=np.zeros(2,np.uint8),capacity_overflow=np.zeros(2,np.uint8),unsupported_public_evidence=np.zeros(2,np.uint8),truncated=np.zeros(2,np.uint8),terminated=np.array([1,0],np.uint8),won=np.array([1,0],np.uint8),ante=np.array([9,4],np.int32))
    assert successor_terminal_status(info,active)==[(0,[True,9])]
    for flag in ("illegal","capacity_overflow","unsupported_public_evidence","truncated"):
        bad=dict(info,**{flag:np.array([0,1],np.uint8)})
        with pytest.raises(ValueError,match=flag):
            successor_terminal_status(bad,active)
    with pytest.raises(ValueError,match="unsupported_public_evidence"):
        successor_terminal_status({k:v for k,v in info.items() if k!="unsupported_public_evidence"},active)
    with pytest.raises(ValueError,match="contradictory"):
        successor_terminal_status(dict(info,won=np.ones(2,np.uint8)),active)
    # Genuine exact shared pointer validator, synthetic native step response.
    # The first long order is a full 7-Joker permutation; second all8 held.
    native=SuccessorNative.__new__(SuccessorNative)
    native.n=2
    native.buf=(None,None,m,sp,np.zeros((2,32),np.int32))
    calls=[]
    native.core=SimpleNamespace(step_active=lambda *x: calls.append(x) or info)
    counts=np.zeros((2,9),np.int32)
    counts[0,1]=7
    counts[1,0]=8
    packet=SimpleNamespace(zone_counts=counts)
    a,p=native.forced_arms(active,[(0,(JOKER_ACTION,tuple(reversed(range(7))))),(1,(HAND_ACTION,tuple(reversed(range(8)))))])
    assert p.shape==(2,WIDTH) and native.checked_step(active,a,p,packet)==[(0,[True,9])]
    assert len(calls)==1
    bad=p.copy()
    bad[1]=pad_macro(HAND_ACTION,range(5))
    with pytest.raises(ValueError,match="target count"):
        native.checked_step(active,a,bad,packet)
    assert len(calls)==1
    native.core=SimpleNamespace(step_active=lambda *x: dict(info,unsupported_public_evidence=np.array([0,1],np.uint8)))
    with pytest.raises(ValueError,match="unsupported_public_evidence"):
        native.checked_step(active,a,p,packet)
    with pytest.raises(ValueError,match="not qualified"):
        native.grade_refill()


def test_v3_successor_grade_rejects_late_failure_without_partial_outcome(monkeypatch):
    import numpy as np
    import successor_actor as exact
    from own_terminal_teacher import SuccessorNative

    tasks=[(0,(exact.JOKER_ACTION,tuple(reversed(range(7)))),1),(1,(exact.HAND_ACTION,tuple(reversed(range(8)))),1)]
    checked=[]
    monkeypatch.setattr(exact,"validate_model_mapping",lambda model: checked.append(model))
    monkeypatch.setattr(exact,"actor",lambda *args: (torch.tensor([5]),torch.full((1,exact.WIDTH),-1,dtype=torch.long)))

    def teacher_fixture(fail):
        native=SuccessorNative.__new__(SuccessorNative)
        native.n=2
        mask=np.zeros((2,exact.N_ACTIONS),np.uint8)
        spec=np.zeros((2,exact.N_SELECTORS,3),np.int32)
        spec[:,:,1]=-1
        mask[0,exact.JOKER_ACTION]=mask[1,exact.HAND_ACTION]=1
        spec[0,exact.JOKER_SELECTOR]=[7,7,127]
        spec[1,exact.HAND_SELECTOR]=[8,8,255]
        native.buf=(np.zeros((2,1)),np.zeros((2,1)),mask,spec,np.zeros((2,32),np.int32))
        counts=np.zeros((2,9),np.int32)
        counts[0,1]=7
        counts[1,0]=8
        native.reset=lambda *args: np.ones(2,np.uint8)
        def input_rows(active):
            on=np.flatnonzero(active)
            return on,[b[on] for b in native.buf],SimpleNamespace(zone_counts=counts[on])
        native.input_rows=input_rows
        native.verify_packet=lambda active,roots:input_rows(active)
        calls=[]
        def step(a,p,active,*_):
            calls.append((a.copy(),p.copy(),active.copy()))
            first=len(calls)==1
            if first:
                mask[1].fill(0)
                mask[1,5]=1
                spec[1]=[0,-1,0]
            return dict(illegal=np.zeros(2,np.uint8),capacity_overflow=np.zeros(2,np.uint8),truncated=np.zeros(2,np.uint8),
                        unsupported_public_evidence=np.array([0,int(fail and not first)],np.uint8),
                        terminated=np.array([1,0] if first else [0,1],np.uint8), won=np.array([1,0] if first else [0,0],np.uint8),ante=np.array([9,4],np.int32))
        native.core=SimpleNamespace(step_active=step)
        return native,calls

    model=object()
    native,calls=teacher_fixture(False)
    assert native.grade(model,"cpu",tasks)=={tasks[0]:[True,9],tasks[1]:[False,4]}
    assert len(calls)==2 and calls[0][1].shape==(2,exact.WIDTH) and calls[1][2].tolist()==[0,1]
    native,calls=teacher_fixture(True)
    with pytest.raises(ValueError,match="unsupported_public_evidence"):
        native.grade(model,"cpu",tasks)
    assert len(calls)==2 and checked==[model,model]
