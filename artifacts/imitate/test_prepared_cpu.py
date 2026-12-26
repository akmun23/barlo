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
    rows = [dict(deck="b_red", seed=1, fingerprint=[1, 2], script="seed X")]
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
    r = dict(deck="b_red", seed=1, script="seed X", fingerprint=[1, 2])
    cs = [(0, ()), (1, ())]
    stages = teacher.PREPARED[stem]
    plan = dict(
        stages=stages,
        model_sha="m",
        ranker_sha="r",
        wheel_sha="n",
        source_sha=journal.sha(source),
        roots=[dict(root=r, actions=cs)],
    )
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
        meta = dict(
            tasks=journal.task_hash(tasks, [r]), model="m", ranker="r", native="n", method="grade", version=version
        )
        name = f"{stem}-{phase}:" + hashlib.sha256(journal.encode(meta).encode()).hexdigest()[:20]
        p.runs.append((name, meta))
        p.cache[name] = {journal.encode(t): [True, 9] if t[1] == cs[0] else [False, 3] for t in tasks}
    row = dict(
        root_index=0,
        root=r,
        actions=cs,
        discovery=[[[True, 9]] * 2, [[False, 3]] * 2],
        seeds=trainer.worlds(0, stages[0], 2),
        confirmation_actions=cs,
        confirmation=[[[True, 9]] * 2, [[False, 3]] * 2],
        confirmation_seeds=trainer.worlds(0, stages[1], 2),
    )
    report = json.loads(journal.encode(dict(roots=[row])))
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
        assert not p.prepared(stem, dict(roots=report["roots"]), plan, digest)
    name, meta = p.runs[1]
    other = "cuda-bf16" if mode == "cpu-fp32" else "cpu-fp32"
    p.runs[1] = (name, dict(meta, version=version.replace(mode, other)))
    assert not p.prepared(stem, report, plan, digest)


def test_typed_auxiliary_overlap_requires_exact_canonical_split(tmp_path):
    source = tmp_path / "overnight_coverage.jsonl.gz"
    source.write_bytes(b"fixture")
    terminal_path = tmp_path / "last_blind_rescue_teacher.plan.json"
    root = dict(deck="b_red", seed=1, script="seed X", fingerprint=[1, 2])
    terminal_path.write_text(json.dumps({"roots": [{"root": root}], "stages": [8430, 8431]}))
    typed_path = tmp_path / "typed_capacity_targets.plan.json"
    part = trainer.split(root)
    evidence = dict(
        source_plan=terminal_path.stem,
        source_group=trainer.seed_group(root),
        split=part,
        source_outcome="loss",
    )
    aux = dict(
        schema="typed-target-plan-v1",
        source_path=source.name,
        source_sha=journal.sha(source),
        model_sha="a" * 64,
        wheel_sha="b" * 64,
        ranker_sha="c" * 64,
        source_plans={terminal_path.stem: journal.sha(terminal_path)},
        source_groups=1,
        source_splits={part: 1},
        roots=[dict(root=root, actions=[[0, []]], evidence=evidence)],
    )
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
