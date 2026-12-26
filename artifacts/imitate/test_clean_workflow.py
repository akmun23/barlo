"""Paired evaluation, resume and held seed isolation."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import paired_fp32_eval as evaluate
import pytest


def test_paired_panel_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "gpu", lambda: pytest.fail("CPU acquired GPU lock"))
    model, ranker = tmp_path / "model", tmp_path / "ranker"
    model.write_bytes(b"model")
    ranker.write_bytes(b"ranker")
    wheel = next(Path(evaluate.antezero_sim.__file__).parent.glob("*.so"))
    actor = SimpleNamespace()
    actor.to = lambda _: actor
    actor.eval = lambda: actor
    monkeypatch.setattr(evaluate, "BalatroVecEnv", lambda *a, **k: SimpleNamespace(groups=[], close=lambda: None))
    monkeypatch.setattr(evaluate, "load_policy", lambda *a: (actor, {}))
    monkeypatch.setattr(evaluate, "BlindRanker", lambda path: path)
    calls = []

    def games(chosen, todo, device, slots, threads, ranker):
        assert chosen.eval_fp32 and device.type == "cpu" and threads == 8
        assert ranker == str(ranker_path)
        calls.append(todo)
        return [dict(deck=d, seed=s, won=True, ante=8, terminated=True, truncated=False, steps=1) for d, s in todo]

    ranker_path = ranker
    monkeypatch.setattr(evaluate, "games", games)
    a = SimpleNamespace(
        model=str(model),
        ranker=str(ranker),
        candidate_model=None,
        base_ranker=str(ranker),
        decks=None,
        seed_base=1000,
        games=900,
        slots=30,
        device="cpu",
        native_sha="wrong",
    )
    with pytest.raises(ValueError, match="SHA"):
        evaluate.paired_eval(a)
    assert not (tmp_path / "paired_fp32_eval.sqlite3").exists()
    a.native_sha = evaluate.sha(wheel)
    evaluate.paired_eval(a)
    assert len(calls) == 12 and sum(map(len, calls)) == 1800
    report = json.loads((tmp_path / f"paired_fp32_{a.seed_base}.json").read_text())
    assert report["delta_pp"] == 0
    assert [(r["deck"], r["seed"]) for r in report["rows"]["base"]] == evaluate.panel(a.seed_base, 900)
    assert set(report["rows"]) == {"base", "rescue"}
    with sqlite3.connect(tmp_path / "paired_fp32_eval.sqlite3") as db:
        assert set(db.execute("select distinct phase from chunks")) == {("base",), ("rescue",)}
    evaluate.paired_eval(a)
    assert len(calls) == 12
    a.slots = 60
    with pytest.raises(ValueError, match="already belongs"):
        evaluate.paired_eval(a)


def test_canonical_seed_alias_and_numeric_held_split(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    (tmp_path / "fresh_example.json").write_text(json.dumps({"meta": {"seed_base": 100, "games": 15}}))
    monkeypatch.setattr(
        evaluate, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    with pytest.raises(ValueError, match="overlaps prior"):
        evaluate.check_training_seeds({100})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.check_training_seeds({200})
    assert evaluate.check_training_seeds({300}) == {300: "G300"}


def test_pending_harvest_reserves_full_range_and_canonical_lineages(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(
        evaluate, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    path = tmp_path / "clean_coverage_fixture.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("create table clean_generation(metadata text)")
        db.execute("insert into clean_generation values(?)", (json.dumps(dict(base=100, games=15)),))
    # No completed games or export: the pending generation owns its whole cohort.
    with pytest.raises(ValueError, match="overlaps prior"):
        evaluate.check_training_seeds({114})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.check_training_seeds({200})
    assert evaluate.check_training_seeds({300}) == {300: "G300"}


def test_training_reservation_disjoint_even_before_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(
        evaluate, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    (tmp_path / "ppo.clean.json").write_text(json.dumps({"seed_range": [100, 110]}))
    with pytest.raises(ValueError, match="overlaps prior"):
        evaluate.check_training_seeds({109})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.check_training_seeds({200})
    assert evaluate.check_training_seeds({300}) == {300: "G300"}


def test_eval_cannot_consume_reserved_panel():
    args = SimpleNamespace(seed_base=80_199_999_999, games=30, decks=None)
    with pytest.raises(ValueError, match="predeclared held"):
        evaluate.paired_eval(args)
