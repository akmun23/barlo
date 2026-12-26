"""Small mocked clean baseline checks; never touch official held panels."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import paired_fp32_eval as evaluate
import pytest


def test_clean_single_panel_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "native_headers", lambda seeds: {int(s): f"G{s}" for s in seeds})
    monkeypatch.setattr(evaluate, "gpu", lambda: pytest.fail("CPU acquired GPU lock"))
    # Old terminal pause must not hold clean public baseline.
    (tmp_path / "pause_labeling").touch()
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
        assert chosen.eval_fp32 and device.type == "cpu" and threads == 2
        assert ranker == str(ranker_path)
        calls.append(todo)
        return [dict(deck=d, seed=s, won=True, ante=8, terminated=True, truncated=False, steps=1) for d, s in todo]

    ranker_path = ranker
    monkeypatch.setattr(evaluate, "games", games)
    a = SimpleNamespace(
        model=str(model),
        ranker=str(ranker),
        candidate_model=None,
        base_ranker=None,
        decks=None,
        seed_base=evaluate.CLEAN_BASELINE_SEED,
        games=900,
        slots=30,
        device="cpu",
        baseline_only=True,
        native_sha="wrong",
    )
    with pytest.raises(ValueError, match="SHA"):
        evaluate.paired_eval(a)
    assert not (tmp_path / "paired_fp32_eval.sqlite3").exists()
    a.native_sha = evaluate.sha(wheel)
    evaluate.paired_eval(a)
    assert len(calls) == 6 and sum(map(len, calls)) == 900
    report = json.loads((tmp_path / f"paired_fp32_{a.seed_base}.json").read_text())
    assert report["winrate_percent"] == 100
    assert [(r["deck"], r["seed"]) for r in report["rows"]["base"]] == evaluate.panel(a.seed_base, 900)
    assert set(report["rows"]) == {"base"}
    with sqlite3.connect(tmp_path / "paired_fp32_eval.sqlite3") as db:
        assert db.execute("select distinct phase from chunks").fetchall() == [("base",)]
    evaluate.paired_eval(a)
    assert len(calls) == 6
    a.slots = 60
    with pytest.raises(ValueError, match="overlaps"):
        evaluate.paired_eval(a)


def test_clean_canonical_seed_alias_and_numeric_held_split(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    (tmp_path / "fresh_example.json").write_text(json.dumps({"meta": {"seed_base": 100, "games": 15}}))
    monkeypatch.setattr(
        evaluate, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    with pytest.raises(ValueError, match="overlaps prior"):
        evaluate.clean_seed_guard({100})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.clean_seed_guard({200})
    assert evaluate.clean_seed_guard({300}) == {300: "G300"}
