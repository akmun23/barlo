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


def test_clean_harvest_generation_and_source_export(tmp_path, monkeypatch):
    import sys
    import zlib

    import harvest_coverage as harvest

    monkeypatch.setattr(harvest, "BASE", tmp_path)
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(harvest, "clean_seed_guard", lambda seeds, own_harvest=None: {s: f"G{s}" for s in seeds})
    monkeypatch.setattr(harvest, "BalatroVecEnv", lambda *a, **k: SimpleNamespace(groups=[], close=lambda: None))
    actor = SimpleNamespace()
    monkeypatch.setattr(harvest, "load_policy", lambda *a: (actor, {}))
    monkeypatch.setattr(harvest, "BlindRanker", lambda path: path)
    monkeypatch.setattr(harvest, "cool", lambda: pytest.fail("CPU acquired GPU cooling"))
    model, ranker = tmp_path / "model", tmp_path / "ranker"
    model.write_bytes(b"fixture")
    ranker.write_bytes(b"ranker")
    monkeypatch.setattr(harvest, "MODEL", model)
    old = tmp_path / "overnight_coverage.jsonl.gz"
    old.write_bytes(b"historical data must remain unchanged")
    (tmp_path / "pause_labeling").touch()
    calls = []

    def record(todo, db, group, model, ranker, slots, device):
        assert device == "cpu" and model.eval_fp32
        calls.extend(todo)
        with db:
            for d, s in todo:
                outcome = dict(terminated=True, truncated=False, won=True, ante=9)
                root = dict(
                    deck=d,
                    seed=s,
                    ante=1,
                    family="shop",
                    action=6,
                    picks=[],
                    fingerprint=[s, 1],
                    script=f"seed G{s} deck {d} stake 8",
                    opportunities=["BUY"],
                    outcome=outcome,
                )
                ep = dict(deck=d, seed=s, final_script=root["script"], outcome=outcome, roots=[root])
                db.execute("INSERT INTO games VALUES(?,?,?,?)", (group, d, s, zlib.compress(json.dumps(ep).encode())))

    monkeypatch.setattr(harvest, "record_shard", record)
    wheel = next(Path(harvest.antezero_sim.__file__).parent.glob("*.so"))
    native = harvest.sha(wheel)
    args = [
        "harvest",
        "--games",
        "15",
        "--seed-base",
        str(evaluate.CLEAN_HARVEST_SEED),
        "--shard",
        "15",
        "--ranker",
        str(ranker),
        "--device",
        "cpu",
        "--clean-native-sha",
        native,
    ]
    monkeypatch.setattr(sys, "argv", args)
    harvest.main()
    assert len(calls) == 15
    prefix = f"clean_coverage_{native[:16]}"
    manifest = json.loads((tmp_path / f"{prefix}.manifest.json").read_text())
    assert manifest["source_groups"] == 15 and len(manifest["deck_games"]) == 15
    assert manifest["source_sha"] == harvest.sha(tmp_path / f"{prefix}.jsonl.gz")
    with sqlite3.connect(tmp_path / f"{prefix}.sqlite3") as db:
        assert db.execute("select count(*) from games").fetchone()[0] == 15
        assert json.loads(db.execute("select metadata from clean_generation").fetchone()[0]) == manifest["meta"]
    harvest.main()
    assert len(calls) == 15 and old.read_bytes() == b"historical data must remain unchanged"
    args[args.index("--shard") + 1] = "30"
    with pytest.raises(ValueError, match="identity mismatch"):
        harvest.main()
