"""Small mocked clean baseline checks; never touch official held panels."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import paired_fp32_eval as evaluate
import pytest


def test_clean_single_panel_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "require_clean_native", lambda _: None)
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

    monkeypatch.setattr(harvest, "require_clean_native", lambda _: None)
    monkeypatch.setattr(harvest, "BASE", tmp_path)
    second = 79_900_000_000
    monkeypatch.setattr(harvest, "CLEAN_HARVEST_COHORTS", {evaluate.CLEAN_HARVEST_SEED: 15, second: 15})
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(
        harvest, "clean_seed_guard", lambda seeds, own_harvest=None, extra_reserved=(): {s: f"G{s}" for s in seeds}
    )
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
    first_sha = harvest.sha(tmp_path / f"{prefix}.jsonl.gz")
    args[args.index("--seed-base") + 1] = str(second)
    harvest.main()
    second_prefix = f"{prefix}_{second}"
    second_manifest = json.loads((tmp_path / f"{second_prefix}.manifest.json").read_text())
    assert len(calls) == 30 and second_manifest["meta"]["base"] == second
    assert harvest.sha(tmp_path / f"{prefix}.jsonl.gz") == first_sha
    assert second_manifest["source_sha"] == harvest.sha(tmp_path / f"{second_prefix}.jsonl.gz")
    harvest.main()
    assert len(calls) == 30
    args[args.index("--shard") + 1] = "30"
    with pytest.raises(ValueError, match="identity mismatch"):
        harvest.main()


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
        evaluate.clean_seed_guard({114})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.clean_seed_guard({200})
    assert evaluate.clean_seed_guard({300}) == {300: "G300"}
    assert evaluate.clean_seed_guard({100}, own_harvest=tmp_path / "clean_coverage_fixture.jsonl.gz") == {100: "same"}


def test_clean_value_source_rejects_wrong_native_and_missing_lineage(tmp_path, monkeypatch):
    import gzip

    import own_curriculum as curriculum

    source = tmp_path / "source.jsonl.gz"
    base, count = 79_900_000_000, 15
    monkeypatch.setattr(evaluate, "CLEAN_HARVEST_COHORTS", {base: count})
    monkeypatch.setattr(evaluate, "native_headers", lambda seeds: {s: f"G{s}" for s in seeds})
    wheel = next(Path(curriculum.antezero_sim.__file__).parent.glob("*.so"))
    monkeypatch.setattr(curriculum, "CLEAN_NATIVE", curriculum.sha(wheel))
    outcome = dict(terminated=True, truncated=False, won=False, ante=1)
    episodes = []
    for i, deck in enumerate(evaluate.DECKS):
        seed = base + i
        script = f"seed G{seed} deck {deck} stake 8"
        root = dict(deck=deck, seed=seed, script=script, fingerprint=[seed, 1], outcome=outcome)
        episodes.append(dict(deck=deck, seed=seed, final_script=script, roots=[root], outcome=outcome))
    meta = dict(
        schema="clean-public-harvest-v1",
        precision="FP32",
        native=curriculum.CLEAN_NATIVE,
        model=curriculum.CLEAN_ACTOR,
        ranker=curriculum.CLEAN_RANKER,
        stake=8,
        coverage_version=2,
        base=base,
        games=count,
    )

    def write():
        with gzip.open(source, "wt") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")
        manifest = dict(
            meta=meta,
            source_path=source.name,
            source_sha=curriculum.sha(source),
            source_groups=count,
            deck_games=dict.fromkeys(evaluate.DECKS, 1),
        )
        source.with_suffix("").with_suffix(".manifest.json").write_text(json.dumps(manifest))

    write()
    assert len(list(curriculum.clean_games(source))) == count
    meta["native"] = "historical"
    write()
    with pytest.raises(ValueError, match="manifest"):
        list(curriculum.clean_games(source))
    meta["native"] = curriculum.CLEAN_NATIVE
    episodes[-1]["roots"][0]["script"] = "seed WRONG"
    write()
    with pytest.raises(ValueError, match="root"):
        list(curriculum.clean_games(source))


@pytest.mark.parametrize("base,mode", list(evaluate.CLEAN_PAIR_PANELS.items()))
def test_clean_candidate_pair_provenance_matched_ranker_and_lock(tmp_path, monkeypatch, base, mode):
    import label_journal
    import own_curriculum as curriculum
    import torch

    monkeypatch.setattr(evaluate, "require_clean_native", lambda _: None)
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "native_headers", lambda seeds: {int(s): f"G{s}" for s in seeds})
    monkeypatch.setattr(evaluate, "gpu", lambda: pytest.fail("CPU acquired GPU lock"))
    (tmp_path / "pause_labeling").touch()
    actor, candidate, critic, ranker = (tmp_path / n for n in ("actor.pt", "candidate.pt", "critic.pt", "ranker.pt"))
    source = tmp_path / "clean.jsonl.gz"
    source.write_bytes(b"fresh corrected source")
    ranker.write_bytes(b"qualified ranker")
    torch.save(dict(model={"w": torch.tensor([0.0])}, config={}), actor)
    native = evaluate.sha(next(Path(evaluate.antezero_sim.__file__).parent.glob("*.so")))
    actor_sha, ranker_sha = evaluate.sha(actor), evaluate.sha(ranker)
    monkeypatch.setattr(label_journal, "CLEAN_NATIVE", native)
    monkeypatch.setattr(curriculum, "CLEAN_ACTOR", actor_sha)
    monkeypatch.setattr(curriculum, "CLEAN_RANKER", ranker_sha)
    manifest = source.with_suffix("").with_suffix(".manifest.json")
    manifest.write_text(
        json.dumps(
            dict(
                source_path=source.name,
                source_sha=evaluate.sha(source),
                meta=dict(
                    native=native, schema="clean-public-harvest-v1", model=actor_sha, ranker=ranker_sha, games=1800
                ),
            )
        )
    )
    plan_hashes = {"main": "a", "opening": "b"}
    monkeypatch.setattr(curriculum, "clean_plan_exclusions", lambda _: ({"held0", "held1"}, plan_hashes))
    provenance = dict(
        model=actor_sha,
        native=native,
        source=evaluate.sha(source),
        source_manifest=evaluate.sha(manifest),
        precision="FP32",
        version=curriculum.CLEAN_VALUE_VERSION,
        terminal_plan_sha=plan_hashes,
    )
    torch.save(
        dict(
            terminal_calibration=dict(
                qualified=True,
                target="behavior-policy recorded terminal wins, not stochastic on-policy value",
                provenance=provenance,
            )
        ),
        critic,
    )
    receipt = provenance | dict(
        critic=evaluate.sha(critic),
        method="terminal-PPO-v2",
        terminal_replay=dict(
            rows_per_episode=8,
            episodes_per_rollout=128,
            sampling="uniform-reservoir",
            target="true-terminal-current-encoder-head-only",
        ),
        source_games=1800,
        source_games_excluded=2,
        seed_range=list(evaluate.CLEAN_PPO_RANGE),
        source_path=source.name,
        train_source_split=curriculum.CLEAN_VALUE_SPLIT,
    )
    cfg = dict(
        clean_provenance=receipt,
        updates=20,
        warm=1,
        lanes=128,
        clean_source=str(source),
        critic=str(critic),
        start=str(actor),
        seed_base=evaluate.CLEAN_PPO_RANGE[0],
        seed_count=8192,
    )
    torch.save(dict(model={"w": torch.tensor([1.0])}, config={}, update=20, args=cfg, provenance=receipt), candidate)
    candidate.with_suffix(".clean.json").write_text(json.dumps(receipt))
    a = SimpleNamespace(
        model=str(actor),
        candidate_model=str(candidate),
        candidate_sha=evaluate.sha(candidate),
        ranker="none" if mode == "actor-only" else str(ranker),
        base_ranker=None,
        decks=None,
        seed_base=base,
        games=900,
        slots=30,
        device="cpu",
        baseline_only=False,
        clean_pair=True,
        native_sha=native,
    )
    monkeypatch.setattr(evaluate, "BalatroVecEnv", lambda *a, **k: SimpleNamespace(groups=[], close=lambda: None))

    def load(path, *_):
        m = SimpleNamespace(won=path == str(candidate))
        m.to = lambda _: m
        m.eval = lambda: m
        return m, {}

    monkeypatch.setattr(evaluate, "load_policy", load)
    monkeypatch.setattr(evaluate, "BlindRanker", lambda path: path)
    calls = []

    def games(chosen, todo, device, slots, threads, ranker):
        assert ranker == (None if mode == "actor-only" else str(ranker_path))
        assert chosen.eval_fp32 and threads == 2
        calls.append((chosen.won, todo))
        return [
            dict(deck=d, seed=s, won=chosen.won, ante=8 if chosen.won else 1, terminated=True, truncated=False, steps=1)
            for d, s in todo
        ]

    ranker_path = ranker
    monkeypatch.setattr(evaluate, "games", games)
    a.candidate_sha = "wrong"
    with pytest.raises(ValueError, match="checkpoint SHA"):
        evaluate.paired_eval(a)
    a.candidate_sha = evaluate.sha(candidate)
    valid_ranker = a.ranker
    a.ranker = str(ranker) if mode == "actor-only" else "none"
    with pytest.raises(ValueError, match="ranker"):
        evaluate.paired_eval(a)
    a.ranker = valid_ranker
    # Even consistently forged old/malformed replay receipts cannot qualify.
    for wrong in (
        receipt | {"method": "terminal-PPO-v1"},
        receipt | {"terminal_replay": receipt["terminal_replay"] | {"rows_per_episode": 0}},
    ):
        torch.save(
            dict(
                model={"w": torch.tensor([1.0])},
                config={},
                update=20,
                args=cfg | {"clean_provenance": wrong},
                provenance=wrong,
            ),
            candidate,
        )
        candidate.with_suffix(".clean.json").write_text(json.dumps(wrong))
        a.candidate_sha = evaluate.sha(candidate)
        with pytest.raises(ValueError, match="completed clean own-PPO"):
            evaluate.paired_eval(a)
    torch.save(dict(model={"w": torch.tensor([1.0])}, config={}, update=20, args=cfg, provenance=receipt), candidate)
    candidate.with_suffix(".clean.json").write_text(json.dumps(receipt))
    a.candidate_sha = evaluate.sha(candidate)
    evaluate.paired_eval(a)
    report = json.loads((tmp_path / f"paired_fp32_{base}.json").read_text())
    assert len(calls) == 12 and report["gains"] == 900 and report["harms"] == 0
    assert report["winrate_percent"] == {"base": 0.0, "rescue": 100.0}
    assert report["cluster_ci_pp"] == [100.0, 100.0]
    assert report["meta"]["base_ranker_sha"] == report["meta"]["ranker_sha"]
    assert report["meta"]["candidate_receipt_sha"] == evaluate.sha(candidate.with_suffix(".clean.json"))
    for phase in ("base", "rescue"):
        assert [(r["deck"], r["seed"]) for r in report["rows"][phase]] == evaluate.panel(base, 900)
    evaluate.paired_eval(a)
    assert len(calls) == 12
    a.slots = 60
    with pytest.raises(ValueError, match="overlaps"):
        evaluate.paired_eval(a)


def test_training_reservation_disjoint_even_before_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(
        evaluate, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    (tmp_path / "ppo.clean.json").write_text(json.dumps({"seed_range": [100, 110]}))
    with pytest.raises(ValueError, match="overlaps prior"):
        evaluate.clean_seed_guard({109})
    with pytest.raises(ValueError, match="canonical"):
        evaluate.clean_seed_guard({200})
    assert evaluate.clean_seed_guard({300}) == {300: "G300"}


def test_legacy_eval_cannot_consume_reserved_clean_panel():
    args = SimpleNamespace(seed_base=80_199_999_999, games=30, decks=None, baseline_only=False, clean_pair=False)
    with pytest.raises(ValueError, match="predeclared clean held"):
        evaluate.paired_eval(args)


@pytest.mark.parametrize("residual", [False, True])
def test_direct_pair_requires_clean_receipt_frozen_actor_and_matched_ranker(tmp_path, monkeypatch, residual):
    import computed
    import label_journal
    import own_curriculum as curriculum
    import own_unified_preferences as trainer
    import torch

    monkeypatch.setattr(computed, "DIRECT_NATIVE_QUALIFIED", True)
    monkeypatch.setattr(label_journal, "require_clean_native", lambda _: None)
    monkeypatch.setattr(evaluate, "require_clean_native", lambda _: None)
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "DIRECT_BASE_TENSORS", 1)
    monkeypatch.setattr(evaluate, "native_headers", lambda seeds: {int(s): f"D{s}" for s in seeds})
    monkeypatch.setattr(evaluate, "gpu", lambda: pytest.fail("CPU acquired GPU lock"))
    actor, candidate, ranker = [tmp_path / name for name in ("actor.pt", "candidate.pt", "ranker.pt")]
    torch.save(dict(model={"w": torch.ones(1)}, config={"d_model": 4}), actor)
    ranker.write_bytes(b"matched")
    monkeypatch.setattr(curriculum, "CLEAN_ACTOR", evaluate.sha(actor))
    monkeypatch.setattr(curriculum, "CLEAN_RANKER", evaluate.sha(ranker))
    native = evaluate.sha(next(Path(evaluate.antezero_sim.__file__).parent.glob("*.so")))
    monkeypatch.setattr(evaluate, "DIRECT_NATIVE_SHA", native)
    kind = computed.RESIDUAL_CONTRACT if residual else computed.DIRECT_CONTRACT
    contract = evaluate.direct_checkpoint_contract(kind)
    receipt = {"logical_journal_sha": "immutable", "source_manifest_sha": "fresh"}
    sources = {label_journal.CLEAN_STEM: "report", "clean_winner_retention": "retention"}
    status = {label_journal.CLEAN_STEM + "|verified": 3}

    def proof(model, native, ranker):
        assert (model, native, ranker) == (curriculum.CLEAN_ACTOR, label_journal.CLEAN_NATIVE, curriculum.CLEAN_RANKER)
        return SimpleNamespace(close=lambda: None)

    def load(stems, proof, audit, uncertainty):
        assert stems == [label_journal.CLEAN_STEM] and not audit and uncertainty
        return [], [1], [], [2], status, sources

    monkeypatch.setattr(trainer, "Provenance", proof)
    monkeypatch.setattr(trainer, "load", load)
    monkeypatch.setattr(trainer, "direct_label_receipt", lambda _: receipt.copy())
    ck = dict(
        config={"d_model": 4},
        model={
            "w": torch.ones(1),
            **{name: torch.ones(shape) for name, shape in computed.adapter_shapes(kind, 4).items()},
        },
        direct_scoring_contract=contract,
        distill=dict(
            direct_scoring_contract=kind,
            native=native,
            label_native=label_journal.CLEAN_NATIVE,
            direct_patch_sha=evaluate.DIRECT_PATCH_SHA,
            model=curriculum.CLEAN_ACTOR,
            ranker=curriculum.CLEAN_RANKER,
            qualified_native=[],
            audit_only=False,
            selection="grouped",
            objective="uncertainty-relative" if residual else "uncertainty",
            selected_baseline=False,
            epoch=1,
            not_promoted=True,
            requires_independent_fresh_gold_eval=True,
            preferences=3,
            verified_preferences=3,
            report_sha256=sources,
            qualification=status,
            direct_label_receipt=receipt.copy(),
        ),
    )
    torch.save(ck, candidate)
    a = SimpleNamespace(
        model=str(actor),
        candidate_model=str(candidate),
        candidate_sha=evaluate.sha(candidate),
        ranker=str(ranker),
        base_ranker=None,
        decks=None,
        seed_base=evaluate.RESIDUAL_PAIR_SEED if residual else evaluate.DIRECT_PAIR_SEED,
        games=900,
        slots=30,
        device="cpu",
        baseline_only=False,
        clean_pair=False,
        clean_direct_pair=True,
        native_sha=native,
    )
    monkeypatch.setattr(evaluate, "BalatroVecEnv", lambda *a, **k: SimpleNamespace(groups=[], close=lambda: None))

    def model(path, *_, direct=False):
        assert direct == (path == str(candidate))
        m = SimpleNamespace(won=direct)
        m.to = lambda _: m
        m.eval = lambda: m
        return m, {}

    monkeypatch.setattr(evaluate, "load_policy", model)
    monkeypatch.setattr(evaluate, "BlindRanker", lambda path: path)
    calls = []

    def games(chosen, todo, device, slots, threads, ranker):
        assert ranker == str(ranker_path) and chosen.eval_fp32 and threads == 2
        calls.append((chosen.won, todo))
        return [
            dict(deck=d, seed=s, won=chosen.won, ante=8 if chosen.won else 1, terminated=True, truncated=False, steps=1)
            for d, s in todo
        ]

    ranker_path = ranker
    monkeypatch.setattr(evaluate, "games", games)
    valid_seed = a.seed_base
    a.seed_base = evaluate.DIRECT_PAIR_SEED if residual else evaluate.RESIDUAL_PAIR_SEED
    with pytest.raises(ValueError, match="selected exact clean terminal fit"):
        evaluate.paired_eval(a)
    a.seed_base = valid_seed
    ck["model"]["w"] += 1
    torch.save(ck, candidate)
    a.candidate_sha = evaluate.sha(candidate)
    with pytest.raises(ValueError, match="actor tensors"):
        evaluate.paired_eval(a)
    ck["model"]["w"] -= 1
    ck["distill"]["direct_label_receipt"]["logical_journal_sha"] = "changed"
    torch.save(ck, candidate)
    a.candidate_sha = evaluate.sha(candidate)
    with pytest.raises(ValueError, match="logical journal receipt"):
        evaluate.paired_eval(a)
    ck["distill"]["direct_label_receipt"] = receipt.copy()
    torch.save(ck, candidate)
    a.candidate_sha = evaluate.sha(candidate)
    a.ranker = "none"
    with pytest.raises(ValueError, match="same qualified ranker"):
        evaluate.paired_eval(a)
    a.ranker = str(ranker)
    assert not calls and not (tmp_path / "paired_fp32_eval.sqlite3").exists()
    monkeypatch.setattr(computed, "DIRECT_NATIVE_QUALIFIED", False)
    with pytest.raises(ValueError, match="quarantined"):
        evaluate.paired_eval(a)
    monkeypatch.setattr(computed, "DIRECT_NATIVE_QUALIFIED", True)
    evaluate.paired_eval(a)
    report = json.loads((tmp_path / f"paired_fp32_{a.seed_base}.json").read_text())
    assert report["not_promoted"] and report["paired_gain_supported"] and report["gains"] == 900
    assert (
        report["meta"]["direct_label_receipt"] == receipt
        and report["meta"]["base_ranker_sha"] == report["meta"]["ranker_sha"]
    )
    assert len(calls) == 12
    evaluate.paired_eval(a)
    assert len(calls) == 12


def test_direct_label_receipt_hashes_logical_tasks_not_sqlite_layout(tmp_path, monkeypatch):
    import own_unified_preferences as trainer

    monkeypatch.setattr(trainer, "BASE", tmp_path)
    stem = trainer.CLEAN_STEM
    plan = dict(
        roots=[dict(root={"seed": 1})], source_manifest_sha="manifest", source_sha="source", stages=[8480, 8481]
    )
    (tmp_path / f"{stem}.plan.json").write_text(json.dumps(plan))
    (tmp_path / f"{stem}.json").write_text(json.dumps(dict(roots=[1])))
    monkeypatch.setattr(trainer, "check_plan_collisions", lambda *args: None)
    monkeypatch.setattr(trainer, "clean_plan_source", lambda *args: None)
    banks = {f"{stem}-discovery:a": {"task": [False, 3]}, f"{stem}-confirm:b": {"task": [True, 9]}}
    proof = SimpleNamespace(
        native=trainer.CLEAN_NATIVE,
        qualified={trainer.CLEAN_NATIVE},
        model="actor",
        ranker="ranker",
        runs=[(k, {"native": trainer.CLEAN_NATIVE}) for k in banks],
        prepared=lambda *args: {0: 1},
        bank=lambda name: banks[name],
    )
    before = trainer.direct_label_receipt(proof)
    proof.runs.reverse()
    assert trainer.direct_label_receipt(proof) == before
    banks[f"{stem}-confirm:b"]["task"] = [False, 8]
    assert trainer.direct_label_receipt(proof)["logical_journal_sha"] != before["logical_journal_sha"]
    proof.qualified.add("old")
    with pytest.raises(ValueError, match="exact corrected native"):
        trainer.direct_label_receipt(proof)


def test_retired_clean_generation_and_disjoint_next_registry():
    from dataclasses import replace

    from label_journal import (
        HISTORICAL_CLEAN,
        NEXT_CLEAN,
        SELECTED_CLEAN,
        V19_CANDIDATE,
        known_clean_native,
        require_clean_native,
    )

    assert not HISTORICAL_CLEAN.qualified and not NEXT_CLEAN.qualified and not V19_CANDIDATE.qualified
    assert known_clean_native(V19_CANDIDATE.native)
    assert not V19_CANDIDATE.reserved_seeds() & (HISTORICAL_CLEAN.reserved_seeds() | NEXT_CLEAN.reserved_seeds())
    assert V19_CANDIDATE.reserved_seeds() <= evaluate.all_clean_reserved_seeds()
    assert not set(V19_CANDIDATE.main_stages + V19_CANDIDATE.opening_stages) & set(
        NEXT_CLEAN.main_stages + NEXT_CLEAN.opening_stages
    )
    assert HISTORICAL_CLEAN.reserved_seeds().isdisjoint(NEXT_CLEAN.reserved_seeds())
    assert len(NEXT_CLEAN.reserved_seeds()) == 1980
    assert set(NEXT_CLEAN.main_stages + NEXT_CLEAN.opening_stages).isdisjoint(
        HISTORICAL_CLEAN.main_stages + HISTORICAL_CLEAN.opening_stages
    )
    with pytest.raises(ValueError, match="retired or unqualified"):
        require_clean_native(HISTORICAL_CLEAN.native)
    with pytest.raises(ValueError, match="retired or unqualified"):
        require_clean_native(NEXT_CLEAN.native)
    with pytest.raises(ValueError, match="retired or unqualified"):
        require_clean_native(V19_CANDIDATE.native)
    assert NEXT_CLEAN.native == "975f01dfd8c013e2a0408d759c12938674844b4e1dfff1fe8dbe545d05b0fb01"
    synthetic = replace(NEXT_CLEAN, qualified=True)
    synthetic.require_native(NEXT_CLEAN.native)
    assert synthetic.stem != HISTORICAL_CLEAN.stem and synthetic.journal != HISTORICAL_CLEAN.journal
    assert SELECTED_CLEAN is V19_CANDIDATE
    from own_unified_preferences import CLEAN_STEM, Provenance

    proof = Provenance.__new__(Provenance)
    proof.native = V19_CANDIDATE.native
    assert proof.label(CLEAN_STEM, {}, {}, [], [], []) == "retired_native"
    with pytest.raises(ValueError, match="retired or unqualified"):
        synthetic.require_native(HISTORICAL_CLEAN.native)


def test_final_v19_pin_and_both_patch_receipts(monkeypatch):
    from dataclasses import replace

    import label_journal as journal

    final = journal.V19_CANDIDATE
    assert final.native == "dd2757a1bf6eb6809ce559ea66392c68ee98f71289b110dd4a303d1c155a1844"
    for retired in (journal.RETIRED_V19_NATIVE, journal.RETIRED_V20_NATIVE, final.native):
        assert journal.known_clean_native(retired)
        with pytest.raises(ValueError, match="retired or unqualified"):
            journal.require_clean_native(retired)
    # Model the future explicit activation without changing any registry source.
    monkeypatch.setattr(journal, "SELECTED_CLEAN", replace(final, qualified=True))
    patches = {
        "antezero-public-hand-joker-visibility.patch": journal.CLEAN_SOURCE_PATCH_SHA,
        "antezero-public-stone-target-v19-research.patch": journal.V19_SOURCE_PATCH_SHA,
    }
    monkeypatch.setattr(journal, "sha", lambda path: patches[path.name])
    journal.require_clean_native(final.native)
    for name in tuple(patches):
        expected = patches[name]
        patches[name] = "changed"
        with pytest.raises(ValueError, match="source patch changed"):
            journal.require_clean_native(final.native)
        patches[name] = expected


def test_clean_winner_controls_family_balanced_and_receipted(tmp_path, monkeypatch):
    import own_unified_preferences as trainer
    from winner_retention import family

    monkeypatch.setattr(trainer, "BASE", tmp_path)
    plan = tmp_path / f"{trainer.CLEAN_STEM}.plan.json"
    plan.write_text(json.dumps({"source_manifest_sha": "manifest"}))
    monkeypatch.setattr(trainer, "clean_plan_source", lambda *a: ({"source_sha": "source"}, None, None))
    actions = {
        f: next(i for i in range(len(trainer.ACTIONS)) if family(i) == f)
        for f in ("hand", "shop", "pack", "use", "blind", "order")
    }
    episodes = [
        {
            "outcome": {"won": True},
            "roots": [
                dict(script=f"seed group{i}", seed=i, deck="b_red", ante=1, action=a, picks=[])
                for a in actions.values()
            ],
        }
        for i in range(600)
    ]
    # First root always hand, which formerly excluded all other families.
    episodes[-1]["outcome"]["won"] = False
    monkeypatch.setattr(trainer, "clean_episodes", lambda *a: iter(episodes))
    proof = SimpleNamespace(model="model", ranker="ranker", native="native")
    rows, receipt = trainer.clean_winner_controls(proof, {"group0", "1"})
    assert len(rows) == receipt["groups"] == 225
    assert len({r["seed"] for r in rows}) == len(rows)
    assert not {0, 1, 599} & {r["seed"] for r in rows}
    for part in ("train", "val", "test"):
        assert min(receipt["families"][f"{part}:{f}"] for f in actions) >= 3
    assert trainer.clean_winner_controls(proof, {"group0", "1"}) == (rows, receipt)
    assert (
        trainer.clean_winner_controls(proof, {"group0", "1", str(rows[0]["seed"])})[1]["roots_sha"]
        != receipt["roots_sha"]
    )


def test_clean_value_and_ppo_exclude_both_terminal_plans(tmp_path, monkeypatch):
    import label_journal
    import mechanic_terminal_teacher as teacher
    import own_curriculum as curriculum
    from own_value_pretrain import examples

    monkeypatch.setattr(curriculum, "ROOT", tmp_path)
    source = tmp_path / "source.jsonl.gz"
    monkeypatch.setattr(teacher, "clean_plan_source", lambda *a: (None, source, None))
    for i, stem in enumerate(label_journal.CLEAN_STEMS):
        (tmp_path / f"{stem}.plan.json").write_text(
            json.dumps({"stages": teacher.PREPARED[stem], "roots": [{"root": {"script": f"seed group{i}"}}]})
        )
    excluded, hashes = curriculum.clean_plan_exclusions(source)
    assert excluded == {"group0", "group1"}
    assert set(hashes) == set(label_journal.CLEAN_STEMS)
    episodes = [
        dict(seed=i, final_script=f"seed group{i}", roots=[dict(seed=i)], outcome={"won": True}) for i in range(5)
    ]
    monkeypatch.setattr(curriculum, "clean_games", lambda _: iter(episodes))
    assert [ep["seed"] for ep in curriculum.clean_training_games(source, excluded)] == [2, 3, 4]
    assert [r["seed"] for r in examples(source, 3, excluded)] == [2, 3, 4]
    # Changing a plan changes the receipt; overlapping plans are rejected.
    second = tmp_path / f"{label_journal.CLEAN_STEMS[1]}.plan.json"
    stages = teacher.PREPARED[label_journal.CLEAN_STEMS[1]]
    second.write_text(json.dumps({"stages": stages, "roots": [{"root": {"script": "seed group2"}}]}))
    assert curriculum.clean_plan_exclusions(source)[1] != hashes
    second.write_text(json.dumps({"stages": stages, "roots": [{"root": {"script": "seed group0"}}]}))
    with pytest.raises(ValueError, match="overlap"):
        curriculum.clean_plan_exclusions(source)
    for bad in (
        {"stages": teacher.PREPARED[label_journal.CLEAN_STEMS[0]], "roots": [{"root": {"script": "seed group2"}}]},
        {"stages": stages, "roots": []},
        {"roots": [{"root": {"script": "seed group2"}}]},
    ):
        second.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="invalid stage identity or empty roots"):
            curriculum.clean_plan_exclusions(source)


def test_terminal_replay_keeps_exact_cross_rollout_inputs_and_drops_timeout():
    import numpy as np
    from selfplay_own import TerminalReplay

    replay = TerminalReplay(2, 17, limit=3)
    continuous = TerminalReplay(2, 17, limit=3)
    for t in range(12):
        rows = np.array([[t], [100 + t]], dtype=np.float32)
        replay.observe([rows])
        continuous.observe([rows])
        rows.fill(-999)  # stored inputs must survive native buffer reuse
        if t == 5:
            replay.begin()  # current rollout resets, unfinished episode does not
    replay.finish(0, True)
    continuous.finish(0, True)
    replay.finish(1, None)
    assert replay.completed_count == 1 and len(replay.completed) == 1
    assert replay.completed[0][1] is True
    got = [int(x[0][0]) for x in replay.completed[0][0]]
    expected = [int(x[0][0]) for x in continuous.completed[0][0]]
    assert got == expected and len(set(got)) == 3 and all(0 <= i < 12 for i in got)
    assert replay.completed[0][2] == sum(i < 6 for i in got)
    assert replay.pending == [[], []] and not replay.seen.any()
    replay.begin()
    for i in range(9):
        replay.observe([np.array([[i], [i]], dtype=np.float32)])
        replay.finish(0, bool(i % 2))
        replay.finish(1, None)
    assert replay.completed_count == 9 and len(replay.completed) == 2
    assert all(len(episode) == 1 and prior == 0 for episode, _, prior in replay.completed)


def test_terminal_replay_reencodes_current_actor_and_updates_only_head(monkeypatch):
    import numpy as np
    import selfplay_own as ppo
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1, 1, bias=False)
            self.terminal_win = nn.Linear(1, 1)

    torch.manual_seed(7)
    model = Tiny()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # Existing actor momentum must not move any policy tensor during replay.
    model.encoder(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    actor_before = model.encoder.weight.detach().clone()
    head_before = model.terminal_win.weight.detach().clone()
    encoded = []

    def forward_current(m, x, _obs, _c):
        assert not torch.is_grad_enabled()
        ro = m.encoder(x)
        assert torch.equal(ro, x @ actor_before.T)
        encoded.extend(x[:, 0].tolist())
        return None, None, ro

    monkeypatch.setattr(ppo, "on_device", lambda *_: None)
    monkeypatch.setattr(ppo, "forward_dual", forward_current)

    def row(x):
        return (np.array([x], dtype=np.float32), *[np.zeros(1, np.float32)] * 3)

    complete = [([row(1), row(2), row(3)], True, 2), ([row(10)], False, 0)]
    count = ppo.replay_terminal_head(model, torch.device("cpu"), complete, optimizer, np.random.default_rng(42), 2)
    assert count == 4 and sorted(encoded) == [1, 2, 3, 10]
    assert torch.equal(model.encoder.weight, actor_before)
    assert not torch.equal(model.terminal_win.weight, head_before)
    assert all(p.grad is None for p in model.parameters())


def test_opening_nomination_worlds_fit_native_rng_key_and_preserve_main(monkeypatch):
    import last_blind_rescue_teacher as rescue

    # The existing main plan used this exact short public lineage identity.
    assert rescue.nomination_world("ABCD1234", 0) == "LAST-BLIND-NOM-ABCD1234-0"
    identity = "CLEAN-OPENING-8540-ABCD1234"
    seeds = [rescue.nomination_world(identity, k) for k in range(2)]
    assert all(len(s.encode()) == 26 and len(s.encode()) + len("resample_public_ancient") <= 63 for s in seeds)
    assert len(set(seeds)) == 2
    assert seeds == [rescue.nomination_world(identity, k) for k in range(2)]
    assert rescue.nomination_world("CLEAN-OPENING-8541-ABCD1234", 0) != seeds[0]
    assert rescue.nomination_world("CLEAN-OPENING-8540-ABCD1235", 0) != seeds[0]
    calls = []

    def probe(_g, arm, world):
        calls.append((arm, world))
        return [bool(arm), float(arm)]

    monkeypatch.setattr(rescue, "probe", probe)
    arms, evidence = rescue.nominate(None, [0, 1], identity)
    assert arms == [0, 1] and evidence["proxy_seeds"] == seeds
    assert calls == [(0, seed) for seed in seeds] + [(1, seed) for seed in seeds]


def test_broad_build_nomination_retains_unresolved_incumbent_packs_and_control(monkeypatch):
    import nebula_loss_shop_teacher as build
    import numpy as np
    from antezero_agent.env import ACTIONS, IDS
    from mechanic_coverage_audit import GROUPS, group

    def fixture(name, picks=()):
        obs = np.zeros(max(off + n * c for off, n, c in GROUPS.values()), np.float32)
        obs[12] = 15
        mask = np.zeros(len(ACTIONS), np.uint8)
        spec = np.full((32, 3), -1, np.int32)
        vmap = np.full(len(ACTIONS), -1, np.int32)
        roots = dict(
            script="seed BUILDTEST deck b_black stake 8\n",
            fingerprint=[1, 2],
            action=ACTIONS.index(name),
            picks=list(picks),
            ante=2,
            family="shop",
            deck="b_black",
        )
        return roots, obs, mask, spec, vmap

    def present(obs, zone, index, center):
        row = group(obs, zone)[index]
        row[0], row[1], row[9], row[10] = 1, IDS["center"][center] + 1, 4, 2

    def enable(mask, *names):
        for name in names:
            mask[ACTIONS.index(name)] = 1

    root, obs, mask, spec, vmap = fixture("OPEN_0")
    for i, pack in enumerate(("buffoon", "arcana", "spectral", "standard")):
        name = next(k for k in IDS["center"] if k.startswith(f"p_{pack}"))
        present(obs, "boosters", i, name)
        enable(mask, f"OPEN_{i}")
    present(obs, "shop", 0, "j_rocket")
    present(obs, "jokers", 0, "j_green_joker")
    enable(mask, "BUY_0", "SELL_JOKER_0", "END_SHOP", "REROLL")
    calls = []

    def proxy(_g, arm, world):
        calls.append((arm, world))
        name = ACTIONS[arm[0]]
        return None if name.startswith("OPEN") or name == "REROLL" or arm[1] else float(name == "BUY_0")

    monkeypatch.setattr(build, "broad_probe", proxy)
    plan = build.broad_nominate(None, root, obs, mask, spec, vmap, 8600)
    names = [ACTIONS[a] for a, _ in plan["actions"]]
    assert names[0] == "OPEN_0" and names[-1] == "END_SHOP"
    assert set(names) == {"OPEN_0", "OPEN_1", "OPEN_2", "OPEN_3", "BUY_0", "SELL_JOKER_0", "END_SHOP", "REROLL"}
    assert len(set(names)) == len(names) and not plan["evidence"]["incumbent_proxy_available"]
    assert plan["evidence"]["control_reason"] == "legal-exit"
    assert {e["kind"] for e in plan["evidence"]["alternatives"] if e["verb"] == "OPEN"} == {
        "buffoon",
        "arcana",
        "spectral",
        "standard",
    }
    assert {e["kind"] for e in plan["evidence"]["alternatives"]} >= {"economy-joker", "scaling-joker"}
    common = plan["evidence"]["proxy_worlds"]
    assert len(set(common)) == 2 and max(map(len, common)) <= 32
    assert all([w for a, w in calls if a == e["action"]] == common for e in plan["evidence"]["alternatives"])
    assert build.broad_nominate(None, root, obs, mask, spec, vmap, 8600) == plan
    assert build.broad_world(root, 8601, 0) != common[0]
    # Four native booster slots; exercise Celestial on another visible offer.
    celestial = next(k for k in IDS["center"] if k.startswith("p_celestial"))
    present(obs, "boosters", 0, celestial)
    _, candidates, _ = build.broad_candidates(root, obs, mask, spec, vmap)
    assert candidates[(ACTIONS.index("OPEN_0"), ())]["kind"] == "celestial"

    # Both actual targeted and alternate targeted picks use the native spec,
    # never a fabricated no-target version.
    root, obs, mask, spec, vmap = fixture("PICK_0", (2,))
    root["family"] = "spectral_pack"
    for i, card in enumerate(("c_aura", "c_black_hole", "c_talisman", "c_ankh")):
        present(obs, "pack", i, card)
        enable(mask, f"PICK_{i}")
    vmap[ACTIONS.index("PICK_0")] = 0
    vmap[ACTIONS.index("PICK_2")] = 1
    spec[:2] = [1, 1, 1 << 2]
    enable(mask, "SKIP_PACK", "SELL_JOKER_0")
    present(obs, "jokers", 0, "j_rocket")
    plan = build.broad_nominate(None, root, obs, mask, spec, vmap, 8600)
    assert plan["actions"][0] == (ACTIONS.index("PICK_0"), (2,))
    assert (ACTIONS.index("PICK_2"), (2,)) in plan["actions"]
    assert (ACTIONS.index("PICK_2"), ()) not in plan["actions"]
    assert len(set(plan["actions"])) == 6 and plan["actions"][-1][0] == ACTIONS.index("SKIP_PACK")
    assert not plan["evidence"]["incumbent_proxy_available"]

    # A two-choice pack is still trainable; one legal choice gets explicit
    # forced coverage, never a fake rival or a zero label.
    root, obs, mask, spec, vmap = fixture("PICK_0")
    root["family"] = "planet_pack"
    present(obs, "pack", 0, "c_earth")
    enable(mask, "PICK_0", "SKIP_PACK")
    plan = build.broad_nominate(None, root, obs, mask, spec, vmap, 8600)
    assert plan["actions"] == [(ACTIONS.index("PICK_0"), ()), (ACTIONS.index("SKIP_PACK"), ())]
    mask[ACTIONS.index("SKIP_PACK")] = 0
    _, candidates, _ = build.broad_candidates(root, obs, mask, spec, vmap)
    assert build.build_coverage(candidates)[0]["reason"] == "forced"
    assert build.broad_nominate(None, root, obs, mask, spec, vmap, 8600) is None


def test_broad_build_source_exclusions_and_unresolved_proxy(monkeypatch):
    import nebula_loss_shop_teacher as build
    import opening_clean_plan as opening
    from antezero_agent.env import ACTIONS

    def game(seed, deck, families):
        roots = [
            dict(
                seed=seed,
                script=f"seed BB{seed} deck {deck} stake 8\n",
                fingerprint=[seed, j],
                family=family,
                deck=deck,
                ante=1 + j % 4,
                opportunities=["PICK", "SKIP"],
            )
            for j, family in enumerate(families)
        ]
        return dict(seed=seed, deck=deck, outcome=dict(terminated=True, truncated=False, won=False), roots=roots)

    source = [
        game(1, "b_black", sorted(opening.BROAD_BUILD_FAMILIES)),
        game(2, "b_nebula", ["shop"]),
        game(3, "b_red", ["spectral_pack"]),
    ]
    selected = list(opening.broad_source_candidates(source, {"BB2"}, {(3, 0)}, 8600))
    assert {r["family"] for r in selected} == opening.BROAD_BUILD_FAMILIES
    assert {r["seed"] for r in selected} == {1}

    class FakeGame:
        def __init__(self):
            self.phase = "shop"
            self.dollars = 5
            self.calls = []

        def clone(self):
            return self

        def resample_hidden(self, seed):
            self.calls.append(seed)

        def legal_codes(self):
            return ["open 0", "reroll"]

        def step(self, code):
            self.calls.append(code)
            if code == "open 0":
                self.phase = "pack"

    for name in ("OPEN_0", "REROLL"):
        g = FakeGame()
        monkeypatch.setattr(build, "round_rollout", lambda *_a, **_kw: pytest.fail("unresolved continuation guessed"))
        assert build.broad_probe(g, (ACTIONS.index(name), ()), "BB-SHARED") is None
        assert g.calls == ["BB-SHARED", "open 0" if name == "OPEN_0" else "reroll"]

    # Engine preflight must retain four exact actor-legal arms, never silently
    # shrink a root after one branch fails execution.
    import numpy as np

    roots = [source[0]["roots"][0], source[2]["roots"][0]]
    arms = [(i, ()) for i in range(4)]
    native = SimpleNamespace(rows=roots, ids=[0, 1], n=2, public_computed={})
    native.reset = lambda *_: None
    native.input_rows = lambda _: (np.arange(2), [np.zeros((2, 1))] * 4, [np.zeros((2, 1))])
    native.verify = lambda *_: [True, True]
    monkeypatch.setattr(build.mech, "visible_game", lambda *_: None)
    monkeypatch.setattr(build, "broad_nominate", lambda _g, r, *_: dict(root=r, actions=arms))
    monkeypatch.setattr(
        build.mech, "actor_check", lambda _, cs: {(i, a) for i, aa in cs.items() for a in aa if i == 0 or a != arms[-1]}
    )
    assert build.broad_preflight(native, None, 8600) == [dict(root=roots[0], actions=arms, native_qualified=True)]
