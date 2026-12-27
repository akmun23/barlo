import json
from pathlib import Path

import numpy as np
import own_puzzle_source as source
import pytest
from own_puzzle_source import matched_controls, original_hold, reserved_groups, select_corpus_games


def test_match_exact_cell_and_lineage():
    def root(deck, ante, family, won, seed, step):
        return dict(deck=deck, ante=ante, source_family=family, source_won=won, lineage=seed, source_step=step)
    roots = [root("black", 2, "BUY", False, "A", 0), root("black", 2, "BUY", False, "A", 1),
             root("black", 2, "BUY", False, "B", 0), root("black", 2, "BUY", True, "C", 0),
             root("black", 3, "BUY", False, "D", 0), root("red", 2, "BUY", True, "E", 0)]
    matched, report = matched_controls(roots, 3)
    assert len(matched) == 2 and {r["source_won"] for r in matched} == {True, False}
    assert report["black|2|BUY"] == dict(lost=2, won=1, matched=1)
    assert not report["black|3|BUY"]["matched"] and not report["red|2|BUY"]["matched"]


def test_reservation_and_original_hold_fail_closed():
    header = {"first": 250000000000, "games": 2}
    ledger = dict(history=[], lineages=[], runs={}, banks={})
    with pytest.raises(ValueError, match="unregistered"):
        reserved_groups(header, "derived.gz", ledger)
    seeds = [header["first"], header["first"] + 1]
    groups = {str(seeds[0]): "A", str(seeds[1]): "B"}
    ledger["banks"]["derived.gz"] = dict(seeds=seeds, groups=groups)
    assert reserved_groups(header, "derived.gz", ledger) == groups
    ledger["runs"]["held"] = dict(seed_range=[*seeds], bank_seeds=[], groups={})
    with pytest.raises(ValueError, match="evaluation"):
        reserved_groups(header, "derived.gz", ledger)
    entries = [(s, i, i, 250000000000+s*60+i, bool(i%2), 1) for s in range(2) for i in range(60)]
    chosen = list(select_corpus_games(entries, 20))
    assert chosen and all(not original_hold(e[2]) for e in chosen)



def test_corpus_manifest_keeps_one_contiguous_origin_and_per_shard_indices():
    native, model = "a"*64, "b"*64
    heads = {str(i): dict(native=native, stake=8, model=model, first=100+4*i, games=4) for i in range(2)}

    class Archive(dict):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def load(path, **kwargs):
        return Archive(head=json.dumps(heads[str(path)]), index=np.array([0, 2]), won=np.array([1, 0]),
                       ante=np.array([8, 2]), n=np.array([4, 3]))

    with pytest.MonkeyPatch.context() as m:
        m.setattr(source.np, "load", load)
        m.setattr(source, "sha", lambda p: model if str(p) == "model" else f"digest-{p}")
        m.setattr(source, "portable_path", str)
        header, manifests, rows = source.corpus_manifest([Path("0"), Path("1")], {"native": native}, Path("model"))
        assert header["first"] == 100 and header["games"] == 8
        assert [x["sha"] for x in manifests] == ["digest-0", "digest-1"]
        assert rows == [(0, 0, 0, 100, True, 8), (0, 1, 2, 102, False, 2),
                        (1, 0, 0, 104, True, 8), (1, 1, 2, 106, False, 2)]
        heads["1"]["first"] = 102
        with pytest.raises(ValueError, match="nonoverlapping"):
            source.corpus_manifest([Path("0"), Path("1")], {"native": native}, Path("model"))



def test_small_cohorts_cover_early_middle_and_late_loss_antes():
    rows = []
    for deck in range(15):
        for ante in range(1, 9):
            rows.append((0, len(rows), 15, 15*(100+ante)+deck, False, ante))
        for rep in range(3):
            rows.append((1, len(rows), 15, 15*(200+rep)+deck, True, 8))
        rows.append((2, len(rows), 0, 15*300+deck, False, 8))  # inherited hold
    selected = list(select_corpus_games(rows, 3))
    assert len(selected) == 90
    assert selected == list(select_corpus_games(list(reversed(rows)), 3))
    for deck in range(15):
        losses = [e[5] for e in selected if e[3] % 15 == deck and not e[4]]
        wins = [e[5] for e in selected if e[3] % 15 == deck and e[4]]
        assert losses == [8, 1, 5]
        assert wins == [8]*3
    assert all(not original_hold(e[2]) for e in selected)
    assert all(e[5] == 8 for e in select_corpus_games(rows, 1))



def test_rare_games_keep_scarce_eligible_and_balance_ceres():
    entries = [(0, i, 15, 15*(100+i)+(i%15), bool(i%2), 1+i%8) for i in range(60)]
    held = (1, 0, 0, 9999, False, 8)
    entries.append(held)
    declarations = {e[3]: {"c_eris"} if i < 10 else {"c_planet_x"} if i < 20 else {"c_ceres"}
                    for i, e in enumerate(entries)}
    declarations[held[3]] = {"c_eris"}
    selected = source.rare_source_games(entries, declarations)
    seeds = {e[3] for e in selected}
    assert {e[3] for e in entries[:20]} <= seeds
    assert held[3] not in seeds and len(seeds) == len(selected)
    ceres = [e for e in selected if declarations[e[3]] == {"c_ceres"}]
    assert len({(e[3]%15,e[4]) for e in ceres}) == len(ceres)
    assert len({e[5] for e in ceres}) > 1


def test_public_rare_offer_and_declared_root_are_not_preferences():
    obs = np.zeros(48)
    obs[3] = 1
    mask = np.zeros(len(source.NAMES), dtype=bool)
    action = source.NAMES.index("PLAY_FLUSH_FIVE")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(source.bank, "shown", lambda _,zone: [(0,"c_eris",None),(1,"c_planet_x",None)] if zone == "shop" else [])
        assert source.rare_opportunities(obs, mask, action, {"c_eris"}) == [
            ("declared","c_eris",-1,True),("shop","c_eris",0,False)]
        mask[source.NAMES.index("BUY_0")] = True
        assert ("shop","c_eris",0,True) in source.rare_opportunities(obs, mask, action, {"c_eris"})


def test_rare_roots_allow_unmatched_no_clear_and_deduplicate():
    root = dict(lineage="A", fingerprint=[1], cells=["play:black@3"], source_clear_step=10)
    same = dict(root, source_rare=["rare declared:c_eris@3"], cells=["rare declared:c_eris@3"])
    new = dict(lineage="B", fingerprint=[2], cells=["rare shop:c_eris@5"], source_clear_step=None, source_rare=["rare shop:c_eris@5"])
    roots = source.merge_rare([root], [same,new])
    assert len(roots) == 2 and roots[1]["source_clear_step"] is None
    assert set(roots[0]["cells"]) == {"play:black@3", "rare declared:c_eris@3"}
    assert roots[0]["source_rare"] == ["rare declared:c_eris@3"]



def test_failure_raw_suffix_is_only_a_conservative_boundary():
    play = source.NAMES.index("PLAY")
    select = source.NAMES.index("SELECT_BLIND")
    cash = source.NAMES.index("CASH_OUT")
    discard = source.NAMES.index("DISCARD")
    assert source.failure_suffix_start([select, play, cash, play, discard]) == 3
    assert source.failure_suffix_start([play, discard]) == 0


def test_failure_augmentation_preserves_existing_roots_and_deduplicates():
    normal = dict(fingerprint=[1], source_step=5, cells=["normal"], source_won=False, action=1)
    rare = dict(fingerprint=[2], source_step=7, cells=["rare"], source_won=False, source_rare=["rare"], action=2)
    game = {"decisions": [normal, rare]}
    def failed(fp, step):
        return dict(fingerprint=[fp], source_step=step, cells=["failed"], source_failure_adjacent=True,
                    source_failure_step=10, source_clear_step=None, seed=3, deck="b_black", lineage="A")
    report = source.merge_failure(game, [failed(1, 6), failed(2, 7), failed(3, 9)])
    assert report == {"duplicate_other_step": 1, "tagged_existing": 1, "added": 1}
    assert game["decisions"][0] == normal and "source_failure_adjacent" not in normal
    assert rare["source_rare"] == ["rare"] and rare["action"] == 2 and rare["source_failure_adjacent"]
    assert game["decisions"][-1]["source_clear_step"] is None
    assert "seed" not in game["decisions"][-1]
    assert not source.merge_failure(game, [failed(2,7), failed(3,9)])
