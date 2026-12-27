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
