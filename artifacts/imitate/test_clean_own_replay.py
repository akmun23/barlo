import copy

import numpy as np
import pytest
from clean_own_replay import (
    RH,
    RJ,
    digest,
    eligible,
    exact,
    exact_gate_delta,
    gate_differences,
    static_identity,
    training_view,
)


def row(a, *picks):
    r = np.full(exact.WIDTH + 1, -1, np.int16)
    r[0] = a
    r[1 : 1 + len(picks)] = picks
    return r


def test_guard_full_occupancy_and_no_auto_advance():
    r = row(RJ, 0, 1)
    nxt = row(0, 0)
    mask = np.zeros(153, bool)
    mask[[RJ, 0, 1]] = True
    spec = np.zeros((exact.JOKER_SELECTOR + 1, 3), np.int32)
    spec[exact.JOKER_SELECTOR] = [2, 2, 3]
    assert static_identity(r) and eligible(r, nxt, mask, spec, 2)
    assert not static_identity(row(RJ)) and not static_identity(row(RJ, 0))
    assert not static_identity(row(RJ, 1, 0))
    assert not eligible(r, nxt, mask, spec, 3)
    assert not eligible(r, row(RH, 0, 1), mask, spec, 2)
    mask[1] = False
    assert not eligible(r, nxt, mask, spec, 2)  # source can auto-advance sole ordinary choice
    mask[1] = True
    mask[0] = False
    assert not eligible(r, nxt, mask, spec, 2)
    assert exact_gate_delta(["seed"], ["seed", "dbg_reorder_identity"])
    assert not exact_gate_delta(["seed"], ["seed", "dbg_reorder_identity", "select"])


def test_gate_only_differences_never_hides_physical_change():
    buf = [
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        np.zeros((2, 153), bool),
        np.zeros((2, exact.JOKER_SELECTOR + 1, 3), np.int32),
        np.zeros((2, 2)),
    ]
    assert not gate_differences(buf)
    buf[2][1, RJ] = 1
    buf[3][1, exact.JOKER_SELECTOR, 0] = 2
    assert gate_differences(buf)
    buf[2][1, 0] = 1
    with pytest.raises(ValueError):
        gate_differences(buf)
    buf[2][1, 0] = 0
    buf[0][1, 0] = 1
    with pytest.raises(ValueError):
        gate_differences(buf)


def test_training_view_source_tamper_and_original_order():
    seq = np.stack([row(RJ, 0, 1), row(0, 2), row(1, 1)])
    drawn = np.array([True, False, True])
    r = dict(
        source_sha="abc",
        lineage="xyz",
        source_split="train",
        index=15,
        scope="exact_recorded_trace_equivalent",
        original_steps=3,
        original_moves_sha=digest(seq),
        original_drawn_sha=digest(drawn),
        deleted_ordinals=[0],
        edited_steps=2,
        edited_moves_sha=digest(seq[1:]),
        edited_drawn_sha=digest(drawn[1:]),
        preterminal_physical_rng_sha="physical",
        deletions=[dict(ordinal=0, macro=seq[0].tolist(), next_ordinal=1, next_macro=seq[1].tolist())],
    )
    labels = training_view(r, seq, drawn, "abc", "xyz", False)
    assert np.array_equal(labels[0], seq[1]) and labels[1] is None
    assert seq[0, 0] == RJ  # untouched original tape
    with pytest.raises(ValueError):
        training_view(r, seq, drawn, "abc", "xyz", True)
    for wrong in (r | dict(preterminal_physical_rng_sha=None), r | dict(edited_drawn_sha="bad")):
        with pytest.raises(ValueError):
            training_view(wrong, seq, drawn, "abc", "xyz", False)
    bad = copy.deepcopy(r)
    bad["deletions"][0]["next_macro"][0] = 2
    with pytest.raises(ValueError):
        training_view(bad, seq, drawn, "abc", "xyz", False)


def test_manifest_exact_source_held_and_conflict(tmp_path):
    import json

    from antezero_agent.env import DECKS
    from clean_own_replay import SCHEMA, CleanViews, sha

    native, model = "a" * 64, "b" * 64
    head = dict(native=native, model=model, stake=8, first=1000, games=30)
    seq = np.stack([row(RJ, 0, 1), row(0, 0), row(1, 1)])
    drawn = np.array([True, False, True])
    source = tmp_path / "source.npz"
    np.savez(
        source,
        head=json.dumps(head),
        index=np.array([15]),
        won=np.array([1]),
        ante=np.array([8]),
        n=np.array([3]),
        moves=seq,
        drawn=drawn,
    )
    source_sha = sha(source)
    line = "lineage"
    seed = 1015
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps(dict(banks={"own": dict(groups={str(seed): line})})))
    r = dict(
        source_sha=source_sha,
        source_row=0,
        index=15,
        seed=seed,
        deck=DECKS[seed % len(DECKS)],
        won=True,
        terminal_ante=8,
        lineage=line,
        source_split="train",
        scope="exact_recorded_trace_equivalent",
        original_steps=3,
        original_moves_sha=digest(seq),
        original_drawn_sha=digest(drawn),
        deleted_ordinals=[0],
        edited_steps=2,
        edited_moves_sha=digest(seq[1:]),
        edited_drawn_sha=digest(drawn[1:]),
        preterminal_physical_rng_sha="1" * 64,
        joint_full_trace_sha="2" * 64,
        original_script_sha="3" * 64,
        edited_script_sha="4" * 64,
        deletions=[
            dict(ordinal=0, macro=seq[0].tolist(), next_ordinal=1, next_macro=seq[1].tolist(), root_fingerprint=[1, 2])
        ],
    )
    m = dict(
        schema=SCHEMA,
        scope="original_source_label_view_only",
        source_native=native,
        proof_native=native,
        source_heads={source_sha: head},
        ledger_sha=sha(ledger),
        verified_deletions=[r],
    )
    manifest = tmp_path / "proof.json"
    manifest.write_text(json.dumps(m))
    view = CleanViews([manifest], native=native, ledger_path=ledger)
    with np.load(source) as z:
        got, fp = view.for_source(source, z, np.array([False]))
        assert np.array_equal(got[0], seq[1]) and got[1] is None and fp == {0: (1, 2)}
        with pytest.raises(ValueError):
            view.for_source(source, z, np.array([False]))
    view.finish()
    assert view.hashes == [sha(manifest)]
    with pytest.raises(ValueError):
        CleanViews([manifest], native="c" * 64, ledger_path=ledger)
    with pytest.raises(ValueError):
        CleanViews([manifest, manifest], native=native, ledger_path=ledger)
    view = CleanViews([manifest], native=native, ledger_path=ledger)
    with np.load(source) as z, pytest.raises(ValueError):
        view.for_source(source, z, np.array([True]))
    view = CleanViews([manifest], native=native, ledger_path=ledger)
    with pytest.raises(ValueError):
        view.finish()
    altered = tmp_path / "altered.npz"
    altered.write_bytes(source.read_bytes() + b"x")
    with np.load(altered) as z:
        assert view.for_source(altered, z, np.array([False])) == ({}, {})
    with pytest.raises(ValueError):
        view.finish()


def test_supervision_hash_distinguishes_explicit_clean_view(monkeypatch):
    import train_games

    monkeypatch.setattr(train_games, "corpus_identity", lambda _: "corpus")

    class Games:
        clean_manifest_hashes = []

    games = Games()
    baseline = train_games.supervision_receipt(games, {}, "start", False, 0.1)
    games.clean_manifest_hashes = ["manifest"]
    clean = train_games.supervision_receipt(games, {}, "start", False, 0.1)
    assert clean["schema"] != baseline["schema"] and clean["clean_manifests"] == ["manifest"]
    with pytest.raises(ValueError):
        train_games.require_resume_receipt({"supervision": baseline}, clean)


def test_shop_tape_shortens_actual_replay_and_remaps_only_unchanged_identities(tmp_path):
    import json

    from antezero_agent.env import DECKS
    from clean_own_replay import CleanViews, sha

    native, model = "a" * 64, "b" * 64
    head = dict(native=native, model=model, stake=8, first=1000, games=30)
    actions = exact.CANONICAL_ACTIONS
    seq = np.stack(
        [row(actions.index(a)) for a in ("SELECT_BLIND", "BUY_0", "OPEN_0", "SELL_JOKER_0", "END_SHOP", "SELECT_BLIND")]
    )
    source = tmp_path / "source.npz"
    np.savez(
        source,
        head=json.dumps(head),
        index=np.array([15, 0]),
        won=np.array([1, 0]),
        ante=np.array([9, 2]),
        n=np.array([len(seq), len(seq)]),
        moves=np.concatenate([seq, seq]),
        drawn=np.zeros(2 * len(seq), bool),
    )
    source_sha = sha(source)
    seed = 1015
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps(dict(banks={"own": dict(groups={str(seed): "source_lineage"})})))
    witness = dict(
        source_sha=source_sha,
        source_row=0,
        index=15,
        seed=seed,
        deck=DECKS[seed % len(DECKS)],
        lineage="source_lineage",
        won=True,
        terminal_ante=9,
        scope="exact_shop_exit_and_full_suffix_replay",
        original_steps=len(seq),
        edited_steps=len(seq) - 2,
        original_moves_sha=digest(seq),
        edited_moves_sha=digest(np.delete(seq, [1, 3], axis=0)),
        deleted_ordinals=[1, 3],
        shop_exit_ordinal=4,
        edited_shop_exit_sha="1" * 64,
        preterminal_sha="2" * 64,
        original_script_sha="3" * 64,
        edited_script_sha="4" * 64,
        suffix_trace_sha="5" * 64,
    )
    manifest = dict(
        schema="strict-shop-tape-deletion-v1",
        native=native,
        model=model,
        selected_games=1,
        counts=dict(complete_source_games=1, fully_verified_deletion=1),
        source_files={source_sha: dict(head=head)},
        games=[witness],
    )
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps(manifest))
    held = np.array([False, True])
    with np.load(source) as z:
        v = CleanViews([proof], native=native, ledger_path=ledger)
        original = z["moves"]
        edited, lengths, labels, fps = v.shorten(source, z, held, original, {5: seq[5]}, {5: (7, 8)})
        v.finish()
        assert lengths.tolist() == [4, 6] and np.array_equal(edited[:4], np.delete(seq, [1, 3], axis=0))
        assert np.array_equal(edited[4:], seq) and list(labels) == [3] and fps == {3: (7, 8)}
        assert np.array_equal(original, np.concatenate([seq, seq]))
        v = CleanViews([proof], native=native, ledger_path=ledger)
        untouched, _, _, _ = v.shorten(source, z, held, original, {0: seq[1], 1: None}, {0: (7, 8)})
        v.finish()
        assert np.array_equal(untouched, original)
        v = CleanViews([proof], native=native, ledger_path=ledger)
        with pytest.raises(ValueError):
            v.shorten(source, z, np.array([True, True]), original, {}, {})
        witness["edited_moves_sha"] = "6" * 64
        proof.write_text(json.dumps(manifest))
        v = CleanViews([proof], native=native, ledger_path=ledger)
        with pytest.raises(ValueError):
            v.shorten(source, z, held, original, {}, {})
