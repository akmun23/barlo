"""The bank must name what is really in play, and leave no decision out."""
import collections
import gzip
import json
from pathlib import Path

import antezero_sim
import numpy as np
import puzzle_bank as pb
import pytest
import seed_ledger as ledger
import successor_actor as exact
import torch
from antezero_agent.env import BalatroVecEnv, StartPool
from antezero_agent.models import _make
from own_terminal_teacher import _count, checkpoint_plan

from barlo.eval import research_options


def test_every_item_of_the_game_is_asked_for():
    asked = {c.split(":")[1] for c in pb.everything()}
    centers = {c[0] for c in antezero_sim.centers() if c[0] != "c_base"}
    assert {pb.pack_kind(c) if c.startswith("p_") else c for c in centers} <= asked
    assert set(pb.IDS["tag"]) <= asked and set(pb.DECKS) <= asked
    assert set(pb.IDS["blind"]) - asked == {"bl_small", "bl_big"}
    assert {key for line in pb.BUILDS for key in line} <= centers


def test_order_covers_every_cell_first_and_drops_nothing():
    rows = [dict(cells=["play:b_red@1", f"play:j_joker@{a}", f"shop:j_baron@{b}"]) for a in range(1, 5) for b in range(1, 5)]
    out = list(pb.ordered(rows))
    assert len(out) == len(rows) and all(r in out for r in rows)
    assert {c for r in out[:4] for c in r["cells"]} == {c for r in rows for c in r["cells"]}


def test_every_kind_takes_its_turn_once(monkeypatch):
    kinds = ("play", "shop", "pack", "blind")
    rows = [dict(kind=k, cells=[f"{k}{i}"], id=f"{k}{i}") for k in kinds for i in range(3 if k == "play" else 2)]
    monkeypatch.setattr(pb, "decisions", lambda *_: iter(rows))
    got = list(pb.in_turns([], {}, kinds))
    assert [q["kind"] for q in got] == [*kinds, *kinds, "play"]
    assert sorted(q["id"] for q in got) == sorted(q["id"] for q in rows)


def test_rare_roles_are_aimed_at():
    vouchers = {c[0] for c in antezero_sim.centers() if c[0].startswith("v_")}
    pairs = {f"v_{a}": f"v_{b}" for a, b in pb.FIRST.items()}
    assert len(pairs) == 16 and set(pairs) | set(pairs.values()) == vouchers
    for role in pb.everything():
        deck, wish = pb.aim(role, 3)
        assert deck in pb.DECKS and role.split(":")[1] in wish
    assert "v_magic_trick" in pb.aim("redeemed:v_illusion", 0)[1] and pb.aim("held in play:c_sigil", 0)[0] == "b_ghost"
    names = {c[0] for c in antezero_sim.centers()}
    assert set(pb.SPECTRAL) <= names and {k for k in pb.COPIES if k[:2] != "p_"} <= names


def test_secret_hands_are_recognised(monkeypatch):
    rng, obs = np.random.default_rng(0), np.zeros(4000)
    hand = lambda *cards: [(k, "c_base", np.array([1, 1, rank, suit, 0, 0, 0, 0])) for k, (rank, suit) in enumerate(cards)]  # noqa: E731
    monkeypatch.setattr(pb, "shown", lambda *_: held)
    held = hand((5, 1), (5, 2), (5, 3), (5, 4), (9, 1), (5, 1))
    assert pb.secret_hand(obs, "c_planet_x", rng) == (pb.PLAY, [0, 1, 2, 3, 5]) and pb.secret_hand(obs, "c_eris", rng) is None
    held = hand((5, 1), (9, 1), (5, 1), (9, 2), (5, 1), (9, 1))
    assert pb.secret_hand(obs, "c_ceres", rng) == (pb.PLAY, [0, 2, 4, 1, 5])
    obs[17] = next(k for k, v in pb.NAME["blind"].items() if v == "bl_final_bell")
    assert pb.secret_hand(obs, "c_ceres", rng) is None


def test_cells_match_the_replayed_game(tmp_path, monkeypatch):
    monkeypatch.setattr(pb.lb, "HARVEST_THREADS", 2)
    probe = BalatroVecEnv(1, threads=1, **research_options())
    device = "cpu"
    torch.manual_seed(5)
    config = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])
    model = exact.initialize_model(_make(config, probe.groups)).eval()
    probe.close()
    with gzip.open(tmp_path / "bank.gz", "wt") as f:
        f.write("{}\n")
        pb.collect(model, device, 30, 94_900_000_000, lambda game: f.write(json.dumps(game) + "\n"), lanes=30)
    roots = list(pb.read(tmp_path / "bank.gz")[1])
    assert roots
    roots = roots[::3]
    assert {r["kind"] for r in roots} == {"play", "shop", "pack", "blind"} and any(r["pursued"] for r in roots)
    pool, checked = StartPool(), collections.Counter()
    for r in roots:
        (at,) = pool.add(r["script"], [len(r["script"].strip().splitlines()) - 1])
        game, cells = json.loads(pool._p.state_json(at)), {c.split("@")[0] for c in r["cells"]}
        role = lambda name, cells=cells: {c.split(":")[1] for c in cells if c.startswith(name + ":")}  # noqa: E731
        kind = r["kind"]
        assert {c.split("@")[1] for c in r["cells"]} == {str(game["ante"])}
        real = {r["deck"]} | {j["key"] for j in game["jokers"]}
        assert role(kind) == real if not game["blind"]["name"] == "Amber Acorn" else role(kind) <= real
        assert role(f"held in {kind}") == {c["key"] for c in game["consumables"]}
        if kind == "shop":
            sold = [*game["shop_jokers"], *game["shop_vouchers"], *game["shop_booster"]]
            keys = {pb.pack_kind(c["key"]) if c["key"].startswith("p_") else c["key"] for c in sold}
            assert role("offered") == {k for k in keys if k[:2] in ("j_", "c_", "v_", "p_") and k != "c_base"}
            assert role("redeemed") == set(game["used_vouchers"])
        if kind == "blind":
            assert role("next") == {game["blind_choices"]["Boss"]}
            assert role("offered") <= set(game["blind_tags"].values())
        checked[kind] += 1
    assert min(checked.values()) >= 5


def test_divergence_and_full_line_boundary():
    src = "seed ABC deck b_red stake 8\n"
    records = [{"script": src + s} for s in ("play 1", "play 10\n", "select\n", "select\ndiscard 1\n", "select\n")]
    plan = list(checkpoint_plan(records))
    assert len(plan) == 3
    assert sorted(i for _, req in plan for i, _ in req) == list(range(len(records)))
    for script, req in plan:
        for i, count in req:
            assert script.startswith(records[i]["script"])
            assert count == _count(records[i]["script"])


def test_native_shared_prefix_replay():
    native = pytest.importorskip("antezero_sim")
    if not hasattr(native, "StartPool"):
        pytest.skip("native checkpoint pool not installed")
    src = "seed PUZZLE deck b_red stake 8\n"
    records = [{"script": src + s} for s in ("", "select\n", "select\n")]
    direct, shared = native.StartPool(), native.StartPool()
    for script, req in checkpoint_plan(records):
        counts = sorted({count for _, count in req})
        ids = dict(zip(counts, shared.add(script, counts), strict=True))
        for i, count in req:
            expected, = direct.add(records[i]["script"], [count])
            assert expected >= 0 and ids[count] >= 0
            assert direct.state_json(expected) == shared.state_json(ids[count])


NATIVE, MODEL = "a" * 64, "b" * 64
ACTOR = {"native": NATIVE}
HEADER = dict(native=NATIVE, model=MODEL, stake=8, seed_base=100, games=1)
EXPECTED = dict(native=NATIVE, model="c" * 64, stake=8, actor_receipt=ACTOR)


def test_same_native_old_source_policy_position_is_qualified():
    path = Path("bank.gz")
    row = dict(seed=100, script="seed XYZ deck b_red stake 8\n", deck="b_red", action=1, picks=[1])
    metadata = dict(history=[], lineages=[], banks={"bank.gz": dict(seeds=[100], groups={"100": "XYZ"})})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pb, "read", lambda _: (HEADER.copy(), iter([row])))
        m.setattr(pb, "sha", lambda _: "digest")
        m.setattr(ledger, "load", lambda: metadata)
        m.setattr(ledger, "portable_path", lambda x: str(x))
        sources, groups = pb.qualified_sources([path], EXPECTED)
        assert groups == ["XYZ"] and sources["bank.gz"]["header"]["model"] != EXPECTED["model"]
        source = next(pb.decisions([path], dict(native=NATIVE, stake=8), sources))
        assert source["source_sha"] == "digest" and source["lineage"] == "XYZ"
        assert source["action"] == row["action"]
        row["script"] = "seed WRONG deck b_red stake 8\n"
        with pytest.raises(ValueError, match="reserved lineage"):
            next(pb.decisions([path], dict(native=NATIVE, stake=8), sources))
        with pytest.raises(ValueError, match="different source"):
            pb.decisions([path], dict(native="wrong", stake=8), sources)


def test_missing_or_overlapping_reservation_is_rejected():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pb, "read", lambda _: (HEADER.copy(), iter([])))
        m.setattr(ledger, "portable_path", lambda x: str(x))
        m.setattr(ledger, "load", lambda: dict(history=[], lineages=[], banks={}))
        with pytest.raises(ValueError, match="absent source seed reservation"):
            pb.qualified_sources([Path("bank.gz")], EXPECTED)
        m.setattr(ledger, "load", lambda: dict(history=[100], lineages=[], banks={"bank.gz": dict(seeds=[100], groups={"100": "XYZ"})}))
        with pytest.raises(ValueError, match="overlaps"):
            pb.qualified_sources([Path("bank.gz")], EXPECTED)


def test_selected_subset_preserves_full_origin_proof():
    head = dict(native="a"*64, model="b"*64, stake=8, seed_base=300, games=2, selected_lineages=["A"])
    source = {"native": head["native"], "stake": 8, "actor_receipt": {}}
    raw = {"seed": 301, "deck": "b_red", "script": "seed B deck b_red stake 8\n"}
    state = dict(history=[], lineages=[], banks={"bank.gz": dict(seeds=[300,301], groups={"300":"A","301":"B"})})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pb, "read", lambda _: (head.copy(), iter([raw])))
        m.setattr(pb, "sha", lambda _: "digest")
        m.setattr(ledger, "load", lambda: state)
        m.setattr(ledger, "portable_path", str)
        proofs, groups = pb.qualified_sources([Path("bank.gz")], source)
        assert groups == ["A"] and set(proofs["bank.gz"]["groups"].values()) == {"A", "B"}
        with pytest.raises(ValueError, match="outside declared"):
            next(pb.decisions([Path("bank.gz")], dict(native=head["native"], stake=8), proofs))
        raw.update(seed=300, script="seed A deck b_red stake 8\n")
        root = next(pb.decisions([Path("bank.gz")], dict(native=head["native"], stake=8), proofs))
        assert root["lineage"] == "A"
        head["selected_lineages"] = ["C"]
        with pytest.raises(ValueError, match="selected lineage subset"):
            pb.qualified_sources([Path("bank.gz")], source)
