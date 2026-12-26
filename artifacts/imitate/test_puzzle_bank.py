"""The bank must name what is really in play, and leave no decision out."""
import collections
import gzip
import json
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import puzzle_bank as pb
import pytest
import successor_actor as exact
import torch
from antezero_agent.env import BalatroVecEnv, StartPool
from computed import sha

MODEL = Path(__file__).with_name("own_successor.pt")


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


@pytest.mark.skipif(not MODEL.exists(), reason="needs the local model")
def test_cells_match_the_replayed_game(tmp_path, monkeypatch):
    monkeypatch.setattr(pb.lb, "HARVEST_THREADS", 2)
    receipt = exact.native_receipt_fields(sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))))
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = exact.load_successor(MODEL, probe.groups, antezero_sim, receipt, device)[0].eval()
    probe.close()
    with gzip.open(tmp_path / "bank.gz", "wt") as f:
        f.write("{}\n")
        pb.collect(model, device, 30, 94_900_000_000, lambda game: f.write(json.dumps(game) + "\n"), lanes=30)
    roots = list(pb.read(tmp_path / "bank.gz")[1])
    assert len(roots) > 1000
    roots = roots[::7]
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
