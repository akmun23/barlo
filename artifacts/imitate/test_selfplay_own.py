"""Small CPU checks. Native integration uses the same independent gate as the CLI."""

import gzip
import json
import random
import tempfile
from collections import Counter
from contextlib import closing

import antezero_sim
import numpy as np
import puzzle_bank as bank
import pytest
import selfplay_own as rl
import successor_actor as exact
import torch
from antezero_agent.models import _make
from test_successor_actor import packet

CONFIG = dict(arch="policy", d_model=16, layers=1, heads=2, deck_emb=True, value_bins=64, value_range=[-2.0, 42.0])


def tiny():
    torch.manual_seed(7)
    return exact.initialize_model(_make(CONFIG, antezero_sim.balatro_obs_layout()[0])).eval()


def sample(model):
    # Synthetic public hand. Only a full permutation is allowed.
    obs = np.zeros((2, 8282), np.float32)
    obs[:, model.g["counts"][0]] = 8
    offset, _, width = model.g["hand"]
    obs[:, offset : offset + 8 * width : width] = 1
    mask = np.zeros((2, exact.N_ACTIONS), np.uint8)
    mask[:, exact.HAND_ACTION] = 1
    spec = np.tile(np.array([0, -1, 0], np.int32), (2, exact.N_SELECTORS, 1))
    spec[:, exact.HAND_SELECTOR] = [8, 8, 255]
    inputs = [obs, np.zeros((2, 44), np.float32), mask, spec, np.zeros((2, 32), np.int32)]
    p = packet([(8, 0)] * 2, [(0, 0, exact.HAND_SELECTOR, range(8))])
    with torch.no_grad():
        result = exact.actor(model, "cpu", *inputs, p, sample=True)
    return (np.arange(2), inputs, p, *rl.numpy_moves(result), result[2], model.value(result[4]).clamp(0, 1))


def test_ordered_parity_gradients_and_kl_rollback():
    model = tiny()
    step = sample(model)
    assert (step[4][:, :8] >= 0).all()
    assert torch.equal(rl.replay(model, "cpu", step)[0], torch.zeros(2))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    outcomes = [(True, 8), None]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stats = rl.learn(model, opt, "cpu", [step], outcomes, 1e-12)
    assert stats["kl_stop"] and not opt.state
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    step[5].add_(0.01)
    with pytest.raises(RuntimeError, match="log-probability"):
        rl.learn(model, opt, "cpu", [step], outcomes, 0.01)
    step = sample(model)
    step[-1][0] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        rl.learn(model, opt, "cpu", [step], outcomes, 0.01)


def check_equal(a, b):
    for key in ("model", "optimizer", "torch_rng"):
        torch.testing.assert_close(a.pop(key), b.pop(key), rtol=0, atol=0)
    if "cuda_rng" in a:
        torch.testing.assert_close(a.pop("cuda_rng"), b.pop("cuda_rng"), rtol=0, atol=0)
    assert a == b


def test_synthetic_minibatch_resume(tmp_path):
    def run(split):
        model = tiny()
        opt = torch.optim.Adam(model.parameters(), lr=1e-5)
        rng = random.Random(44)
        coverage = Counter()
        out = tmp_path / "synthetic.pt"
        for i in range(2):
            if split and i == 1:
                state = torch.load(out, weights_only=True)
                model = tiny()
                model.load_state_dict(state["model"])
                opt = torch.optim.Adam(model.parameters())
                coverage = Counter(state["coverage"])
                rng = random.Random()
                rl.restore(state, opt, rng)
            coverage[rng.randrange(20)] += 1
            step = sample(model)
            stats = rl.learn(model, opt, "cpu", [step], [(True, 8), (False, 2)], 0.01)
            assert not stats["kl_stop"]
            rl.save(out, model, CONFIG, {}, opt, dict(device="cpu"), coverage, i + 1, 2 * (i + 1), rng, set())
        return torch.load(out, weights_only=True)

    full, split = run(False), run(True)
    assert full["optimizer"]["state"] and not torch.equal(full["model"]["sel_q.2.weight"], tiny().sel_q[2].weight)
    check_equal(full, split)


def test_partial_results_never_become_losses():
    live = np.ones(6, np.uint8)
    outcomes = [None] * 6
    info = {
        k: np.zeros(6, np.uint8)
        for k in (
            "illegal",
            "truncated",
            "unsupported_public_evidence",
            "capacity_overflow",
            "dead_end",
            "terminated",
            "won",
            "ante",
        )
    }
    info["terminated"][:] = 1
    for i, k in enumerate(("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end", "won")):
        info[k][i] = 1
    info["ante"][:] = 8
    rl.finish(info, live, outcomes)
    assert outcomes == [None] * 4 + [(True, 8), (False, 8)]
    assert not live.any()
    m = tiny()
    opt = torch.optim.Adam(m.parameters())
    rl.learn(m, opt, "cpu", [sample(m)], [None, None], 0.01)
    assert not opt.state


def test_multi_bank_and_lowest_coverage(tmp_path):
    paths = [tmp_path / "a.gz", tmp_path / "b.gz"]
    head = dict(native="build", model="model", stake=8)
    for i, path in enumerate(paths):
        script = f"seed TEST{i} deck b_red stake 8\n"
        with gzip.open(path, "wt") as f:
            print(json.dumps(head), file=f)
            print(
                json.dumps(
                    dict(
                        seed=i,
                        script=script,
                        deck="b_red",
                        pursued=False,
                        decisions=[
                            dict(length=len(script), state=1, cells=[f"play:j_joker@{a}"]) for a in range(1 + i, 9, 2)
                        ],
                    )
                ),
                file=f,
            )
    roots = bank.decisions(paths, head)
    assert len(list(bank.ordered(roots))) == 8
    with pytest.raises(ValueError, match="different source"):
        bank.decisions(paths, dict(head, native="other"))
    with pytest.raises(ValueError, match="different source"):
        bank.decisions(paths, dict(head, model="other"))
    with tempfile.TemporaryFile() as spool:
        starts = rl.Starts(bank.decisions(paths, head), spool)
        have = Counter({"play:j_joker@1": 100})
        chosen = starts.draw(have, random.Random(1), 701)
        assert len({q["cells"][0] for q in chosen[:7]}) == 7
        assert all(q["cells"][0] != "play:j_joker@1" for q in chosen[:700])
        assert len(have) == 1
        starts.reject(chosen[0])
        assert chosen[0]["cells"][0] not in starts.offsets
        with tempfile.TemporaryFile() as other:
            resumed = rl.Starts(bank.decisions(paths, head), other, starts.refused)
            assert resumed.offsets == starts.offsets


def test_seeds_disjoint_both_directions(tmp_path, monkeypatch):
    monkeypatch.setattr(rl.panels, "OUT", tmp_path)
    monkeypatch.setattr(rl.panels, "native_headers", lambda seeds: {s: str(10 if s == 50 else s) for s in seeds})
    rl.panels.store(dict(history=[80_200_000_000], lineages=["80200000000"], runs={}, banks={}))
    rl.reserve(10, 12, {30: "30"}, "run")
    rl.reserve(10, 14, {30: "30"}, "run", True)
    for seed in [11, 13, 30, 50, 80_200_000_000]:
        with pytest.raises(ValueError, match="overlaps"):
            rl.reserve(seed, seed + 1, {}, "evaluation")
    rl.reserve(60, 62, {}, "evaluation")
    with pytest.raises(ValueError, match="overlaps"):
        rl.reserve(70, 72, {61: "61"}, "run")
    with pytest.raises(ValueError, match="overlaps"):
        rl.reserve(59, 61, {}, "run")


def test_paired_uses_only_complete_pairs_and_clusters_decks():
    win, loss = (True, 8), (False, 2)
    result = rl.paired(
        [
            ("b_red", 1, loss, win),
            ("b_blue", 1, win, loss),
            ("b_red", 2, loss, win),
            ("b_blue", 2, loss, win),
            ("b_blue", 3, None, win),
        ]
    )
    assert result["pairs"] == 4 and result["withheld"] == 1
    assert result["delta_pp"] == 50 and result["cluster_ci95_pp"] == [0, 100]
    assert result["by_deck"]["b_red"]["delta_pp"] == 100
    assert result["cleared_by_ante"] == dict(base=[4] + [1] * 7, candidate=[4] + [3] * 7)


@pytest.fixture
def qualified(tmp_path, monkeypatch):
    receipt = rl.qualified_receipt()
    monkeypatch.setattr(bank.lb, "HARVEST_THREADS", 1)
    model = tiny()
    path = tmp_path / "start.pt"
    torch.save(dict(model=model.state_dict(), config=CONFIG, successor_contract=receipt), path)
    games = []
    bank.collect(model, "cpu", 1, 94_200_000_000, games.append, lanes=1)
    archive = tmp_path / "bank.gz"
    with gzip.open(archive, "wt") as f:
        print(json.dumps(dict(native=receipt["native"], model=exact.sha(path), stake=8)), file=f)
        print(json.dumps(games[0]), file=f)
    return path, archive, receipt


def test_restart_public_equality_and_refusal(qualified, monkeypatch):
    path, archive, receipt = qualified
    root = next(bank.read(archive)[1])
    with closing(rl.SuccessorNative([root], 2, receipt=receipt, model_path=path)) as native:
        fresh = [("b_blue", 700)]
        live, refused = rl.start_games(native, fresh, [701])
        assert live.tolist() == [1, 1] and not refused
        reset = native.reset

        def refuse(req, reseed, lanes=None):
            if reseed:
                raise ValueError("public hidden sort tie")
            return reset(req, reseed, lanes)

        monkeypatch.setattr(native, "reset", refuse)
        live, refused = rl.start_games(native, fresh, [702])
        assert live.tolist() == [0, 1] and refused == [0]
        root["fingerprint"][0] += 1
        with pytest.raises(ValueError, match="recorded public"):
            rl.start_games(native, fresh, [703])


def test_exact_resume(qualified, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path, archive, receipt = qualified

    def run(folder, split):
        folder.mkdir()
        monkeypatch.setattr(rl.panels, "OUT", folder)
        rl.panels.store(dict(history=[], lineages=[], runs={}, banks={}))
        out = folder / "last.pt"
        args = ["train", "--out", str(out), "--updates"]
        rl.main(
            [
                *args,
                "1" if split else "2",
                "--bank",
                str(archive),
                "--start",
                str(path),
                "--games",
                "2",
                "--seed-base",
                "96000000000",
            ]
        )
        if split:
            rl.main([*args, "2", "--resume"])
        exact.load_successor(out, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt)
        return torch.load(out, map_location="cpu", weights_only=True)

    a, b = run(tmp_path / "full", False), run(tmp_path / "split", True)
    assert a["next_seed"] == 96_000_000_004 and a["coverage"] and a["optimizer"]["state"]
    assert any(not torch.equal(v, a["model"][k]) for k, v in tiny().state_dict().items())
    check_equal(a, b)
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(logs) == 4 and all(x["fresh_games"] == 1 for x in logs)
