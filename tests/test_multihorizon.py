"""Invariants of the survival critic, whole-game play and the paired comparison."""
import importlib.util
import json
import math
import pathlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("antezero_agent")

_path = pathlib.Path(__file__).parents[1] / "scripts" / "experiment_multihorizon.py"
_spec = importlib.util.spec_from_file_location("multihorizon_experiment", _path)
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)


def test_seed_blocks_are_disjoint_and_unseen():
    v = sorted(exp.SEED_BLOCKS.values())
    assert min(v) > 2_000_000_000 and min(b - a for a, b in zip(v, v[1:], strict=False)) >= 10**9


def test_hazard_loss_is_the_survival_likelihood():
    hz = torch.randn(3, 8)
    ante, death = torch.tensor([3, 3, 8]), torch.tensor([5, 9, 8])
    p = hz.sigmoid()
    want = [(1 - p[0, 2]) * (1 - p[0, 3]) * p[0, 4], (1 - p[1, 2:]).prod(), p[2, 7]]
    got = exp.hazard_loss(hz, ante.float(), death)
    assert torch.allclose(got, -torch.stack(want).log(), atol=1e-5)
    # a loss below the recorded ante (Hieroglyph) is a loss now, not a survival
    assert torch.allclose(exp.hazard_loss(hz[:1], torch.tensor([4.0]), torch.tensor([2])), -p[0, 3].log())


def test_win_probability_uses_only_antes_still_ahead():
    c = exp.Critic().eval()
    f = torch.zeros(2, exp.N_FEAT)
    f[:, 385 + exp.ANTE] = torch.tensor([1.0, 8.0])
    hz = c(f)[0]
    w = c.win(f)
    assert torch.allclose(w[0], (1 - hz[0].sigmoid()).prod(), atol=1e-6)
    assert torch.allclose(w[1], 1 - hz[1, 7].sigmoid(), atol=1e-6)


def test_losing_games_stay_useful_and_next_shop_targets_stay_in_their_game():
    feat = torch.zeros(4, exp.N_FEAT)
    feat[:, 385 + exp.DOLLARS] = torch.tensor([1.0, 5.0, 100.0, 7.0])
    d = dict(feat=feat, game=torch.tensor([0, 0, 1, 1]), leaf=torch.tensor([True] * 4),
             share=torch.tensor([0.0, 2.0, 3.0, 4.0]), death=torch.tensor([4, 9], dtype=torch.int8))
    t = exp.targets(d)
    assert t["clear"].tolist() == [1, 0, 1, 1]  # the lost game's first blind was still cleared
    assert t["has"].tolist() == [True, False, True, False]
    assert t["econ"][0, 0] == pytest.approx(math.log1p(5)) and t["econ"][0, 1] == 2


def test_paired_comparison_reports_gains_and_losses(tmp_path, capsys):
    def panel(name, wins):
        rows = [{"seed": s, "deck": "b_red", "won": bool(w)} for s, w in enumerate(wins)]
        (tmp_path / name).write_text(json.dumps({"rows": rows, "protocol": "whole-games-v1",
                                                 "contract": exp.BASELINE_CONTRACT, "model_sha256": name}))
        return [tmp_path / name]
    exp.compare(SimpleNamespace(base=panel("a", [1, 0, 0, 1]), candidate=panel("b", [0, 1, 1, 1]), partial=False))
    r = json.loads(capsys.readouterr().out)
    assert (r["gained"], r["lost"], r["base_wins"], r["candidate_wins"]) == (2, 1, 2, 3)
    assert exp.mcnemar(10, 0) == pytest.approx(2 / 1024)


def test_whole_games_do_not_depend_on_how_they_are_scheduled():
    todo = [(d, exp.SEED_BLOCKS["dev"] + 999_000 + i) for i, d in enumerate(exp.DECKS[:2])]
    ends = []
    for slots in (1, 2):
        results, steps = {}, {}
        for t in exp.whole_games(todo, slots, "cpu", results, amp=False, record=True):
            for g, k in zip(t.game.tolist(), t.step.tolist(), strict=True):
                assert steps.get(g, -1) + 1 == k  # every decision once, in order
                steps[g] = k
        assert sorted(results) == [0, 1]
        assert all(results[g]["steps"] == steps[g] + 1 for g in results)
        ends.append(results)
    assert ends[0] == ends[1]


def test_shared_indices_preserves_tail_and_disables_cpu_claims():
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    enabled = ctx.Value("b", True)
    cpu = exp.shared_indices(counter, 10, 3, enabled)
    assert next(cpu) == 0
    assert next(cpu) == 1
    enabled.value = False
    assert list(cpu) == []
    enabled.value = True
    assert list(exp.shared_indices(counter, 10, 3, enabled)) == [2, 3, 4, 5, 6]
    assert list(exp.shared_indices(counter, 10)) == [7, 8, 9]
    assert list(exp.shared_indices(counter, 10)) == []

def test_auc_assigns_half_credit_to_ties():
    assert exp.auc(torch.ones(4), torch.tensor([True, True, False, False])) == 0.5
    assert exp.auc(torch.tensor([0., 1., 1., 2.]), torch.tensor([False, True, False, True])) == 0.875


def test_comparison_rejects_duplicate_games_mixed_checkpoints_and_contracts(tmp_path):
    def write(name, seed, model, contract=exp.BASELINE_CONTRACT):
        p = tmp_path / name
        p.write_text(json.dumps({"protocol": "whole-games-v1", "contract": contract, "model_sha256": model,
                                 "rows": [{"seed": seed, "deck": "b_red", "won": False}]}))
        return p
    a = write("a", 1, "same")
    with pytest.raises(ValueError, match="duplicate game"):
        exp.comparison_rows([a, write("b", 1, "same")])
    with pytest.raises(ValueError, match="different checkpoints"):
        exp.comparison_rows([a, write("c", 2, "other")])
    with pytest.raises(ValueError, match="incompatible"):
        exp.comparison_rows([write("d", 3, "same", {})])


def test_critic_source_seeds_and_encoder_are_checked():
    def source(split, start, n, sha=exp.MODEL_SHA):
        return {"split": split, "base": exp.SEED_BLOCKS[split] + start, "games": n, "model_sha": sha}
    train = source("train", 0, 10)
    exp.validate_critic_sources([train, source("train", 10, 4), source("val", 0, 10)])
    with pytest.raises(ValueError, match="overlapping"):
        exp.validate_critic_sources([train, source("train", 9, 4)])
    with pytest.raises(ValueError, match="outside"):
        exp.validate_critic_sources([source("val", -1, 10)])
    with pytest.raises(ValueError, match="different encoder"):
        exp.validate_critic_sources([source("val", 0, 10, "wrong")])
