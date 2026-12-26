"""CPU checks for coherent signed root utilities and independent controls."""

from types import SimpleNamespace

import numpy as np
import own_unified_preferences as trainer
import pytest
import torch


def pair(i, a, b, g, h, n=24):
    return i, (a, ()), (b, ()), 0.0, "source", "verified", g, h, n


def test_latent_utility_is_coherent_and_uncertain_not_tie_anchor():
    # A>B directly, with A~C and B~C inconclusive. The fit produces a coherent
    # nonzero advantage rather than demanding contradictory actor margins.
    rows = [pair(0, 0, 1, 16, 0), pair(0, 0, 2, 1, 0), pair(0, 1, 2, 3, 3)]
    _, arms, u, cov = trainer.latent_utilities(rows)[0]
    assert arms == [(0, ()), (1, ()), (2, ())]
    assert u[1] > u[0]
    assert np.isclose(u.sum(), 0)
    assert np.linalg.eigvalsh(cov).min() > 0
    assert np.allclose(trainer.latent_utilities(rows * 5)[0][2], u)
    _, _, zero, _ = trainer.latent_utilities([pair(0, 0, 1, 3, 3)])[0]
    assert np.array_equal(zero, np.zeros(2))
    weak = trainer.latent_utilities([pair(0, 0, 1, 1, 0)])[0][2]
    strong = trainer.latent_utilities([pair(0, 0, 1, 16, 0)])[0][2]
    assert 0 < weak[1] - weak[0] < strong[1] - strong[0]
    reversed_u = trainer.latent_utilities([pair(0, 1, 0, 0, 16)])[0][2]
    assert np.allclose(strong, reversed_u)


def test_control_kl_and_grouped_validation():
    ref = torch.tensor([-2.0, -0.3])
    assert torch.equal(trainer.control_kl(ref, ref), torch.zeros(2))
    assert trainer.control_kl(ref + 0.3, ref).min() > 0
    groups = {"A": [(0.03, 0.01)], "B": [(0.01, 0.02)]}
    assert trainer.uncertainty_gain(groups) == trainer.uncertainty_gain({"A": [(0.03, 0.01)] * 100, "B": groups["B"]})
    assert trainer.uncertainty_gain({"A": [(0.03, 0.01)]}) == (0.0, 0.0)


def test_uncertainty_epoch_resume_and_held_isolation(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    dev = torch.device("cpu")

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.glob_head = torch.nn.Linear(2, 2)

    def logps(model, device, data, ids, arms):
        x = torch.from_numpy(data[0][ids]).to(device)
        a = torch.tensor([v[0] for v in arms], device=device)
        return model.glob_head(x).log_softmax(1).gather(1, a[:, None]).squeeze(1)

    monkeypatch.setattr(trainer, "logps", logps)
    groups = {p: [] for p in ("train", "val", "test")}
    for i in range(1000):
        r = dict(deck="b_red", seed=i, script=f"seed U{i} deck b_red stake 8", fingerprint=[i, i + 1], family="hand")
        groups[trainer.split(r)].append(r)
    roots = []
    pref = []
    controls = []
    for part in groups:
        n = 8 if part == "train" else 4
        for r in groups[part][:n]:
            pref.append(pair(len(roots), 0, 1, 16, 0))
            roots.append(r)
        for r in groups[part][n : 2 * n]:
            controls.append((len(roots), (0, ())))
            roots.append(r)
    data = [np.random.default_rng(42).standard_normal((len(roots), 2)).astype(np.float32)]
    torch.manual_seed(42)
    start = tmp_path / "start.pt"
    torch.save({"config": {}, "model": Actor().state_dict()}, start)

    def actor():
        m = Actor()
        m.load_state_dict(torch.load(start, weights_only=True)["model"])
        return m.eval()

    args = SimpleNamespace(
        epochs=3, lr=0.01, start=start, out=tmp_path / "full.pt", objective="uncertainty", selection="grouped"
    )
    trainer.train(actor(), data, roots, pref, [], controls, args, {}, dev)
    full = torch.load(args.out, weights_only=True)
    save = trainer.durable_save
    args.out = tmp_path / "resume.pt"

    def interrupt(value, path):
        save(value, path)
        if value.get("completed_epochs") == 1:
            raise InterruptedError

    monkeypatch.setattr(trainer, "durable_save", interrupt)
    with pytest.raises(InterruptedError):
        trainer.train(actor(), data, roots, pref, [], controls, args, {}, dev)
    monkeypatch.setattr(trainer, "durable_save", save)
    trainer.train(actor(), data, roots, pref, [], controls, args, {}, dev)
    resumed = torch.load(args.out, weights_only=True)
    assert full["distill"] == resumed["distill"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in full["model"].items())
    held = [data[0].copy()]
    held[0][-8:] *= -10
    args.out = tmp_path / "held.pt"
    trainer.train(actor(), held, roots, pref, [], controls, args, {}, dev)
    altered = torch.load(args.out, weights_only=True)
    assert full["distill"]["epoch"] == altered["distill"]["epoch"]
    assert full["distill"]["validation"] == altered["distill"]["validation"]
    assert all(torch.equal(v, altered["model"][k]) for k, v in full["model"].items())
    with pytest.raises(RuntimeError, match="overlap"):
        trainer.train(actor(), data, roots, pref, [], controls + [(0, (0, ()))], args, {}, dev)
