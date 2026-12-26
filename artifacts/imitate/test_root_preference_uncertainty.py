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


@pytest.mark.parametrize("auxiliary", [False, True])
def test_uncertainty_epoch_resume_and_held_isolation(tmp_path, monkeypatch, auxiliary):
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
    meta = {"native": trainer.CLEAN_NATIVE} if auxiliary else {}
    if auxiliary:
        monkeypatch.setattr(trainer, "require_clean_native", lambda native: None)
    groups = {p: [] for p in ("train", "val", "test")}
    for i in range(1000):
        r = dict(deck="b_red", seed=i, script=f"seed U{i} deck b_red stake 8", fingerprint=[i, i + 1], family="hand", ante=3)
        groups[trainer.split(r)].append(r)
    roots = []
    pref = []
    controls = []
    for part in groups:
        n = 8 if part == "train" else 4
        for r in groups[part][:n]:
            row = pair(len(roots), 0, 1, 16, 0)
            pref.append(row + (32, 128, 8) if auxiliary else row)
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
        epochs=3, lr=0.01, start=start, out=tmp_path / "full.pt",
        objective=trainer.SURVIVAL_OBJECTIVE if auxiliary else "uncertainty", selection="grouped"
    )
    trainer.train(actor(), data, roots, pref, [], controls, args, meta, dev)
    full = torch.load(args.out, weights_only=True)
    save = trainer.durable_save
    args.out = tmp_path / "resume.pt"

    def interrupt(value, path):
        save(value, path)
        if value.get("completed_epochs") == 1:
            raise InterruptedError

    monkeypatch.setattr(trainer, "durable_save", interrupt)
    with pytest.raises(InterruptedError):
        trainer.train(actor(), data, roots, pref, [], controls, args, meta, dev)
    monkeypatch.setattr(trainer, "durable_save", save)
    trainer.train(actor(), data, roots, pref, [], controls, args, meta, dev)
    resumed = torch.load(args.out, weights_only=True)
    assert full["distill"] == resumed["distill"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in full["model"].items())
    held = [data[0].copy()]
    held[0][-8:] *= -10
    args.out = tmp_path / "held.pt"
    trainer.train(actor(), held, roots, pref, [], controls, args, meta, dev)
    altered = torch.load(args.out, weights_only=True)
    assert full["distill"]["validation"] == altered["distill"]["validation"]
    if auxiliary:
        assert full["distill"]["attempted_epoch"] == altered["distill"]["attempted_epoch"]
        # Held auxiliary evidence can only veto an already selected epoch,
        # never choose a different one. A veto restores the original actor.
        changed = [(*r[:9], -r[9], *r[10:]) if trainer.split(roots[r[0]]) == "test" else r for r in pref]
        args.out = tmp_path / "held_labels.pt"
        trainer.train(actor(), data, roots, changed, [], controls, args, meta, dev)
        checked = torch.load(args.out, weights_only=True)
        assert checked["distill"]["attempted_epoch"] == full["distill"]["attempted_epoch"]
        assert checked["distill"]["validation"] == full["distill"]["validation"]
        for candidate in (altered, checked):
            if not candidate["distill"]["ending_ante_held_gate_passed"]:
                assert candidate["distill"]["selected_baseline"]
                assert all(torch.equal(v, candidate["model"][k]) for k, v in actor().state_dict().items())
    else:
        assert full["distill"]["epoch"] == altered["distill"]["epoch"]
        assert all(torch.equal(v, altered["model"][k]) for k, v in full["model"].items())
    with pytest.raises(RuntimeError, match="overlap"):
        trainer.train(actor(), data, roots, pref, [], controls + [(0, (0, ()))], args, meta, dev)


def test_ending_ante_auxiliary_uses_all_worlds_and_never_acts_as_win():
    low, high, win = [False, 3], [False, 7], [True, 9]
    x, y = [low] * 4 + [win] * 4, [high] * 4 + [low] * 4
    assert trainer.paired(x, y)[:3] == (0, 4, 8)
    assert trainer.paired_survival(x, y) == (16, 64, 4)
    assert trainer.paired_survival(y, x) == (-16, 64, 4)
    assert trainer.paired_survival([win] * 8, [low] * 8) == (0, 0, 0)
    assert trainer.paired_survival([low] * 8, [high] * 7 + [None]) is None
    old = pair(0, 0, 1, 0, 0, n=8)
    row = old + trainer.paired_survival([low] * 8, [high] * 8)
    win_u = trainer.latent_utilities([row])[0][2]
    assert np.array_equal(win_u, trainer.latent_utilities([old])[0][2])
    assert np.array_equal(win_u, np.zeros(2))
    _, _, aux, cov = trainer.latent_utilities([row], survival=True)[0]
    assert aux[1] > aux[0] and np.linalg.eigvalsh(cov).min() > 0
    assert np.allclose(aux, trainer.latent_utilities([row] * 4, survival=True)[0][2])
    reverse = pair(0, 1, 0, 0, 0, n=8) + (-32, 128, 8)
    assert np.allclose(aux, trainer.latent_utilities([reverse], survival=True)[0][2])
    with pytest.raises(ValueError, match="moments"):
        trainer.latent_utilities([pair(0, 0, 1, 2, 0, n=8) + (32, 128, 8)], survival=True)
    reference = torch.tensor([-1., -2.])
    logits = reference.clone().requires_grad_()
    primary = trainer.relative_utility_loss(logits, reference, win_u)
    assert torch.equal(trainer.survival_utility_loss(logits, reference, win_u, np.zeros(2)), primary)
    loss = trainer.survival_utility_loss(logits, reference, win_u, aux)
    loss.backward()
    assert logits.grad[1] < 0 < logits.grad[0]


def test_ending_ante_auxiliary_terminal_gate_and_fail_closed():
    m = {"gain_lcb": 0.02, "ending_ante_gain_lcb": 0.1, "control_families": {"hand": {"kl": 0.01}}}
    assert trainer.survival_selection_quality(m) == pytest.approx(0.02)
    assert trainer.survival_selection_quality(dict(m, gain_lcb=-0.001)) is None
    assert trainer.survival_selection_quality(dict(m, gain_lcb=0.005)) is None
    assert trainer.survival_selection_quality(dict(m, ending_ante_gain_lcb=0.0)) is None
    assert trainer.survival_selection_quality(dict(m, ending_ante_gain_lcb=float("nan"))) is None
    with pytest.raises(ValueError, match="exact current clean"):
        trainer.load([], SimpleNamespace(native="old", qualified={"old"}), False, True, survival=True)
    with pytest.raises(ValueError, match="exact current clean"):
        trainer.load([], SimpleNamespace(native=trainer.CLEAN_NATIVE, qualified={trainer.CLEAN_NATIVE, "old"}),
                     False, True, survival=True)


def test_ending_ante_auxiliary_repeated_world_dedup_and_conflict(tmp_path, monkeypatch):
    import json

    from label_journal import CLEAN_OPENING_STEM

    native = trainer.CLEAN_NATIVE
    monkeypatch.setattr(trainer, "BASE", tmp_path)
    monkeypatch.setattr(trainer, "clean_winner_controls", lambda *a: ([], {}))
    proof = SimpleNamespace(native=native, qualified={native}, label=lambda *a: "verified:" + native)
    root = dict(deck="b_red", seed=1, script="seed SAME deck b_red stake 8", fingerprint=[1, 2], ante=3)
    row = dict(root=root, actions=[[0, [0]], [0, [1]]], confirmation_seeds=list(range(100, 108)),
               confirmation=[[[False, 3]] * 8, [[False, 7]] * 8])
    paths = [tmp_path / (s + ".json") for s in (trainer.CLEAN_STEM, CLEAN_OPENING_STEM)]
    for path in paths:
        path.write_text(json.dumps({"roots": [row]}))
    _, pairs, *_ = trainer.load([trainer.CLEAN_STEM, CLEAN_OPENING_STEM], proof, False, True, survival=True)
    assert len(pairs) == 1 and pairs[0][9:12] == (32, 128, 8)
    row["confirmation"][1] = [[False, 6]] * 8
    paths[-1].write_text(json.dumps({"roots": [row]}))
    with pytest.raises(ValueError, match="conflicting repeated terminal world"):
        trainer.load([trainer.CLEAN_STEM, CLEAN_OPENING_STEM], proof, False, True, survival=True)


def test_actual_macro_flip_is_not_softmax_movement_and_near_tie_controls():
    arms = [(0, (0,)), (0, (1,))]
    u = np.array([-0.1, 0.1])
    cov = np.eye(2) * 0.01
    # The candidate can move probability while keeping the same actual macro.
    same = trainer.covered_macro_flip(arms, arms[0], arms[0], u, cov)
    assert same == dict(changed=False, gain=0.0, sd=0.0)
    gain = trainer.covered_macro_flip(arms, arms[0], arms[1], u, cov)
    assert gain["changed"] and gain["gain"] == pytest.approx(0.2)
    assert trainer.covered_macro_flip(arms, arms[1], arms[0], u, cov)["gain"] == pytest.approx(-0.2)
    assert trainer.covered_macro_flip(arms, arms[0], (0, (2,)), u, cov) is None
    old = torch.tensor([-0.1, 0.1, -2., -0.1])
    new = torch.tensor([-0.05, 0.05, -2., 2.], requires_grad=True)
    loss = trainer.bounded_near_tie_loss(new, old, torch.tensor([0.2, -0.2, 0.2, 0.2]))
    loss.backward()
    assert new.grad[0] < 0 < new.grad[1] and new.grad[2] == new.grad[3] == 0
    # A recorded winning macro with unchanged probability has zero retention KL;
    # damaging that macro despite a positive flip must remain a penalty.
    winner = torch.tensor([-0.2])
    assert trainer.control_kl(winner, winner).item() == 0
    assert trainer.control_kl(winner - 1, winner).item() > 0
