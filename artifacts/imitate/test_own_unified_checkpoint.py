"""CPU interruption/resume parity for the existing unified preference trainer."""

from types import SimpleNamespace

import numpy as np
import own_unified_preferences as trainer
import pytest
import torch


@pytest.mark.parametrize("objective", ["relative", "absolute"])
@pytest.mark.parametrize("selection", ["legacy", "grouped"])
def test_exact_epoch_resume_and_mismatch(tmp_path, monkeypatch, objective, selection):
    torch.set_num_threads(2)
    device = torch.device("cpu")

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.glob_head = torch.nn.Linear(3, 3)

    def logits(model, dev, data, ids, arms):
        x = torch.from_numpy(data[0][ids]).to(dev)
        idx = torch.tensor([a[0] for a in arms], device=dev)
        return model.glob_head(x).log_softmax(1).gather(1, idx[:, None]).squeeze(1)

    monkeypatch.setattr(trainer, "logps", logits)
    groups = {part: [] for part in ("train", "val", "test")}
    for i in range(1000):
        r = {
            "deck": "b_red" if i % 2 else "b_blue",
            "seed": i,
            "script": f"seed CASE{i} deck b_red stake 8",
            "fingerprint": [i, i + 1],
        }
        groups[trainer.split(r)].append(r)
    roots = groups["train"][:10] + groups["val"][:4] + groups["test"][:4]
    data = [np.random.default_rng(42).standard_normal((len(roots), 3)).astype(np.float32)]
    controls = [(i, (0, ())) for i in range(len(roots))]
    pref = [(i, (0, ()), (1, ()), 0.8, "source", "verified", 1, 0, 8) for i in range(len(roots))]
    ties = [(i, (0, ()), (2, ()), "source", "verified") for i in range(len(roots))]
    torch.manual_seed(2026)
    start = tmp_path / "start.pt"
    torch.save({"config": {}, "model": Actor().state_dict()}, start)

    def actor():
        model = Actor()
        model.load_state_dict(torch.load(start, weights_only=True)["model"])
        return model.eval()

    if selection == "grouped":
        # Force every fitted epoch to lose against baseline to verify rejection
        # and epoch-zero identity even after interruption and test mutation.
        monkeypatch.setattr(trainer, "validation_change", lambda *_: 1.0)
    metadata = {"input_fixture": "native trainer optimizer regression"}
    args = SimpleNamespace(
        epochs=3, lr=0.01, start=start, out=tmp_path / "full.pt", objective=objective, selection=selection
    )
    trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    full = torch.load(args.out, weights_only=True)
    if selection == "grouped":
        assert full["distill"]["epoch"] == 0
        assert full["distill"]["selected_baseline"]
        for key in full["model"]:
            assert torch.equal(full["model"][key], actor().state_dict()[key])
    args.out = tmp_path / "resumed.pt"
    save = trainer.durable_save

    def interrupt(value, path):
        save(value, path)
        if value.get("completed_epochs") == 1:
            raise InterruptedError("after completed epoch write")

    monkeypatch.setattr(trainer, "durable_save", interrupt)
    with pytest.raises(InterruptedError):
        trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    checkpoint = args.out.with_suffix(".pt.resume")
    partial = torch.load(checkpoint, weights_only=True)
    assert partial["completed_epochs"] == 1 and not args.out.exists()
    assert "model" not in partial and "config" not in partial and "distill" not in partial
    assert partial["optimizer"]["state"] and "test" not in partial
    monkeypatch.setattr(trainer, "durable_save", save)
    changed = [data[0].copy()]
    changed[0][0, 0] += 1
    with pytest.raises(ValueError, match="identity mismatch"):
        trainer.train(actor(), changed, roots, pref, ties, controls, args, metadata, device)
    assert checkpoint.is_file() and not args.out.exists()
    args.objective = "absolute" if objective == "relative" else "relative"
    with pytest.raises(ValueError, match="identity mismatch"):
        trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    args.objective = objective
    args.selection = "grouped" if selection == "legacy" else "legacy"
    with pytest.raises(ValueError, match="identity mismatch"):
        trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    args.selection = selection
    trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    resumed = torch.load(args.out, weights_only=True)
    assert not checkpoint.exists()
    assert full["distill"] == resumed["distill"]
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key])
    # Drastically change held-test observations. Epoch selection and fitted
    # tensors must be entirely invariant; only final test diagnostics may vary.
    held = [data[0].copy()]
    held[0][-4:] *= -100
    args.out = tmp_path / "altered_test.pt"
    trainer.train(actor(), held, roots, pref, ties, controls, args, metadata, device)
    altered = torch.load(args.out, weights_only=True)
    assert altered["distill"]["epoch"] == full["distill"]["epoch"]
    assert altered["distill"]["validation"] == full["distill"]["validation"]
    for key in full["model"]:
        assert torch.equal(full["model"][key], altered["model"][key])


def test_absolute_confident_order_and_ties():
    margin = torch.tensor([-5.0, -0.5, 2.0], requires_grad=True)
    reference = margin.detach()
    weights = torch.ones(3)
    absolute = trainer.preference_loss(margin, reference, weights, "absolute")
    relative = trainer.preference_loss(margin, reference, weights, "relative")
    gradient = torch.autograd.grad(absolute, margin)[0]
    assert gradient[0] < gradient[1] < gradient[2] < 0
    assert torch.allclose(torch.autograd.grad(relative, margin)[0], torch.full((3,), -1 / 6))
    assert trainer.preference_loss(-margin, reference, weights, "absolute") != absolute
    win, lose = [True, 9], [False, 3]
    assert trainer.paired([lose] * 8, [win] * 8)[3] > 0
    assert trainer.paired([win] * 8, [lose] * 8)[3] > 0
    assert trainer.paired([win] * 8, [win] * 8)[3] == 0


def test_support_regularizes_rare_source_selection():
    val = {
        "logistic_loss_change": 0.1,
        "strata": {
            "coverage": {"pairs": 100, "seed_groups": 80, "logistic_loss_change": 0.1},
            "rare": {"pairs": 100, "seed_groups": 1, "logistic_loss_change": -1.0},
        },
    }
    assert trainer.validation_change(val, "relative") < 0
    assert trainer.validation_change(val, "absolute") > 0


def test_grouped_validation_duplicates_cannot_inflate_seed_support():
    source = ["common", "common", "rare", "rare"]
    seeds = ["A", "B", "A", "C"]
    changes = [0.1, 0.2, -0.5, 0.4]
    baseline = trainer.grouped_validation_change(source, seeds, changes)
    # Replicating one full source-seed row 500 times cannot alter its vote.
    assert (
        trainer.grouped_validation_change(source + ["rare"] * 500, seeds + ["A"] * 500, changes + [-0.5] * 500)
        == baseline
    )


def test_direct_training_contract_preserves_exact_clean_label_native(tmp_path, monkeypatch):
    import computed
    import label_journal
    from computed import DIRECT_CONTRACT, DIRECT_NATIVE_SHA, DIRECT_PATCH_SHA
    from label_journal import HISTORICAL_CLEAN
    from own_curriculum import CLEAN_ACTOR

    monkeypatch.setattr(trainer, "BASE", tmp_path)
    monkeypatch.setattr(label_journal, "require_clean_native", lambda _: None)
    monkeypatch.setattr(trainer, "sha", lambda _: DIRECT_PATCH_SHA)
    args = SimpleNamespace(
        qualified_native=(),
        sources=None,
        selection="legacy",
        run=True,
        direct_scoring=True,
        out=tmp_path / "clean_direct_candidate.pt",
    )
    meta = dict(model=CLEAN_ACTOR, native=DIRECT_NATIVE_SHA)
    monkeypatch.setattr(computed, "DIRECT_NATIVE_QUALIFIED", False)
    with pytest.raises(ValueError, match="quarantined"):
        trainer.direct_training_contract(args, meta)
    monkeypatch.setattr(computed, "DIRECT_NATIVE_QUALIFIED", True)
    assert trainer.direct_training_contract(args, meta) == trainer.CLEAN_NATIVE
    assert args.sources == [trainer.CLEAN_STEM] and args.selection == "grouped"
    assert meta["native"] == DIRECT_NATIVE_SHA and meta["label_native"] == trainer.CLEAN_NATIVE
    assert meta["direct_scoring_contract"] == DIRECT_CONTRACT
    args.sources = ["historical"]
    with pytest.raises(ValueError, match="clean labels only"):
        trainer.direct_training_contract(args, dict(model=CLEAN_ACTOR, native=DIRECT_NATIVE_SHA))
    args.sources = None
    args.qualified_native = ("other",)
    with pytest.raises(ValueError, match="clean labels only"):
        trainer.direct_training_contract(args, dict(model=CLEAN_ACTOR, native=DIRECT_NATIVE_SHA))
    args.qualified_native = ()
    with pytest.raises(ValueError, match="exact V18"):
        trainer.direct_training_contract(args, dict(model=CLEAN_ACTOR, native=HISTORICAL_CLEAN.native))

    args.direct_scoring = False
    with pytest.raises(ValueError, match="explicit mode"):
        trainer.direct_training_contract(args, dict(model=CLEAN_ACTOR, native=trainer.CLEAN_NATIVE))
    args.out = tmp_path / "clean_normal_candidate.pt"
    normal = dict(model=CLEAN_ACTOR, native=trainer.CLEAN_NATIVE)
    assert trainer.direct_training_contract(args, normal) == trainer.CLEAN_NATIVE
    assert "direct_scoring_contract" not in normal


def test_uncertainty_relative_signal_does_not_vanish_on_saturated_macros():
    ref = torch.tensor([0.0, -40.0, -80.0])
    current = ref.clone().requires_grad_()
    u = [0.0, 0.1, -0.1]
    loss = trainer.relative_utility_loss(current, ref, u)
    loss.backward()
    assert current.grad[1] < -0.2 and current.grad[2] > 0.2
    assert abs(float(current.grad.sum())) < 1e-6
    assert trainer.relative_utility_loss(ref + 100, ref, [0.0, 0.0, 0.0]) == 0
    assert trainer.relative_utility_loss(ref + torch.tensor(u) * 8, ref, u) < 1e-10
