"""CPU interruption/resume parity for the existing unified preference trainer."""

from types import SimpleNamespace

import numpy as np
import own_unified_preferences as trainer
import pytest
import torch


def test_exact_epoch_resume_and_mismatch(tmp_path, monkeypatch):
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

    metadata = {"input_fixture": "native trainer optimizer regression"}
    args = SimpleNamespace(epochs=3, lr=0.01, start=start, out=tmp_path / "full.pt")
    trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    full = torch.load(args.out, weights_only=True)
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
    trainer.train(actor(), data, roots, pref, ties, controls, args, metadata, device)
    resumed = torch.load(args.out, weights_only=True)
    assert not checkpoint.exists()
    assert full["distill"] == resumed["distill"]
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key])
