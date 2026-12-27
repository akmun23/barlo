"""Pure loss and deployed-greedy reporting contracts; no game run or training."""
import numpy as np
import torch
import train_labels as tl


def test_collapsed_kl_detects_third_macro_leak_and_is_order_invariant():
    before = torch.tensor([[.4, .4]], dtype=torch.float64).log()
    logits = torch.tensor([[.1, .1, .8]], dtype=torch.float64).log().requires_grad_()
    now = logits.log_softmax(-1)[:, :2]
    gain = torch.zeros_like(before)
    loss = tl.collapsed_kl(before, now, gain)
    assert loss.item() > .8
    loss.backward()
    assert torch.allclose(logits.grad, torch.tensor([[-.3, -.3, .6]], dtype=logits.dtype))
    assert torch.allclose(loss, tl.collapsed_kl(before.flip(1), now.flip(1), gain.flip(1)))
    assert abs(tl.collapsed_kl(before, before, gain).item()) < 1e-12


def test_collapsed_kl_tilt_retains_old_pair_mass():
    before = torch.tensor([[.25, .35]], dtype=torch.float64).log()
    gain = torch.tensor([[0., .03]], dtype=torch.float64)
    ideal = (before + gain / tl.BETA).softmax(1) * .6
    assert abs(tl.collapsed_kl(before, ideal.log(), gain).item()) < 1e-12
    assert tl.collapsed_kl(before, (ideal * .5).log(), gain) > .1


def test_collapsed_kl_finite_at_near_zero_and_one():
    for probs in ([1e-100, 2e-100, 1.], [.4, .6, 1e-15], [.4, .6, 0.]):
        before = torch.tensor([probs[:2]], dtype=torch.float64).log()
        logits = torch.tensor([[max(p, 1e-300) for p in probs]], dtype=torch.float64).log().requires_grad_()
        loss = tl.collapsed_kl(before, logits.log_softmax(-1)[:, :2], torch.tensor([[0., .01]]))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_greedy_reports_exact_order_or_neither(monkeypatch):
    action = tl.exact.CANONICAL_ACTIONS.index("PLAY")
    orders = [(0, 1), (1, 0), (0, 2)]
    picks = np.stack([tl.exact.pad_macro(action, order) for order in orders])
    def actor(*args, **kwargs):
        assert kwargs == {"sample": False}
        return torch.full((3,), action), torch.from_numpy(picks)
    monkeypatch.setattr(tl.exact, "actor", actor)
    monkeypatch.setattr(tl.exact, "Packet", lambda *a: a)
    got = tl.greedy_macros(None, "cpu", [np.zeros((3, 1))] * 5, [0, 1, 2])
    incumbent, rival = (action, orders[0]), (action, orders[1])
    assert [tl.macro_choice(m, incumbent, rival) for m in got] == ["incumbent", "rival", "neither"]
