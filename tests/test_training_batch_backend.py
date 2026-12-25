"""The training loss sees exactly the policy: packed rows and routed actions against its own forward."""
from types import SimpleNamespace

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from antezero_agent.models.policy import Policy
from puzzle_train import BatchSource, encode_pick_views, joint, order_picks
from puzzle_views import first_views


def test_graded_actions_get_the_policys_own_probabilities_and_gradients():
    torch.manual_seed(29)
    groups, views = first_views(["b_red"])
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    select, play, discard = (ACTIONS.index(a) for a in ("SELECT_BLIND", "PLAY", "DISCARD"))
    jobs = [(0, select, []), (1, play, [0, 2, 3]), (1, discard, [1, 3])]
    net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    pk, sp, pm, _ = order_picks(net, views, jobs, encode_pick_views(net, views), [True] * len(jobs))
    d = {"x": torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views])),
         "mask": torch.from_numpy(np.stack([v[2] for v in views]).astype(bool)),
         "act": torch.full((2, 2), -1), "picks": torch.full((2, 2, 5), -1),
         "sp": torch.full((2, 2, 4), -1), "pm": torch.zeros((2, 2, 5), dtype=torch.long)}
    for i, (row, a, _) in enumerate(jobs):
        col = 1 if i == 2 else 0
        d["act"][row, col], d["picks"][row, col], d["sp"][row, col], d["pm"][row, col] = a, pk[i], sp[i], pm[i]
    rows = torch.tensor([1, 0, 1])
    source = BatchSource(d, model)
    b = source.batch(rows)
    assert all(torch.equal(v, d[k][rows]) for k, v in b.items())
    got, lpa = joint(model, b, source.route(rows), source.lens[rows])
    got[b["act"] >= 0].sum().backward()
    grads = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}
    model.zero_grad(set_to_none=True)
    # The same quantities from the policy's own forward, one graded action at a time.
    out = model(b["x"], extra=True)
    want_a = model.action_dist(out[0], out[3], b["mask"])[0]
    want = []
    for r, c in (b["act"] >= 0).nonzero().tolist():
        lp = want_a[r, b["act"][r, c]]
        if b["sp"][r, c, 2] >= 0:
            one = slice(r, r + 1)
            lp = lp + model.pick_cards(out[2][one], out[3][one], *b["sp"][one, c].unbind(1), picks=b["picks"][one, c],
                                       hand_info=tuple(z[one] for z in out[4]), pmask=b["pm"][one, c],
                                       joker_h=out[5][one])[1][0]
        want.append(lp)
    want = torch.stack(want)
    want.sum().backward()
    torch.testing.assert_close(got[b["act"] >= 0], want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lpa, want_a, rtol=1e-5, atol=1e-5)
    for k, v in model.named_parameters():
        if k in grads:
            torch.testing.assert_close(grads[k], v.grad, rtol=1e-4, atol=1e-5)
    one = torch.tensor([0])  # a position without any card selection
    assert torch.isfinite(joint(model, source.batch(one), source.route(one), source.lens[one])[0]).all()

    # Frozen head-only training must match packed full-forward gradients.
    from puzzle_head_cache import FrozenHeadBank

    model.zero_grad(set_to_none=True)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(("verb_head", "glob_head", "sel_")))
    cached = FrozenHeadBank(model, d, torch.tensor([0, 1]), batch=1)
    active = [p for p in model.parameters() if p.requires_grad]
    baseline, baseline_a = joint(model, b, source.route(rows), source.lens[rows])
    fast, fast_a = joint(model, b, source.route(rows), source.lens[rows], cached.encoder(rows))
    torch.testing.assert_close(fast, baseline, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(fast_a, baseline_a, atol=2e-5, rtol=2e-5)
    reference = torch.autograd.grad(baseline[b["act"] >= 0].mean(), active, allow_unused=True)
    actual = torch.autograd.grad(fast[b["act"] >= 0].mean(), active, allow_unused=True)
    for a, v in zip(reference, actual, strict=True):
        if a is None:
            assert v is None
        else:
            torch.testing.assert_close(v, a, atol=2e-5, rtol=2e-4)
