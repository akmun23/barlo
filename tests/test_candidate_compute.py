"""Shared candidate generation preserves pinned FP32 ordered greedy selection."""

from types import SimpleNamespace

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from antezero_agent.models.policy import Policy
from puzzle_candidate_compute import encoded_candidate_batches, root_encodings, select_alternatives
from puzzle_views import first_views


def test_shared_alternative_picks_and_logits():
    torch.manual_seed(29)
    groups, views = first_views(["b_red"])
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    with torch.no_grad():
        model.sel_q[2].weight.normal_(std=0.1)
    select = ACTIONS.index("SELECT_BLIND")
    play, discard = (ACTIONS.index(a) for a in ("PLAY", "DISCARD"))
    jobs = [(1, play), (0, select), (1, discard), (1, play), (0, select)]
    net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    lp, encoded = root_encodings(net, views)
    with torch.no_grad():
        x = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views]))
        mask = torch.from_numpy(np.stack([v[2] for v in views])).bool()
        out = model(x, extra=True)
        np.testing.assert_array_equal(lp, model.action_dist(out[0], out[3], mask)[0].numpy())
    rs, aa = zip(*jobs, strict=True)
    batch = [views[r] for r in rs]
    o, sel, mask, spec, hctx = (np.stack(z) for z in zip(*batch, strict=True))
    only = np.zeros_like(mask)
    only[np.arange(len(only)), aa] = 1
    _, _, _, pk, _, _ = model.act(
        torch.from_numpy(np.concatenate([o, sel], 1)),
        torch.from_numpy(only).bool(),
        torch.from_numpy(spec).long(),
        torch.from_numpy(hctx).long(),
        hctx,
        greedy=True,
    )
    ref = [tuple(int(c) for c in r if c >= 0) for r in pk.numpy()]
    assert select_alternatives(net, views, jobs, encoded) == ref
    assert encoded_candidate_batches(net, views, jobs) == ref
