"""Share immutable root encoding across all alternative actions in a grading batch."""
from __future__ import annotations

import numpy as np
import torch
from antezero_agent.models import hand_select as hs


@torch.no_grad()
def root_encodings(net, views):
    """The stock FP32 logits and picker embeddings; no wasted incumbent picks."""
    m, dev = net.model, net.dev
    x = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views])).to(dev)
    mask = torch.from_numpy(np.stack([v[2] for v in views])).to(dev).bool()
    m.len_buckets = 4 if len(views) >= 256 else 2 if len(views) >= 128 else 1
    out = m(x, extra=True)
    lp = m.action_dist(out[0], out[3], mask)[0].cpu().numpy()
    return lp, (out[2].float(), out[3].float(), out[4], out[5].float())


@torch.no_grad()
def select_alternatives(net, views, jobs, encoded):
    """Exact ordered greedy picks for selected alternative actions; no encoder reruns."""
    m, dev = net.model, net.dev
    if not jobs:
        return []
    # A nonselection action has no picks. Read the model's fixed verb mapping once.
    vmap = m.sel_vmap.detach().cpu().numpy()
    positions = [i for i, (root, action) in enumerate(jobs)
                 if vmap[action] >= 0 and views[root][3][vmap[action], 1] >= 0]
    result = [()] * len(jobs)
    if not positions:
        return result
    hand, readout, info, joker = encoded
    for start in range(0, len(positions), 512):
        part = positions[start:start + 512]
        rs = [jobs[i][0] for i in part]
        aa = [jobs[i][1] for i in part]
        ix = torch.tensor(rs, dtype=torch.long, device=dev)
        acts = torch.tensor(aa, dtype=torch.long, device=dev)
        spec = torch.from_numpy(np.stack([views[r][3] for r in rs])).long().to(dev)
        hctx = np.ascontiguousarray(np.stack([views[r][4] for r in rs]))
        vi = m.sel_vmap[acts]
        lo, hi, elig = spec.gather(1, vi[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        tgt = m.sel_ht[vi]
        masker = hs.HandMasker(torch.from_numpy(hctx).long().to(dev), tgt, boss=True, ctx_host=hctx)
        pk, _, _ = m.pick_cards(hand[ix], readout[ix], vi, lo, hi, elig, hand_info=tuple(z[ix] for z in info),
                                masker=masker, joker_h=joker[ix], greedy=True)
        for i, row in zip(part, pk.cpu().numpy(), strict=True):
            result[i] = tuple(int(c) for c in row if c >= 0)
    return result


def encoded_candidate_batches(net, views, jobs, batch=512):
    """Use bounded root batches to avoid retaining the entire bank on the accelerator."""
    roots = list(dict.fromkeys(r for r, _ in jobs))
    output = [()] * len(jobs)
    by_root = {r: [] for r in roots}
    for i, (r, a) in enumerate(jobs):
        by_root[r].append((i, a))
    for start in range(0, len(roots), batch):
        part = roots[start:start + batch]
        local_views = [views[r] for r in part]
        _, enc = root_encodings(net, local_views)
        local, dest = [], []
        for i, r in enumerate(part):
            for k, a in by_root[r]:
                local.append((i, a))
                dest.append(k)
        for k, picks in zip(dest, select_alternatives(net, local_views, local, enc), strict=True):
            output[k] = picks
    return output
