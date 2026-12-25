"""Greedy research rollouts without training-only action/picker statistics."""
from __future__ import annotations

import numpy as np
import torch
from antezero_agent.models import hand_select as hs
from antezero_agent.models.policy import C_BASE
from antezero_agent.speed import bucket_plan
from torch.nn import functional as F


def action_logp(model, logits, readout, mask):
    """The pinned gated action distribution, excluding its unused entropy."""
    if readout.dim() == 3:
        readout = readout[:, 0]
    jmove = mask & model.jmove_mask
    other = mask & ~model.jmove_mask
    gate = model.jmove_gate(readout).float().masked_fill(~jmove.any(1, keepdim=True), -1e9)
    top = F.log_softmax(torch.cat([logits.float().masked_fill(~other, -1e9), gate], 1), -1)
    sub = F.log_softmax(logits.float().masked_fill(~jmove, -1e9), -1)
    return torch.where(model.jmove_mask, top[:, -1:] + sub, top[:, :-1]).masked_fill(~mask, -1e9)


def host_token_lengths(model, obs):
    """The pinned row_lens calculation on the already-available native CPU rows."""
    n = len(obs)
    cards = obs[:, model.card_off:model.card_off + model.card_rows * model.cf].reshape(n, model.card_rows, model.cf)

    def part(name):
        off, r, c = model.g[name]
        return obs[:, off:off + r * c].reshape(n, r, c)

    tags = part("tags")[:, :, 0].astype(np.int64)
    deck = part("deck")
    center, edition, seal = (deck[:, :, i].astype(np.int64) for i in (1, 4, 5))
    special = (deck[:, :, 0] > 0) & ((center != C_BASE) | (edition > 0) | (seal > 0))
    return 4 + (cards[:, :, 0] > 0).sum(1) + (tags > 0).sum(1) + special.sum(1)


def host_forward(model, x, obs):
    """Run the stock packed rows with its identical stable bucket plan.

    The encoder no longer has to read dynamic tensor lengths back from the
    accelerator. The model weights, masks, padded lengths and assembly order
    are unchanged. This research path intentionally does not need its forward
    hook, because the rollout consumes these returned tensors directly.
    """
    lens = host_token_lengths(model, obs)
    rows = model._rows if model.rows_fn is None else model.rows_fn[model.training]
    cap, rnd = model.n_slots(), model.len_round
    if model.len_buckets <= 1:
        ln = int(lens.max())
        return rows(x, True, min(cap, -(-ln // rnd) * rnd))
    plan = bucket_plan(np.bincount(lens, minlength=cap + 1).tolist(), model.len_buckets, rnd, cap)
    if len(plan) == 1:
        return rows(x, True, plan[0][1])
    order = np.argsort(lens, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    order, inv = torch.from_numpy(np.stack([order, inv])).to(x.device).unbind(0)
    outputs, start = [], 0
    for nb, length in plan:
        outputs.append(rows(x.index_select(0, order[start:start + nb]), True, length))
        start += nb

    def merge(parts):
        if parts[0] is None:
            return None
        if isinstance(parts[0], torch.Tensor):
            return torch.cat(parts, 0).index_select(0, inv)
        return type(parts[0])(merge([p[i] for p in parts]) for i in range(len(parts[0])))

    return merge(outputs)


def greedy_picks(model, hand_h, readout, verb, lo, hi, elig, hand_info, joker_h, he_rows, declared, masker):
    """The same ordered autoregressive recurrence and native legality masks.

    All input rows have a real selection verb. Keep masked log-softmax before
    argmax (not raw logits), so its rounding/tie semantics remain unchanged.
    """
    n, dev = hand_h.shape[0], hand_h.device
    vh = readout[torch.arange(n, device=dev), verb] if readout.dim() == 3 else readout
    q0 = model.sel_q(torch.cat([vh, model.sel_verb(verb)], 1))
    tgt = model.sel_ht[verb]
    q0 = q0 + model.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
    is_joker = (verb == model.sel_verb_reorder_jokers)[:, None, None]
    items = torch.where(is_joker, F.pad(joker_h, (0, 0, 0, hs.MAX_HAND - joker_h.shape[1])), hand_h)
    keys = model.sel_k(items)
    ok = ((elig[:, None] >> torch.arange(hs.MAX_HAND, device=dev)) & 1).bool()
    use_he = model.sel_he[verb]
    prep = model._prep_hand_info(tuple(v[he_rows] for v in hand_info)) if len(he_rows) else None
    chosen = torch.zeros(n, hs.MAX_HAND, dtype=torch.bool, device=dev)
    count = torch.zeros(n, dtype=torch.long, device=dev)
    cond = torch.zeros_like(q0)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    outs = []
    for k in range(5):
        q = q0 + model.sel_cond(cond)
        if k == 0:
            q = q + model.hand_emb.weight[12] * use_he[:, None]
        elif len(he_rows):
            q[he_rows] = q[he_rows] + model.hand_emb(model._eval_hand(chosen[he_rows], prep))
        logits = torch.cat([(keys * q[:, None, :]).sum(-1), (q * model.sel_stop).sum(-1, keepdim=True)], 1)
        logits = logits.float() * (model.d ** -0.5)
        allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], 1)
        if masker is not None:
            card_ok, stop_ok = masker.card_stop(chosen[declared])
            allow[declared] = torch.cat([card_ok, stop_ok[:, None]], 1)
        allow[:, hs.MAX_HAND] |= done | ~allow[:, :hs.MAX_HAND].any(1)
        c = F.log_softmax(logits.masked_fill(~allow, -1e9), -1).argmax(1)
        card = ~done & (c < hs.MAX_HAND)
        outs.append(torch.where(card, c, -1))
        if k < 4:
            cc = c.clamp(max=hs.MAX_HAND - 1)
            chosen = chosen | (F.one_hot(cc, hs.MAX_HAND).bool() & card[:, None])
            count = count + card.long()
            cond = cond + items.gather(1, cc[:, None, None].expand(-1, 1, items.shape[2])).squeeze(1) * card[:, None]
            done = done | (c == hs.MAX_HAND)
    return torch.stack(outs, 1)


@torch.no_grad()
def greedy_actor(net, obs, sel, mask, spec, hctx, *, critic=None, shop=None, amp=True,
                 features=False, logp=False):
    """One exact frozen actor for evaluation, harvest, collection and labeling.

    Compute only the outputs requested by each caller; no training entropy or
    selection records are materialized during greedy inference.
    """
    model, dev = net.model, net.dev
    model.len_buckets = 4 if len(obs) >= 256 else 2 if len(obs) >= 128 else 1
    amp = amp and dev.type == "cuda"
    if hasattr(net, "prepare_rows"):
        net.prepare_rows(len(obs))

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

    hctx = np.ascontiguousarray(hctx)
    x, legal = tensor(np.concatenate([obs, sel], 1)), tensor(mask).bool()
    sp, hc = tensor(spec).long(), tensor(hctx).long()
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        custom = getattr(net, "rollout_rows", None)
        if custom is not None:
            out = custom(model, x, obs)
        elif not amp:
            # Full-precision real-token packing preserves matched decisions
            # and saves projection/FFN work on both CPU and GPU.
            from puzzle_gpu_backend import packed_forward
            out = packed_forward(model, x, torch.from_numpy(host_token_lengths(model, obs)))
        else:
            out = host_forward(model, x, obs)
        action_lp = action_logp(model, out[0], out[3], legal)
        a = action_lp.argmax(1)
    vi = model.sel_vmap[a]
    lo, hi, elig = sp.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    active = (vi >= 0) & (hi >= 0)
    tgt = model.sel_ht[vi.clamp(min=0)]
    # One tiny routing transfer, rather than three independent accelerator
    # nonzero synchronizations for dynamic selection/declared/hand rows.
    flags = (active.to(torch.uint8) | ((active & (tgt >= 0)).to(torch.uint8) << 1)
             | ((active & model.sel_he[vi.clamp(min=0)]).to(torch.uint8) << 2)).cpu().numpy()
    active_np = np.flatnonzero(flags & 1)
    declared_np = np.flatnonzero(flags[active_np] & 2)
    he_np = np.flatnonzero(flags[active_np] & 4)
    ix, declared, he_rows = tensor(np.concatenate([active_np, declared_np, he_np])).split(
        [len(active_np), len(declared_np), len(he_np)])
    picks = torch.full((len(obs), 5), -1, dtype=torch.long, device=dev)
    if len(ix):
        # HandMasker reads ctx_host only to determine which straight tables to
        # include. Keep the original batch's modes, avoiding an extra device
        # to host index transfer and preserving the same legality calculation.
        masker = hs.HandMasker(hc[ix[declared]], tgt[ix[declared]], boss=True, ctx_host=hctx) if len(declared) else None
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            picks[ix] = greedy_picks(model, out[2][ix].float(), out[3][ix].float(), vi[ix], lo[ix], hi[ix],
                                      elig[ix], tuple(z[ix] for z in out[4]), out[5][ix].float(), he_rows, declared, masker)
    # The critic is evaluated in full precision. The diagnostic action
    # probabilities must be from the distribution that actually chose the move.
    with torch.autocast("cuda", torch.bfloat16, enabled=False):
        feat = None
        if features:
            feat = torch.cat([out[3][:, 0].float(), model.value(out[1]).float()[:, None], x[:, :48]], 1)
        win = torch.full((len(obs),), float("nan"), dtype=torch.float32, device=dev)
        leaves = np.flatnonzero(obs[:, shop] == 1) if critic is not None else ()
        if len(leaves):
            j = tensor(leaves).long()
            leaf_feat = torch.cat([out[3][j, 0].float(), model.value(out[1][j]).float()[:, None], x[j, :48]], 1)
            win[j] = critic.win(leaf_feat)
        lp = action_lp.cpu().numpy() if logp else None
    result = torch.cat([a[:, None].float(), picks.float(), win[:, None]], 1).cpu().numpy()
    return (result[:, 0].astype(np.int32), np.ascontiguousarray(result[:, 1:6], dtype=np.int32),
            result[:, 6].copy(), feat, lp)


def greedy_rollout(net, critic, obs, sel, mask, spec, hctx, *, shop, amp=True):
    """The labeling actor requests critic values only at shop arrivals."""
    return greedy_actor(net, obs, sel, mask, spec, hctx, critic=critic, shop=shop, amp=amp)[:3]
