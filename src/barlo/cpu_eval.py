"""CPU FP32 evaluation-only encoder packing for the pinned Policy backend.

Padded keys are masked in every layer; all remaining projections, norms and
MLPs are token-local. Keep the original attention layout/mask, compact only
real-token linear/normalization work. This is not a training/runtime format.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_LAYER_SHA = '1feec512e2008273c442dddb2d3fa5f71ece3cc4d182a83081d48459bae6a636'
_POLICY_SHA = 'e2f0a4143a0895581be2f422019c3aeb07661b4800ecc22bb321190c3fe2b1f1'

class CompactCPUEncoder(nn.Module):
    """Share the original parameter modules; no weights or names are copied."""
    def __init__(self, encoder):
        super().__init__()
        self.layers = encoder.layers
        self.eval()

    def _stock(self, x, pad):
        for layer in self.layers:
            x = layer(x, pad)
        return x

    def forward(self, x, src_key_padding_mask):
        pad = src_key_padding_mask
        if (self.training or torch.is_grad_enabled() or x.device.type != 'cpu'
                or x.dtype != torch.float32 or x.shape[0] <= 1
                or pad.dtype != torch.bool or not bool(pad.any())):
            return self._stock(x, pad)
        B, L, D = x.shape
        keep = ~pad
        ix = torch.nonzero(keep.reshape(-1), as_tuple=False).flatten()
        z = x.reshape(B * L, D).index_select(0, ix)
        attn_mask = keep[:, None, None, :]
        for layer in self.layers:
            attn = layer.self_attn
            h, dh = attn.h, attn.dh
            qkv = F.linear(layer.norm1(z), attn.in_proj_weight, attn.in_proj_bias)
            padded = qkv.new_zeros(B * L, 3 * D)
            padded.index_copy_(0, ix, qkv)
            q, k, v = padded.view(B, L, 3, h, dh).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            o = o.transpose(1, 2).reshape(B * L, D).index_select(0, ix)
            z = z + attn.out_proj(o)
            z = z + layer.linear2(F.relu(layer.linear1(layer.norm2(z))))
        padded = z.new_zeros(B * L, D)
        padded.index_copy_(0, ix, z)
        return padded.view(B, L, D)

def enable_cpu_eval_compaction(model, device):
    """Optimize a local frozen evaluation model; unknown backends stay stock."""
    if device.type != 'cpu' or model.training:
        return False
    try:
        from antezero_agent.models.layers import FastEncoder, FastEncoderLayer, FastSelfAttention
        from antezero_agent.models.policy import Policy
        def source_sha(obj):
            return hashlib.sha256(Path(inspect.getsourcefile(obj)).read_text(encoding='utf-8').encode()).hexdigest()
        if source_sha(Policy) != _POLICY_SHA or source_sha(FastEncoder) != _LAYER_SHA:
            return False
        if type(model) is not Policy or type(model.enc) is not FastEncoder:
            return False
        if any(type(layer) is not FastEncoderLayer or type(layer.self_attn) is not FastSelfAttention for layer in model.enc.layers):
            return False
        if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
            return False
    except (ImportError, OSError, TypeError, AttributeError):
        return False
    original = model.enc
    wrapped = CompactCPUEncoder(original)
    if list(original.state_dict()) != list(wrapped.state_dict()):
        return False
    if any(a is not b for a, b in zip(original.parameters(), wrapped.parameters())):
        return False
    model.enc = wrapped
    return True


def _greedy_action_log_probs(model, logits, readout, mask):
    """Pinned Policy.action_dist without the unused entropy calculation."""
    if readout.dim() == 3:
        readout = readout[:, 0]
    jm = mask & model.jmove_mask
    other = mask & ~model.jmove_mask
    gate = model.jmove_gate(readout).float().masked_fill(~jm.any(1, keepdim=True), -1e9)
    top = F.log_softmax(torch.cat([logits.float().masked_fill(~other, -1e9), gate], 1), -1)
    sub = F.log_softmax(logits.float().masked_fill(~jm, -1e9), -1)
    return torch.where(model.jmove_mask, top[:, -1:] + sub, top[:, :-1]).masked_fill(~mask, -1e9)


def _greedy_picker(model, hand_h, readout, verb, lo, hi, elig, hand_info, masker, joker_h):
    """Pinned greedy picker recurrence: only indices, not training statistics."""
    from antezero_agent.models.policy import MAX_HAND

    n, dev = hand_h.shape[0], hand_h.device
    vh = readout[torch.arange(n, device=dev), verb] if readout.dim() == 3 else readout
    q0 = model.sel_q(torch.cat([vh, model.sel_verb(verb)], 1))
    tgt = model.sel_ht[verb]
    q0 = q0 + model.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
    is_joker = (verb == model.sel_verb_reorder_jokers)[:, None, None]
    items = torch.where(is_joker, F.pad(joker_h, (0, 0, 0, MAX_HAND - joker_h.shape[1])), hand_h)
    keys = model.sel_k(items)
    ok = ((elig[:, None] >> torch.arange(MAX_HAND, device=dev)) & 1).bool()
    use_he = model.sel_he[verb]
    prep = model._prep_hand_info(hand_info) if hand_info is not None and use_he.any() else None
    chosen = torch.zeros(n, MAX_HAND, dtype=torch.bool, device=dev)
    count = torch.zeros(n, dtype=torch.long, device=dev)
    cond = torch.zeros_like(q0)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    picks = torch.full((n, 5), -1, dtype=torch.long, device=dev)
    for k in range(5):
        if done.all():
            break
        q = q0 + model.sel_cond(cond)
        if prep is not None:
            he = model.hand_emb.weight[12] if k == 0 else model.hand_emb(model._eval_hand(chosen, prep))
            q = q + he * use_he[:, None]
        logits = torch.cat([(keys * q[:, None, :]).sum(-1), (q * model.sel_stop).sum(-1, keepdim=True)], 1).float() * model.d**-.5
        allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], 1)
        if masker is not None:
            card_ok, stop_ok = masker.card_stop(chosen)
            allow = torch.where(masker.active[:, None], torch.cat([card_ok, stop_ok[:, None]], 1), allow)
        allow[:, MAX_HAND] |= done | ~allow[:, :MAX_HAND].any(1)
        # Match the stock log-softmax/argmax, including floating-point ties.
        c = F.log_softmax(logits.masked_fill(~allow, -1e9), -1).argmax(1)
        card = ~done & (c < MAX_HAND)
        picks[:, k] = torch.where(card, c, -1)
        if k < 4:
            cc = c.clamp(max=MAX_HAND - 1)
            chosen |= F.one_hot(cc, MAX_HAND).bool() & card[:, None]
            count += card.long()
            cond = cond + items.gather(1, cc[:, None, None].expand(-1, 1, items.shape[2])).squeeze(1) * card[:, None]
            done |= c == MAX_HAND
    return picks


@torch.no_grad()
def greedy_eval_step(model, x, mask, spec, hctx, hctx_np):
    """Return greedy action, card picks and value for pinned CPU evaluation."""
    if (type(getattr(model, 'enc', None)) is not CompactCPUEncoder
            or model.training or x.device.type != 'cpu' or x.dtype != torch.float32
            or mask.dtype != torch.bool or torch.is_autocast_enabled('cpu')):
        a, _, value, picks, _, _ = model.act(
            x, mask, spec, hctx, hctx_np, amp=False, pick_fn=model.pick_cards, greedy=True,
        )
        return a, picks, value
    from antezero_agent.models.hand_select import HandMasker

    out = model(x, extra=True)
    a = _greedy_action_log_probs(model, out[0], out[3], mask).argmax(1)
    vi = model.sel_vmap[a]
    lo, hi, elig = spec.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    active = (vi >= 0) & (hi >= 0)
    picks = torch.full((x.shape[0], 5), -1, dtype=torch.long, device=x.device)
    if active.any():
        ids = torch.nonzero(active).flatten()
        all_active = len(ids) == len(a)

        def take(tensor):
            return tensor if all_active else tensor.index_select(0, ids)

        vi, lo, hi, elig = map(take, (vi, lo, hi, elig))
        tgt = model.sel_ht[vi]
        ctx = hctx_np if all_active or hctx_np is None else hctx_np[ids.numpy()]
        masker = HandMasker(take(hctx), tgt, boss=True, ctx_host=ctx) if tgt.ge(0).any() else None
        hand_info = tuple(take(v) for v in out[4])
        selected = _greedy_picker(
            model, take(out[2]).float(), take(out[3]).float(), vi, lo, hi, elig,
            hand_info, masker, take(out[5]).float(),
        )
        picks[ids] = selected
    return a, picks, model.value(out[1])
