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


@torch.no_grad()
def greedy_eval_step(model, x, mask, spec, hctx, hctx_np):
    """Return exact greedy action, card picks and value for evaluation."""
    if (type(getattr(model, 'enc', None)) is not CompactCPUEncoder
            or model.training or x.device.type != 'cpu' or x.dtype != torch.float32
            or mask.dtype != torch.bool):
        a, _, value, picks, _, _ = model.act(
            x, mask, spec, hctx, hctx_np, amp=False, pick_fn=model.pick_cards, greedy=True,
        )
        return a, picks, value
    from antezero_agent.models.hand_select import HandMasker
    out = model(x, extra=True)
    a = model.action_dist(out[0], out[3], mask)[0].argmax(1)
    vi = model.sel_vmap[a]
    lo, hi, elig = spec.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    hi = torch.where(vi >= 0, hi, torch.full_like(hi, -1))
    active = (vi >= 0) & (hi >= 0)
    if not active.any():
        picks = torch.full((x.shape[0], 5), -1, dtype=torch.long, device=x.device)
    else:
        tgt = torch.where(active, model.sel_ht[vi.clamp(min=0)], -1)
        masker = HandMasker(hctx, tgt, boss=True, ctx_host=hctx_np)
        picks, _, _ = model.pick_cards(
            out[2].float(), out[3].float(), vi, lo, hi, elig, hand_info=out[4],
            masker=masker, record=False, joker_h=out[5].float(), greedy=True,
        )
    return a, picks, model.value(out[1])
