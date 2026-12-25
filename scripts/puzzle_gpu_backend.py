"""The unchanged policy with its encoder run on real tokens only.

Projections and feed-forward layers skip padding; attention stays PyTorch's
batched kernel. Full precision gives the stock decisions exactly, BF16 differs
from full precision as much as the stock encoder's own BF16 does.
"""
from __future__ import annotations

import numpy as np
import torch
from puzzle_rollout_compute import host_token_lengths
from torch import nn
from torch.nn import functional as F


class PackedEncoder(nn.Module):
    """Only real tokens execute the QKV projections and the feed-forward block."""

    def __init__(self, encoder):
        super().__init__()
        self.layers = encoder.layers  # original modules and parameter names
        self.real = None

    def configure(self, lens, length, dev):
        lens = np.asarray(lens)
        if np.any((lens < 1) | (lens > length)):
            raise ValueError("invalid ragged token lengths")
        self.real = torch.from_numpy(np.flatnonzero((np.arange(length)[None] < lens[:, None]).reshape(-1))).to(dev)

    def forward(self, x, src_key_padding_mask):
        b, length, d = x.shape
        z = x.reshape(b * length, d).index_select(0, self.real)
        for layer in self.layers:
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(z), attn.in_proj_weight, attn.in_proj_bias).view(-1, 3, attn.h, attn.dh)
            full = qkv.new_zeros(b * length, 3, attn.h, attn.dh).index_copy(0, self.real, qkv)
            q, k, v = full.view(b, length, 3, attn.h, attn.dh).permute(2, 0, 3, 1, 4)
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=~src_key_padding_mask[:, None, None, :])
            z = z + attn.out_proj(att.transpose(1, 2).reshape(b * length, d).index_select(0, self.real))
            z = z + layer.linear2(F.relu(layer.linear1(layer.norm2(z))))
        # The policy never reads absent slots.
        return z.new_zeros(b * length, d).index_copy(0, self.real, z).view(b, length, d)


def token_lengths(model, x):
    """Real tokens of every row of an observation bank."""
    return torch.from_numpy(np.concatenate([host_token_lengths(model, z.numpy()) for z in x.split(1024)]))


def packed_forward(model, x, lens):
    """model(x, extra=True), given the rows' token lengths."""
    stock, packed, length = model.enc, PackedEncoder(model.enc), int(lens.max())
    packed.configure(lens, length, x.device)
    model.enc = packed
    try:
        return model._rows(x, True, length)
    finally:
        model.enc = stock
