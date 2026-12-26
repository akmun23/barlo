"""Ordered pointer prefix representation for a fresh successor actor.

Each selected physical *public slot* retains its ordinal, even when two card
embeddings coincide. A cheap position-weighted token summary adds card/order
interaction without another d×d projection or recurrent network. No physical
hidden identity or actual future is ever an input.
"""

import torch
from torch import nn

KIND = "public-slot-ordinal-weighted-v1"


class OrderedPrefix(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        if type(d) is not int or type(width) is not int or min(d, width) <= 0:
            raise ValueError("invalid ordered prefix width")
        self.width = width
        # Distinct position coefficients initially; no forced prefix symmetry.
        self.position = nn.Parameter(torch.linspace(0.125, 1.0, width)[:, None].repeat(1, d))
        self.ordinal = nn.Linear(width, d, bias=False)
        nn.init.normal_(self.ordinal.weight, std=width ** -0.5)

    def start(self, query):
        return torch.zeros_like(query), query.new_zeros((len(query), self.width))

    def summary(self, state):
        weighted, ordinal = state
        return weighted + self.ordinal(ordinal / self.width)

    def add(self, state, token, selected_slot_mask, step):
        """Use the already checked native pointer choice; STOP has zero mask."""
        weighted, ordinal = state
        take = selected_slot_mask.any(1, keepdim=True)
        return (weighted + token * self.position[step] * take,
                ordinal + selected_slot_mask.to(ordinal.dtype) * (step + 1))
