"""Research-only adapter for one public native order table per root.

This does not enumerate candidates, choose actions, change legality or attach
anything to the actor. A later exact-native contract must bind the table.
"""

import torch
from antezero_agent.models.hand_select import MAX_HAND
from torch import nn

# Per proposal: delta mean useful score, delta clear probability, worst useful
# delta, normalized cash delta, delta immediate loss probability, useful std.
ORDER_FEATURES = 6


def _gather_best(features, match):
    """Best useful-score matched completion, plus an explicit known flag.

    `match` is [B,K,next_choices]; ties preserve the native table's order.
    No match is unknown, not zero predicted utility or an illegal action.
    """
    if features.shape[1] == 0:
        return features.new_zeros((len(features), match.shape[-1], features.shape[-1] + 1))
    rank = features[..., 0, None].masked_fill(~match, -torch.inf)
    best = rank.argmax(1)
    known = match.any(1)
    found = features.gather(1, best[..., None].expand(-1, -1, features.shape[-1]))
    found = torch.where(known[..., None], found, torch.zeros_like(found))
    return torch.cat([found, known[..., None].to(features.dtype)], -1)


def gate_features(features, valid):
    """One compact available-order feature row; no forced reorder."""
    return _gather_best(features, valid[..., None])[:, 0]


def prefix_features(proposals, features, valid, prefix):
    """[B,MAX_HAND+1,F+1] facts for each next pointer choice.

    `proposals` contains complete ordered original-slot prefixes padded -1.
    `prefix` is the actual previously chosen sequence, not a set mask. The
    candidate STOP gets the -1 completion; previous STOP never matches.
    Unrepresented choices stay legal and receive known=0.
    """
    step = prefix.shape[1]
    if step >= proposals.shape[2]:
        raise ValueError("prefix exceeds order pointer length")
    match = valid & (proposals[:, :, :step] == prefix[:, None]).all(-1) & (prefix >= 0).all(-1)[:, None]
    choices = proposals[:, :, step]
    choices = torch.where(choices == -1, MAX_HAND, choices)
    next_match = match[..., None] & (choices[..., None] == torch.arange(MAX_HAND + 1, device=proposals.device))
    return _gather_best(features, next_match)


class OrderProposalResidual(nn.Module):
    """Independent zero-init linear gate and ordered-pointer residuals."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(ORDER_FEATURES + 1, 1, bias=False)
        self.pick = nn.Linear(ORDER_FEATURES + 1, 1, bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.pick.weight)

    def gate_delta(self, features, valid):
        return self.gate(gate_features(features, valid)).squeeze(-1)

    def pick_delta(self, proposals, features, valid, prefix):
        return self.pick(prefix_features(proposals, features, valid, prefix)).squeeze(-1)
