"""Shared action probabilities, token lengths and replay grouping."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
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
    """Tokens of every row, by the model's own rule, on the native CPU rows."""
    return model.row_lens(torch.from_numpy(np.ascontiguousarray(obs))).numpy()


def _count(script):
    return sum(bool(line.split('#')[0].strip()) for line in script.splitlines()) - 1


def _prefix(short, long):
    # Never match a partially written action (for instance `play 1` vs `play 10`).
    return long.startswith(short) and (len(short) == len(long) or short.endswith('\n')
                                      or long[len(short)] == '\n')


def checkpoint_plan(records):
    """Return longest scripts with their exact action counts and original record indices.

    Sharing the initial seed is not enough: two played branches can diverge.
    Partition every group by verified full-script prefixes.
    """
    groups = defaultdict(list)
    for i, record in enumerate(records):
        script = record['script']
        header = next((line for line in script.splitlines() if line.split('#')[0].strip()), '')
        groups[header].append((i, script, _count(script)))
    for entries in groups.values():
        branches = []
        for i, script, count in sorted(entries, key=lambda x: -len(x[1])):
            if count < 0:
                raise ValueError('record has no seed header')
            for longest, requests in branches:
                if _prefix(script, longest):
                    requests.append((i, count))
                    break
            else:
                branches.append((script, [(i, count)]))
        yield from branches
