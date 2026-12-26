"""A policy that is given what can be computed: play scores, clear chances, what each item does for the build.

RESEARCH ONLY: new inputs are a new observation contract. The added layers start at zero, so a policy with
them is exactly the old one until training finds a use for them.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from antezero_agent.models import hand_select as hs
from puzzle_gpu_backend import PackedEncoder
from puzzle_rollout_compute import host_token_lengths
from torch import nn

GLOB, FOOL, ROWS, COLS, PLAYS = (
    34,
    32,
    78,
    4,
    64,
)  # column FOOL of the whole-game values is an id: what The Fool would copy
GROUPS = (("hand", 24), ("jokers", 20), ("consumables", 10), ("shop", 8), ("vouchers", 4), ("boosters", 4), ("pack", 8))


N_STEP = 10


def step_features(chosen, forced, plays, share, clear, play, toss):
    """What each next card, or stopping, leads to after `chosen` (B, P, 24): (B, P, 25, N_STEP).

    For a play: its score if it is played now, and the best one that can still be reached.
    For a discard: the best play among the cards that stay.
    """
    bit = 2 ** torch.arange(hs.MAX_HAND + 1, device=chosen.device, dtype=torch.int32)
    bit[-1] = 0  # stop adds no card
    have = (chosen.int() * bit[:-1]).sum(-1).int()
    then = (have[..., None] | bit)[..., None]                       # B, P, 25, 1
    m, real = plays[:, None, None, :], (plays >= 0)[:, None, None, :]
    full = then | forced[:, None, None, None]

    def best(on, value):
        return torch.where(on & real, value[:, None, None, :], 0.0).amax(-1)

    now, reach, stay = m == full, (m & full) == full, (m & then) == 0
    s0, c0, s1, c1 = best(now, share), best(now, clear), best(reach, share), best(reach, clear)
    s1, c1 = torch.cat([s1[..., :-1], s0[..., -1:]], -1), torch.cat([c1[..., :-1], c0[..., -1:]], -1)
    f = torch.stack([s0, c0, s1, c1, s0 - s0[..., -1:], c0 - c0[..., -1:], s1 - s1.amax(-1, True), c1 - c1.amax(-1, True)], -1)
    g = torch.stack([best(stay, share), best(stay, clear)], -1)
    return torch.cat([f * play[:, None, None, None], g * toss[:, None, None, None]], -1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def macro(a, p):
    return int(a), tuple(int(s) for s in p)


def canonical(m):
    a, p = m
    return ("PLAY" if ACTIONS[a].startswith("PLAY") else ACTIONS[a], tuple(p))


def allowed(a, picks, mask, spec, vmap):
    if not mask[a] or len(picks) > 5 or len(set(picks)) != len(picks) or any(p < 0 or p >= 24 for p in picks):
        return False
    vi = vmap[a]
    if vi < 0 or spec[vi, 1] < 0:
        return not picks
    lo, hi, bits = map(int, spec[vi])
    return lo <= len(picks) <= hi and all(bits & (1 << p) for p in picks)


def zero_last(*layers):
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class Computed(nn.Module):
    def __init__(self, d, width=128):
        super().__init__()
        self.glob = zero_last(nn.Linear(GLOB, width), nn.GELU(), nn.Linear(width, d))
        self.fool = nn.Embedding(64, d)
        nn.init.zeros_(self.fool.weight)
        self.item = zero_last(nn.Linear(COLS + len(GROUPS), width), nn.GELU(), nn.Linear(width, d))
        self.pick = zero_last(nn.Linear(N_STEP + GLOB, 64), nn.GELU(), nn.Linear(64, 1))
        kind = torch.cat([torch.full((n,), k) for k, (_, n) in enumerate(GROUPS)])
        self.register_buffer("kind", nn.functional.one_hot(kind, len(GROUPS)).float(), persistent=False)

    def tokens(self, seq, present, c):
        """Adds to the policy's input tokens: 1 is the whole-game token, cards follow from 4 in packed order."""
        with torch.autocast("cuda", enabled=False):
            item = self.item(torch.cat([c["items"], self.kind.expand(len(present), -1, -1)], -1))
            item = item * (c["items"][..., 3] > 0)[..., None]
            at = (3 + present.long().cumsum(1)).clamp(max=seq.shape[1] - 1)
            add = torch.zeros(seq.shape, device=seq.device).scatter_add(
                1, at[..., None].expand_as(item), item * present[..., None]
            )
            add[:, 1] = add[:, 1] + self.glob(c["glob"]) + self.fool(c["fool"])
            if hasattr(self, "history"):
                add[:, 1] = add[:, 1] + self.history(c["public_history"])
        return seq + add

    def step(self, c, r, chosen, play, toss):
        """(R, P, 25) terms for the next pick after `chosen` (R, P, 24) at rows r."""
        f = step_features(chosen, c["forced"][r], c["plays"][r], c["values"][r, :, 0], c["values"][r, :, 1], play, toss)
        g = c["glob"][r][:, None, None].expand(*f.shape[:3], -1)
        logits = self.pick(torch.cat([f, g], -1)).squeeze(-1)
        return logits * (play + toss)[:, None, None]


class WithTokens(PackedEncoder):
    def __init__(self, encoder, add):
        super().__init__(encoder)
        self.add = add

    def forward(self, x, src_key_padding_mask):
        return super().forward(self.add(x) if self.add is not None else x, src_key_padding_mask)


def forward(m, x, obs, c, amp=True):
    """The policy's outputs; c: the computed inputs, not used by a policy without the added layers."""
    comp, stock, length = getattr(m, "computed", None), m.enc, 0
    lens = host_token_lengths(m, obs)
    length = int(lens.max())
    add = None
    if comp is not None:
        f = x[:, m.card_off : m.card_off + m.card_rows * m.cf].reshape(len(x), m.card_rows, m.cf)
        add = lambda seq: comp.tokens(seq, f[..., 0] > 0, c)  # noqa: E731
    m.enc = enc = WithTokens(stock, add)
    enc.configure(lens, length, x.device)
    try:
        with torch.autocast("cuda", torch.bfloat16, enabled=amp and not getattr(m, "eval_fp32", False)):
            out = m._rows(x, True, length)
        return out
    finally:
        m.enc = stock


def is_kind(m, act):
    if not hasattr(m, "_kinds"):
        names = m.actions
        m._kinds = (torch.tensor([n.startswith("PLAY") for n in names]), torch.tensor([n == "DISCARD" for n in names]))
    return tuple(k.to(act.device)[act].float() for k in m._kinds)
