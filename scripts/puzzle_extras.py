"""Public score-preview features for the computed policy."""
import torch
from antezero_agent.models import hand_select as hs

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
