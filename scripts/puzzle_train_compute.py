"""Loss-only teacher-forced pointer scoring; the published policy is unchanged."""
import torch
from antezero_agent.models import hand_select as hs
from torch.nn import functional as F


def pick_logprob(model, hand_h, ro, verb, hi, picks, hand_info, pmask, joker_h, extra=None, *, return_greedy=False):
    """The policy's log-probability for the exact recorded action and legal prefix masks.

    Use a batched matrix multiply rather than materializing [B,5,MAX_HAND,d],
    and omit entropy terms not used by the supervised loss.
    extra: (B, 5, cards + stop) added to the scores of the choices, if given.
    """
    B, dev = hand_h.shape[0], hand_h.device
    active = (verb >= 0) & (hi >= 0)
    v = verb.clamp(min=0)
    vh = ro[torch.arange(B, device=dev), v] if ro.dim() == 3 else ro
    q0 = model.sel_q(torch.cat([vh, model.sel_verb(v)], 1))
    tgt = torch.where(verb >= 0, model.sel_ht[v], -1)
    q0 = q0 + model.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
    is_joker = (verb == model.sel_verb_reorder_jokers)[:, None, None]
    items = torch.where(is_joker, F.pad(joker_h, (0, 0, 0, hs.MAX_HAND - joker_h.shape[1])), hand_h)
    keys = model.sel_k(items)
    is_card = active[:, None] & (picks >= 0)
    live = torch.cat([active[:, None], is_card[:, :-1]], 1)
    choice = torch.where(picks >= 0, picks, hs.MAX_HAND)
    cc = picks.clamp(0, hs.MAX_HAND - 1)
    chosen = torch.zeros(B, 5, hs.MAX_HAND, dtype=torch.bool, device=dev)
    chosen[:, 1:] = (F.one_hot(cc, hs.MAX_HAND).bool() & is_card[..., None])[:, :-1].cumsum(1) > 0
    picked = items.gather(1, cc[..., None].expand(-1, -1, items.shape[2])) * is_card[..., None]
    cond = torch.zeros_like(picked)
    cond[:, 1:] = picked[:, :-1].cumsum(1)
    q = q0[:, None, :] + model.sel_cond(cond)
    r_idx, s_idx, wild, need, ff_sc = model._prep_hand_info(hand_info)
    prep4 = (
        r_idx[:, None].expand(-1, 4, -1).reshape(B * 4, hs.MAX_HAND),
        s_idx[:, None].expand(-1, 4, -1).reshape(B * 4, hs.MAX_HAND),
        wild[:, None].expand(-1, 4, -1).reshape(B * 4, hs.MAX_HAND),
        need[:, None].expand(-1, 4).reshape(B * 4),
        ff_sc[:, None].expand(-1, 4).reshape(B * 4),
    )
    ht = torch.full((B, 5), 12, dtype=torch.long, device=dev)
    ht[:, 1:] = model._eval_hand(chosen[:, 1:].reshape(B * 4, hs.MAX_HAND), prep4).reshape(B, 4)
    q = q + model.hand_emb(ht) * ((verb >= 0) & model.sel_he[v])[:, None, None]
    # The CPU BMM is faster with certified gradient parity. On CUDA the
    # reduction-order change propagates through BF16 encoder backpropagation,
    # so retain the pinned reduction there, still omitting unused entropy.
    dot = (keys[:, None, :, :] * q[:, :, None, :]).sum(-1) if dev.type == "cuda" else torch.bmm(q, keys.transpose(1, 2))
    lg = torch.cat([dot, (q * model.sel_stop).sum(-1, keepdim=True)], -1)
    lg = lg.float() * model.d ** -0.5
    if extra is not None:
        lg = lg + extra
    allow = hs.unpack_allow(pmask)
    allow = torch.cat([allow[..., :hs.MAX_HAND], (allow[..., hs.MAX_HAND] | ~live)[..., None]], -1)
    lp_all = F.log_softmax(lg.masked_fill(~allow, -1e9), -1)
    lp = (lp_all.gather(2, choice[..., None]).squeeze(2) * live).sum(1)
    if return_greedy:
        return lp, ((lp_all.argmax(2) == choice) | ~live).all(1) & active
    return lp


def compact_observations(x):
    """FP16 storage plus exact FP32 columns wherever FP16 would lose a bit."""
    if x.dtype == torch.float16:
        return {"x": x, "x_cols": torch.empty(0, dtype=torch.long),
                "x_exact": torch.empty((len(x), 0), dtype=torch.float32)}
    x = x.float()
    half = x.half()
    precise = torch.zeros(x.shape[1], dtype=torch.bool)
    for a, b in zip(x.split(1024), half.split(1024), strict=True):
        precise |= (a.view(torch.int32) != b.float().view(torch.int32)).any(0)
    cols = torch.where(precise)[0]
    return {"x": half, "x_cols": cols, "x_exact": x.index_select(1, cols)}


def join_observations(parts):
    """Merge files without materializing the full precision observation bank."""
    packed = [p if "x_cols" in p else compact_observations(p["x"]) for p in parts]
    if len(packed) == 1:
        return {k: packed[0][k] for k in ("x", "x_cols", "x_exact")}
    cols = torch.unique(torch.cat([p["x_cols"] for p in packed]), sorted=True)
    exact = []
    for p in packed:
        a = p["x"].index_select(1, cols).float()
        a.index_copy_(1, torch.searchsorted(cols, p["x_cols"]), p["x_exact"])
        exact.append(a)
    return {"x": torch.cat([p["x"] for p in packed]), "x_cols": cols, "x_exact": torch.cat(exact)}


def observation_rows(data, rows, device="cpu", columns=None):
    """Restore exact FP32 input after transferring only compact rows to device."""
    x = data["x"].index_select(0, rows).to(device).float()
    if "x_cols" in data and data["x_cols"].numel():
        cols = data["x_cols"].to(device) if columns is None else columns
        x.index_copy_(1, cols, data["x_exact"].index_select(0, rows).to(device))
    return x
