"""A policy that is given what can be computed: play scores, clear chances, what each item does for the build.

RESEARCH ONLY: new inputs are a new observation contract. The added layers start at zero, so a policy with
them is exactly the old one until training finds a use for them.
"""

import numpy as np
import torch
from antezero_agent.models import _make
from antezero_agent.models import hand_select as hs
from order_proposal_features import action_delta, pack_table
from puzzle_extras import N_STEP, step_features
from puzzle_gpu_backend import PackedEncoder
from puzzle_rollout_compute import action_logp, host_token_lengths
from torch import nn

GLOB, FOOL, ROWS, COLS, PLAYS = (
    34,
    32,
    78,
    4,
    64,
)  # column FOOL of the whole-game values is an id: what The Fool would copy
GROUPS = (("hand", 24), ("jokers", 20), ("consumables", 10), ("shop", 8), ("vouchers", 4), ("boosters", 4), ("pack", 8))

DIRECT_NATIVE_SHA = "975f01dfd8c013e2a0408d759c12938674844b4e1dfff1fe8dbe545d05b0fb01"
DIRECT_PATCH_SHA = "b1a64d35ecad5679024c88f3611f9eae729fb4717bdc2fb9ef7c98cac5f5aba1"
DIRECT_CONTRACT = "research-direct-scoring-v18-unpublished"
RESIDUAL_CONTRACT = "research-action-residual-v18-unpublished"
RESEARCH_CONTRACTS = (DIRECT_CONTRACT, RESIDUAL_CONTRACT)
# V18 Stone hidden-rank observation/scoring defect; do not train or evaluate adapters.
DIRECT_NATIVE_QUALIFIED = False


def require_direct_native():
    if not DIRECT_NATIVE_QUALIFIED:
        raise ValueError("direct scoring native quarantined pending public-state correction")
    from pathlib import Path

    from label_journal import require_clean_native, sha

    require_clean_native(DIRECT_NATIVE_SHA)
    if sha(Path("patches/antezero-direct-scoring-v16.patch")) != DIRECT_PATCH_SHA:
        raise ValueError("qualified direct scoring source patch changed")


DIRECT_GLOB, DIRECT_ITEM = 61, 4
DIRECT_SIZE = DIRECT_GLOB + ROWS * DIRECT_ITEM


class DirectScoring(nn.Module):
    """Zero-initialized research-only native sidecar; no released schema change."""

    def __init__(self, d):
        super().__init__()
        self.glob = nn.Linear(DIRECT_GLOB, d, bias=False)
        self.item = nn.Linear(DIRECT_ITEM, d, bias=False)
        nn.init.zeros_(self.glob.weight)
        nn.init.zeros_(self.item.weight)

    def forward(self, data):
        return self.glob(data[:, :DIRECT_GLOB]), self.item(data[:, DIRECT_GLOB:].reshape(-1, ROWS, DIRECT_ITEM))


PUBLIC_HISTORY_CONTRACT = "research-public-history-v1-dormant"
TAG_CONTEXT_SIZE, HISTORY_CONTEXT_SIZE, DISCARD_CONTEXT_SIZE = 96, 48, 53
PUBLIC_HISTORY_SIZE = TAG_CONTEXT_SIZE + HISTORY_CONTEXT_SIZE + DISCARD_CONTEXT_SIZE + 3


class PublicHistoryAdapter(nn.Module):
    """Add remembered public context to the global actor token; exact zero start."""

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(PUBLIC_HISTORY_SIZE, d, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, data):
        return self.proj(data)


def public_history_inputs(core, lanes, history_known):
    """Explicit source receipt decides whether remembered history is trustworthy.

    Fresh native games or full recorded script replay may be marked known;
    arbitrary external dumps may not. Offered tags remain independently visible.
    No unqualified model loader or default collection path consumes this schema.
    """
    lanes = list(map(int, lanes))
    known = np.broadcast_to(np.asarray(history_known, dtype=bool), (len(lanes),))
    tags = np.asarray(core.tag_contexts(lanes), dtype=np.float32).reshape(len(lanes), TAG_CONTEXT_SIZE)
    history = np.zeros((len(lanes), HISTORY_CONTEXT_SIZE), np.float32)
    if known.any():
        ids = np.flatnonzero(known)
        history[ids] = np.asarray(
            core.public_history_contexts_v1([lanes[i] for i in ids]), dtype=np.float32
        ).reshape(len(ids), HISTORY_CONTEXT_SIZE)
    discards = np.asarray(core.public_discard_contexts_v1(lanes), dtype=np.float32).reshape(len(lanes), DISCARD_CONTEXT_SIZE)
    if not (np.isfinite(tags).all() and np.isfinite(history).all() and np.isfinite(discards).all()):
        raise ValueError("nonfinite public history context")
    return np.concatenate(
        [tags, history, discards, np.ones((len(lanes), 1), np.float32), known[:, None].astype(np.float32),
         np.ones((len(lanes), 1), np.float32)], axis=1
    )


class ActionResidual(nn.Module):
    """Direct public pointer/PLAY-vs-DISCARD adjustment; exact zero baseline."""

    def __init__(self):
        super().__init__()
        self.pick = nn.Linear(N_STEP, 1, bias=False)
        self.play = nn.Linear(8, 1, bias=False)
        nn.init.zeros_(self.pick.weight)
        nn.init.zeros_(self.play.weight)

    def action_logits(self, model, obs, c):
        g = c["glob"]
        hands_discards = model.part(obs, "scalars")[:, 0, 13:15].float() / 5.0
        contrast = self.play(torch.cat([g[:, 1:7], hands_discards], -1)) * g[:, :1]
        if not hasattr(model, "_kinds"):
            model._kinds = (
                torch.tensor([n.startswith("PLAY") for n in model.actions]),
                torch.tensor([n == "DISCARD" for n in model.actions]),
            )
        p, d = (k.to(obs.device).float() for k in model._kinds)
        return contrast * (p - d) * 0.5


def research_adapter(model, contract):
    if contract == DIRECT_CONTRACT:
        model.computed.direct = DirectScoring(model.d)
    elif contract == RESIDUAL_CONTRACT:
        model.computed.residual = ActionResidual()
    else:
        raise ValueError("unsupported research adapter")


def adapter_shapes(contract, d):
    if contract == DIRECT_CONTRACT:
        return {"computed.direct.glob.weight": (d, DIRECT_GLOB), "computed.direct.item.weight": (d, DIRECT_ITEM)}
    if contract == RESIDUAL_CONTRACT:
        return {"computed.residual.pick.weight": (1, N_STEP), "computed.residual.play.weight": (1, 8)}
    raise ValueError("unsupported research adapter")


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
            direct_glob = None
            if hasattr(self, "direct"):
                direct_glob, direct_items = self.direct(c["direct"])
                item = item + direct_items
            at = (3 + present.long().cumsum(1)).clamp(max=seq.shape[1] - 1)
            add = torch.zeros(seq.shape, device=seq.device).scatter_add(
                1, at[..., None].expand_as(item), item * present[..., None]
            )
            add[:, 1] = add[:, 1] + self.glob(c["glob"]) + self.fool(c["fool"])
            if direct_glob is not None:
                add[:, 1] = add[:, 1] + direct_glob
            if hasattr(self, "history"):
                add[:, 1] = add[:, 1] + self.history(c["public_history"])
        return seq + add

    def step(self, c, r, chosen, play, toss):
        """(R, P, 25) terms for the next pick after `chosen` (R, P, 24) at rows r."""
        f = step_features(chosen, c["forced"][r], c["plays"][r], c["values"][r, :, 0], c["values"][r, :, 1], play, toss)
        g = c["glob"][r][:, None, None].expand(*f.shape[:3], -1)
        logits = self.pick(torch.cat([f, g], -1)).squeeze(-1)
        if hasattr(self, "residual"):
            logits = logits + self.residual.pick(f).squeeze(-1)
        return logits * (play + toss)[:, None, None]


class WithTokens(PackedEncoder):
    def __init__(self, encoder, add):
        super().__init__(encoder)
        self.add = add

    def forward(self, x, src_key_padding_mask):
        return super().forward(self.add(x) if self.add is not None else x, src_key_padding_mask)


def direct_checkpoint_contract(contract=DIRECT_CONTRACT):
    from label_journal import CLEAN_NATIVE

    if contract not in RESEARCH_CONTRACTS:
        raise ValueError("unsupported research adapter")
    return dict(
        version=contract,
        required_native=DIRECT_NATIVE_SHA,
        label_native=CLEAN_NATIVE,
        input_size=DIRECT_SIZE if contract == DIRECT_CONTRACT else N_STEP + 8,
        patch_sha=DIRECT_PATCH_SHA,
        published=False,
    )


def load_policy(path, groups, dev="cpu", *, direct=False):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "public_history_contract" in ck or any(k.startswith("computed.history.") for k in ck["model"]):
        raise ValueError("dormant public history contract requires independent qualification")
    if direct:
        require_direct_native()
        from pathlib import Path

        import antezero_sim
        from label_journal import sha

        if sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))) != DIRECT_NATIVE_SHA:
            raise ValueError("direct scorer requires exact isolated native wheel")
        contract = ck.get("direct_scoring_contract", {}).get("version")
        if contract not in RESEARCH_CONTRACTS or ck.get("direct_scoring_contract") != direct_checkpoint_contract(
            contract
        ):
            raise ValueError("unqualified direct-scoring tensor contract")
    elif "direct_scoring_contract" in ck:
        raise ValueError("direct-scoring checkpoint requires isolated research evaluator")
    m = _make(ck["config"], groups)
    if any(k.startswith("computed.") for k in ck["model"]):
        m.computed = Computed(m.d)
        if direct:
            research_adapter(m, contract)
    m.load_state_dict(ck["model"])
    return m.float().to(dev), ck["config"]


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
        if comp is not None and hasattr(comp, "residual"):
            out = (out[0] + comp.residual.action_logits(m, x, c), *out[1:])
        if comp is not None and hasattr(comp, "order_proposal"):
            out = (out[0] + action_delta(m, c), *out[1:])
        return out
    finally:
        m.enc = stock


def on_device(dev, comp, hctx):
    history = None
    if len(comp) == 5 and comp[-1].shape == (len(comp[0]), PUBLIC_HISTORY_SIZE):
        history, comp = comp[-1], comp[:4]
        if history.dtype != np.float32 or not np.isfinite(history).all():
            raise ValueError("invalid public history sidecar")
    c = {
        k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True)
        for k, v in zip(("glob", "items", "plays", "values"), comp)
    }
    if len(comp) not in (4, 5, 7, 8):
        raise ValueError("unknown computed tensor contract")
    if len(comp) in (7, 8):
        from order_proposal_features import ORDER_FEATURES, ORDER_PICKS, ORDER_PROPOSALS

        q, f, v = map(np.ascontiguousarray, comp[-3:])
        shape = (len(comp[0]), ORDER_PROPOSALS)
        if (
            q.shape != (*shape, ORDER_PICKS) or f.shape != (*shape, ORDER_FEATURES) or v.shape != shape
            or q.dtype != np.int32 or f.dtype != np.float32 or v.dtype != np.bool_
        ):
            raise ValueError("order proposal tensor shape or dtype mismatch")
        c["order"] = tuple(torch.from_numpy(a).to(dev, non_blocking=True) for a in (q, f, v))
    if len(comp) in (5, 8):
        direct = np.ascontiguousarray(comp[4])
        if direct.shape != (len(comp[0]), DIRECT_SIZE):
            raise ValueError("direct scoring sidecar shape mismatch")
        c["direct"] = torch.from_numpy(direct).to(dev, non_blocking=True)
    if history is not None:
        c["public_history"] = torch.from_numpy(np.ascontiguousarray(history)).to(dev, non_blocking=True)
    c["fool"] = c["glob"][:, FOOL].long()
    if c["glob"].device.type == "cpu":
        c["glob"] = c["glob"].clone()
    c["glob"][:, FOOL] = 0
    bits = ((np.asarray(hctx)[:, :24] >> 9) & 1) << np.arange(24)
    c["forced"] = torch.from_numpy(bits.sum(1).astype(np.int32)).to(dev)
    return c


class Buffers:
    """The computed inputs of a vector environment, refreshed for the lanes in play."""

    def __init__(self, core, n, direct=False, order=False, history_known=None):
        self.core = core
        self.order = order
        if history_known is not None and (direct or order):
            raise ValueError("public history is an isolated successor contract")
        self.history_known = history_known
        self.n = n
        self.all = (
            np.zeros((n, GLOB), np.float32),
            np.zeros((n, ROWS, COLS), np.float32),
            np.zeros((n, PLAYS), np.int32),
            np.zeros((n, PLAYS, 2), np.float32),
        )
        if direct:
            self.all += (np.zeros((n, DIRECT_SIZE), np.float32),)

    def rows(self, live, on):
        if not self.order:
            self.core.computed(live, *self.all)
            rows = [z[on] for z in self.all]
            if self.history_known is not None:
                lanes = np.arange(self.n)[on]
                if not np.asarray(live)[lanes].all():
                    raise ValueError("public history requested for inactive lane")
                known = np.broadcast_to(np.asarray(self.history_known, dtype=bool), (self.n,))[lanes]
                rows.append(public_history_inputs(self.core, lanes, known))
            return rows
        table = self.core.computed(live, *self.all, include_order=True)
        if table is None or len(table) != len(live):
            raise ValueError("native order proposal table unavailable")
        return [z[on] for z in self.all] + [z[on] for z in pack_table(table)]


@torch.no_grad()
def greedy(models, dev, obs, sel, mask, spec, hctx, comp, weights=None):
    """The best action and cards by the (weighted) mean log-probability of one or more policies."""
    T = lambda z: torch.from_numpy(np.ascontiguousarray(z)).to(dev)  # noqa: E731
    x, legal, c, w = (
        T(np.concatenate([obs, sel], 1)),
        T(mask).bool(),
        on_device(dev, comp, hctx),
        weights or [1 / len(models)] * len(models),
    )
    outs = [forward(m, x, obs, c) for m in models]
    with torch.autocast("cuda", enabled=False):
        a = sum(k * action_logp(m, o[0], o[3].float(), legal) for k, m, o in zip(w, models, outs)).argmax(1)
        m = models[0]
        vi = m.sel_vmap[a]
        lo, hi, el = T(spec).long().gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        picks = torch.full((len(obs), 5), -1, dtype=torch.long, device=dev)
        r = torch.where((vi >= 0) & (hi >= 0))[0]
        if len(r):
            picks[r] = choose(models, w, outs, c, r, a[r], vi[r], lo[r], hi[r], el[r], T(hctx).long()[r], hctx)
    return a.cpu().numpy().astype(np.int32), picks.cpu().numpy().astype(np.int32)


def is_kind(m, act):
    if not hasattr(m, "_kinds"):
        names = m.actions
        m._kinds = (torch.tensor([n.startswith("PLAY") for n in names]), torch.tensor([n == "DISCARD" for n in names]))
    return tuple(k.to(act.device)[act].float() for k in m._kinds)


def choose(models, w, outs, c, r, act, vi, lo, hi, el, hc, hctx, order=None, free=None, sample=False):
    """Card by card, the most likely legal choice.

    With order (N, 5; -1 after the last card): takes those cards instead, and returns the log-probability of
    doing so, with gradients. Where free, they are a set: each step counts the probability of any card still
    missing from it, so nothing is learnt about an order that does not matter. The entropy of the steps is
    returned with it. With sample: draws the cards, and returns them with their log-probability.
    """
    n, dev = len(r), r.device
    m0 = models[0]
    masker = hs.HandMasker(hc, m0.sel_ht[vi], boss=True, ctx_host=hctx)
    play, toss = is_kind(m0, act)
    st = []
    for m, o in zip(models, outs):
        hand, ro, jok = o[2][r].float(), o[3][r].float(), o[5][r].float()
        vh = ro[torch.arange(n, device=dev), vi] if ro.dim() == 3 else ro
        q0, t = m.sel_q(torch.cat([vh, m.sel_verb(vi)], 1)), m.sel_ht[vi]
        q0 = q0 + m.hand_emb(t.clamp(0, 11)) * ((t >= 0) & (t < 12))[:, None]
        items = torch.where(
            (vi == m.sel_verb_reorder_jokers)[:, None, None],
            nn.functional.pad(jok, (0, 0, 0, hs.MAX_HAND - jok.shape[1])),
            hand,
        )
        st.append([m, q0, items, m.sel_k(items), m._prep_hand_info(tuple(z[r] for z in o[4])), torch.zeros_like(q0)])
    ok = ((el[:, None] >> torch.arange(hs.MAX_HAND, device=dev)) & 1).bool()
    chosen, count, done, out = (
        torch.zeros(n, hs.MAX_HAND, dtype=torch.bool, device=dev),
        torch.zeros(n, dtype=torch.long, device=dev),
        torch.zeros(n, dtype=torch.bool, device=dev),
        [],
    )
    logp, ent = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    order_data = None
    if any(hasattr(getattr(m, "computed", None), "order_proposal") for m in models):
        order_data = tuple(z[r] for z in c["order"])
    if order is not None:
        whole = (nn.functional.one_hot(order.clamp(min=0), hs.MAX_HAND).bool() & (order >= 0)[..., None]).any(1)
    for k in range(5):
        allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], 1)
        card_ok, stop_ok = masker.card_stop(chosen)
        allow = torch.where(masker.active[:, None], torch.cat([card_ok, stop_ok[:, None]], 1), allow)
        allow[:, hs.MAX_HAND] |= done | ~allow[:, : hs.MAX_HAND].any(1)
        total = 0
        if order_data is not None:
            prefix = torch.stack(out, 1) if out else torch.empty((n, 0), dtype=torch.long, device=dev)
        for kw, s in zip(w, st):
            m, q0, items, keys, prep, cond = s
            he = m.hand_emb.weight[12] if k == 0 else m.hand_emb(m._eval_hand(chosen, prep))
            q = q0 + m.sel_cond(cond) + he * m.sel_he[vi][:, None]
            lg = (
                torch.cat([(keys * q[:, None, :]).sum(-1), (q * m.sel_stop).sum(-1, keepdim=True)], 1).float()
                * m.d**-0.5
            )
            if hasattr(m, "computed"):
                lg = lg + m.computed.step(c, r, chosen[:, None], play, toss)[:, 0]
                if hasattr(m.computed, "order_proposal"):
                    delta = m.computed.order_proposal.pick_delta(*order_data, prefix)
                    lg = lg + torch.where((vi == m.sel_verb_reorder_jokers)[:, None], delta, 0.0)
            total = total + kw * torch.log_softmax(lg.masked_fill(~allow, -1e9), -1)
        if order is None:
            p = total.masked_fill(~allow, -torch.inf)
            p = (p - torch.empty_like(p).exponential_().log() if sample else p).argmax(1)
            logp = logp + total.gather(1, p[:, None])[:, 0] * ~done
        else:
            exact = nn.functional.one_hot(
                torch.where(order[:, k] >= 0, order[:, k], hs.MAX_HAND), hs.MAX_HAND + 1
            ).bool()
            aim = (
                exact
                if free is None
                else torch.where(
                    free[:, None], torch.cat([whole & ~chosen, (whole == chosen).all(1)[:, None]], 1), exact
                )
            )
            ent = ent - (total.exp() * total.clamp(min=-1e4)).sum(1) * ~done
            aimed = total.masked_fill(~aim, -1e9)
            logp = logp + torch.logsumexp(aimed, 1) * ~done
            p = aimed.detach().argmax(1)
        card = ~done & (p < hs.MAX_HAND)
        out.append(torch.where(card, p, -1))
        cc = p.clamp(max=hs.MAX_HAND - 1)
        chosen = chosen | (nn.functional.one_hot(cc, hs.MAX_HAND).bool() & card[:, None])
        count = count + card.long()
        for s in st:
            s[5] = s[5] + s[2].gather(1, cc[:, None, None].expand(-1, 1, s[2].shape[2])).squeeze(1) * card[:, None]
        done = done | (p == hs.MAX_HAND)
    out = torch.stack(out, 1)
    return (logp, ent) if order is not None else (out, logp) if sample else out
