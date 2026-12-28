"""How a trained net sees moves in a blind, for judging one against another: tokens of the cards, joker or consumable meant, kind of move, and computed scores."""

import numpy as np
import successor_actor as exact
import torch

N = exact.CANONICAL_ACTIONS
KINDS = ["PLAY", "DISCARD", "USE_CONS", "SELL_JOKER", "SELL_CONS", "REORDER_JOKERS", "REORDER_HAND"]
fam = lambda a: "PLAY" if N[a].startswith("PLAY") else N[a].rstrip("0123456789").rstrip("_")  # noqa: E731
KIND = np.array([KINDS.index(fam(a)) if fam(a) in KINDS else -1 for a in range(len(N))])
SLOT = np.array([int(x.rsplit("_", 1)[1]) if x.rsplit("_", 1)[-1].isdigit() else -1 for x in N])


class View:
    """state: (B, S) and moves(rows, actions, picks): (M, F), both floats on the device."""

    def __init__(self, model, o, c, legal, spec, obs, plays, values):
        ro = o[3].float()
        self.sel = ro if ro.dim() == 3 else ro[:, None]
        self.ro = self.sel[:, 0]
        self.hand, self.jokers = o[2].float(), o[5].float()
        self.dev = self.ro.device
        self.lp = exact.action_logp(model, o[0].float(), o[3].float(), legal)
        self.v, self.vmap = model.value(o[1].float()), model.sel_vmap
        self.plays, self.values, self.obs = plays, values, obs
        len(obs)
        on = plays > 0
        share, clear = values[..., 0] * on, values[..., 1] * on
        self.top = np.c_[share.max(1), clear.max(1)]
        scal = np.c_[
            obs[:, 10] / 8,
            np.log1p(np.maximum(obs[:, 12], 0)) / 5,
            obs[:, 13] / 5,
            obs[:, 14] / 5,
            self.top,
            on.sum(1) / 64,
        ]
        self.state = torch.cat(
            [self.ro, c["glob"].float(), self.v[:, None], torch.from_numpy(scal.astype(np.float32)).to(self.dev)], 1
        )
        self.table = [{int(m): v for m, v in zip(p, w) if m > 0} for p, w in zip(plays, values)]

    def moves(self, r, a, picks, after=None):
        # after: best hand in the table right after a sale, a card used or a new order, as (share, chance to clear) or None
        n = len(r)
        facts = np.zeros((n, 15), np.float32)
        after = [None] * n if after is None else after
        kind = np.zeros((n, len(KINDS)), np.float32)
        cards = np.zeros((n, self.hand.shape[1]), np.float32)
        for k, (j, x, q) in enumerate(zip(r, a, picks)):
            kd = KIND[x]
            m = sum(1 << int(i) for i in q)
            kind[k, kd] = kd >= 0
            if kd in (0, 1, 2):
                cards[k, [i for i in q if i < cards.shape[1]]] = 1
            if kd == 0 and m in self.table[j]:
                s, w = self.table[j][m]
                facts[k, :6] = s, w, 1, s - self.top[j, 0], w - self.top[j, 1], w > 0.98
            if kd == 1:
                stay = [v for t, v in self.table[j].items() if not t & m]
                facts[k, 6:9] = (max(v[0] for v in stay), max(v[1] for v in stay), 1) if stay else (0, 0, 0)
            facts[k, 9] = len(q) / 5
            w = facts[k, :2] if kd == 0 else after[k]
            if w is not None:
                facts[k, 10:] = w[0], w[1], 1, w[0] - self.top[j, 0], w[1] - self.top[j, 1]
        r, a = torch.as_tensor(r, device=self.dev).long(), torch.as_tensor(a, device=self.dev).long()
        cards = torch.from_numpy(cards).to(self.dev)
        mean = torch.einsum("mc,mcd->md", cards, self.hand[r]) / cards.sum(1, keepdim=True).clamp(min=1)
        token = torch.zeros_like(mean)
        kd, slot = KIND[a.cpu().numpy()], SLOT[a.cpu().numpy()]
        s = torch.from_numpy(np.flatnonzero((kd == 3) & (slot < self.jokers.shape[1]))).to(self.dev)
        token[s] = self.jokers[r[s], torch.as_tensor(slot, device=self.dev)[s]]
        if self.sel.shape[1] > 1:
            u = torch.from_numpy(np.flatnonzero(kd == 2)).to(self.dev)
            token[u] = self.sel[r[u], self.vmap[a[u]].clamp(min=0)]
        return torch.cat(
            [
                token,
                mean,
                torch.from_numpy(np.c_[kind, facts]).to(self.dev),
                self.lp[r, a].clamp(min=-20)[:, None] / 10,
            ],
            1,
        )


class Worth(torch.nn.Module):
    """How much a move is worth in a position; only differences between moves of one position mean anything."""

    def __init__(self, s, f, d=96, drop=0.3):
        super().__init__()
        self.register_buffer("ms", torch.zeros(s))
        self.register_buffer("ds", torch.ones(s))
        self.register_buffer("mf", torch.zeros(f))
        self.register_buffer("df", torch.ones(f))
        self.s = torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(s, d), torch.nn.GELU())
        self.f = torch.nn.Sequential(torch.nn.Dropout(drop / 2), torch.nn.Linear(f, d), torch.nn.GELU())
        self.out = torch.nn.Sequential(
            torch.nn.Dropout(drop),
            torch.nn.Linear(3 * d, d),
            torch.nn.GELU(),
            torch.nn.Dropout(drop),
            torch.nn.Linear(d, 1),
        )

    def forward(self, s, f):
        a, b = self.s(((s - self.ms) / self.ds).clamp(-6, 6)), self.f(((f - self.mf) / self.df).clamp(-6, 6))
        return self.out(torch.cat([a, b, a * b], -1)).squeeze(-1)
