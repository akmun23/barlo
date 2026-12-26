"""Inference for saved blind ranker ensembles used by the evaluators."""
from __future__ import annotations

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import allowed, canonical, greedy, macro
from torch import nn

PLAY = np.array([a.startswith("PLAY") for a in ACTIONS])
DISCARD = ACTIONS.index("DISCARD")
GENERIC = ACTIONS.index("PLAY")


def macro_features(c, a, p):
    glob, items, plays, values = c
    selected = ((np.sum(np.where(p >= 0, 1 << np.maximum(p, 0), 0), axis=1)[:, None] >> np.arange(24)) & 1).astype(
        np.float32
    )
    count = selected.sum(1)
    bits = (selected * (1 << np.arange(24))).sum(1).astype(np.int32)
    match = (plays == bits[:, None]) & (bits[:, None] > 0) & PLAY[a, None]
    idx = np.argmax(match, axis=1)
    known = match.any(1)
    scored = values[np.arange(len(a)), idx] * known[:, None]
    it = items[:, :24, :]
    kept = (1 - selected) * (it[..., 3] > 0)
    mean = (it * selected[..., None]).sum(1) / np.maximum(count, 1)[:, None]
    remaining = (it * kept[..., None]).sum(1) / np.maximum(kept.sum(1), 1)[:, None]
    maxsel = (it * selected[..., None]).max(1)
    num_order = np.sum(
        (p[:, :, None] > p[:, None, :])
        & (p[:, :, None] >= 0)
        & (p[:, None, :] >= 0)
        & np.triu(np.ones((5, 5), bool), 1),
        axis=(1, 2),
    )
    arr = np.column_stack(
        [
            PLAY[a],
            a == DISCARD,
            ~PLAY[a] & (a != DISCARD),
            count / 5,
            known,
            scored,
            idx / 64 * known,
            mean,
            remaining,
            maxsel,
            num_order / 10,
            np.maximum(p[:, 0], 0) / 24,
        ]
    )
    return arr.astype(np.float32)


def features(obs, c, deck, base_a, base_p, alt_a, alt_p):
    g = obs[:, :32]
    context = np.column_stack(
        [
            g[:, 10] / 8,
            g[:, 11] / 24,
            np.sign(g[:, 12]) * np.log1p(np.abs(g[:, 12])) / 5,
            g[:, 13] / 5,
            g[:, 14] / 5,
            np.clip(g[:, 15] / np.maximum(g[:, 16], 1), 0, 4),
            np.log1p(np.maximum(g[:, 16], 1)) / 15,
            g[:, 17] / 35,
            g[:, 18],
            g[:, 19],
            g[:, 20] / 24,
            g[:, 21] / 10,
            g[:, 22] / 5,
            g[:, 28] / 100,
            g[:, 29] / 100,
            np.clip(c[0], -6, 6),
            np.eye(15, dtype=np.float32)[deck],
        ]
    )
    a = macro_features(c, base_a, base_p)
    b = macro_features(c, alt_a, alt_p)
    return np.nan_to_num(np.concatenate([context, a, b, b - a], axis=1).astype(np.float32), nan=0, posinf=6, neginf=-6)


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x).reshape(-1, 2, 3)


def act_arrays(arms):
    a = np.asarray([m[0] for m in arms], np.int32)
    p = np.full((len(arms), 5), -1, np.int32)
    for j, m in enumerate(arms):
        p[j, : len(m[1])] = m[1]
    return a, p


class BlindRanker:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.mu = ck["mu"].numpy()
        self.sd = ck["sd"].numpy()
        self.threshold = float(ck["threshold"])
        self.scope = ck.get("scope", "all")
        self.terminal_weight = float(ck.get("terminal_weight", 0.0))
        self.members = []
        for s in ck["members"]:
            m = Net(len(self.mu))
            m.load_state_dict(s)
            self.members.append(m.eval())
        self.changed = 0
        self.eligible = 0

    @torch.no_grad()
    def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
        a, p = greedy([model], dev, obs, sel, mask, spec, hctx, comp)
        return self.decide(model, obs, mask, spec, comp, decks, a, p)

    @torch.no_grad()
    def decide(self, model, obs, mask, spec, comp, decks, a, p):
        """Compare candidate choices without re-running the expensive shared encoder."""
        a, p = a.copy(), p.copy()
        vmap = model.sel_vmap.cpu().numpy()
        candidates = []
        ids = []
        support = (obs[:, 1] == 1) & (PLAY[a] | (a == DISCARD)) & mask[:, GENERIC].astype(bool)
        if self.scope in ("last", "last_play_risk"):
            support &= obs[:, 13] <= 1
        if self.scope == "last_play_risk":
            bits = np.sum(np.where(p >= 0, 1 << np.maximum(p, 0), 0), axis=1)
            match = (comp[2] == bits[:, None]) & (bits[:, None] > 0) & PLAY[a, None]
            baseline = comp[3][np.arange(len(a)), match.argmax(1), 1]
            support &= PLAY[a] & match.any(1) & (baseline < 0.5)
        for j in np.flatnonzero(support):
            base = macro(a[j], p[j][p[j] >= 0])
            played = comp[2][j]
            values = comp[3][j]
            ranked = sorted(
                (k for k, m in enumerate(played) if m > 0), key=lambda k: (values[k, 1], values[k, 0]), reverse=True
            )
            seen = {canonical(base)}
            for k in ranked[:4]:
                bits = int(played[k])
                cards = tuple(c for c in range(24) if bits & (1 << c))
                for order in (cards, cards[::-1]) if k == ranked[0] else (cards,):
                    candidate = (GENERIC, order)
                    if canonical(candidate) not in seen and allowed(*candidate, mask[j], spec[j], vmap):
                        seen.add(canonical(candidate))
                        candidates.append(candidate)
                        ids.append(j)
        if not ids:
            return a, p
        ix = np.asarray(ids, dtype=int)
        aa, ap = act_arrays(candidates)
        xx = features(obs[ix], [q[ix] for q in comp[:4]], np.asarray(decks)[ix], a[ix], p[ix], aa, ap)
        z = torch.tensor(np.clip((xx - self.mu) / self.sd, -8, 8))
        ensemble = []
        for net in self.members:
            v = net(z).softmax(-1).numpy()
            ensemble.append(v[:, 0, 2] - v[:, 0, 0] + self.terminal_weight * (v[:, 1, 2] - v[:, 1, 0]))
        vals = np.stack(ensemble)
        score = vals.mean(0) - 1.5 * vals.std(0)
        self.eligible += len(np.unique(ix))
        chosen = {}
        for q, j in enumerate(ids):
            if score[q] > self.threshold and (j not in chosen or score[q] > score[chosen[j]]):
                chosen[j] = q
        for j, q in chosen.items():
            a[j] = aa[q]
            p[j] = ap[q]
        self.changed += len(chosen)
        return a, p
