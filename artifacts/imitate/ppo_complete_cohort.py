"""Dormant PPO-v3 primitives for frozen, complete own-episode cohorts.

No collector/trainer entrypoint or checkpoint loader is activated here. V2
is unchanged; exact v3 resume remains unqualified until boundary state is saved.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

METHOD = "terminal-PPO-v3-complete-cohort"
RESUME_CONTRACT = "non-resumable until exact completed-cohort boundary state is qualified"


@dataclass(frozen=True)
class Start:
    seed: int
    lineage: str  # canonical independent continuation RNG seed header
    deck: int
    ante: int  # 0 = full fresh game, 1..8 = own verified replay start
    source_group: str | None = None


class CompleteCohort:
    """One fixed episode per slot and one frozen actor; no fast-loss refill.

    Uniform per-episode reservoir bounds memory. Each sampled decision retains
    the old exact macro logp and baseline at collection, not a stale encoder.
    Completed targets are true wins only. Any censored slot fails this cohort;
    it is not quietly dropped or labelled a loss.
    """

    def __init__(self, starts, policy, seed, limit):
        starts = self.starts = tuple(starts)
        n = len(starts)
        if (
            not n or limit < 1 or not policy
            or len({s.seed for s in starts}) != n or len({s.lineage for s in starts}) != n
            or any(not s.lineage or not 0 <= s.deck < 15 or not 0 <= s.ante <= 8
                   or bool(s.source_group) != bool(s.ante) for s in starts)
        ):
            raise ValueError("invalid independent complete-cohort starts")
        self.policy, self.limit = policy, limit
        self.rng = np.random.default_rng(seed)
        self.rows = [[] for _ in starts]
        self.length = np.zeros(n, np.int64)
        self.done = np.zeros(n, bool)
        self.censored = np.zeros(n, bool)
        self.won = np.zeros(n, bool)

    def observe(self, policy, lanes, inputs, action, picks, old_logp, value):
        lanes = np.asarray(lanes, np.int64)
        n = len(lanes)
        if (
            policy != self.policy or len(set(lanes.tolist())) != n
            or np.any(lanes < 0) or np.any(lanes >= len(self.starts)) or self.done[lanes].any()
            or any(len(a) != n for a in (*inputs, action, picks, old_logp, value))
            or not np.isfinite(old_logp).all() or not np.isfinite(value).all()
            or np.any(np.asarray(value) < 0) or np.any(np.asarray(value) > 1)
        ):
            raise ValueError("mixed policy, inactive lane or invalid cohort observation")
        for j, i in enumerate(lanes):
            self.length[i] += 1
            seen = int(self.length[i])
            at = seen - 1 if seen <= self.limit else int(self.rng.integers(seen))
            if at < self.limit:
                row = (tuple(a[j].copy() for a in inputs), int(action[j]), picks[j].copy(),
                       float(old_logp[j]), float(value[j]))
                if at == len(self.rows[i]):
                    self.rows[i].append(row)
                else:
                    self.rows[i][at] = row

    def finish(self, lane, *, terminated, truncated, won):
        if not 0 <= lane < len(self.starts) or self.done[lane] or not self.length[lane]:
            raise ValueError("invalid cohort terminal lane")
        if bool(terminated) == bool(truncated):
            raise ValueError("outcome must be terminal or censored, not both")
        self.done[lane] = True
        self.censored[lane] = truncated
        self.won[lane] = bool(won) if terminated else False

    def pack(self):
        if not self.done.all() or self.censored.any():
            raise ValueError("complete cohort required; censored/pending episodes have no terminal target")
        rows = [r for ep in self.rows for r in ep]
        kept = np.array([len(ep) for ep in self.rows])
        episode = np.repeat(np.arange(len(kept)), kept)
        # Actor: unbiased reservoir estimate of equal-episode score-function
        # sums, scaled by the cohort's fixed mean length for numerical scale.
        # Critic V(s) also targets visited-state occupancy: longer episodes
        # supply more actual visits. Episode-equal weights are a separate
        # diagnostic, not the state-value training distribution.
        aw = self.length[episode] / kept[episode] / self.length.sum()
        ew = 1 / kept[episode] / len(kept)
        target = self.won[episode].astype(np.float32)
        value = np.asarray([r[4] for r in rows], np.float32)
        return dict(
            inputs=[np.stack([r[0][k] for r in rows]) for k in range(len(rows[0][0]))],
            action=np.array([r[1] for r in rows], np.int32), picks=np.stack([r[2] for r in rows]),
            old=np.asarray([r[3] for r in rows], np.float32), target=target, advantage=target-value,
            actor_weight=aw, critic_weight=aw.copy(), episode_weight=ew, episode=episode,
            deck=np.array([s.deck for s in self.starts])[episode],
            ante=np.array([s.ante for s in self.starts])[episode],
        )


def terminal_logits(model, readout):
    """Critic BCE cannot bypass an actor's clipped policy update via its encoder."""
    return model.terminal_win(readout.detach()).squeeze(-1)


def verify_reseed(core, lanes, actor_buffers, computed_rows, expected):
    """Fail closed before training a reseeded root on changed public inputs.

    `expected` contains the exact original native fingerprint and copies of
    computed rows from the same qualified root replay, in this lane order.
    """
    lanes = np.asarray(lanes, np.int64)
    actual = core.policy_fingerprints(lanes, *actor_buffers)
    if len(actual) != len(expected) or any(len(a) != len(expected) for a in computed_rows):
        raise ValueError("reseeded public row count differs")
    for i, (fp, rows) in enumerate(expected):
        if tuple(actual[i]) != tuple(fp) or len(rows) != len(computed_rows):
            raise ValueError("reseeded public fingerprint differs")
        for arr, ref in zip(computed_rows, rows, strict=True):
            got = arr[i]
            if got.dtype != ref.dtype or got.shape != ref.shape or got.tobytes() != ref.tobytes():
                raise ValueError("reseeded public computed row differs")


def final_policy_stats(old, new, weight, deck, ante):
    """Recompute matched sampled macro ratio diagnostics AFTER the last update.

    Sampled k3 KL is not an exact full-distribution KL. Report stratified
    support, do not claim positivity or promotion from this training cohort.
    """
    old, new, weight, deck, ante = map(np.asarray, (old, new, weight, deck, ante))
    if (
        old.ndim != 1 or not len(old) or any(a.shape != old.shape for a in (new, weight, deck, ante))
        or not np.isfinite(old).all() or not np.isfinite(new).all() or not np.isfinite(weight).all()
        or np.any(weight < 0) or not weight.sum() > 0
    ):
        raise ValueError("invalid matched final-policy sample")
    d = new.astype(np.float64) - old
    with np.errstate(over="ignore"):
        ratio = np.exp(d.astype(np.float32))
    if not np.isfinite(ratio).all():
        raise ValueError("nonfinite final-policy importance ratio")
    def stats(i):
        w = weight[i] / weight[i].sum()
        return dict(rows=int(i.sum()), kl=float(w @ (np.expm1(d[i]) - d[i])),
                    clip=float(w @ (np.abs(ratio[i] - 1) > 0.2)), max_abs_logratio=float(np.abs(d[i]).max()))
    return dict(all=stats(weight > 0), by_start={
        f"{int(dk)}:{int(a)}": stats((deck == dk) & (ante == a) & (weight > 0))
        for dk, a in sorted(set(zip(deck[weight > 0], ante[weight > 0], strict=True)))
    })


def value_root_selected(root, probability, namespace="own-value-visit-v3"):
    """Fixed Bernoulli hash inclusion of a public root, independent of episode length/result."""
    if not 0 < probability <= 1:
        raise ValueError("invalid fixed inclusion probability")
    # Only the public replay prefix and exact native fingerprint identify a root.
    raw = json.dumps([namespace, root["script"], root["fingerprint"]], separators=(",", ":")).encode()
    v = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
    return v < int(probability * (1 << 64))


def value_cell_baseline(train_y, train_deck, train_ante, deck, ante, prior=16):
    """Shrink deck×ante visit calibration from train roots ONLY; no held fitting."""
    y, d, a, ed, ea = map(np.asarray, (train_y, train_deck, train_ante, deck, ante))
    if (y.ndim != 1 or not len(y) or d.shape != y.shape or a.shape != y.shape or ed.shape != ea.shape
        or not np.isin(y, [0, 1]).all() or prior <= 0
        or any(np.any(x < 0) or np.any(x >= 15) for x in (d, ed))
        or any(np.any(x < 1) or np.any(x > 8) for x in (a, ea))):
        raise ValueError("invalid train-only value calibration strata")
    n, wins = np.zeros((15, 8)), np.zeros((15, 8))
    np.add.at(n, (d, a - 1), 1)
    np.add.at(wins, (d, a - 1), y)
    pooled = (y.sum() + 0.5) / (len(y) + 1)
    return ((wins + prior * pooled) / (n + prior))[ed, ea - 1]


def held_value_deltas(pred, baseline, target, deck, ante, groups):
    """State-visit NLL/Brier differences with source-cluster UCB and stratified support."""
    p, b, y, d, a, g = map(np.asarray, (pred, baseline, target, deck, ante, groups))
    if (p.ndim != 1 or not len(p) or any(x.shape != p.shape for x in (b, y, d, a, g))
        or not np.isfinite(p).all() or not np.isfinite(b).all() or not np.isin(y, [0, 1]).all()
        or np.any((p < 0) | (p > 1)) or np.any((b < 0) | (b > 1))):
        raise ValueError("invalid held value calibration rows")
    p, b = np.clip(p, 1e-7, 1 - 1e-7), np.clip(b, 1e-7, 1 - 1e-7)
    nll = -(y * np.log(p / b) + (1 - y) * np.log((1 - p) / (1 - b)))
    brier = (p - y)**2 - (b - y)**2
    def metric(x, group):
        mean = float(x.mean())
        unique, inv = np.unique(group, return_inverse=True)
        if len(unique) < 2:
            return dict(mean=mean, ucb=None)
        influence = np.bincount(inv, weights=x - mean)
        se = np.sqrt(len(unique) / (len(unique) - 1) * (influence**2).sum()) / len(x)
        return dict(mean=mean, ucb=mean + 1.645 * float(se))
    def stats(i):
        return dict(rows=int(i.sum()), groups=len(set(g[i])), nll=metric(nll[i], g[i]), brier=metric(brier[i], g[i]))
    return dict(all=stats(np.ones(len(p), bool)), by_cell={
        f"{int(dk)}:{int(at)}": stats((d == dk) & (a == at))
        for dk, at in sorted(set(zip(d, a, strict=True)))
    })
