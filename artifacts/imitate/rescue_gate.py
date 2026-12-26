"""Conservatively learn when to veto or expand the best verified rescue model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import DECKS
from blind_ranker import BlindRanker, counts, features
from computed import greedy
from own_terminal_teacher import BASE, Native
from train_blind_preferences import act_arrays, canonical, macro, pack


def partition(s):
    return int(hashlib.sha256(f"rescue-gate-{int(s)}".encode()).hexdigest(), 16) % 5


def phi(obs, c, decks, ba, bp, aa, ap, kind):
    return np.column_stack(
        (features(obs, c, decks, ba, bp, aa, ap), np.asarray(kind) == "veto", np.asarray(kind) == "expand")
    ).astype(np.float32)


def dataset():
    records = json.loads((BASE / "rescue_disagreement_labels.json").read_text())["roots"]
    roots = [r["root"] for r in records]
    native = Native(roots, 384)
    data, raw, valid = pack(native, roots)
    native.close()
    xx, dd, cc, ids, seeds = [], [], [], [], []
    for i, r in enumerate(records):
        if not valid[i]:
            continue
        arms = [macro(*m) for m in r["actions"]]
        for j, a in enumerate(arms[1:], 1):
            d = counts(r["discovery"][0], r["discovery"][j])
            c = counts(r["confirmation"][0], r["confirmation"][j])
            if d is None or c is None:
                continue
            ba, bp = act_arrays([arms[0]])
            aa, ap = act_arrays([a])
            F = phi(
                raw[0][i : i + 1],
                [z[i : i + 1] for z in data[4:]],
                np.array([DECKS.index(roots[i]["deck"])]),
                ba,
                bp,
                aa,
                ap,
                [r["types"][j]],
            )
            xx.append(F[0])
            dd.append(d)
            cc.append(c)
            ids.append(i)
            seeds.append(int(roots[i]["seed"]))
    return tuple(np.asarray(z) for z in (xx, dd, cc, ids, seeds))


def train(args):
    np.random.seed(11)
    torch.set_num_threads(2)
    rng = np.random.default_rng(2027)
    x, d, c, ids, seeds = dataset()
    part = np.array([partition(s) for s in seeds])
    tr = part >= 2
    val = part == 1
    test = part == 0
    if not (tr.any() and val.any() and test.any()):
        raise ValueError("not enough independent seed groups")
    mu = x[tr].mean(0)
    sd = np.maximum(x[tr].std(0), 0.02)
    z = np.clip((x - mu) / sd, -6, 6)
    z = np.column_stack((np.ones(len(z)), z))
    n = (d + c).sum(1)
    y = ((d + c)[:, 2] - (d + c)[:, 0]) / n
    groups = np.unique(seeds[tr])
    membership = {s: np.flatnonzero(tr & (seeds == s)) for s in groups}

    def aggregate(pred, where, threshold, arr):
        select = []
        for i in np.unique(ids[where]):
            j = np.flatnonzero(where & (ids == i) & (pred > threshold))
            if len(j):
                select.append(j[np.argmax(pred[j])])
        j = np.asarray(select, int)
        return dict(actions=len(j), gain=int(arr[j, 2].sum()), harm=int(arr[j, 0].sum()))

    candidates = []
    models = {}
    for ridge in (10.0, 30.0, 100.0, 300.0, 1000.0):
        weights = []
        for _ in range(12):
            q = rng.choice(groups, len(groups), replace=True)
            j = np.concatenate([membership[s] for s in q])
            a = z[j]
            w = n[j]
            # Solve symmetric regularized paired advantage regression.
            beta = np.linalg.solve((a.T * w) @ a + np.eye(a.shape[1]) * ridge, (a.T * w) @ y[j])
            weights.append(beta)
        w = np.asarray(weights)
        p = z @ w.T
        models[ridge] = w
        for certainty in (1.0, 1.5, 2.0):
            lower = p.mean(1) - certainty * p.std(1)
            for threshold in (0.0, 0.025, 0.05, 0.1, 0.15):
                dc = aggregate(lower, val, threshold, d)
                cc = aggregate(lower, val, threshold, c)
                candidates.append(
                    dict(ridge=ridge, certainty=certainty, threshold=threshold, discovery=dc, confirmation=cc)
                )

    def merit(q):
        return q["gain"] - 2 * q["harm"]

    valid = [r for r in candidates if merit(r["confirmation"]) > 0 and merit(r["discovery"]) >= 0]
    best = max(valid or candidates, key=lambda r: (merit(r["confirmation"]), merit(r["discovery"])))
    w = models[best["ridge"]]
    p = z @ w.T
    lower = p.mean(1) - best["certainty"] * p.std(1)
    held_discovery = aggregate(lower, test, best["threshold"], d)
    held_confirmation = aggregate(lower, test, best["threshold"], c)
    enabled = bool(valid) and merit(held_discovery) >= 0 and merit(held_confirmation) > 0
    report = dict(
        enabled=enabled,
        pairs=len(x),
        groups=len(np.unique(seeds)),
        chosen=best,
        held_discovery=held_discovery,
        held_confirmation=held_confirmation,
    )
    state = dict(
        mu=torch.tensor(mu),
        sd=torch.tensor(sd),
        weights=torch.tensor(w),
        enabled=enabled,
        threshold=best["threshold"],
        certainty=best["certainty"],
        report=report,
    )
    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(report))
    print(json.dumps(report), flush=True)


class RescueGate:
    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.mu = d["mu"].numpy()
        self.sd = d["sd"].numpy()
        self.weights = d["weights"].numpy()
        self.enabled = d["enabled"]
        self.threshold = d["threshold"]
        self.certainty = d["certainty"]
        self.inner = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
        self.broad = BlindRanker(str(BASE / "own_blind_ranker_extended_all.pt"))
        self.changed = self.eligible = 0

    @torch.no_grad()
    def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
        a, p = greedy([model], dev, obs, sel, mask, spec, hctx, comp)
        ca, cp = self.inner.decide(model, obs, mask, spec, comp, decks, a, p)
        if not self.enabled:
            return ca, cp
        ba, bp = self.broad.decide(model, obs, mask, spec, comp, decks, a, p)
        changed = np.flatnonzero((ca != ba) | (ca != a) | np.any(cp != bp, 1) | np.any(cp != p, 1))
        rows = []
        base = []
        alt = []
        kind = []
        for j in changed:
            if obs[j, 1] != 1:
                continue
            v = macro(ca[j], cp[j][cp[j] >= 0])
            seen = {canonical(v)}
            for t, k, q in (("veto", a, p), ("expand", ba, bp)):
                m = macro(k[j], q[j][q[j] >= 0])
                if canonical(m) in seen:
                    continue
                seen.add(canonical(m))
                rows.append(j)
                base.append(v)
                alt.append(m)
                kind.append(t)
        if not rows:
            return ca, cp
        i = np.asarray(rows, int)
        ba, bp = act_arrays(base)
        aa, ap = act_arrays(alt)
        x = phi(obs[i], [v[i] for v in comp], np.asarray(decks)[i], ba, bp, aa, ap, kind)
        z = np.column_stack((np.ones(len(x)), np.clip((x - self.mu) / self.sd, -6, 6)))
        p = z @ self.weights.T
        low = p.mean(1) - self.certainty * p.std(1)
        self.eligible += len(np.unique(i))
        for j in np.unique(i):
            q = np.flatnonzero((i == j) & (low > self.threshold))
            if len(q):
                k = q[np.argmax(low[q])]
                ca[j], cp[j] = aa[k], ap[k]
                self.changed += 1
        return ca, cp


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(BASE / "rescue_gate.pt"))
    train(p.parse_args())
