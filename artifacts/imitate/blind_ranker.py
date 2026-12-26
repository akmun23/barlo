"""Learn a candidate-level action advantage from paired native blind/terminal outcomes.

The native solver computes visible play scores and probabilities. A small ensemble
learns the relative benefit of each complete macro versus the incumbent; no rule
dictates that a particular hand, card, or action must be chosen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import greedy
from own_action_teacher import allowed
from own_terminal_teacher import BASE, Native
from torch import nn
from train_blind_preferences import act_arrays, canonical, group, macro, pack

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


def counts(a, b):
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return None
    loss = sum(x[0] and not y[0] for x, y in pairs)
    gain = sum(y[0] and not x[0] for x, y in pairs)
    return [loss, len(pairs) - gain - loss, gain]


def key(root, arm):
    return root["deck"], root["seed"], root["script"], canonical(arm)


def dataset():
    roots = []
    rawrows = []
    terminal = {}
    conf = {}
    for stem in (
        "own_blind_teacher",
        "own_blind_controls",
        "own_blind_teacher_extended",
        "own_blind_controls_extended",
        "own_boss_teacher",
        "own_blind_teacher_weak",
        "own_blind_controls_weak",
    ):
        report = BASE / (stem + ".json")
        if not report.exists():
            continue
        for r in json.loads(report.read_text())["roots"]:
            a, b = [macro(*m) for m in r["actions"]]
            k = key(r["root"], b)
            conf[k] = counts(*r["confirmation"])
            if "terminal" in r:
                terminal[k] = counts(*r["terminal"])
        for r in json.loads((BASE / (stem + ".discovery.json")).read_text()):
            i = len(roots)
            roots.append(r["root"])
            arms = [macro(*m) for m in r["actions"]]
            for j, b in enumerate(arms[1:], 1):
                if canonical(arms[0]) == canonical(b):
                    continue
                lab = counts(r["discovery"][0], r["discovery"][j])
                if lab is not None:
                    k = key(r["root"], b)
                    rawrows.append((i, arms[0], b, lab, terminal.get(k), conf.get(k)))
    native = Native(roots, 384)
    data, raw, valid = pack(native, roots)
    native.close()
    rawrows = [r for r in rawrows if valid[r[0]]]
    ids = np.asarray([r[0] for r in rawrows])
    ba, bp = act_arrays([r[1] for r in rawrows])
    aa, ap = act_arrays([r[2] for r in rawrows])
    d = np.asarray([DECKS.index(roots[i]["deck"]) for i in ids])
    x = features(raw[0][ids], [v[ids] for v in data[4:]], d, ba, bp, aa, ap)
    y = np.asarray([r[3] for r in rawrows], np.float32)
    t = np.asarray([r[4] if r[4] is not None else [0, 0, 0] for r in rawrows], np.float32)
    held = np.asarray([group(roots[i]) for i in ids])
    c = np.asarray([r[5] if r[5] is not None else [0, 0, 0] for r in rawrows], np.float32)
    bits = np.sum(np.where(bp >= 0, 1 << np.maximum(bp, 0), 0), axis=1)
    matches = (data[6][ids] == bits[:, None]) & (bits[:, None] > 0) & PLAY[ba, None]
    base_clear = data[7][ids][np.arange(len(ids)), matches.argmax(1), 1]
    last = raw[0][ids, 13] <= 1
    risk = last & PLAY[ba] & matches.any(1) & (base_clear < 0.5)
    return x, y, t, c, ids, held, aa, last, risk


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x).reshape(-1, 2, 3)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(97)
    rng = np.random.default_rng(98)
    x, y, t, c, ids, held, aa, last, risk = dataset()
    mu = x[~held].mean(0)
    sd = np.maximum(x[~held].std(0), 0.02)
    xx = torch.tensor(np.clip((x - mu) / sd, -8, 8))
    yy = torch.tensor(y)
    tt = torch.tensor(t)
    train_ids = np.unique(ids[~held])
    validation = np.flatnonzero(held)
    members = []
    preds = []
    print(
        json.dumps(
            dict(
                pairs=len(y),
                roots=len(np.unique(ids)),
                held_roots=len(np.unique(ids[held])),
                terminal=int((t.sum(1) > 0).sum()),
            )
        ),
        flush=True,
    )
    for k in range(5):
        net = Net(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        sampled = rng.choice(train_ids, len(train_ids), replace=True)
        multiplicity = {i: int((sampled == i).sum()) for i in np.unique(sampled)}
        tr = np.asarray([j for j, i in enumerate(ids) if i in multiplicity and not held[j]])
        counts_root = {i: int((ids[tr] == i).sum()) for i in multiplicity}
        wt = torch.tensor([multiplicity[ids[j]] / counts_root[ids[j]] for j in tr], dtype=torch.float32)
        best = None
        for ep in range(150):
            net.train()
            for sel in np.array_split(rng.permutation(len(tr)), max(1, (len(tr) + 63) // 64)):
                j = tr[sel]
                w = wt[sel]
                o = net(xx[j]).log_softmax(-1)
                loss = (-(o[:, 0] * yy[j]).sum(1) * w).sum() / ((yy[j].sum(1) * w).sum())
                if tt[j].sum() > 0:
                    loss += 0.3 * (-(o[:, 1] * tt[j]).sum(1) * w).sum() / ((tt[j].sum(1) * w).sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = net(xx[validation]).log_softmax(-1)
                nll = float(-(v[:, 0] * yy[validation]).sum() / yy[validation].sum())
            if best is None or nll < best[0]:
                best = (nll, {n: p.detach().clone() for n, p in net.state_dict().items()}, ep)
        net.load_state_dict(best[1])
        members.append(best[1])
        with torch.no_grad():
            p = net(xx).softmax(-1).numpy()
            preds.append(p[:, :, 2] - p[:, :, 0])
        print(json.dumps(dict(member=k, nll=best[0], epoch=best[2] + 1)), flush=True)
    pred = np.stack(preds)
    qualified = PLAY[aa]
    reports = {}
    for scope, support in (("last_play_risk", risk), ("last", last), ("all", np.ones(len(aa), bool))):
        candidates = []
        for weight in (0.0, 0.25, 0.5, 1.0):
            pred_combined = pred[:, :, 0] + weight * pred[:, :, 1]
            lower = pred_combined.mean(0) - 1.5 * pred_combined.std(0)
            for threshold in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
                gains = harms = cg = ch = tg = th = n = 0
                for i in np.unique(ids[held]):
                    j = np.flatnonzero((ids == i) & held & qualified & support & (lower > threshold))
                    if len(j):
                        q = j[np.argmax(lower[j])]
                        gains += int(y[q, 2])
                        harms += int(y[q, 0])
                        cg += int(c[q, 2])
                        ch += int(c[q, 0])
                        tg += int(t[q, 2])
                        th += int(t[q, 0])
                        n += 1
                candidates.append(
                    dict(
                        scope=scope,
                        weight=weight,
                        threshold=threshold,
                        chosen=n,
                        gains=gains,
                        harms=harms,
                        confirmed_gains=cg,
                        confirmed_harms=ch,
                        terminal_gains=tg,
                        terminal_harms=th,
                    )
                )
        # Prefer validation terminal support with no large blind regression. All selection is
        # on held source games; actual fresh full games still determine deployment.
        valid = [z for z in candidates if z["gains"] > 2 * z["harms"] and z["confirmed_gains"] > z["confirmed_harms"]]
        best = max(
            valid or candidates,
            key=lambda r: (
                r["terminal_gains"] - 2 * r["terminal_harms"],
                r["confirmed_gains"] - 2 * r["confirmed_harms"],
                r["gains"] - 2 * r["harms"],
                r["threshold"],
            ),
        )
        reports[scope] = best
        ck = dict(
            mu=torch.tensor(mu),
            sd=torch.tensor(sd),
            members=members,
            threshold=best["threshold"],
            terminal_weight=best["weight"],
            scope=scope,
            metrics=best,
            validation=candidates,
        )
        dest = Path(args.out)
        if scope != "last_play_risk":
            dest = dest.with_name(dest.stem + "_" + scope + dest.suffix)
        tmp = dest.with_suffix(".tmp")
        torch.save(ck, tmp)
        tmp.replace(dest)
    print(json.dumps(reports), flush=True)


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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(BASE / "own_blind_ranker.pt"))
    train(p.parse_args())
