"""Learn a discard advantage from our own paired native outcomes.

Uses exact public draw-pattern probabilities where available. Held source seeds
are separate from both fitting and threshold selection. No policy change if the
validation evidence does not justify one.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, IDS
from blind_ranker import PLAY, Net, counts, features
from computed import greedy
from discard_features import probability_features
from own_action_teacher import allowed
from own_terminal_teacher import BASE, Native
from train_blind_preferences import act_arrays, canonical, macro, pack

DISCARD = ACTIONS.index("DISCARD")
STEMS = (
    "own_blind_teacher",
    "own_blind_controls",
    "own_blind_teacher_extended",
    "own_blind_controls_extended",
    "own_boss_teacher",
    "own_blind_teacher_weak",
    "own_blind_controls_weak",
    "discard_curriculum",
)


def flags(obs):
    j = obs[1044:1824].reshape(20, 39)
    active = (j[:, 0] > 0) & (j[:, 6] == 0) & (j[:, 7] == 0)
    return tuple(bool(np.any(active & (j[:, 1] == IDS["center"][key] + 1))) for key in ("j_four_fingers", "j_shortcut"))


def augmented(obs, comp, deck, ba, bp, aa, ap):
    x = features(obs, comp, deck, ba, bp, aa, ap)
    a = np.zeros((len(ba), 16), np.float32)
    b = a.copy()
    # Call once per distinct observation; all choices at a root share a pool.
    # Training extraction and runtime both group one root per call.
    ff, sc = flags(obs[0])
    if (ba == DISCARD).any():
        a[ba == DISCARD] = probability_features(obs[0], bp[ba == DISCARD], ff, sc)
    if (aa == DISCARD).any():
        b[aa == DISCARD] = probability_features(obs[0], ap[aa == DISCARD], ff, sc)
    hand_levels = np.clip(obs[:, 48:108], -10000, 10000)
    hand_levels = np.sign(hand_levels) * np.log1p(np.abs(hand_levels)) / 5
    return np.column_stack((x, hand_levels, a, b, b - a)).astype(np.float32)


def partition(seed):
    return int(hashlib.sha256(f"discard-{seed}".encode()).hexdigest(), 16) % 5


def dataset():
    roots, pairs = [], []
    for name in STEMS:
        path = BASE / (name + ".json")
        dpath = BASE / (name + ".discovery.json")
        if not path.exists() or not dpath.exists():
            continue

        def k(root, alt):
            return root["seed"], root["deck"], root["script"], canonical(alt)

        labels = {}
        for r in json.loads(path.read_text())["roots"]:
            base, alt = [macro(*m) for m in r["actions"]]
            labels[k(r["root"], alt)] = (
                counts(*r["confirmation"]),
                counts(*r["terminal"]) if "terminal" in r else None,
            )
        for r in json.loads(dpath.read_text()):
            ms = [macro(*m) for m in r["actions"]]
            cand = []
            for j, alt in enumerate(ms[1:], 1):
                if alt[0] != DISCARD or canonical(ms[0]) == canonical(alt):
                    continue
                y = counts(r["discovery"][0], r["discovery"][j])
                if y is None:
                    continue
                c, t = labels.get(k(r["root"], alt), (None, None))
                cand.append((ms[0], alt, y, c or [0, 0, 0], t or [0, 0, 0]))
            if cand:
                roots.append(r["root"])
                pairs.append(cand)
    native = Native(roots, 384)
    data, raw, valid = pack(native, roots)
    native.close()
    xx, yy, cc, tt, ii, gg = [], [], [], [], [], []
    for i, rs in enumerate(pairs):
        if not valid[i]:
            continue
        ba, bp = act_arrays([r[0] for r in rs])
        aa, ap = act_arrays([r[1] for r in rs])
        n = len(rs)
        o = np.repeat(raw[0][i : i + 1], n, 0)
        c = [np.repeat(a[i : i + 1], n, 0) for a in data[4:]]
        xx.append(augmented(o, c, np.full(n, DECKS.index(roots[i]["deck"])), ba, bp, aa, ap))
        yy.extend(r[2] for r in rs)
        cc.extend(r[3] for r in rs)
        tt.extend(r[4] for r in rs)
        ii.extend([i] * n)
        gg.extend([int(roots[i]["seed"])] * n)
    return (
        np.concatenate(xx),
        np.asarray(yy, np.float32),
        np.asarray(cc, np.float32),
        np.asarray(tt, np.float32),
        np.asarray(ii),
        np.asarray(gg),
    )


def eval_choose(score, y, c, t, ids, where, threshold):
    ix = []
    for i in np.unique(ids[where]):
        j = np.flatnonzero(where & (ids == i) & (score > threshold))
        if len(j):
            ix.append(j[np.argmax(score[j])])
    ix = np.asarray(ix, int)

    def tally(x):
        return dict(gains=int(x[ix, 2].sum()), harms=int(x[ix, 0].sum()), covered=int((x[ix].sum(1) > 0).sum()))

    return dict(changed=len(ix), discovery=tally(y), confirmation=tally(c), terminal=tally(t))


def train(args):
    torch.manual_seed(1974)
    torch.set_num_threads(2)
    rng = np.random.default_rng(1974)
    x, y, c, t, ids, seeds = dataset()
    part = np.asarray([partition(s) for s in seeds])
    tr = part >= 2
    val = part == 1
    test = part == 0
    assert tr.any() and val.any() and test.any()
    mu = x[tr].mean(0)
    sd = np.maximum(x[tr].std(0), 0.02)
    xx = torch.tensor(np.clip((x - mu) / sd, -8, 8))
    # Independent outcomes are valid fit labels on training roots, not on held groups.
    yy = torch.tensor(y + c)
    tt = torch.tensor(t)
    members = []
    preds = []
    u = np.unique(ids[tr])
    for member in range(5):
        net = Net(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        sampled = rng.choice(u, len(u), replace=True)
        mult = {i: int((sampled == i).sum()) for i in np.unique(sampled)}
        ix = np.asarray([j for j, i in enumerate(ids) if tr[j] and i in mult])
        wt = torch.tensor([mult[ids[j]] / int((ids[ix] == ids[j]).sum()) for j in ix], dtype=torch.float32)
        best = None
        for ep in range(80):
            net.train()
            for batch in np.array_split(rng.permutation(len(ix)), max(1, (len(ix) + 63) // 64)):
                j = ix[batch]
                w = wt[batch]
                z = net(xx[j]).log_softmax(-1)
                loss = (-(z[:, 0] * yy[j]).sum(1) * w).sum() / (yy[j].sum(1) * w).sum()
                if tt[j].sum() > 0:
                    loss += 0.4 * (-(z[:, 1] * tt[j]).sum(1) * w).sum() / (tt[j].sum(1) * w).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = net(xx[val]).log_softmax(-1)
                nll = float(-(vl[:, 0] * yy[val]).sum() / yy[val].sum())
            if best is None or nll < best[0]:
                best = nll, {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best[1])
        members.append(best[1])
        with torch.no_grad():
            z = net(xx).softmax(-1).numpy()
            preds.append(z[:, :, 2] - z[:, :, 0])
    pred = np.stack(preds)
    options = []
    for w in (0.0, 0.25, 0.5):
        z = pred[:, :, 0] + w * pred[:, :, 1]
        low = z.mean(0) - 1.5 * z.std(0)
        for threshold in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
            options.append(dict(weight=w, threshold=threshold, **eval_choose(low, y, c, t, ids, val, threshold)))

    def net(d):
        return d["gains"] - 2 * d["harms"]

    useful = [o for o in options if net(o["confirmation"]) > 0 and net(o["discovery"]) > 0 and net(o["terminal"]) >= 0]
    best = max(useful or options, key=lambda o: (net(o["terminal"]), net(o["confirmation"]), net(o["discovery"])))
    z = pred[:, :, 0] + best["weight"] * pred[:, :, 1]
    low = z.mean(0) - 1.5 * z.std(0)
    report = dict(
        enabled=bool(useful),
        pairs=len(x),
        groups=len(np.unique(seeds)),
        roots=[len(np.unique(ids[p])) for p in (tr, val, test)],
        chosen=best,
        held=eval_choose(low, y, c, t, ids, test, best["threshold"]),
        options=options,
    )
    ck = dict(
        mu=torch.tensor(mu),
        sd=torch.tensor(sd),
        members=members,
        enabled=bool(useful),
        threshold=best["threshold"],
        terminal_weight=best["weight"],
        report=report,
    )
    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != "options"}), flush=True)


class DiscardRanker:
    def __init__(self, path, inner=None):
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.enabled = d["enabled"]
        self.mu = d["mu"].numpy()
        self.sd = d["sd"].numpy()
        self.threshold = d["threshold"]
        self.weight = d["terminal_weight"]
        self.inner = inner
        self.members = []
        self.changed = self.eligible = 0
        for state in d["members"]:
            m = Net(len(self.mu))
            m.load_state_dict(state)
            self.members.append(m.eval())

    @torch.no_grad()
    def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
        a, p = (
            self.inner.act(model, dev, obs, sel, mask, spec, hctx, comp, decks)
            if self.inner
            else greedy([model], dev, obs, sel, mask, spec, hctx, comp)
        )
        if not self.enabled:
            return a, p
        vmap = model.sel_vmap.cpu().numpy()
        support = (obs[:, 1] == 1) & mask[:, DISCARD].astype(bool) & (obs[:, 14] > 0) & (comp[3][:, :, 1].max(1) < 0.5)
        for j in np.flatnonzero(support & (PLAY[a] | (a == DISCARD))):
            lo, hi, bits = map(int, spec[j, vmap[DISCARD]])
            hand = [q for q in range(24) if bits & (1 << q)]
            # The trained curriculum covers normal <=10-card hands. Abstain
            # outside support rather than pretend to know combinatorial states.
            if len(hand) > 10:
                continue
            base = macro(a[j], p[j][p[j] >= 0])
            arms = [
                (DISCARD, q)
                for n in range(max(1, lo), min(5, hi, len(hand)) + 1)
                for q in itertools.combinations(hand, n)
                if canonical((DISCARD, q)) != canonical(base)
            ]
            if not arms:
                continue
            aa, ap = act_arrays(arms)
            ba, bp = act_arrays([base] * len(arms))
            n = len(arms)
            o = np.repeat(obs[j : j + 1], n, 0)
            c = [np.repeat(z[j : j + 1], n, 0) for z in comp]
            x = augmented(o, c, np.full(n, decks[j]), ba, bp, aa, ap)
            z = torch.tensor(np.clip((x - self.mu) / self.sd, -8, 8))
            pred = []
            for m in self.members:
                q = m(z).softmax(-1).numpy()
                pred.append(q[:, 0, 2] - q[:, 0, 0] + self.weight * (q[:, 1, 2] - q[:, 1, 0]))
            v = np.stack(pred)
            low = v.mean(0) - 1.5 * v.std(0)
            k = int(np.argmax(low))
            self.eligible += 1
            if low[k] > self.threshold:
                assert allowed(int(aa[k]), ap[k][ap[k] >= 0], mask[j], spec[j], vmap)
                a[j], p[j] = aa[k], ap[k]
                self.changed += 1
        return a, p


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--out", default=str(BASE / "own_discard_ranker.pt"))
    train(q.parse_args())
