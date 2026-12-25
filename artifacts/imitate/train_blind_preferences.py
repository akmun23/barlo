"""Distill paired, terminal-screened rescue choices with incumbent retention."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import greedy, load_policy
from imitate import cool, gpu
from own_terminal_teacher import BASE, Native
from selfplay_own import add_win_head, evaluate
from torch import nn


def macro(a, p):
    return int(a), tuple(int(s) for s in p)


def canonical(m):
    a, p = m
    return ("PLAY" if ACTIONS[a].startswith("PLAY") else ACTIONS[a], tuple(p))


def group(r):
    # Source game held out as a unit, not individual decisions.
    return (int(r["seed"]) + sum(map(ord, r["deck"]))) % 5 == 0


def load_data():
    report = json.loads((BASE / "own_blind_teacher.json").read_text())
    roots = []
    pairs = []
    for r in report["roots"]:
        # Clear improvement must survive independent future samples and no net terminal harm.
        if r["plus"] < r["minus"] + 3 or r.get("terminal_plus", 0) < r.get("terminal_minus", 0):
            continue
        a, b = [macro(*m) for m in r["actions"]]
        if canonical(a) == canonical(b):
            continue
        i = len(roots)
        roots.append(r["root"])
        strength = (r["plus"] - r["minus"]) / len(r["confirmation"][0])
        pairs.append((i, a, b, strength))
    controls = []
    for line in gzip.open(BASE / "own_risk_harvest.jsonl.gz", "rt"):
        e = json.loads(line)
        if e["outcome"]["won"]:
            controls.extend(e["roots"])
    strategic = []
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        e = json.loads(line)
        if e["outcome"]["terminated"]:
            strategic.extend(e["roots"])
    rng = np.random.default_rng(42)
    # Retain exact incumbent behaviour on both game types; source games stay distinct.
    control = []
    for bank, n in ((controls, 160), (strategic, 180)):
        groups = set()
        for j in rng.permutation(len(bank)):
            r = bank[j]
            key = r["deck"], r["seed"]
            if key in groups:
                continue
            groups.add(key)
            i = len(roots)
            roots.append(r)
            control.append((i, macro(r["action"], r["picks"])))
            if len(groups) >= n:
                break
    return roots, pairs, control


def pack(native, roots):
    keep = []
    valid = np.zeros(len(roots), bool)
    raw = []
    for start in range(0, len(roots), native.n):
        inds = [i for i in range(start, min(start + native.n, len(roots))) if native.ids[i] >= 0]
        if len(inds) != min(native.n, len(roots) - start):
            raise RuntimeError("root could not replay")
        active = native.reset([(i, 73_998_000_000) for i in inds], False)
        on, b, c = native.input_rows(active)
        valid[inds] = native.verify(on, inds)
        keep.append([np.concatenate(b[:2], 1), *b[2:], *c])
        raw.append(b)
    data = [np.concatenate(x, 0) for x in zip(*keep, strict=True)]
    original = [np.concatenate(x, 0) for x in zip(*raw, strict=True)]
    return data, original, valid


def input_at(data, i):
    return [z[i] for z in data]


def act_arrays(arms):
    a = np.asarray([m[0] for m in arms], np.int32)
    p = np.full((len(arms), 5), -1, np.int32)
    for j, m in enumerate(arms):
        p[j, : len(m[1])] = m[1]
    return a, p


def logps(model, dev, data, ids, arms):
    a, p = act_arrays(arms)
    lp, _, _, _ = evaluate(model, dev, input_at(data, ids), a, p)
    return lp


@torch.no_grad()
def stats(model, dev, data, raw, pairs, controls, refpair, refctrl, held):
    pi = [j for j, (i, *_) in enumerate(pairs) if held[i]]
    ci = [j for j, (i, _) in enumerate(controls) if held[i]]
    if not pi or not ci:
        return None
    ids = np.asarray([pairs[j][0] for j in pi], int)
    a = [pairs[j][1] for j in pi]
    b = [pairs[j][2] for j in pi]
    gains = (logps(model, dev, data, ids, b) - logps(model, dev, data, ids, a) - refpair[pi]).cpu().numpy()
    cids = np.asarray([controls[j][0] for j in ci], int)
    control_delta = (logps(model, dev, data, cids, [controls[j][1] for j in ci]) - refctrl[ci]).cpu().numpy()
    aa, pp = greedy([model], dev, *(z[ids] for z in raw), [z[ids] for z in data[4:]])
    actual = [canonical(macro(k, p[p >= 0])) for k, p in zip(aa, pp, strict=True)]
    pref = sum(m == canonical(v) for m, v in zip(actual, b, strict=True))
    incumbent = sum(m == canonical(v) for m, v in zip(actual, a, strict=True))
    return dict(
        held=len(pi),
        mean_preference_shift=float(gains.mean()),
        positive_shift=float((gains > 0).mean()),
        alternative_greedy=pref,
        incumbent_greedy=incumbent,
        retention_logp_change=float(control_delta.mean()),
        retention_rms=float(np.sqrt((control_delta**2).mean())),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(BASE / "own_blind_distill.pt"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--pick-only", action="store_true")
    args = p.parse_args()
    roots, pairs, control = load_data()
    native = Native(roots, 384)
    data, raw, valid = pack(native, roots)
    held = np.asarray([group(r) for r in roots])
    pairs = [r for r in pairs if valid[r[0]]]
    control = [r for r in control if valid[r[0]]]
    print(
        json.dumps(
            dict(
                preferences=len(pairs),
                controls=len(control),
                rejected=int((~valid).sum()),
                held_preferences=int(sum(held[i] for i, *_ in pairs)),
            )
        ),
        flush=True,
    )
    cool()
    torch.set_num_threads(2)
    torch.manual_seed(941)
    rng = np.random.default_rng(941)
    dev = torch.device("cuda")
    start = str(BASE / "own_value_pretrained.pt")
    with gpu():
        model, config = load_policy(start, native.env.groups, str(dev))
        model = add_win_head(model, start).to(dev).eval()
        native.close()
        with torch.no_grad():
            ids = np.array([r[0] for r in pairs])
            refpair = logps(model, dev, data, ids, [r[2] for r in pairs]) - logps(
                model, dev, data, ids, [r[1] for r in pairs]
            )
            refctrl = torch.cat(
                [
                    logps(
                        model,
                        dev,
                        data,
                        np.array([r[0] for r in control[k : k + 64]]),
                        [r[1] for r in control[k : k + 64]],
                    )
                    for k in range(0, len(control), 64)
                ]
            )
        policy_heads = (
            "sel_q.",
            "sel_k.",
            "sel_cond.",
            "sel_verb.",
            "sel_stop",
            "sel_he",
            "hand_emb.",
            "computed.pick.",
        )
        if not args.pick_only:
            policy_heads += ("glob_head.", "verb_head.", "jmove_gate.")
        for name, q in model.named_parameters():
            q.requires_grad_(name.startswith(policy_heads))
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.01)
        print(
            json.dumps(
                dict(
                    trainable=sum(q.numel() for q in model.parameters() if q.requires_grad),
                    baseline=stats(model, dev, data, raw, pairs, control, refpair, refctrl, held),
                )
            ),
            flush=True,
        )
        train = np.asarray([j for j, (i, *_) in enumerate(pairs) if not held[i]])
        retain = np.asarray([j for j, (i, _) in enumerate(control) if not held[i]])
        best = None
        for epoch in range(args.epochs):
            model.eval()  # no dropout mismatch; gradients still enabled
            for q in np.array_split(rng.permutation(train), max(1, (len(train) + 7) // 8)):
                # Balanced batches from the whole set, with matched root weights and unrelated retention.
                c = rng.choice(retain, size=min(48, len(retain)), replace=False)
                ids = np.asarray([pairs[k][0] for k in q])
                a = [pairs[k][1] for k in q]
                b = [pairs[k][2] for k in q]
                la = logps(model, dev, data, ids, a)
                lb = logps(model, dev, data, ids, b)
                delta = lb - la - refpair[q]
                w = torch.tensor([pairs[k][3] for k in q], device=dev)
                preference = (nn.functional.softplus(-delta) * w).mean()
                # Anchor the incumbent likelihood on original successful and strategic decisions.
                cids = np.asarray([control[k][0] for k in c])
                lc = logps(model, dev, data, cids, [control[k][1] for k in c])
                loss = preference - 0.04 * (w * lb).mean() + 0.5 * (lc - refctrl[c]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            model.eval()
            val = stats(model, dev, data, raw, pairs, control, refpair, refctrl, held)
            print(json.dumps(dict(epoch=epoch + 1, **val)), flush=True)
            quality = val["mean_preference_shift"] - 0.8 * val["retention_rms"]
            if best is None or quality > best[0]:
                best = (
                    quality,
                    {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                        if not k.startswith("terminal_win.")
                    },
                    val,
                    epoch + 1,
                )
        ck = torch.load(start, map_location="cpu", weights_only=True)
        ck["model"] = best[1]
        ck["distill"] = dict(
            epoch=best[3], held=best[2], pairs=len(pairs), controls=len(control), own_native_terminal_screened=True
        )
        dest = Path(args.out)
        tmp = dest.with_suffix(".tmp")
        torch.save(ck, tmp)
        tmp.replace(dest)
        print(json.dumps(ck["distill"]), flush=True)


if __name__ == "__main__":
    main()
