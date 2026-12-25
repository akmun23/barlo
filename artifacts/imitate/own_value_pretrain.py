"""Calibrate a terminal-win critic on own full games without changing the policy."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from computed import load_policy, on_device
from imitate import cool, gpu
from own_terminal_teacher import BASE, Native
from selfplay_own import add_win_head, forward_dual
from torch import nn


def examples():
    # Entire runs, not observations, assigned to validation.
    rows = []
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        if ep["outcome"]["terminated"]:
            rows.extend(ep["roots"])
    return rows


@torch.no_grad()
def extract(path, rows):
    native = Native(rows, 384)
    dev = torch.device("cuda")
    data, labels, group = [], [], []
    cool()
    with gpu():
        model, _ = load_policy(path, native.env.groups, str(dev))
        model = add_win_head(model, path).to(dev).eval()
        for start in range(0, len(rows), native.n):
            inds = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
            if not inds:
                continue
            active = native.reset([(i, 69_991_000_000) for i in inds], False)
            on, b, comp = native.input_rows(active)
            valid = np.array(native.verify(on, inds))
            obs, sel, _, _, hctx = b
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            _, _, ro = forward_dual(model, x, obs, on_device(dev, comp, hctx))
            data.append(ro.cpu().numpy()[valid])
            accepted = [rows[i] for i, ok in zip(inds, valid, strict=True) if ok]
            labels.extend(float(r["outcome"]["won"]) for r in accepted)
            group.extend(int(r["seed"]) % 5 == 0 for r in accepted)
        head = model.terminal_win.cpu()
    native.close()
    return torch.from_numpy(np.concatenate(data)), torch.tensor(labels), torch.tensor(group, dtype=torch.bool), head


def metrics(head, x, y):
    with torch.no_grad():
        p = head(x).squeeze(-1).sigmoid()
        return dict(
            nll=float(nn.functional.binary_cross_entropy(p, y)),
            brier=float((p - y).square().mean()),
            accuracy=float(((p >= 0.5) == y.bool()).float().mean()),
            mean=float(p.mean()),
            truth=float(y.mean()),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=str(BASE / "own_curriculum_candidate.pt"))
    p.add_argument("--out", default=str(BASE / "own_value_pretrained.pt"))
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    torch.manual_seed(174)
    torch.set_num_threads(2)
    rows = examples()
    x, y, held, head = extract(args.start, rows)
    print(
        json.dumps(
            dict(
                accepted=len(y),
                rejected=len(rows) - len(y),
                train=int((~held).sum()),
                held=int(held.sum()),
                baseline=metrics(head, x[held], y[held]),
            )
        ),
        flush=True,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    tr = torch.where(~held)[0]
    best = None
    for epoch in range(args.epochs):
        for j in tr[torch.randperm(len(tr))].split(256):
            v = nn.functional.binary_cross_entropy_with_logits(head(x[j]).squeeze(-1), y[j])
            opt.zero_grad()
            v.backward()
            opt.step()
        m = metrics(head, x[held], y[held])
        print(json.dumps(dict(epoch=epoch + 1, **m)), flush=True)
        if best is None or m["nll"] < best[0]:
            best = (m["nll"], {k: v.detach().clone() for k, v in head.state_dict().items()}, m, epoch + 1)
    ck = torch.load(args.start, map_location="cpu", weights_only=True)
    ck["terminal_head"] = best[1]
    ck["terminal_calibration"] = dict(held_metrics=best[2], epoch=best[3], rows=len(y), split="whole seed%5")
    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)
    print(json.dumps(ck["terminal_calibration"]), flush=True)


if __name__ == "__main__":
    main()
