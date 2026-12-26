"""Calibrate the current actor's terminal critic on its own complete games.

Readouts are cached by exact actor, source and simulator identity. Source games
are disjoint across fit, epoch selection and final acceptance. The policy
weights are copied unchanged; an unqualified critic is never saved.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import antezero_sim
import numpy as np
import torch
from computed import load_policy, on_device
from imitate import cool, gpu
from label_journal import CLEAN_NATIVE, Journal, encode, require_clean_native, sha
from own_curriculum import CLEAN_ACTOR, CLEAN_VALUE_VERSION, clean_plan_exclusions, clean_training_games, partition
from own_terminal_teacher import BASE, Native
from selfplay_own import add_win_head, forward_dual
from torch import nn


def examples(source, per_game, excluded):
    rows = []
    for ep in clean_training_games(source, excluded):
        roots = ep["roots"]
        for i in np.linspace(0, len(roots) - 1, min(per_game, len(roots)), dtype=int):
            rows.append(dict(roots[i], outcome=ep["outcome"]))
    return rows


@torch.no_grad()
def extract(args, rows, plan_hashes):
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    meta = dict(
        model=sha(args.start),
        source=sha(args.source),
        native=sha(wheel),
        per_game=args.roots_per_game,
        device=args.device,
        slots=args.slots,
        version=CLEAN_VALUE_VERSION,
        terminal_plan_sha=plan_hashes,
        source_manifest=sha(Path(args.source).with_suffix("").with_suffix(".manifest.json")),
        precision="FP32",
        torch=str(torch.__version__),
        torch_threads=torch.get_num_threads(),
        native_threads=1,
    )
    tasks = [(i,) for i in range(len(rows))]
    if meta["model"] != CLEAN_ACTOR or meta["native"] != CLEAN_NATIVE:
        raise ValueError("clean critic requires exact b25 actor and corrected wheel")
    journal = Journal(BASE / f"clean_value_features_{CLEAN_NATIVE[:8]}_v2.sqlite3", "critic-readout", encode(meta))
    dev = torch.device(args.device)
    model = None
    if dev.type == "cuda":
        cool()
    try:
        saved = journal.load(tasks)
        pending = [i for (i,) in tasks if (i,) not in saved]
        print(json.dumps(dict(resumed=len(saved), total=len(rows), provenance=meta)), flush=True)
        if not rows:
            raise RuntimeError("no complete source games")
        for start in range(0, len(pending), args.slots):
            while (BASE / "pause_clean_value").exists():
                time.sleep(2)
            ix = pending[start : start + args.slots]
            native = Native([rows[i] for i in ix], len(ix), threads=1)
            try:
                reachable = [i for i in range(len(ix)) if native.ids[i] >= 0]
                values = {(i,): None for i in ix}
                if not reachable:
                    raise RuntimeError("corrected harvest root is not replayable")
                active = native.reset([(i, 69_991_000_000) for i in reachable], False)
                on, b, comp = native.input_rows(active)
                valid = native.verify(on, reachable)
                if len(reachable) != len(ix) or not all(valid):
                    raise RuntimeError("corrected harvest root replay disagrees with recorded fingerprint")
                with gpu() if dev.type == "cuda" else contextlib.nullcontext():
                    if model is None:
                        model, _ = load_policy(args.start, native.env.groups, "cpu")
                        model = add_win_head(model, None).eval()
                    model.to(dev)
                    obs, sel, _, _, hctx = b
                    x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
                    _, _, ro = forward_dual(model, x, obs, on_device(dev, comp, hctx))
                    vals = ro.cpu().numpy()
                    if dev.type == "cuda":
                        model.to("cpu")
                        torch.cuda.empty_cache()
                values.update(
                    {
                        (ix[i],): vals[k].tolist() if ok else None
                        for k, (i, ok) in enumerate(zip(reachable, valid, strict=True))
                    }
                )
                journal.write([(i,) for i in ix], values)
                saved.update(values)
                print(json.dumps(dict(completed=len(saved), total=len(rows))), flush=True)
            finally:
                native.close()
        if model is None:
            native = Native(rows[:1], 1, threads=1)
            try:
                model, _ = load_policy(args.start, native.env.groups, "cpu")
                model = add_win_head(model, None).eval()
            finally:
                native.close()
        valid = [i for (i,) in tasks if saved[i,] is not None]
        if len(valid) != len(rows):
            raise RuntimeError("incomplete replay-verified clean critic readouts")
        x = torch.tensor([saved[i,] for i in valid], dtype=torch.float32)
        y = torch.tensor([float(rows[i]["outcome"]["won"]) for i in valid])
        split = torch.tensor([partition(rows[i]["seed"]) for i in valid])
        return x, y, split, model.terminal_win.cpu(), meta
    finally:
        journal.close()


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
    p.add_argument("--start", default=str(BASE / "b_25_last.pt"))
    p.add_argument("--out", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--roots-per-game", type=int, default=3)
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.manual_seed(174)
    torch.set_num_threads(2)
    if (
        Path(args.out).exists()
        or Path(args.out).name.startswith("own_value_pretrained")
        or Path(args.out).parent.resolve() != BASE.resolve()
        or min(args.epochs, args.slots, args.roots_per_game) < 1
    ):
        raise ValueError("clean value output must be new and isolated")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require_clean_native(sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))))
    excluded, plan_hashes = clean_plan_exclusions(args.source)
    rows = examples(args.source, args.roots_per_game, excluded)
    x, y, split, head, meta = extract(args, rows, plan_hashes)
    tr, va, te = split >= 2, split == 1, split == 0
    if not all(bool(z.any()) for z in (tr, va, te)):
        raise RuntimeError("all three source-game partitions must be represented")
    base_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    base_val = metrics(head, x[va], y[va])
    best = (base_val["nll"], base_state, base_val, 0)
    print(
        json.dumps(
            dict(
                accepted=len(y),
                rejected=len(rows) - len(y),
                train=int(tr.sum()),
                val=int(va.sum()),
                test=int(te.sum()),
                baseline_val=base_val,
            )
        ),
        flush=True,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    ids = torch.where(tr)[0]
    for epoch in range(args.epochs):
        for j in ids[torch.randperm(len(ids))].split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(head(x[j]).squeeze(-1), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = metrics(head, x[va], y[va])
        print(json.dumps(dict(epoch=epoch + 1, **m)), flush=True)
        if m["nll"] < best[0]:
            best = (m["nll"], {k: v.detach().clone() for k, v in head.state_dict().items()}, m, epoch + 1)
    head.load_state_dict(base_state)
    base_test = metrics(head, x[te], y[te])
    head.load_state_dict(best[1])
    test = metrics(head, x[te], y[te])
    enabled = best[3] > 0 and test["nll"] < base_test["nll"] and test["brier"] < base_test["brier"]
    report = dict(
        qualified=enabled,
        validation=best[2],
        baseline_validation=base_val,
        test=test,
        baseline_test=base_test,
        epoch=best[3],
        rows=len(y),
        split="whole seed hash%5; validation=1; test=0; exclude all terminal plan lineages",
        target="behavior-policy recorded terminal wins, not stochastic on-policy value",
        provenance=meta,
    )
    if enabled:
        ck = torch.load(args.start, map_location="cpu", weights_only=True)
        ck["terminal_head"] = best[1]
        ck["terminal_calibration"] = report
        dest = Path(args.out)
        tmp = dest.with_suffix(".tmp")
        torch.save(ck, tmp)
        tmp.replace(dest)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
