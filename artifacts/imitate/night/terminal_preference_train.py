"""Research actor update from paired terminal/ante outcomes of actual legal plans.

No imported weights, no terminal-only imitation of winning games, no forced
agreement with the incumbent. Soft targets reflect discordant matched worlds;
source lineages are kept disjoint. The combined checkpoint ABI is unchanged.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
from contextlib import closing
from pathlib import Path

import antezero_sim
import judged
import numpy as np
import review_plans as Q
import torch
from own_terminal_teacher import SuccessorNative
from strategic_fact_ranker import lineage_split
from train_labels import likelihood

E = Q.exact
HEADS = ("verb_head.", "glob_head.", "sel_q.2.", "sel_k.", "sel_cond.")


def plan(x):
    return Q.key([x] if len(x) == 2 and isinstance(x[0], int) else x)


def observations(paths, sha, native):
    rows = []
    seen = set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r.get("status") != "complete" or "ends" not in r:
                continue
            root = r["root"]
            if root["source_actor"] != sha or root["source_native"] != native:
                raise ValueError("terminal preference source actor/native mismatch")
            arms = [plan(x) for x in r.get("arms", [r.get("current"), r.get("rival")])]
            worlds = tuple(r.get("worlds", r.get("confirmation_worlds", ())))
            if len(worlds) < 8 or len(set(worlds)) != len(worlds):
                continue
            ends = r["ends"]
            if len(arms) != len(ends) or any(x is None for x in ends):
                continue
            candidates = []
            for i, j in itertools.combinations(range(len(arms)), 2):
                if arms[i] == arms[j] or any(v is None for v in ends[i] + ends[j]):
                    continue
                if len(ends[i]) != len(worlds) or len(ends[j]) != len(worlds):
                    raise ValueError("terminal world count mismatch")
                if any(not Q.STAYS[a] for arm in (arms[i], arms[j]) for a, _ in arm[:-1]):
                    continue
                pair = (root["seed"], root["source_step"], arms[i], arms[j], worlds)
                if pair in seen:
                    continue
                seen.add(pair)
                win = np.array([[float(v[1]) for v in ends[k]] for k in (i, j)])
                ante = np.array([[float(v[1] or v[2] > root["ante"]) for v in ends[k]] for k in (i, j)])
                delta = (win[1] - win[0]) + (0.5 if root["ante"] <= 2 else 0.25) * (ante[1] - ante[0])
                positive = np.maximum(delta, 0).sum()
                negative = np.maximum(-delta, 0).sum()
                if positive + negative <= 0:
                    continue
                target = float((positive + 1) / (positive + negative + 2))
                candidates.append(
                    dict(
                        arms=(arms[i], arms[j]),
                        target=target,
                        weight=min(3.0, float(np.sqrt(positive + negative))),
                        terminal_delta=float((win[1] - win[0]).mean()),
                        ante_delta=float((ante[1] - ante[0]).mean()),
                    )
                )
            if candidates:
                for v in candidates:
                    v["weight"] /= len(candidates)
                rows.append(dict(root=root, candidates=candidates, domain=Path(path).name))
    return rows


def packets(rows, model_path, rec):
    roots = [r["root"] for r in rows]
    data = []
    pairs = []
    with closing(SuccessorNative(roots, 1, receipt=rec, model_path=model_path, threads=1)) as native:
        for i, r in enumerate(rows):
            cache = {}

            def capture(arm):
                live = native.reset([(i, 0)], False)
                on, b, p = native.input_rows(live)
                if not all(native.verify(on, [i])):
                    raise ValueError("source root fingerprint differs")
                ids = []
                for step, (a, q) in enumerate(arm):
                    act = np.array([a], np.int32)
                    picks = E.pad_macro(a, q)[None].astype(np.int32)
                    E.decision_disposition(b[2], b[3], b[4], p.zone_counts, act, picks)
                    prefix = arm[:step]
                    if prefix not in cache:
                        cache[prefix] = len(data)
                        data.append([x[0].copy() for x in (*b, *p.arrays())])
                    ids.append(cache[prefix])
                    if step + 1 < len(arm):
                        info = native.core.step_active(act, picks, live, *native.buf)
                        if info["illegal"][0] or info["terminated"][0] or any(info[k][0] for k in Q.L.BAD):
                            raise ValueError("unsupported fixed public prefix")
                        on, b, p = native.input_rows(live)
                return ids

            for v in r["candidates"]:
                try:
                    ids = [capture(arm) for arm in v["arms"]]
                except (ValueError, RuntimeError, E.UnsupportedPublicEvidence, E.CapacityOverflow):
                    continue
                pairs.append(dict(**v, rows=ids, seed=roots[i]["seed"], domain=r["domain"]))
    if not pairs:
        raise ValueError("no exact supported preference packets")
    return [np.stack(x) for x in zip(*data, strict=True)], pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("labels", nargs="+", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    torch.manual_seed(29)
    torch.set_num_threads(3)
    rec = E.native_receipt_fields(E.native_binary_sha(antezero_sim))
    sha = Q.L.sha(a.model)
    rows = observations(a.labels, sha, rec["native"])
    data, pairs = packets(rows, a.model, rec)
    train = [i for i, r in enumerate(pairs) if lineage_split(r["seed"]) < 8]
    held = [i for i, r in enumerate(pairs) if lineage_split(r["seed"]) >= 8]
    if min(len({pairs[i]["seed"] for i in train}), len({pairs[i]["seed"] for i in held})) < 8:
        raise ValueError("insufficient disjoint lineage groups")
    ck = judged.read(a.model)
    m = judged.network_part(ck, antezero_sim.balatro_obs_layout()[0], antezero_sim, rec, a.device)
    m.requires_grad_(False)
    params = {k: v.requires_grad_(True) for k, v in m.named_parameters() if k == "sel_stop" or k.startswith(HEADS)}
    if not all(any(k.startswith(prefix) for k in params) for prefix in HEADS) or "sel_stop" not in params:
        raise ValueError("pinned action head layout differs")

    def batches(ids):
        return [ids[i : i + a.batch] for i in range(0, len(ids), a.batch)]

    def odds(ids):
        rows, moves, counts = [], [], []
        for i in ids:
            for rs, arm in zip(pairs[i]["rows"], pairs[i]["arms"], strict=True):
                rows.extend(rs)
                moves.extend(arm)
                counts.append(len(arm))
        lp = likelihood(m, a.device, data, rows, moves)
        sums = torch.stack([x.sum() for x in torch.split(lp, counts)]).reshape(-1, 2)
        return sums[:, 1] - sums[:, 0]

    with torch.no_grad():
        ref = torch.cat([odds(b) for b in batches(list(range(len(pairs))))]).detach()

    def metrics(ids):
        with torch.no_grad():
            changes = torch.cat([odds(b) - ref[b] for b in batches(ids)])
            target = torch.tensor([pairs[i]["target"] for i in ids], device=a.device)
            return dict(
                pairs=len(ids),
                lineages=len({pairs[i]["seed"] for i in ids}),
                mean_change=float(changes.abs().mean()),
                soft_preference_loss=float(torch.nn.functional.binary_cross_entropy_with_logits(changes, target)),
            )

    before = dict(train=metrics(train), held=metrics(held))
    opt = torch.optim.AdamW(params.values(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(29)
    for epoch in range(a.epochs):
        for ids in batches(list(rng.permutation(train))):
            opt.zero_grad()
            logits = odds(ids) - ref[ids]
            target = torch.tensor([pairs[i]["target"] for i in ids], device=a.device)
            weights = torch.tensor([pairs[i]["weight"] for i in ids], device=a.device)
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights
            ).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1)
            opt.step()
        print("epoch", epoch + 1, metrics(train), metrics(held), flush=True)
    state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    changed = [k for k in state if not torch.equal(state[k], ck["network"][k])]
    if not changed or any(k not in params for k in changed):
        raise ValueError("frozen weights changed or no update")
    ck["network"] = state
    ck["head"]["network_sha"] = judged.digest(state)
    tmp = a.out.with_suffix(".part")
    torch.save(ck, tmp)
    tmp.replace(a.out)
    judged.read(a.out)
    report = dict(
        before=before,
        after=dict(train=metrics(train), held=metrics(held)),
        domains=dict(collections.Counter(r["domain"] for r in pairs)),
        positive=sum(r["target"] > 0.5 for r in pairs),
        negative=sum(r["target"] < 0.5 for r in pairs),
        model=Q.L.sha(a.out),
        source=sha,
        native=rec["native"],
        promoted=False,
    )
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
