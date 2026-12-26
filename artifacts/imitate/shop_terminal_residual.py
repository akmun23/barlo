"""Private, CPU-only frozen-actor shop residual feasibility experiment.

Own terminal worlds only. No policy/checkpoint publication, no actor updates.
All uncertain comparisons are signed empirical targets; no tie-logit anchor.
"""

from __future__ import annotations

import collections
import itertools
import json
import sqlite3
import zlib
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import DECKS
from computed import load_policy
from opus_strategic_ranker import KIND, columns, policy_logp, shortlist
from own_terminal_teacher import BASE, MODEL, Native
from own_unified_preferences import Provenance, arm, canonical, paired, seed_group, sha, split, terminal, validate

SOURCES = ("coverage_teacher", "shop_joint_followup_teacher", "strategic_racing")
PARTS = ("train", "val", "test")
CAP = 0.5


def label_rows(proof):
    roots, pairs = [], []
    seen = set()
    for source in SOURCES:
        report = json.loads((BASE / f"{source}.json").read_text())
        for row in report["roots"]:
            root = row["root"]
            if root.get("family") != "shop":
                continue
            actions, vals, seeds = terminal(source, row)
            if not actions or not seeds or set(seeds) & set(row.get("seeds", [])):
                continue
            if not proof.label(source, report, row, actions, vals, seeds).startswith("verified:"):
                continue
            i = len(roots)
            roots.append(root)
            for (a, x), (b, y) in itertools.combinations(zip(actions, vals, strict=True), 2):
                a, b = arm(a), arm(b)
                if a[1] or b[1] or canonical(a) == canonical(b) or not KIND[a[0]] or not KIND[b[0]]:
                    continue
                stat = paired(x, y)
                if stat is None:
                    continue
                g, h, n, _ = stat
                key = root["script"], tuple(sorted((a, b))), tuple(seeds)
                if key not in seen:
                    pairs.append((i, a, b, g, h, n))
                    seen.add(key)
    return roots, pairs


def own_controls(roots, proof):
    # Read exact recorded winner payloads from the matching durable native
    # run, not an unverified JSON export. Never overlap label seed groups.
    used = {seed_group(r) for r in roots}
    counts = collections.Counter()
    controls = []
    with sqlite3.connect(f"file:{BASE / 'overnight_coverage.sqlite3'}?mode=ro", uri=True) as db:
        runs = [
            r
            for (r,) in db.execute("SELECT DISTINCT run FROM games")
            if all(
                json.loads(r).get(k) == v
                for k, v in (("model", proof.model), ("native", proof.native), ("ranker", proof.ranker))
            )
        ]
        if len(runs) != 1:
            raise ValueError("ambiguous or missing exact own-winner provenance")
        for (payload,) in db.execute("SELECT payload FROM games WHERE run=? ORDER BY seed,deck", (runs[0],)):
            if all(counts[p] >= (32 if p == "train" else 16) for p in PARTS):
                break
            episode = json.loads(zlib.decompress(payload))
            outcome = episode["outcome"]
            if not (outcome["terminated"] and outcome["won"]):
                continue
            for root in episode["roots"]:
                if root["family"] != "shop" or root["picks"] or not KIND[root["action"]]:
                    continue
                seed, part = seed_group(root), split(root)
                if seed in used or counts[part] >= (32 if part == "train" else 16):
                    continue
                controls.append((len(roots), arm([root["action"], root["picks"]])))
                roots.append(root)
                used.add(seed)
                counts[part] += 1
                break
    return controls


def residual(model, x, family):
    # Identity exactly outside supported family, including zero residual.
    return CAP * torch.tanh(model(x).squeeze(-1)) if family == "shop" else torch.zeros(x.shape[0])


def select(logs, correction, incumbent, enabled=True):
    # Explicit incumbent takes ties; disabling or zero correction is exact.
    if not enabled or not np.any(correction):
        return incumbent
    scores = logs + correction
    return int(np.argmax(scores)) if scores.max() > scores[incumbent] else incumbent


def grouped_weights(ids, roots):
    counts = collections.Counter(seed_group(roots[i]) for i in ids)
    return torch.tensor([1 / counts[seed_group(roots[i])] for i in ids], dtype=torch.float32)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dev = torch.device("cpu")
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    proof = Provenance(sha(MODEL), sha(wheel), sha(BASE / "own_blind_ranker_extended_last.pt"))
    try:
        roots, pairs = label_rows(proof)
        controls = own_controls(roots, proof)
    finally:
        proof.close()
    native = Native(roots, 32)
    try:
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        obs_len = native.buf[0].shape[1]
        roots, data, pairs, _, controls = validate(native, model, roots, pairs, [], controls)
    finally:
        native.close()
    obs, sel = data[0][:, :obs_len], data[0][:, obs_len:]
    mask, spec, hctx, comp = data[1], data[2], data[3], data[4:]
    logs = np.concatenate(
        [
            policy_logp(model, dev, obs[at], sel[at], mask[at], hctx[at], [z[at] for z in comp])
            for at in np.array_split(np.arange(len(roots)), max(1, (len(roots) + 31) // 32))
        ]
    )
    arms = collections.defaultdict(set)
    for i, a, b, *_ in pairs:
        arms[i].update((a[0], b[0]))
    ctl = {}
    vmap = model.sel_vmap.cpu().numpy()
    for i, a in controls:
        base = int(np.argmax(logs[i]))
        if base != a[0]:
            continue  # recorded action must agree with exact frozen greedy actor
        candidates = [q for q in shortlist(base, mask[i], spec[i], vmap, logs[i], comp[1][i]) if KIND[q]]
        if len(candidates) > 1:
            ctl[i] = base
            arms[i].update(candidates)
    keys = [(i, a) for i in sorted(arms) for a in sorted(arms[i])]
    row, act = np.array(keys).T
    f = columns(
        obs[row], comp[1][row], comp[0][row], logs[row], np.array([DECKS.index(r["deck"]) for r in roots])[row], act
    )
    # Compact public features, independent of latent actor representations.
    features = [
        v
        for k, v in f.items()
        if k.startswith(("kind ", "card "))
        or k
        in (
            "effect known",
            "effect log",
            "effect ratio",
            "effect clear",
            "effect deficit",
            "price",
            "price share",
            "interest",
            "joker room",
            "policy",
        )
    ]
    x = torch.tensor(np.column_stack(features), dtype=torch.float32)
    lookup = {k: j for j, k in enumerate(keys)}
    bypart = {p: [r for r in pairs if split(roots[r[0]]) == p] for p in PARTS}
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01)

    def pair_data(part):
        pp = bypart[part]
        ids = [r[0] for r in pp]
        a = [lookup[i, lo[0]] for i, lo, *_ in pp]
        b = [lookup[i, hi[0]] for i, _, hi, *_ in pp]
        target = torch.tensor([(g - h) / n for _, _, _, g, h, n in pp], dtype=torch.float32)
        return a, b, target, grouped_weights(ids, roots)

    a, b, y, w = pair_data("train")
    control_pairs = [
        (i, lookup[i, base], lookup[i, other])
        for i, base in ctl.items()
        if split(roots[i]) == "train"
        for other in arms[i]
        if other != base
    ]
    ci, cb, co = zip(*control_pairs, strict=True)
    cw = grouped_weights(ci, roots)
    for _ in range(100):
        r = residual(net, x, "shop")
        delta = (r[b] - r[a]) / 2
        loss = (w * (delta - y).square()).sum() / w.sum()
        # Preserve incumbent on independent same-family winner controls.
        excess = torch.relu(
            r[list(co)]
            - r[list(cb)]
            + torch.tensor([logs[i, keys[j][1]] - logs[i, keys[k][1]] for i, k, j in control_pairs])
        )
        loss += (cw * excess.square()).sum() / cw.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        r = residual(net, x, "shop").numpy()

    def metrics(part, enabled):
        a, b, y, w = pair_data(part)
        delta = (r[b] - r[a]) / 2 if enabled else np.zeros(len(a))
        loss = float(np.average((delta - y.numpy()) ** 2, weights=w.numpy()))
        groups = collections.defaultdict(list)
        for i, lo, hi, g, h, n in bypart[part]:
            groups[i].append((lo[0], hi[0], g, h, n))
        changes = collections.Counter()
        controls_changed = 0
        ctl_count = 0
        for i, ps in groups.items():
            base = int(np.argmax(logs[i]))
            candidates = sorted(arms[i])
            if base not in candidates:
                continue
            bi = candidates.index(base)
            chosen = candidates[select(logs[i, candidates], r[[lookup[i, q] for q in candidates]], bi, enabled)]
            changes["eligible"] += 1
            if chosen != base:
                for lo, hi, g, h, n in ps:
                    if (lo, hi) == (base, chosen) or (hi, lo) == (base, chosen):
                        if lo != base:
                            g, h = h, g
                        changes.update(changed=1, gains=g, harms=h)
                        break
        for i, base in ctl.items():
            if split(roots[i]) != part:
                continue
            candidates = sorted(arms[i])
            ctl_count += 1
            controls_changed += (
                candidates[
                    select(logs[i, candidates], r[[lookup[i, q] for q in candidates]], candidates.index(base), enabled)
                ]
                != base
            )
        return dict(
            pairs=len(a),
            seeds=len({seed_group(roots[z[0]]) for z in bypart[part]}),
            effect_mse=loss,
            controls=ctl_count,
            controls_changed=controls_changed,
            **changes,
        )

    val0, val1 = metrics("val", False), metrics("val", True)
    enabled = (
        val1.get("gains", 0) > val1.get("harms", 0)
        and val1["controls_changed"] == 0
        and val1["effect_mse"] < val0["effect_mse"]
    )
    print(
        json.dumps(
            dict(
                validation_baseline=val0,
                validation_residual=val1,
                selected=enabled,
                test_baseline=metrics("test", False),
                test_selected=metrics("test", enabled),
                candidate_test_diagnostic=metrics("test", True),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
