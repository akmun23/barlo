"""Small research ranker for calculated public candidate effects.

Fit paired terminal and next-ante differences, with equal source-root weight.
Unlike imitation, the original action is not privileged; the measured target
is an actual later outcome. Never export this as a released policy model.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

SCHEMA = "public-strategy-fact-ranker-v1"


def lineage_split(seed):
    return int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8], "little") % 10


def order_rows(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r.get("status") != "complete" or "candidate_features" not in r:
                continue
            root = r["root"]
            known = [i for i, arm in enumerate(r["ends"]) if all(x is not None for x in arm)]
            if 0 not in known or len(known) < 2:
                continue
            f = np.asarray([r["candidate_features"][i] for i in known], np.float64)
            if len(f.shape) != 2 or f.shape[1] != 42 or not np.isfinite(f).all():
                raise ValueError("unrecognized order feature shape")
            ends = np.asarray([r["ends"][i] for i in known], np.float64)
            if ends.shape[2] != 3:
                raise ValueError("missing exact terminal ante receipts")
            won = ends[:, :, 1] > 0
            ante = (ends[:, :, 2] > root["ante"]) | won
            rows.append(
                dict(
                    seed=root["seed"],
                    step=root["source_step"],
                    features=f,
                    targets=np.stack((won.mean(1), ante.mean(1)), 1),
                    worlds=ends.shape[1],
                    model=r["model"],
                    native=r["native"],
                )
            )
    return rows


def pair_design(rows):
    x, y, w = [], [], []
    for r in rows:
        pairs = list(itertools.combinations(range(len(r["features"])), 2))
        for i, j in pairs:
            x.append(r["features"][j] - r["features"][i])
            y.append(r["targets"][j] - r["targets"][i])
            w.append(1 / len(pairs))
    return np.asarray(x), np.asarray(y), np.asarray(w)


def fit(rows, penalty):
    x, y, w = pair_design(rows)
    scale = np.maximum(np.sqrt(np.average(x * x, axis=0, weights=w)), 1e-4)
    z = x / scale
    a = z.T @ (w[:, None] * z) + penalty * np.eye(z.shape[1])
    coef = np.linalg.solve(a, z.T @ (w[:, None] * y))
    return scale, coef


def measure(rows, scale, coef, progress_weight):
    sums = np.zeros((2, 2))
    changes = 0
    for r in rows:
        pred = (r["features"] / scale) @ coef
        score = pred[:, 0] + progress_weight * pred[:, 1]
        k = int(np.argmax(score))
        changes += int(k != 0)
        sums[0] += r["targets"][0] * r["worlds"]
        sums[1] += r["targets"][k] * r["worlds"]
    return dict(
        roots=len(rows),
        worlds=sum(r["worlds"] for r in rows),
        selections_changed=changes,
        terminal_wins=sums[:, 0].tolist(),
        next_ante_clears=sums[:, 1].tolist(),
    )


class FactRanker:
    def __init__(self, path, model_sha, native_sha):
        self.path = Path(path)
        doc = json.loads(self.path.read_text())
        if (
            doc["schema"] != SCHEMA
            or doc["domain"] != "joker-order"
            or doc["model"] != model_sha
            or doc["native"] != native_sha
        ):
            raise ValueError("unqualified fact ranker receipt")
        self.scale = np.asarray(doc["scale"], np.float64)
        self.coef = np.asarray(doc["coef"], np.float64)
        self.progress_weight = float(doc["progress_weight"])
        if (
            self.scale.shape != (42,)
            or self.coef.shape != (42, 2)
            or not np.isfinite(self.coef).all()
            or not np.isfinite(self.scale).all()
            or not (self.scale > 0).all()
            or not np.isfinite(self.progress_weight)
            or self.progress_weight < 0
        ):
            raise ValueError("invalid fact ranker weights")
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def choose(self, features):
        known = [i for i, v in enumerate(features) if v is not None]
        if not known or known[0] != 0:
            return 0
        pred = (np.stack([features[i] for i in known]) / self.scale) @ self.coef
        scores = pred[:, 0] + self.progress_weight * pred[:, 1]
        return known[int(np.argmax(scores))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("labels", nargs="+", type=Path)
    a = p.parse_args()
    rows = order_rows(a.labels)
    keys = {(r["seed"], r["step"]) for r in rows}
    if len(keys) != len(rows) or len({(r["model"], r["native"]) for r in rows}) != 1:
        raise ValueError("duplicated roots or mismatched model/native")
    train = [r for r in rows if lineage_split(r["seed"]) < 6]
    dev = [r for r in rows if 6 <= lineage_split(r["seed"]) < 8]
    held = [r for r in rows if lineage_split(r["seed"]) >= 8]
    if min(map(len, (train, dev, held))) < 3:
        raise ValueError("too few distinct lineage groups for train/dev/held")
    options = []
    for penalty in (1, 5, 20, 100):
        scale, coef = fit(train, penalty)
        for pw in (0, 0.25, 0.5, 1.0):
            m = measure(dev, scale, coef, pw)
            # Select on dev only; the fixed held lineages are never used to fit.
            options.append((m["terminal_wins"][1], m["next_ante_clears"][1], -penalty, -pw, penalty, pw))
    _, _, _, _, penalty, pw = max(options)
    scale, coef = fit(train + dev, penalty)
    report = dict(
        train=measure(train, scale, coef, pw), dev=measure(dev, scale, coef, pw), held=measure(held, scale, coef, pw)
    )
    doc = dict(
        schema=SCHEMA,
        domain="joker-order",
        model=rows[0]["model"],
        native=rows[0]["native"],
        scale=scale.tolist(),
        coef=coef.tolist(),
        penalty=penalty,
        progress_weight=pw,
        report=report,
        scope="paired-public-world-terminal-and-next-ante",
        promoted=False,
    )
    tmp = a.out.with_suffix(".part")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False))
    tmp.replace(a.out)
    FactRanker(a.out, doc["model"], doc["native"])
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
