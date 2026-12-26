"""Matched public-state evaluation of Plasma's preview shortlist.

One random hand and shop root per recorded game; no model inference, original
future RNG, external weights, or modifications to the actor. Run separately
under the frozen old/new wheels with identical root selection and world IDs.
Research only: V12 changes preview observations and requires a separately
qualified model contract and controlled retraining before deployment.
"""

import argparse
import collections
import gzip
import hashlib
import json
import time
from pathlib import Path

import antezero_sim as sim
import numpy as np
from own_terminal_teacher import Native

BASE = Path("artifacts/imitate")


def roots():
    rng = np.random.default_rng(591)
    for line in gzip.open(BASE / "overnight_coverage.jsonl.gz", "rt"):
        ep = json.loads(line)
        if ep["deck"] not in ("b_plasma", "b_red") or not ep["outcome"]["terminated"]:
            continue
        for family in ("hand", "shop"):
            rows = [r for r in ep["roots"] if r["family"] == family]
            if rows:
                yield rows[int(rng.integers(len(rows)))]


def public_digest(obs):
    h = hashlib.sha256()
    for k in ("tok_i", "tok_f", "glob_i", "glob_f", "ops", "ops_f"):
        h.update(obs[k].tobytes())
    return h.hexdigest()


def evaluate(r, g, comp, verified):
    o = g.encode(play_candidates=0, build_previews=False, order_gain=False)
    if g.ante != r["ante"] or g.phase != ("round" if r["family"] == "hand" else "shop"):
        return None
    row = {k: r[k] for k in ("deck", "seed", "ante", "family", "outcome")}
    row["digest"] = public_digest(o)
    row["recorded_fingerprint_verified"] = bool(verified)
    row["actor_global"] = comp[0].tolist()
    row["actor_component_sha"] = [hashlib.sha256(z.tobytes()).hexdigest() for z in comp]
    if r["family"] == "shop":
        obs = g.encode(play_candidates=0, build_previews=True, order_gain=False)
        row["capacity"] = obs["glob_f"][155:161].tolist()
        items = np.isin(obs["tok_i"][:, 0], [2, 3, 4, 5])
        row["items"] = obs["tok_f"][items, 26:30].tolist()
        return row
    if np.any((o["tok_i"][:, 0] == 1) & (o["tok_f"][:, 1] > 0)) or np.any(
        (o["tok_i"][:, 0] == 2) & (o["tok_f"][:, 1] > 0)
    ):
        return None
    # Compare previewed candidates with every legal actual ordered-context
    # play in three independent public draw/chance worlds. Capped score is
    # sufficient for evaluating clear opportunities and blind shortfall.
    obs = g.encode(play_candidates=8, build_previews=False, order_gain=False)
    masks = set(int(m[4]) for m in obs["ops"] if m[0] == 21)
    outcomes = g.hidden_play_outcomes("PLASMAPREVIEW", 3)
    legal = np.asarray(outcomes[0])
    scores = np.asarray(outcomes[1])
    clears = np.asarray(outcomes[2], bool)
    selected = np.isin(legal, list(masks))
    if not selected.any():
        return None
    actor_selected = np.isin(legal, comp[2][comp[2] >= 0])
    if not actor_selected.any():
        return None
    best, covered = scores.max(axis=1), scores[:, selected].max(axis=1)
    row.update(
        best=best.tolist(),
        covered=covered.tolist(),
        possible=clears.any(axis=1).tolist(),
        preview_clear=clears[:, selected].any(axis=1).tolist(),
        actor_covered=scores[:, actor_selected].max(axis=1).tolist(),
        actor_clear=clears[:, actor_selected].any(axis=1).tolist(),
        actor_selected=int(actor_selected.sum()),
        mask_count=len(legal),
        selected=len(masks),
        full_outcome_sha=hashlib.sha256(legal.tobytes() + scores.tobytes() + clears.tobytes()).hexdigest(),
    )
    return row


def timing():
    """Fixed balanced actual-state panel; time native computed features only."""
    rng = np.random.default_rng(591)
    groups = collections.defaultdict(list)
    for line in gzip.open(BASE / "overnight_coverage.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for family in ("hand", "shop"):
            rows = [r for r in ep["roots"] if r["family"] == family]
            key = ep["deck"], family
            if rows and len(groups[key]) < 24:
                groups[key].append(rows[int(rng.integers(len(rows)))])
    rows = []
    inds = {}
    for key in sorted(groups):
        inds[key] = list(range(len(rows), len(rows) + len(groups[key])))
        rows.extend(groups[key])
    native = Native(rows, 24)
    samples = collections.defaultdict(list)
    try:
        # The previous state of each lane differs on every timed computation.
        for trial in range(5):
            for key in sorted(inds):
                ii = inds[key]
                active = native.reset([(i, 0) for i in ii], False)
                on = np.flatnonzero(active)
                t0, c0 = time.perf_counter(), time.process_time()
                native.computed.rows(active, on)
                dt, dc = time.perf_counter() - t0, time.process_time() - c0
                if trial:
                    samples["|".join(key)].append([dt / len(ii), dc / len(ii)])
    finally:
        native.close()
    return dict(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.timing:
        args.output.write_text(json.dumps(timing()))
        return
    result = []
    rejected = 0
    rows = list(roots())
    native = Native(rows, 64)
    try:
        for i in range(0, len(rows), native.n):
            inds = list(range(i, min(i + native.n, len(rows))))
            active = native.reset([(j, 0) for j in inds], False)
            on, _, comp = native.input_rows(active)
            checks = native.verify(on, inds)
            for k, j in enumerate(inds):
                r = rows[j]
                g = sim.Game("PLASMAAUDIT", r["deck"], 8)
                g.load_state(native.pool._p.state_json(native.ids[j]))
                row = evaluate(r, g, [z[k] for z in comp], checks[k])
                if row is None:
                    rejected += 1
                else:
                    result.append(row)
    finally:
        native.close()
    args.output.write_text(json.dumps({"rows": result, "rejected": rejected}))
    print("verified public rows", len(result), "excluded", rejected, flush=True)


if __name__ == "__main__":
    main()
