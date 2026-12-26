"""Own-policy adaptive replay curriculum; fresh full games remain the win objective."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict, deque
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
from antezero_agent.env import DECKS, BalatroVecEnv, StartPool
from puzzle_snapshots import checkpoint_plan

ROOT = Path("artifacts/imitate")
BASE = Path("artifacts/lab/bank.jsonl.gz")
HARVEST = ROOT / "own_harvest_69000.jsonl.gz"


def records():
    # Earlier own General native rollout scripts: exclude held sources used by previous puzzle validation.
    with gzip.open(BASE, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["family"] == "blind" and int(r["seed"]) % 8 and "edit" not in r:
                yield {**r, "origin": "own_barlo_general"}
    if HARVEST.is_file():
        with gzip.open(HARVEST, "rt") as f:
            for line in f:
                episode = json.loads(line)
                for r in episode["roots"]:
                    if r["family"] == "blind":
                        yield {**r, "origin": "own_b25_last"}


def build_pool():
    # One earliest blind decision per lineage/deck/ante, with native replay proof.
    unique = {}
    for r in records():
        key = (r["deck"], int(r["seed"]), int(r["ante"]), r["origin"])
        if key not in unique or len(r["script"]) < len(unique[key]["script"]):
            unique[key] = r
    rows = list(unique.values())
    pool = StartPool()
    ids = np.full(len(rows), -1, np.int32)
    for script, req in checkpoint_plan(rows):
        counts = sorted({k for _, k in req})
        points = pool.add(script, counts)
        by_count = dict(zip(counts, points, strict=True))
        for i, k in req:
            ids[i] = by_count[k]
    verified = [i for i in range(len(rows)) if ids[i] >= 0]
    # Verify actual actor equality for the new model roots; only include real blind-select states.
    env = BalatroVecEnv(1, threads=1, **mh.options())
    native = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    active = np.ones(1, np.uint8)
    seeds = np.array([69_990_000_000], np.uint64)
    buckets = defaultdict(list)
    rejected = len(rows) - len(verified)
    bad_fingerprint = 0
    origins = defaultdict(int)
    for i in verified:
        r, sid = rows[i], int(ids[i])
        env.set_start(0, pool, sid, False)
        native.reset_active(seeds, active, *buf)
        if buf[0][0, 0] != 1 or int(buf[0][0, 10]) != int(r["ante"]):
            rejected += 1
            continue
        if "fingerprint" in r:
            got = list(native.policy_fingerprints(np.array([0], np.int64), *buf)[0])
            if got != r["fingerprint"]:
                bad_fingerprint += 1
                continue
        d, a = DECKS.index(r["deck"]), int(r["ante"]) - 1
        buckets[d, a].append(sid)
        origins[r["origin"]] += 1
    env.close()
    counts = np.zeros((15, 8), int)
    for cell, points in buckets.items():
        counts[cell] = len(points)
    print(
        json.dumps(
            dict(
                curriculum_roots=int(counts.sum()),
                rejected=rejected,
                fingerprint_rejected=bad_fingerprint,
                by_origin=dict(origins),
                counts=counts.tolist(),
                missing=np.argwhere(counts == 0).tolist(),
            )
        ),
        flush=True,
    )
    return pool, buckets, counts


class OwnCurriculum:
    def __init__(self, seed, start_frac=0.35, focus_deck=None):
        self.rng = np.random.default_rng(seed)
        self.pool, self.buckets, self.counts = build_pool()
        data = json.loads((ROOT / "fresh_68250.json").read_text())
        baseline = data["policies"]["artifacts/imitate/b_25_last.pt"]["summary"]["by_deck"]
        self.prior_reached = np.array([baseline[d]["reached"] for d in DECKS], float)
        self.prior_cleared = np.array([baseline[d]["cleared"] for d in DECKS], float)
        self.start_frac = float(start_frac)
        self.focus_deck = None if focus_deck is None else DECKS.index(focus_deck)
        self.fresh_history = deque(maxlen=4000)
        self.refresh()

    def refresh(self):
        from independent_prep.ante_mastery_curriculum import conditional_counts, mastery_distribution

        a, b = conditional_counts(self.fresh_history)
        # Keep a development anchor until sampled fresh games give enough observations.
        # This is sampling guidance only, not a held-out result.
        p = 1.0 / (1.0 + len(self.fresh_history) / 900.0)
        w = mastery_distribution(a + self.prior_reached * p, b + self.prior_cleared * p, self.counts > 0)
        self.fresh_p = w["fresh_weights"]
        self.start_p = w["start_weights"].reshape(-1)
        if self.focus_deck is not None:
            self.fresh_p = np.eye(15)[self.focus_deck]
            p = self.start_p.reshape(15, 8).copy()
            p[np.arange(15) != self.focus_deck] = 0
            self.start_p = (p / p.sum()).reshape(-1)

    def choose(self, env, lane):
        if self.rng.random() < self.start_frac:
            k = int(self.rng.choice(120, p=self.start_p))
            d, a = divmod(k, 8)
            sid = int(self.rng.choice(self.buckets[d, a]))
            env.set_start(int(lane), self.pool, sid, True)
            return d, a + 1
        d = int(self.rng.choice(15, p=self.fresh_p))
        env.set_start(int(lane), None, -1, False)
        env.set_deck(int(lane), DECKS[d], 8)
        return d, 0

    def outcome(self, deck, start_ante, final_ante, won, terminated):
        if start_ante == 0:
            from independent_prep.ante_mastery_curriculum import Episode

            self.fresh_history.append(Episode(int(deck), int(final_ante), bool(won), bool(terminated)))

    def info(self):
        return dict(
            start_frac=self.start_frac,
            focused_deck=None if self.focus_deck is None else DECKS[self.focus_deck],
            fresh_weights=self.fresh_p.tolist(),
            observed_fresh=len(self.fresh_history),
            root_counts=self.counts.tolist(),
        )


if __name__ == "__main__":
    build_pool()
