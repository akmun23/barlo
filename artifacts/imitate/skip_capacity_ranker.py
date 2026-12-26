"""Train a skip value model from paired terminal games and public native capacity.

The capacity rollout excludes new shop purchases. It represents the ability
of the current build to clear a sequence of blinds, not the terminal value of
a tag. Terminal counterfactual labels teach the latter. No hidden future is
used for actor features; feature sampling uses independent common worlds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import greedy, load_policy
from opus_strategic_ranker import (
    ANTE,
    BLIND_SELECT,
    ON_DECK,
    advantage,
    fit,
    load_records,
    names,
    phi,
    pick,
    policy_logp,
    tables,
)
from own_terminal_teacher import BASE, MODEL, Native

SELECT, SKIP = (ACTIONS.index(x) for x in ("SELECT_BLIND", "SKIP_BLIND"))
BUDGET_NAMES = [
    "valid",
    "next-clear",
    "ante-clear",
    "mean-score",
    "lower-score",
    "sampled-peak",
    "hands",
    "discards",
    "blind-clears",
]
EXTRA_NAMES = ["capacity " + x for x in BUDGET_NAMES]
EXTRA_NAMES += ["skip capacity " + x for x in BUDGET_NAMES]
EXTRA_NAMES += ["skip capacity " + x + " * ante" for x in BUDGET_NAMES[:6]]
HANDS = (
    "flush-five",
    "flush-house",
    "five-kind",
    "straight-flush",
    "four-kind",
    "full-house",
    "flush",
    "straight",
    "three-kind",
    "two-pair",
    "pair",
    "high-card",
)
TAG_NAMES = ["offered orbital " + h for h in HANDS]
TAG_NAMES += [f"active tag {i}" for i in range(24)]
TAG_NAMES += [f"triggered tag {i}" for i in range(24)]
TAG_NAMES += [f"{state} orbital {h}" for state in ("active", "triggered") for h in HANDS]


def tag_columns(obs, actions, tags):
    tags = np.asarray(tags, dtype=np.float64)
    if tags.shape != (len(actions), 96) or not np.isfinite(tags).all():
        raise ValueError("invalid public tag context")
    # Use the actual target of the currently offered tag, not a future Orbital.
    blind = obs[:, ON_DECK].astype(int) - 1
    orbital = np.where((blind == 0)[:, None], tags[:, :12], np.where((blind == 1)[:, None], tags[:, 12:24], 0))
    return np.column_stack((orbital, np.log1p(tags[:, 24:]))) * (actions == SKIP)[:, None]


def features(obs, comp, logs, deck, actions, capacity, tags=None):
    cap = np.asarray(capacity, dtype=np.float64).copy()
    if cap.shape != (len(actions), 9) or not np.isfinite(cap).all():
        raise ValueError("invalid capacity shape")
    cap[:, 3:6] = np.log1p(np.clip(cap[:, 3:6], 0, 1e6)) / 3
    cap[:, 6:] /= 5
    skip = (actions == SKIP)[:, None]
    extra = np.column_stack((cap, cap * skip, cap[:, :6] * skip * obs[:, ANTE, None] / 8))
    if tags is not None:
        extra = np.column_stack((extra, tag_columns(obs, actions, tags)))
    return np.column_stack((phi(obs, comp[1], comp[0], logs, deck, actions), extra))


def key(root, actions, worlds, version):
    return hashlib.sha256(json.dumps([root, actions, worlds, version], sort_keys=True).encode()).hexdigest()


def extract(args):
    torch.set_num_threads(2)
    records = []
    for stem, row in load_records(args.sources):
        if SELECT in row["actions"] and SKIP in row["actions"]:
            records.append((stem, row))
    # Deduplicate the same original decision, avoiding repeated source panels.
    unique = {}
    for stem, row in records:
        root = row["root"]
        unique[(root["deck"], root["seed"], tuple(root["fingerprint"]))] = (stem, row)
    records = list(unique.values())
    if not records:
        raise RuntimeError("no actual paired skip roots")
    roots = [r["root"] for _, r in records]
    native = Native(roots, args.slots)
    with_tags = hasattr(native.core, "tag_contexts")
    result_stem = "skip_tag_capacity" if with_tags else "skip_capacity"
    wheel = next(Path(__import__("antezero_sim").__file__).parent.glob("*.so"))
    version = hashlib.sha256(wheel.read_bytes()).hexdigest()
    database = sqlite3.connect(BASE / "skip_capacity_features.sqlite3")
    database.execute("create table if not exists rows (key text primary key, value text not null)")
    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
    model.eval()
    selected, capacities, counts, acts, xs = [], [], [], [], []
    try:
        for i in range(0, len(roots), native.n):
            inds = list(range(i, min(i + native.n, len(roots))))
            active = native.reset([(j, 0) for j in inds], False)
            on, b, comp = native.input_rows(active)
            good = native.verify(on, inds)
            obs, sel, mask, _, ctx = b
            todo, cache = [], {}
            for k, j in enumerate(inds):
                if not good[k] or not mask[k, [SELECT, SKIP]].all():
                    continue
                tag = key(roots[j], [SELECT, SKIP], args.worlds, version)
                val = database.execute("select value from rows where key=?", (tag,)).fetchone()
                if val:
                    cache[k] = json.loads(val[0])
                else:
                    todo.append((k, tag))
            if todo:
                values = native.core.budget_previews(
                    [int(on[k]) for k, _ in todo],
                    [[["select"], ["skip"]] for _ in todo],
                    args.worlds,
                )
                for (k, tag), val in zip(todo, values, strict=True):
                    cache[k] = val
                    database.execute("insert into rows values (?,?)", (tag, json.dumps(val)))
                database.commit()
            if not cache:
                continue
            at = np.array(list(cache))
            tags = np.asarray(native.core.tag_contexts(on[at].tolist())) if with_tags else None
            logs = policy_logp(
                model, torch.device("cpu"), *(z[at] for z in (obs, sel, mask, ctx)), [z[at] for z in comp]
            )
            for n, k in enumerate(at):
                j = inds[k]
                row = records[j][1]
                base = row["actions"][0]
                if base not in (SELECT, SKIP):
                    continue
                actions = [base, SKIP if base == SELECT else SELECT]
                val = np.asarray(cache[k])
                if not (val[:, 0] == 1).all():
                    continue
                if base == SKIP:
                    val = val[::-1].copy()
                ix = np.repeat(k, 2)
                deck = np.repeat(DECKS.index(roots[j]["deck"]), 2)
                xs.append(
                    features(
                        obs[ix],
                        [z[ix] for z in comp],
                        logs[np.repeat(n, 2)],
                        deck,
                        np.asarray(actions),
                        val,
                        None if tags is None else tags[np.repeat(n, 2)],
                    )
                )
                counts.append(tables(row)[[row["actions"].index(a) for a in actions]])
                acts.extend(actions)
                capacities.extend(val.tolist())
                selected.append(j)
            print(
                json.dumps(
                    {
                        "roots": i + len(inds),
                        "total": len(roots),
                        "valid": len(selected),
                        "seconds": time.monotonic() - args.start,
                    }
                ),
                flush=True,
            )
    finally:
        native.close()
        database.close()
    if not selected:
        raise RuntimeError("no valid public capacity estimates")
    data = dict(
        x=np.concatenate(xs).astype(np.float32),
        names=np.array(names() + EXTRA_NAMES + (TAG_NAMES if with_tags else [])),
        root=np.repeat(np.arange(len(selected)), 2),
        action=np.array(acts),
        counts=np.concatenate(counts),
        seed=np.array([int(roots[j]["seed"]) for j in selected]),
        deck=np.array([DECKS.index(roots[j]["deck"]) for j in selected]),
        shop=np.zeros(len(selected), bool),
        ante=np.array([roots[j]["ante"] for j in selected]),
        source=np.array([records[j][0] for j in selected]),
        capacity=np.asarray(capacities),
    )
    np.savez_compressed(BASE / f"{result_stem}_features.npz", **data)
    ranker, report = fit(data)
    ck = {**ranker, "report": json.loads(json.dumps(report)), "worlds": args.worlds}
    torch.save(ck, BASE / f"{result_stem}_ranker.pt")
    (BASE / f"{result_stem}_ranker.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


class SkipCapacityRanker:
    def __init__(self, path, inner=None):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.with_tags = ck["names"] == names() + EXTRA_NAMES + TAG_NAMES
        if not self.with_tags and ck["names"] != names() + EXTRA_NAMES:
            raise ValueError("wrong skip capacity features")
        self.beta, self.inverse = ck["beta"].numpy(), ck["inverse"].numpy()
        self.slope, self.scale, self.caution, self.enabled, self.worlds = (
            ck[k] for k in ("slope", "scale", "caution", "enabled", "worlds")
        )
        self.inner = inner
        self.changed = self.eligible = 0

    def native_context(self, core, lanes):
        if self.with_tags and not hasattr(core, "tag_contexts"):
            raise ValueError("tag-capacity ranker requires native public tag context")
        self.core, self.lanes = core, np.asarray(lanes)

    @torch.no_grad()
    def act(self, model, dev, obs, sel, mask, spec, ctx, comp, decks):
        if self.inner is None:
            a, p = greedy([model], dev, obs, sel, mask, spec, ctx, comp)
        else:
            a, p = self.inner.act(model, dev, obs, sel, mask, spec, ctx, comp, decks)
        if not self.enabled:
            return a, p
        at = np.flatnonzero(
            (obs[:, BLIND_SELECT] == 1)
            & mask[:, SELECT].astype(bool)
            & mask[:, SKIP].astype(bool)
            & np.isin(a, [SELECT, SKIP])
        )
        if not len(at):
            return a, p
        values = np.asarray(
            self.core.budget_previews(self.lanes[at].tolist(), [[["select"], ["skip"]] for _ in at], self.worlds)
        )
        tags = np.asarray(self.core.tag_contexts(self.lanes[at].tolist())) if self.with_tags else None
        logs = policy_logp(model, dev, *(z[at] for z in (obs, sel, mask, ctx)), [z[at] for z in comp])
        for k, j in enumerate(at):
            if not (values[k, :, 0] == 1).all():
                continue
            self.eligible += 1
            base = int(a[j])
            actions = np.array([base, SKIP if base == SELECT else SELECT])
            val = values[k] if base == SELECT else values[k, ::-1]
            ix = np.repeat(j, 2)
            x = features(
                obs[ix],
                [z[ix] for z in comp],
                logs[np.repeat(k, 2)],
                np.repeat(decks[j], 2),
                actions,
                val,
                None if tags is None else tags[np.repeat(k, 2)],
            )
            best = pick(*advantage(x, 0, self.beta, self.inverse, self.slope, self.scale), self.caution)
            if best:
                a[j] = actions[best]
                self.changed += 1
        return a, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["strategic_pairs", "early_strategic_teacher", "strategic_value_teacher", "skip_terminal_teacher"],
    )
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--slots", type=int, default=16)
    args = parser.parse_args()
    args.start = time.monotonic()
    extract(args)


if __name__ == "__main__":
    main()
