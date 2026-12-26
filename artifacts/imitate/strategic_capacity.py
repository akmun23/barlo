"""Paired terminal strategic teacher with public sequential blind capacity.

The native budget simulation evaluates the build after a legal action, using
common independent future worlds and consuming actual cards/hands/discards.
No new shopping occurs in that reference. Terminal labels, not budget
survival alone, determine the long-term value of choosing the action.
Unavailable estimates are explicit, not treated as certain losses.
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
from computed import load_policy
from opus_strategic_ranker import (
    ANTE,
    BLIND_SELECT,
    SHOP,
    fit,
    load_records,
    names,
    phi,
    policy_logp,
    tables,
)
from own_terminal_teacher import BASE, MODEL, Native
from skip_capacity_ranker import BUDGET_NAMES, TAG_NAMES, key, tag_columns

PLAIN = {
    "SELECT_BLIND": "select",
    "SKIP_BLIND": "skip",
    "REROLL_BOSS": "reroll_boss",
    "REROLL": "reroll",
    "END_SHOP": "end_shop",
    "CASH_OUT": "cash_out",
    "SKIP_PACK": "skip_pack",
}
PREFIX = {
    "BUY_USE_": ("buy_use", True),
    "BUY_": ("buy", False),
    "SELL_JOKER_": ("sell_joker", False),
    "SELL_CONS_": ("sell_consumable", False),
    "USE_CONS_": ("use", True),
    "REDEEM_": ("redeem", False),
    "OPEN_": ("open", False),
    "PICK_": ("pick", True),
}


def plan(action):
    name = ACTIONS[int(action)]
    if name in PLAIN:
        return [PLAIN[name]]
    for prefix, (native, mask) in PREFIX.items():
        if name.startswith(prefix):
            i = name[len(prefix) :]
            if i.isdigit():
                return [f"{native} {i}" + (" 0" if mask else "")]
    return None


BASE_NAMES = ["capacity " + n for n in BUDGET_NAMES]
BASE_NAMES += ["shop capacity " + n for n in BUDGET_NAMES[:6]]
BASE_NAMES += ["ante capacity " + n for n in BUDGET_NAMES[:6]]


def columns(obs, comp, logs, deck, actions, values, tags=None):
    cap = np.asarray(values, dtype=float).copy()
    if cap.shape != (len(actions), 9) or not np.isfinite(cap).all():
        raise ValueError("invalid native capacity")
    cap[:, 3:6] = np.log1p(np.clip(cap[:, 3:6], 0, 1e6)) / 3
    cap[:, 6:] /= 5
    x = np.column_stack(
        (
            phi(obs, comp[1], comp[0], logs, deck, actions),
            cap,
            cap[:, :6] * obs[:, SHOP, None],
            cap[:, :6] * obs[:, ANTE, None] / 8,
        )
    )
    if tags is not None:
        x = np.column_stack((x, tag_columns(obs, actions, tags)))
    return x


def query(core, lanes, arms, worlds):
    """Allow explicit missing features for unsupported plans (e.g. complex picks)."""
    out = [np.zeros((len(a), 9), np.float32) for a in arms]
    requests = []
    for j, aa in enumerate(arms):
        valid = [(i, p) for i, a in enumerate(aa) if (p := plan(a)) is not None]
        if valid:
            requests.append((j, valid))
    if requests:
        values = core.budget_previews(
            [int(lanes[j]) for j, _ in requests], [[p for _, p in v] for _, v in requests], worlds
        )
        for (j, valid), vals in zip(requests, values, strict=True):
            for (i, _), v in zip(valid, vals, strict=True):
                out[j][i] = v
    return out


def extract(args):
    torch.set_num_threads(2)
    records = []
    for stem, row in load_records(args.sources):
        if len(row["actions"]) >= 2 and all(isinstance(a, int) for a in row["actions"]):
            records.append((stem, row))
    unique = {}
    for stem, row in records:
        root = row["root"]
        unique[(root["deck"], root["seed"], tuple(root["fingerprint"]))] = (stem, row)
    records = list(unique.values())
    roots = [r["root"] for _, r in records]
    native = Native(roots, args.slots)
    wheel = next(Path(__import__("antezero_sim").__file__).parent.glob("*.so"))
    version = hashlib.sha256(wheel.read_bytes()).hexdigest()
    use_tags = hasattr(native.core, "tag_contexts")
    db = sqlite3.connect(BASE / "strategic_capacity_features.sqlite3")
    db.execute("create table if not exists rows (key text primary key, value text not null)")
    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
    model.eval()
    selected, capacities, acts, counts, xs = [], [], [], [], []
    start = time.monotonic()
    try:
        for i in range(0, len(roots), native.n):
            inds = list(range(i, min(i + native.n, len(roots))))
            active = native.reset([(j, 0) for j in inds], False)
            on, b, comp = native.input_rows(active)
            good = native.verify(on, inds)
            obs, sel, mask, _, ctx = b
            cache, requests = {}, []
            for k, j in enumerate(inds):
                acts_j = records[j][1]["actions"]
                if not good[k] or not (obs[k, BLIND_SELECT] or obs[k, SHOP]) or not mask[k, acts_j].all():
                    continue
                tag = key(roots[j], acts_j, args.worlds, version)
                row = db.execute("select value from rows where key=?", (tag,)).fetchone()
                if row:
                    cache[k] = json.loads(row[0])
                else:
                    requests.append((k, tag, acts_j))
            if requests:
                vals = query(native.core, [on[k] for k, _, _ in requests], [a for _, _, a in requests], args.worlds)
                for (k, tag, _), v in zip(requests, vals, strict=True):
                    cache[k] = v.tolist()
                    db.execute("insert into rows values (?,?)", (tag, json.dumps(cache[k])))
                db.commit()
            if not cache:
                continue
            at = np.array(list(cache))
            tags = np.asarray(native.core.tag_contexts(on[at].tolist())) if use_tags else None
            logs = policy_logp(
                model, torch.device("cpu"), *(z[at] for z in (obs, sel, mask, ctx)), [z[at] for z in comp]
            )
            for n, k in enumerate(at):
                j = inds[k]
                row = records[j][1]
                actions = np.asarray(row["actions"])
                ix = np.repeat(k, len(actions))
                iv = np.repeat(n, len(actions))
                v = np.asarray(cache[k])
                deck = np.repeat(DECKS.index(roots[j]["deck"]), len(actions))
                xs.append(
                    columns(
                        obs[ix], [z[ix] for z in comp], logs[iv], deck, actions, v, None if tags is None else tags[iv]
                    )
                )
                capacities.extend(v.tolist())
                acts.extend(actions.tolist())
                counts.append(tables(row))
                selected.append(j)
            print(
                json.dumps(
                    {
                        "roots": i + len(inds),
                        "total": len(roots),
                        "valid": len(selected),
                        "seconds": time.monotonic() - start,
                    }
                ),
                flush=True,
            )
    finally:
        native.close()
        db.close()
    if not selected:
        raise RuntimeError("no valid own terminal roots")
    root_index = np.repeat(np.arange(len(selected)), [len(records[j][1]["actions"]) for j in selected])
    d = dict(
        x=np.concatenate(xs).astype(np.float32),
        names=np.array(names() + BASE_NAMES + (TAG_NAMES if use_tags else [])),
        root=root_index,
        action=np.asarray(acts),
        counts=np.concatenate(counts),
        seed=np.asarray([int(roots[j]["seed"]) for j in selected]),
        deck=np.asarray([DECKS.index(roots[j]["deck"]) for j in selected]),
        ante=np.asarray([roots[j]["ante"] for j in selected]),
        shop=np.asarray([roots[j]["family"] == "shop" for j in selected]),
        source=np.asarray([records[j][0] for j in selected]),
        capacity=np.asarray(capacities),
    )
    name = "strategic_tag_capacity" if use_tags else "strategic_capacity"
    np.savez_compressed(BASE / f"{name}_features.npz", **d)
    ranker, report = fit(d)
    old = {**d, "x": d["x"][:, : len(names())], "names": np.array(names())}
    _, baseline = fit(old)
    report["matched_original"] = {
        "validation_loss": baseline["validation_loss"],
        "test": baseline["test"],
        "enabled": baseline["enabled"],
    }
    report["native_capacity_valid_fraction"] = float((d["capacity"][:, 0] == 1).mean())
    torch.save({**ranker, "worlds": args.worlds, "report": json.loads(json.dumps(report))}, BASE / f"{name}_ranker.pt")
    (BASE / f"{name}_ranker.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources",
        nargs="+",
        default=["strategic_pairs", "early_strategic_teacher", "strategic_value_teacher", "strategic_racing"],
    )
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--slots", type=int, default=16)
    extract(p.parse_args())


if __name__ == "__main__":
    main()
