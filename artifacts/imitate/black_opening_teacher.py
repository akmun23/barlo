"""Own first-Small-Blind Black Deck teacher; terminal evidence, not skip heuristics."""

from __future__ import annotations

import argparse
import collections
import gzip
import json

import antezero_sim as sim
import numpy as np
import skip_terminal_teacher as skip
import torch
from antezero_agent.env import ACTIONS, IDS
from capacity_budget import budget_policy, step_public
from label_journal import sha
from own_terminal_teacher import BASE, Native, worlds

STEM = "black_opening_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
SELECT, SKIP = [ACTIONS.index(x) for x in ("SELECT_BLIND", "SKIP_BLIND")]


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def source():
    rows = []
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if ep["deck"] != "b_black" or not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
            continue
        r = ep["roots"][0]
        if r["ante"] == 1 and r["family"] == "blind" and r["action"] in (SELECT, SKIP):
            rows.append(r)
    if len({r["seed"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate initial roots")
    return rows


def shop_world(g, action, world):
    """Public first-shop projection from independent world, not a teacher label.

    The native budget reference chooses actual legal hands. A tag-opened pack
    is unresolved here: a full policy must select its contents. Do not call
    it a loss or pretend its rewards were empty.
    """
    h = g.clone()
    h.resample_hidden(world)
    try:
        step_public(h, action)
        if h.phase == "pack":
            return None
        if h.phase == "blind_select":
            step_public(h, "select")
        if h.phase != "round":
            return None
        for _ in range(16):
            if h.phase != "round" or h.is_terminal():
                break
            cmd = budget_policy(h, 2)
            if cmd is None:
                return None
            step_public(h, cmd)
        if h.is_terminal():
            return [0, 0.0, 0, 0]
        if h.phase == "round_eval":
            step_public(h, "cash_out")
        if h.phase != "shop":
            return None
        obs = h.encode(play_candidates=0, build_previews=False, order_gain=False)
        zone = obs["tok_i"][:, 0]
        offered = (zone == 4) | (zone == 5) | (zone == 6)
        costs = obs["tok_f"][offered, 2] * 10
        return [1, float(h.dollars), int((costs <= h.dollars + 1e-5).sum()), int((costs < 1e-6).sum())]
    except (ValueError, RuntimeError):
        return None


def shop_projection(g, i, count):
    out = {}
    for action in ("select", "skip"):
        vals = [shop_world(g, action, f"BLACKOPEN{i:03}W{k:02}") for k in range(count)]
        valid = [v for v in vals if v is not None]
        reached = [v for v in valid if v[0]]
        out[action] = dict(
            resolved=len(valid),
            worlds=count,
            first_shop_reached=len(reached),
            projected_cash_if_shop=float(np.mean([v[1] for v in reached])) if reached else None,
            affordable_offers_if_shop=float(np.mean([v[2] for v in reached])) if reached else None,
            free_offers_if_shop=float(np.mean([v[3] for v in reached])) if reached else None,
        )
    return out


def plan(args, meta):
    rows = source()
    native = Native(rows, args.slots)
    valid = []
    try:
        for i in range(0, len(rows), native.n):
            inds = list(range(i, min(i + native.n, len(rows))))
            active = native.reset([(j, 0) for j in inds], False)
            on = np.flatnonzero(active)
            checks = native.verify(on, inds)
            obs, _, mask, _, _ = (a[on] for a in native.buf)
            caps = native.core.budget_previews(on.tolist(), [[["select"], ["skip"]] for _ in on], 8)
            for k, j in enumerate(inds):
                if not checks[k] or not mask[k, [SELECT, SKIP]].all() or int(obs[k, 26]) != 1:
                    continue
                tag = int(obs[k, 7864])
                if tag <= 0:
                    continue
                # Pass opaque recorded snapshot to native Game; never inspect hidden cards.
                game = sim.Game("BLACKOPEN", "b_black", 8)
                game.load_state(native.pool._p.state_json(native.ids[j]))
                proj = shop_projection(game, j, args.shop_worlds)
                valid.append(dict(rows[j], skip_tag=tag, skip_blind=0, budget=caps[k], shop_projection=proj))
            if len(valid) % 48 == 0:
                print(f"verified {len(valid)}/{len(rows)}", flush=True)
    finally:
        native.close()
    tags = {v + 1: k for k, v in IDS["tag"].items()}
    report = dict(
        config=meta,
        source_run={"source": SOURCE.name, "sha256": sha(SOURCE)},
        source_games=len(rows),
        verified_roots=len(valid),
        roots=valid,
        tags=dict(collections.Counter(tags[r["skip_tag"]] for r in valid)),
        incumbent_actions=dict(collections.Counter(ACTIONS[r["action"]] for r in valid)),
        unique_seeds=len({r["seed"] for r in valid}),
    )
    atomic(PLAN, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--shop-worlds", type=int, default=3)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    args.roots = 240
    args.seed = 8296
    torch.set_num_threads(2)
    meta = dict(skip.config(args), shop_worlds=args.shop_worlds, stages=[8297, 8298], source_sha=sha(SOURCE))
    if PLAN.exists():
        report = json.loads(PLAN.read_text())
        if report["config"] != meta:
            raise RuntimeError("existing immutable Black opening plan has different configuration")
    else:
        report = plan(args, meta)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"}), flush=True)
    if args.run:
        # Use the established paired terminal protocol with unique journal
        # stem and independent seed namespaces, rather than duplicate it.
        skip.STEM = STEM
        skip.worlds = lambda i, stage, n: worlds(i, stage + 17, n)
        skip.label(args, report, args.device)


if __name__ == "__main__":
    main()
