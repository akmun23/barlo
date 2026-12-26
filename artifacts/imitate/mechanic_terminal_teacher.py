"""Resumable own terminal teacher for under-covered observable mechanics.

Every nomination starts from a fingerprint-verified own root. Enumerate
all distinct Joker orders when <=5, all first/second placements otherwise;
enumerate legal spectral target masks and one-card discards. Short native
paired score/cash/build probes nominate candidates and adverse controls;
only independent full-game native terminal outcomes become labels.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from blind_ranker import BlindRanker
from computed import greedy, load_policy
from imitate import cool
from label_journal import run_batched, sha
from mechanic_coverage_audit import SPECTRALS, family, group, touched_item
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from puzzle_order_compute import hand_plan
from train_blind_preferences import canonical, macro

STEM = "mechanic_terminal_teacher"
PLAN = BASE / f"{STEM}.plan.json"
RANKER = BASE / "own_blind_ranker_extended_last.pt"
SOURCE = BASE / "mechanic_coverage_audit.json"
REORDER = ACTIONS.index("REORDER_JOKERS")
DISCARD = ACTIONS.index("DISCARD")


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def ordered_moves(n, picks):
    current = list(range(n))
    seq = []
    for to, slot in enumerate(picks):
        at = current.index(slot)
        if at != to:
            seq.append(f"move_joker {at} {to}")
            current.insert(to, current.pop(at))
    return seq, tuple(current)


def reorder_arms(obs, mask, spec, vmap):
    if not mask[REORDER]:
        return []
    lo, hi, bits = map(int, spec[vmap[REORDER]])
    cards = [i for i in range(20) if bits & (1 << i)]
    n = len(cards)
    if n < 2:
        return []
    # In the common <=5 case, every permutation of the whole visible row
    # is achievable by its shortest legal prefix. For long rows enumerate
    # all legal one/two-front placements and all full reversal controls.
    sizes = range(max(1, lo), min(hi, n, 5) + 1) if n <= 5 else range(max(1, lo), min(hi, 2) + 1)
    # If min picks is >2 on a long row, retain each pair then fill remaining
    # selected prefixes in visible order; still enumerate every first pair.
    if n > 5 and lo > 2:
        orders = (p + tuple(x for x in cards if x not in p)[: lo - 2] for p in itertools.permutations(cards, 2))
    else:
        orders = (p for k in sizes for p in itertools.permutations(cards, k))
    seen = set()
    out = []
    for p in orders:
        if not allowed(REORDER, p, mask, spec, vmap):
            continue
        _, final = ordered_moves(int(obs[7855]), p)
        if final not in seen:
            seen.add(final)
            out.append((REORDER, p))
    rev = tuple(reversed(cards))[: min(hi, 5)]
    if allowed(REORDER, rev, mask, spec, vmap) and ordered_moves(int(obs[7855]), rev)[1] not in seen:
        out.append((REORDER, rev))
    return out


def from_native(code):
    p = code.split()
    cmd = p[0]
    if cmd == "discard":
        return macro(DISCARD, tuple(i for i in range(24) if int(p[1]) & (1 << i)))
    if cmd in ("use", "buy", "buy_use", "pick", "sell_consumable", "sell_joker"):
        prefix = {
            "use": "USE_CONS",
            "buy": "BUY",
            "buy_use": "BUY_USE",
            "pick": "PICK",
            "sell_consumable": "SELL_CONS",
            "sell_joker": "SELL_JOKER",
        }[cmd]
        name = f"{prefix}_{p[1]}"
        if name not in ACTIONS:
            return None
        bits = int(p[2]) if len(p) > 2 else 0
        return macro(ACTIONS.index(name), tuple(i for i in range(24) if bits & (1 << i)))
    return None


def commands(arm, n):
    act, picks = arm
    name = ACTIONS[act]
    if family(name) == "REORDER":
        return ordered_moves(n, picks)[0]
    if name.startswith("PLAY"):
        hm, mask = hand_plan(picks)
        return [*(f"move_hand {a} {b}" for a, b in hm), f"play {mask}"]
    if name == "DISCARD":
        return [f"discard {sum(1 << x for x in picks)}"]
    for prefix, verb in (
        ("USE_CONS_", "use"),
        ("PICK_", "pick"),
        ("BUY_USE_", "buy_use"),
        ("BUY_", "buy"),
        ("SELL_CONS_", "sell_consumable"),
        ("SELL_JOKER_", "sell_joker"),
    ):
        if name.startswith(prefix):
            slot = int(name[len(prefix) :])
            if verb in ("use", "pick", "buy_use"):
                return [f"{verb} {slot} {sum(1 << x for x in picks)}"]
            return [f"{verb} {slot}"]
    return [
        {
            "SELECT_BLIND": "select",
            "SKIP_BLIND": "skip",
            "END_SHOP": "end_shop",
            "SKIP_PACK": "skip_pack",
            "CASH_OUT": "cash_out",
        }.get(name)
    ]


def visible_game(native, i):
    # The opaque state is passed only into the native simulator, never opened
    # or inspected. Candidate generation is from verified public observations.
    g = sim.Game("CURR", native.rows[i]["deck"], 8)
    g.load_state(native.pool._p.state_json(native.ids[i]))
    return g


def nominate(g, arm, n, world):
    h = g.clone()
    h.resample_hidden(world)
    try:
        for code in commands(arm, n):
            if code is None:
                return None
            h.step(code)
        # Pack/shop nominations test the same first encountered blind; this
        # deliberately ignores future shop choices and is NOT the final label.
        for _ in range(6):
            if h.phase == "round" or h.is_terminal():
                break
            legal = set(h.legal_codes())
            cmd = next((c for c in ("skip_pack", "cash_out", "end_shop", "select") if c in legal), None)
            if cmd is None:
                break
            h.step(cmd)
        if h.is_terminal():
            return -100.0 if not h.run_won else 100.0
        val = 0.0
        if h.phase == "round":
            obs = h.encode(play_candidates=sim.MAX_CANDIDATES, build_previews=False, order_gain=False)
            if obs["n_hand"] <= 10:
                masks = [int(c.split()[1]) for c in h.legal_codes() if c.startswith("play ")]
            else:
                masks = [int(op[4]) for op in obs["ops"][: obs["n_ops"]] if op[0] == sim.OP_PLAY_TOP]
            if masks:
                a = h.exact_ordered_play_outcomes([[]], [([], m) for m in masks], False)
                val = math.log1p(max(0.0, float(a[0, :, 0].max())) / max(1.0, h.blind_chips))
        return val + 0.005 * float(h.dollars)
    except (ValueError, RuntimeError):
        return None


def candidates(g, obs, mask, spec, vmap, base, focus):
    out = []
    if focus in ("copy", "order", "retrigger"):
        out += reorder_arms(obs, mask, spec, vmap)
        if ACTIONS[base[0]].startswith("PLAY") and len(base[1]) > 1 and not any(row[30] for row in group(obs, "hand")):
            out += [macro(base[0], p) for p in itertools.permutations(base[1])]
    if focus == "scaling_discard":
        out += [(DISCARD, (i,)) for i in range(24)]
    if focus in ("spectral", "retrigger"):
        for code in g.legal_codes():
            a = from_native(code)
            if a is None:
                continue
            n = ACTIONS[a[0]]
            item = touched_item(obs, a[0])
            if (focus == "spectral" and item in SPECTRALS) or (
                focus == "retrigger" and family(n) in ("BUY", "PICK", "SELL_JOKER")
            ):
                out.append(a)
    out = list(dict.fromkeys(a for a in out if allowed(*a, mask, spec, vmap)))
    return out


def actor_check(native, arms):
    good = set()
    tasks = [(i, a) for i, cs in arms.items() for a in cs]
    for at in range(0, len(tasks), native.n):
        batch = tasks[at : at + native.n]
        active = native.reset([(i, 0) for i, _ in batch], False)
        act = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        for k, (_, a) in enumerate(batch):
            act[k] = a[0]
            picks[k, : len(a[1])] = a[1]
        info = native.core.step_active(act, picks, active, *native.buf)
        good.update(t for k, t in enumerate(batch) if not info["illegal"][k])
    return good


def preflight(native, model):
    vmap = model.sel_vmap.cpu().numpy()
    arms, evidence = {}, {}
    for start in range(0, len(native.rows), native.n):
        inds = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, b, comp = native.input_rows(active)
        valid = native.verify(on, inds)
        obs, _, mask, spec, _ = b
        advancing = np.array(
            [a.startswith("PLAY") or a in ("DISCARD", "SELECT_BLIND", "END_SHOP", "SKIP_PACK") for a in ACTIONS]
        )
        decline = mask * advancing
        ix = np.flatnonzero(decline.any(1))
        decline_arms = {}
        if len(ix):
            bb = [z[ix] for z in b]
            bb[2] = decline[ix]
            aa, pp = greedy([model], torch.device("cpu"), *bb, [z[ix] for z in comp])
            decline_arms = {int(j): macro(a, [v for v in p if v >= 0]) for j, a, p in zip(ix, aa, pp, strict=True)}
        for j, i in enumerate(inds):
            if not valid[j]:
                continue
            row = native.rows[i]
            base = macro(row["action"], row["picks"])
            if not allowed(*base, mask[j], spec[j], vmap):
                continue
            g = visible_game(native, i)
            cs = candidates(g, obs[j], mask[j], spec[j], vmap, base, row["focus"])
            if not cs:
                continue
            n = int(obs[j, 7855])
            # All legal single-card discards receive labels, rather than
            # ranking away the only action that grows some Jokers.
            if row["focus"] == "scaling_discard":
                selected = cs
                ranked = []
            else:
                ranked = []
                for a in cs:
                    vals = [nominate(g, a, n, f"MEC{i:04}W{k}") for k in range(2)]
                    if all(v is not None for v in vals):
                        ranked.append((float(np.mean(vals)), a))
                ranked.sort(reverse=True)
                selected = [a for _, a in ranked[:2]] + [a for _, a in ranked[-1:]]
            offered = [base, *selected]
            if j in decline_arms:
                offered.append(decline_arms[j])
            # Keep all distinct picks in actual order, not a sorted card set.
            unique = dict((canonical(a), a) for a in reversed(offered) if allowed(*a, mask[j], spec[j], vmap))
            out = list(dict.fromkeys([base, *unique.values()]))
            if len(out) > 1:
                arms[i] = out
                evidence[i] = dict(
                    enumerated=len(cs),
                    scored=len(ranked),
                    focused=row["focus"],
                    ranked_best=ranked[:2],
                    ranked_worst=ranked[-1:],
                )
                native.public_computed[i] = tuple(z[j].copy() for z in comp)
    good = actor_check(native, arms)
    ret = {}
    for i, cs in arms.items():
        valid = [a for a in cs if (i, a) in good]
        if cs[0] in valid and len(valid) > 1:
            ret[i] = valid
    return ret, evidence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, default=48)
    p.add_argument("--run", action="store_true")
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.run:
        cool()
    if PLAN.exists():
        plan = json.loads(PLAN.read_text())
        rows = [r["root"] for r in plan["roots"]]
    else:
        source = json.loads(SOURCE.read_text())["curriculum"]
        rows = [dict(x["root"], focus=x["focus"]) for x in source]
        plan = None
    native = Native(rows, args.slots)
    try:
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        if plan is None:
            arms, evidence = preflight(native, model)
            plan = dict(
                source_sha=sha(SOURCE),
                model_sha=sha(MODEL),
                wheel_sha=sha(next(Path(sim.__file__).parent.glob("*.so"))),
                roots=[dict(root=rows[i], actions=cs, evidence=evidence[i]) for i, cs in arms.items()],
            )
            atomic(PLAN, plan)
            print(
                json.dumps(
                    dict(
                        eligible=len(arms),
                        arms=sum(map(len, arms.values())),
                        focus=collections.Counter(rows[i]["focus"] for i in arms),
                    )
                ),
                flush=True,
            )
            return
        if not args.run:
            print(
                json.dumps(
                    dict(
                        eligible=len(rows),
                        arms=sum(len(r["actions"]) for r in plan["roots"]),
                        focus=collections.Counter(r["focus"] for r in rows),
                    )
                ),
                flush=True,
            )
            return
        if plan["model_sha"] != sha(MODEL) or plan["wheel_sha"] != sha(next(Path(sim.__file__).parent.glob("*.so"))):
            raise RuntimeError("immutable plan was qualified for different model or simulator")
        arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
        for start in range(0, len(rows), native.n):
            inds = list(range(start, min(start + native.n, len(rows))))
            active = native.reset([(i, 0) for i in inds], False)
            on, _, comp = native.input_rows(active)
            if not all(native.verify(on, inds)):
                raise RuntimeError("immutable plan fingerprint mismatch")
            for j, i in enumerate(inds):
                native.public_computed[i] = tuple(z[j].copy() for z in comp)
        native.ranker = BlindRanker(str(RANKER))
        dev = torch.device("cuda")
        d = run_batched(
            STEM + "-discovery",
            native,
            model,
            dev,
            [(i, a, w) for i, cs in arms.items() for w in worlds(i, 8270, args.discovery) for a in cs],
            "grade",
            MODEL,
            RANKER,
        )
        finals = {}
        records = []
        for i, cs in arms.items():
            w = worlds(i, 8270, args.discovery)
            vals = [score(d, i, a, w) for a in cs]
            valid = [j for j in range(len(cs)) if all(x is not None for x in vals[j])]
            if 0 not in valid or len(valid) < 2:
                continue
            # Every nominated arm is retained for independent confirmation,
            # including worst and tied controls, not only discovery winners.
            finals[i] = [cs[j] for j in valid]
            records.append(dict(root_index=i, root=rows[i], actions=cs, discovery=vals, seeds=w))
        atomic(BASE / f"{STEM}.discovery.json", records)
        c = run_batched(
            STEM + "-confirm",
            native,
            model,
            dev,
            [(i, a, w) for i, cs in finals.items() for w in worlds(i, 8271, args.confirm) for a in cs],
            "grade",
            MODEL,
            RANKER,
        )
        gains = harms = 0
        for r in records:
            i = r["root_index"]
            w = worlds(i, 8271, args.confirm)
            vals = [score(c, i, a, w) for a in finals[i]]
            r.update(confirmation_actions=finals[i], confirmation=vals, confirmation_seeds=w)
            for y in vals[1:]:
                good = [(a, b) for a, b in zip(vals[0], y, strict=True) if a is not None and b is not None]
                gains += sum(b[0] and not a[0] for a, b in good)
                harms += sum(a[0] and not b[0] for a, b in good)
        atomic(BASE / f"{STEM}.json", dict(roots=records, eligible=len(arms), gains=gains, harms=harms))
    finally:
        native.close()


if __name__ == "__main__":
    main()
