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
import contextlib
import fcntl
import gzip
import hashlib
import itertools
import json
import math
import sqlite3
import zlib
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from blind_ranker import BlindRanker
from computed import greedy, load_policy
from imitate import cool
from label_journal import (
    CLEAN_NATIVE,
    CLEAN_OPENING_STEM,
    CLEAN_STEM,
    CLEAN_STEMS,
    JOURNAL,
    SELECTED_CLEAN,
    encode,
    journal_batch_size,
    journal_path,
    journal_version,
    require_clean_native,
    run_batched,
    sha,
    signature,
)
from mechanic_coverage_audit import SPECTRALS, family, group, touched_item
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from puzzle_order_compute import hand_plan
from successor_actor import CANONICAL_ACTIONS as V3_ACTIONS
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


def successor_reorder_arms(mask,spec,vmap,packet=None,row=0):
    """Complete *orders*, bounded material proposals, never a five-slot prefix."""
    from own_action_teacher import successor_legal_shape
    from successor_actor import HAND_ACTION, HAND_SELECTOR, JOKER_ACTION, JOKER_SELECTOR, WIDTH
    out=[]
    for a,v in ((JOKER_ACTION,JOKER_SELECTOR),(HAND_ACTION,HAND_SELECTOR)):
        if not mask[a]:
            continue
        lo,hi,bits=map(int,spec[vmap[a]])
        cards=tuple(i for i in range(WIDTH) if bits&(1<<i))
        if not 2<=len(cards)==lo==hi:
            raise ValueError("successor reorder is not a full row specification")
        proposals=[cards,cards[::-1]]
        for k in range(len(cards)-1):
            order=list(cards)
            order[k],order[k+1]=order[k+1],order[k]
            proposals.append(tuple(order))
        if packet is not None:
            for k in np.flatnonzero(packet.order_valid[row] & (packet.order_selector[row]==v)):
                proposals.append(tuple(int(x) for x in packet.order_picks[row,k] if x>=0))
        out.extend((a,p) for p in dict.fromkeys(proposals) if successor_legal_shape(a,p,mask,spec,vmap))
    return out


def from_native(code):
    p = code.split()
    cmd = p[0]
    if cmd == "discard":
        return macro(DISCARD, tuple(i for i in range(24) if int(p[1]) & (1 << i)))
    if cmd in ("use", "buy", "buy_use", "pick", "sell_consumable", "sell_joker", "redeem", "open"):
        prefix = {
            "use": "USE_CONS",
            "buy": "BUY",
            "buy_use": "BUY_USE",
            "pick": "PICK",
            "sell_consumable": "SELL_CONS",
            "sell_joker": "SELL_JOKER",
            "redeem": "REDEEM",
            "open": "OPEN",
        }[cmd]
        name = f"{prefix}_{p[1]}"
        if name not in ACTIONS:
            return None
        bits = int(p[2]) if len(p) > 2 else 0
        return macro(ACTIONS.index(name), tuple(i for i in range(24) if bits & (1 << i)))
    name = {"select": "SELECT_BLIND", "skip": "SKIP_BLIND", "reroll_boss": "REROLL_BOSS",
            "reroll": "REROLL", "end_shop": "END_SHOP", "skip_pack": "SKIP_PACK", "cash_out": "CASH_OUT"}.get(cmd)
    return macro(ACTIONS.index(name), ()) if name is not None and len(p) == 1 else None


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
        ("REDEEM_", "redeem"),
        ("OPEN_", "open"),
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
            "REROLL_BOSS": "reroll_boss",
            "REROLL": "reroll",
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
                evidence[i] = {
                    "enumerated": len(cs),
                    "scored": len(ranked),
                    "focused": row["focus"],
                    "ranked_best": ranked[:2],
                    "ranked_worst": ranked[-1:],
                }
                native.public_computed[i] = tuple(z[j].copy() for z in comp)
    good = actor_check(native, arms)
    ret = {}
    for i, cs in arms.items():
        valid = [a for a in cs if (i, a) in good]
        if cs[0] in valid and len(valid) > 1:
            ret[i] = valid
    return ret, evidence


# Prepared curricula use explicit owned world namespaces. Legacy wrappers keep
# their historical seed function and journal version unchanged.
PREPARED = {
    "nebula_loss_shop_teacher": (8394, 8395),
    "scaling_terminal_teacher": (8410, 8411),
    "chance_consumable_teacher": (8420, 8421),
    "last_blind_rescue_teacher": (8430, 8431),
    CLEAN_STEM: SELECTED_CLEAN.main_stages,
    CLEAN_OPENING_STEM: SELECTED_CLEAN.opening_stages,
}


def stage_tasks(arms, stage, count, seed_fn=worlds):
    return [(i, a, w) for i, cs in arms.items() for w in seed_fn(i, stage, count) for a in cs]


def validate_typed_auxiliary(path, meta, terminal_rows):
    """Recognize only the isolated typed-target schema, never terminal labels."""
    from own_unified_preferences import seed_group, split

    if path.name != "typed_capacity_targets.plan.json" or meta.get("schema") != "typed-target-plan-v1":
        return False
    columns = {
        "schema",
        "source_path",
        "source_sha",
        "wheel_sha",
        "model_sha",
        "ranker_sha",
        "selector_seed",
        "source_plans",
        "held_eval_panels",
        "source_groups",
        "roots",
        "arms",
        "decks",
        "antes",
        "phases",
        "source_splits",
        "source_result",
        "plan_roots",
        "qualified",
    }
    # The auxiliary exporter has its own typed_capacity_targets.sqlite3 and
    # TYPED-WORLD namespace. Any terminal stages/config/evidence are invalid
    # under this narrowly recognized schema, even if they do not intersect.
    if set(meta) - columns or meta.get("source_path") != "overnight_coverage.jsonl.gz":
        raise ValueError("invalid typed auxiliary schema or terminal namespace")
    if meta.get("source_sha") != sha(path.parent / meta["source_path"]):
        raise ValueError("typed auxiliary source changed")
    for key in ("wheel_sha", "model_sha", "ranker_sha"):
        digest = meta.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid typed auxiliary identity")
    linked = {}
    for stem, digest in meta["source_plans"].items():
        if Path(stem).name != stem or not stem.endswith(".plan") or stem == path.stem:
            raise ValueError("invalid typed auxiliary source plan reference")
        source = path.parent / (stem + ".json")
        if sha(source) != digest:
            raise ValueError("typed auxiliary source plan changed")
        linked[stem] = {
            (seed_group(e["root"]), str(e["root"]["seed"]), tuple(e["root"]["fingerprint"]))
            for e in json.loads(source.read_text())["roots"]
        }
    groups, seeds, fps = set(), set(), set()
    counts = collections.Counter()
    byseed = {str(r["seed"]): seed_group(r) for r in terminal_rows}
    byfp = {tuple(r["fingerprint"]): seed_group(r) for r in terminal_rows}
    for e in meta["roots"]:
        if set(e) != {"root", "actions", "evidence"}:
            raise ValueError("typed auxiliary cannot contain terminal records")
        r, evidence = e["root"], e["evidence"]
        if set(evidence) != {"source_plan", "source_group", "split", "source_outcome"}:
            raise ValueError("invalid typed auxiliary evidence schema")
        group, part, seed, fp = seed_group(r), split(r), str(r["seed"]), tuple(r["fingerprint"])
        if (
            evidence["source_group"] != group
            or evidence["split"] != part
            or group in groups
            or seed in seeds
            or fp in fps
            or len(fp) != 2
            or byseed.get(seed, group) != group
            or byfp.get(fp, group) != group
        ):
            raise ValueError("typed auxiliary seed-group/split identity mismatch")
        origin = evidence["source_plan"]
        if origin is not None and (origin not in linked or (group, seed, fp) not in linked[origin]):
            raise ValueError("typed auxiliary source root changed")
        groups.add(group)
        seeds.add(seed)
        fps.add(fp)
        counts[part] += 1
    if not groups or meta.get("source_groups") != len(groups) or meta.get("source_splits") != dict(counts):
        raise ValueError("typed auxiliary group support mismatch")
    return True


def check_plan_collisions(path, rows, stages):
    from own_unified_preferences import seed_group

    seed_ids = {str(r["seed"]) for r in rows}
    fingerprints = {tuple(r["fingerprint"]) for r in rows}
    groups = {seed_group(r) for r in rows}
    for other in path.parent.glob("*.plan.json"):
        if other == path:
            continue
        meta = json.loads(other.read_text())
        reserved = meta.get("stages", meta.get("config", {}).get("stages", ()))
        if isinstance(reserved, (list, tuple)) and set(stages).intersection(reserved):
            raise ValueError(f"world namespace collision with {other.name}")
        if validate_typed_auxiliary(other, meta, rows):
            continue
        for entry in meta.get("roots", []):
            root = entry.get("root", entry)
            if (
                str(root.get("seed")) in seed_ids
                or tuple(root.get("fingerprint", ())) in fingerprints
                or ("script" in root and seed_group(root) in groups)
            ):
                raise ValueError(f"root identity collision with {other.name}")



V3_ROLE_STAGES = {"fatal": (8560, 8561), "build": (8570, 8571)}
V3_PHASES = {
    "build": ("cashout", "shop", "buffoon_pack", "tarot_pack", "planet_pack", "spectral_pack", "standard_pack"),
    "fatal": ("hand", "blind"),
}


def v3_role_root(episode, root):
    """Only the seed header assigns the role, split and strategic horizon."""
    from harvest_coverage import v3_horizon

    return (root["family"] in V3_PHASES[episode["role"]]
            and 0 <= root["ante"] <= 8 and v3_horizon(root["ante"]) == episode["horizon"])


def v3_nominate(root, obs, mask, spec, packet, row):
    """Keep the entire bounded public proposal set, including the incumbent."""
    from harvest_coverage import coverage_v3_legal, v3_public_items
    from successor_mechanic_candidates import VMAP, candidate_evidence, successor_candidate_arms

    if (coverage_v3_legal(mask, spec) != root["legal"]
            or not np.array_equal(packet.zone_counts[row], root["zone_counts"])
            or v3_public_items(obs, root["legal"]) != root["public_items"]):
        raise ValueError("coverage-v3 replayed legal actions, occupancy or public slots differ")
    public = {key: root[key] for key in ("action", "picks", "ante", "hctx", "zone_counts")}
    arms = successor_candidate_arms(public, obs, packet.plays[row], packet.values[row],
                                    mask, spec, VMAP, packet, row)
    alternatives = []
    for arm in arms:
        facts = candidate_evidence(obs, arm)
        facts["verb"] = facts.pop("action")
        alternatives.append(dict(action=arm, **facts))
    represented = {a for a, _ in arms}
    omitted = {
        str(a): ("legacy partial Joker move excluded from full-order proposals"
                 if V3_ACTIONS[a].startswith(("JOKER_FRONT_", "JOKER_BACK_", "JOKER_RIGHT_"))
                 else "no valid macro among bounded public proposals after pointer checks")
        for a, *_ in root["legal"] if a not in represented
    }
    evidence = dict(alternatives=alternatives, unrepresented_legal=omitted)
    if any(len(p) > 5 for _, p in arms):
        evidence.update(order_scope="long-order-incomplete",
                        unresolved_order_reason="bounded full permutations, not exhaustive")
    entry = dict(root=root, actions=arms, evidence=evidence)
    v3_catalog(entry)
    return entry


def v3_plan_entries(native, role):
    """Dormant planner for screened roots. Replay again at execution before grading."""
    from harvest_coverage import coverage_v3_partition, v3_capture_native
    from own_terminal_teacher import SuccessorReplayNative

    if not isinstance(native, SuccessorReplayNative):
        raise ValueError("coverage-v3 requires successor native")
    entries = []
    for start in range(0, len(native.rows), native.n):
        inds = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, b, packet = native.input_rows(active)
        if len(on) != len(inds) or not all(native.verify(on, inds)):
            raise ValueError("coverage-v3 immutable plan fingerprint mismatch")
        packet.validate()
        for j, i in enumerate(inds):
            root = native.rows[i]
            part = coverage_v3_partition(root["script"])
            if part["role"] != role or not v3_role_root(part, root) or root["disposition"].startswith("deterministic-"):
                raise ValueError("coverage-v3 root outside assigned strategic choices")
            proof = dict(root)
            v3_capture_native(proof, native.core, native.buf, int(on[j]),packet=packet,row=j)
            if (proof != root or list(map(int, b[4][j])) != root["hctx"]
                    or hashlib.sha256(packet.history[j].tobytes()).hexdigest() != root["public_context_sha"]):
                raise ValueError("coverage-v3 replayed public context, pack or pointer proof differs")
            native.public_computed[i] = tuple(z[j].copy() for z in packet.arrays())
            entries.append(v3_nominate(root, b[0][j], b[2][j], b[3][j], packet, j))
    arms = {i: e["actions"] for i, e in enumerate(entries)}
    if native.preflight_arms(arms) != {(i, a) for i, cs in arms.items() for a in cs}:
        raise ValueError("coverage-v3 native rejected immutable candidate action")
    for entry in entries:
        entry["native_qualified"] = True
    return entries


def v3_exact_arm(a,picks):
    from successor_actor import pad_macro

    if type(a) is not int or any(type(p) is not int for p in picks):
        raise ValueError("coverage-v3 noninteger macro identity")
    pad_macro(a,picks)
    return a,tuple(picks)


def v3_catalog(entry):
    """Validate complete available-slot accounting and exact actor macro identities."""
    root, evidence = entry["root"], entry["evidence"]
    legal = {row[0]: tuple(row[1:]) for row in root["legal"]}

    arms = [v3_exact_arm(*a) for a in entry["actions"]]
    catalog = {v3_exact_arm(*d["action"]): d for d in evidence["alternatives"]}
    if (len(catalog) != len(evidence["alternatives"]) or len(set(arms)) != len(arms)
            or len(arms) < 2 or arms[0] != v3_exact_arm(root["action"], root["picks"]) or not set(arms) <= set(catalog)):
        raise ValueError("coverage-v3 missing/duplicate exact catalog or incumbent")
    for a, picks in catalog:
        if a not in legal:
            raise ValueError("coverage-v3 catalog action outside actor mask")
        lo, hi, bits = legal[a]
        if catalog[a, picks].get("item") != root["public_items"].get(str(a)):
            raise ValueError("coverage-v3 catalog item differs from native public slot")
        if (hi < 0 and picks) or (hi >= 0 and not (lo <= len(picks) <= hi and len(set(picks)) == len(picks) and all(0 <= p < 24 and bits & (1 << p) for p in picks))):
            raise ValueError("coverage-v3 catalog target outside native spec")
    missing = set(legal) - {a for a, _ in catalog}
    reasons = {int(a): reason for a, reason in evidence.get("unrepresented_legal", {}).items()}
    if set(reasons) != missing or any(not isinstance(x, str) or not x.strip() for x in reasons.values()):
        raise ValueError("coverage-v3 unrepresented native actions require explicit reasons")
    material_missing = [V3_ACTIONS[a] for a in missing if not V3_ACTIONS[a].startswith(("PLAY", "JOKER_FRONT_", "JOKER_BACK_", "JOKER_RIGHT_"))]
    if material_missing:
        raise ValueError(f"coverage-v3 material legal action omitted: {material_missing}")
    if root["family"].endswith("_pack"):
        for a in legal:
            if V3_ACTIONS[a].startswith("PICK_") or V3_ACTIONS[a] == "SKIP_PACK":
                if a not in {a0 for a0, _ in arms}:
                    raise ValueError("coverage-v3 offered pack slot not nominated")
    for a in arms:
        if root["public_items"].get(str(a[0])) == "c_death" and a[1] and (a[0], a[1][::-1]) not in arms:
            raise ValueError("coverage-v3 directed Death has no reverse comparison")
    if list(catalog) != arms:
        raise ValueError("coverage-v3 catalog differs from ordered nominations")
    # Declaration aliases cannot by themselves supply a strategic comparator.
    if len({("PLAY" if V3_ACTIONS[a].startswith("PLAY") else a, p) for a, p in arms}) < 2:
        raise ValueError("coverage-v3 no distinct comparison")
    if evidence.get("visible", {}).get("order_scope", evidence.get("order_scope")) == "long-order-incomplete" and not evidence.get("unresolved_order_reason"):
        raise ValueError("coverage-v3 long order coverage must remain explicitly unresolved")
    return legal, arms, catalog, reasons


def v3_complete_graph(arms, record, discovery_worlds=8, confirm_worlds=24):
    """Both immutable panels must cover every nominated macro in the same order."""
    if record is None:
        return "no-terminal-report", set(), set()
    dvalid, cvalid = set(), set()
    seen = []
    for field, akey, seeds, n, valid in (
        ("discovery", "actions", "seeds", discovery_worlds, dvalid),
        ("confirmation", "confirmation_actions", "confirmation_seeds", confirm_worlds, cvalid),
    ):
        panel = record.get(seeds, [])
        try:
            aa = [v3_exact_arm(*a) for a in record.get(akey, [])]
        except (ValueError,TypeError):
            return f"invalid-{field}-panel",dvalid,cvalid
        vals = record.get(field, [])
        if any(type(w) is not int for w in panel) or len(panel) != n or len(set(panel)) != n or set(panel) & set(seen) or len(aa) != len(vals) or len(set(aa)) != len(aa) or not set(aa) <= set(arms):
            return f"invalid-{field}-panel", dvalid, cvalid
        seen.extend(panel)
        for a, ys in zip(aa, vals, strict=True):
            if len(ys) == n and all(isinstance(y, list) and len(y) == 2 and type(y[0]) is bool and type(y[1]) is int and 0 <= y[1] <= 9 for y in ys):
                valid.add(a)
        if aa != arms or valid != set(arms):
            return f"incomplete-{field}-graph", dvalid, cvalid
    return "complete", dvalid, cvalid


def v3_root_key(root):
    return hashlib.sha256(encode({k: v for k, v in root.items() if k != "focus"}).encode()).hexdigest()


def v3_pack_cells(root, action, picks):
    if root["family"] == "shop":
        return (("shop-decision", f'{root["ante"]}:{root["shop_in_ante"]}:{V3_ACTIONS[action]}:{len(picks)}'),)
    if not root["family"].endswith("_pack"):
        return ()
    size, initial, remaining = root["pack_shape"]
    if not 1 <= remaining <= initial <= size <= 8:
        raise ValueError("coverage-v3 invalid pack shape")
    return (("pack-decision", f'{root["family"]}:{size}:{initial}:{remaining}:{V3_ACTIONS[action]}:{len(picks)}'),)


def v3_ante_cells(root,action):
    """Joint deck/ante and common strategic opportunities, not item Cartesian."""
    name=V3_ACTIONS[action]
    if name.startswith(("JOKER_FRONT_","JOKER_BACK_","JOKER_RIGHT_")):
        return ()
    verb=family(name)
    common={"PLAY","DISCARD","SELECT","SKIP","REROLL","BUY","BUY_USE","SELL_JOKER","SELL_CONS","REDEEM","OPEN","PICK","SKIP_PACK","END_SHOP","CASH_OUT","USE_CONS","REORDER"}
    if root["deck"] not in DECKS or type(root["ante"]) is not int or not 0<=root["ante"]<=8:
        raise ValueError("coverage-v3 invalid joint deck/ante identity")
    return (("deck-ante",f'{root["deck"]}:{root["ante"]}'),)+(("ante-strategy",f'{root["ante"]}:{root["family"]}:{verb}'),) if verb in common else (("deck-ante",f'{root["deck"]}:{root["ante"]}'),)


def v3_screening(episodes, role, ledger, selected, *, source_counts=None):
    """Every captured source root gets one exact disposition; no aggregate claims."""
    expected, required = {}, set()
    from harvest_coverage import coverage_v3_partition

    for ep in episodes:
        if any(ep.get(k) != v for k, v in coverage_v3_partition(ep["final_script"]).items()):
            raise ValueError("coverage-v3 source partition mismatch")
        if not ep["roots"]:
            raise ValueError("coverage-v3 empty source episode")
        for root in ep["roots"]:
            key = v3_root_key(root)
            if key in expected:
                raise ValueError("coverage-v3 duplicate source root identity")
            decision = root["disposition"]
            if decision not in ("deterministic-action", "deterministic-selection", "action-choice", "pointer-choice"):
                raise ValueError("coverage-v3 invalid captured decision disposition")
            if ep["role"] != role or not v3_role_root(ep, root):
                status = "outside-role"
            elif decision.startswith("deterministic-"):
                status = decision
            else:
                status = "qualified" if key in selected else "quota-not-selected"
                required.add((ep["split"], "horizon-phase", f'{ep["horizon"]}:{root["family"]}'))
                if root["ante"]==0:
                    required.add((ep["split"],"ante","0"))
                # Native legal actions and target cardinalities, not just five names.
                for a, lo, hi, bits in root["legal"]:
                    if not V3_ACTIONS[a].startswith(("JOKER_FRONT_", "JOKER_BACK_", "JOKER_RIGHT_")):
                        required.add((ep["split"],"action",V3_ACTIONS[a]))
                    ns = range(lo, min(hi, bits.bit_count()) + 1) if hi >= 0 else (0,)
                    for n in ns:
                        required.update((ep["split"], dim, value) for dim, value in v3_pack_cells(root, a, [0] * n))
            if ep["role"]==role and root["family"] in V3_PHASES[role]:
                cells={(ep["split"],dim,value) for a,*_ in root["legal"] for dim,value in v3_ante_cells(root,a)}
                eligible=status in ("qualified","quota-not-selected")
                if eligible:
                    required.update(cells)
                if source_counts is not None:
                    for cell in cells:
                        count=source_counts.setdefault("|".join(cell),collections.Counter())
                        count["observed"]+=1
                        count["eligible"]+=int(eligible)
                        count["selected"]+=int(status=="qualified")
                        count["forced"]+=int(status.startswith("deterministic-"))
                        count["outside_horizon"]+=int(status=="outside-role")
            expected[key] = status
    if ledger != expected or set(selected) != {k for k, v in expected.items() if v == "qualified"}:
        raise ValueError("coverage-v3 screening differs from exact source root ledger")
    return required


def v3_requirements(role):
    from mechanic_requirements import HORIZONS

    required = {
        "horizon": HORIZONS,
        "phase": V3_PHASES[role],
        "deck": DECKS,
        "ante": [str(a) for a in range(1, 9)],
        "subtype": ("CASH_OUT", "PICK", "SKIP_PACK", "targeted", "death-directed", "ordered") if role == "build" else ("PLAY", "DISCARD", "SELECT", "SKIP", "ordered"),
    }
    if role == "fatal":
        required["hand-blind"] = ("ordinary", "final")
    return [(split, dim, value) for split in ("train", "val", "test") for dim, values in required.items() for value in values]


def validate_v3_plan(plan, manifest, report=None, *, raise_on_failure=True):
    """Fail closed on omitted gameplay strata, role overlap, or incomplete labels.

    This is a gate for the future V3 planner/executor, not an active training path.
    Counts are marginal by split and dimension, never inferred from old labels.
    """
    from harvest_coverage import coverage_v3_partition

    role = plan.get("source_role")
    if role not in V3_PHASES or not plan.get("actor_schema") or plan.get("actor_schema") != manifest["meta"].get("actor_schema") or plan.get("coverage_version") != 3 or len(plan.get("stages", ())) != 2 or len(set(plan["stages"])) != 2:
        raise ValueError("coverage-v3 role/actor contract differs")
    if not plan.get("screening") or any(not isinstance(k, str) or len(k) != 64 or v not in ("outside-role", "deterministic-action", "deterministic-selection", "quota-not-selected", "qualified") for k, v in plan["screening"].items()):
        raise ValueError("coverage-v3 missing screening/disposition ledger")
    records = {} if report is None else {r["root_index"]: r for r in report.get("roots", [])}
    if report is not None and (len(records) != len(report.get("roots", [])) or any(not 0 <= i < len(plan["roots"]) for i in records)):
        raise ValueError("coverage-v3 report root identity differs")
    matrix = collections.defaultdict(collections.Counter)
    ante_matrix=collections.defaultdict(collections.Counter)
    source_fields={"observed","eligible","selected","forced","outside_horizon"}
    for key,counts in plan.get("source_ante_counts",{}).items():
        parts=key.split("|")
        if (len(parts)!=3 or parts[0] not in ("train","val","test") or parts[1] not in ("deck-ante","ante-strategy")
                or not isinstance(counts,dict) or set(counts)!=source_fields or any(type(v) is not int or v<0 for v in counts.values())
                or counts["observed"]!=counts["eligible"]+counts["forced"]+counts["outside_horizon"] or counts["selected"]>counts["eligible"]):
            raise ValueError("coverage-v3 invalid source ante count proof")
        ante_matrix[key].update(counts)
    groups, fps, seeds = set(), set(), set()
    reasons = collections.Counter(f"screening:{v}" for v in plan["screening"].values())
    if {v3_root_key(e["root"]) for e in plan["roots"]} != {k for k, v in plan["screening"].items() if v == "qualified"}:
        raise ValueError("coverage-v3 selected roots differ from qualified ledger")
    for i, entry in enumerate(plan["roots"]):
        root = entry["root"]
        part = coverage_v3_partition(root["script"])
        lineage, split = part["source_group"], part["split"]
        if part["role"] != role or not v3_role_root(part, root) or lineage in groups or tuple(root["fingerprint"]) in fps or root["seed"] in seeds:
            raise ValueError("coverage-v3 duplicated or cross-role root lineage")
        groups.add(lineage)
        fps.add(tuple(root["fingerprint"]))
        seeds.add(root["seed"])
        legal, arms, catalog, omitted = v3_catalog(entry)
        record = records.get(i)
        if record is not None and (record["root"] != root or record.get("seeds") != worlds(i, plan["stages"][0], 8) or record.get("confirmation_seeds") != worlds(i, plan["stages"][1], 24)):
            raise ValueError("coverage-v3 report root or world namespace differs")
        reason, disc, confirm = v3_complete_graph(arms, record)
        if report is not None:
            reasons[reason] += 1
        def cells(a, d):
            name = V3_ACTIONS[a[0]]
            verb = family(name)
            typ = "death-directed" if d.get("item") == "c_death" and a[1] else "targeted" if a[1] and verb in ("PICK", "USE_CONS", "BUY_USE") else "ordered" if verb == "REORDER" else verb
            strata = [("horizon", part["horizon"]), ("horizon-phase", f'{part["horizon"]}:{root["family"]}')]
            if root["family"] == "hand":
                strata.append(("hand-blind", "final" if root["final_blind"] else "ordinary"))
            return (*strata, ("phase", root["family"]), ("deck", root["deck"]), ("ante", str(root["ante"])), ("action", name), ("subtype", typ), ("arity", str(len(a[1]))), *v3_pack_cells(root, *a))
        for a, d in catalog.items():
            for dimension, value in cells(a, d):
                c = matrix[split, dimension, value]
                c["available"] += 1
                c["nominated"] += int(a in arms)
                c["native-qualified"] += int(a in arms and entry.get("native_qualified") is True)
                c["discovery"] += int(a in disc)
                c["confirmation"] += int(a in confirm)
        for a, omission in omitted.items():
            matrix[split, "action", V3_ACTIONS[a]]["available"] += 1
            reasons[f"unrepresented:{omission}"] += 1
        represented={"|".join((split,dim,value)) for a in arms for dim,value in v3_ante_cells(root,a[0])}
        informed=set()
        if reason=="complete":
            from successor_journal import paired_terminal
            for u,v in itertools.combinations(range(len(arms)),2):
                if paired_terminal(record["confirmation"][u],record["confirmation"][v])[3]>0:
                    informed.update("|".join((split,dim,value)) for a in (arms[u],arms[v]) for dim,value in v3_ante_cells(root,a[0]))
        for cell in represented:
            ante_matrix[cell]["native-qualified"]+=1
            ante_matrix[cell]["confirmation"]+=int(reason=="complete")
            ante_matrix[cell]["informative"]+=int(cell in informed)
        if not entry.get("native_qualified"):
            raise ValueError("coverage-v3 root lacks exact native actor preflight")
    stage = "confirmation" if report is not None else "native-qualified"
    required = set(v3_requirements(role)) | {tuple(k) for k in plan["pack_requirements"]}
    joint={k for k in required if k[1] in ("deck-ante","ante-strategy")}
    missing = ["|".join(k) for k in sorted(required-joint) if not matrix[k][stage]]
    missing.extend("|".join(k) for k in sorted(joint) if not ante_matrix["|".join(k)][stage])
    if report is not None:
        missing.extend("|".join(k)+"|informative" for k in sorted(joint) if not ante_matrix["|".join(k)]["informative"])
    if not plan.get("source_ante_counts"):
        missing.append("source-ante-counts")
    elif ({key for key,c in ante_matrix.items() if c["eligible"]}!={"|".join(k) for k in joint}
            or any(c["native-qualified"]>c["selected"] for c in ante_matrix.values())):
        raise ValueError("coverage-v3 represented joint roots differ from exact source eligible/selected count")
    result = dict(
        source_role=role, stage=stage, roots=len(groups), complete=not missing and (report is None or reasons["complete"] == len(groups)),
        missing=missing, reasons=dict(reasons), matrix={"|".join(k): dict(v) for k, v in sorted(matrix.items())},
        ante_matrix={k:dict(v) for k,v in sorted(ante_matrix.items())},
    )
    if raise_on_failure and not result["complete"]:
        raise ValueError(f"coverage-v3 gate incomplete: {missing}; {dict(reasons)}")
    return result

def v3_aggregate_ante_audit(reports):
    """Pure joint-root coverage accounting; never authenticates production.

    Actual prelabel/learner admission must bind both immutable role plans,
    source receipts and journals independently before using this result.
    """
    if len(reports)!=2 or {r.get("source_role") for r in reports}!=set(V3_PHASES):
        raise ValueError("coverage-v3 aggregate requires both disjoint role reports")
    stages={r.get("stage") for r in reports}
    if len(stages)!=1 or not stages<={"native-qualified","confirmation"}:
        raise ValueError("coverage-v3 aggregate role stages differ")
    stage=next(iter(stages))
    matrix=collections.defaultdict(collections.Counter)
    for report in reports:
        for key,counts in report["ante_matrix"].items():
            matrix[key].update(counts)
    required={f"{split}|deck-ante|{deck}:{ante}" for split in ("train","val","test") for deck in DECKS for ante in range(1,9)}
    required.update(key for key,c in matrix.items() if "|ante-strategy|" in key and c["eligible"])
    gaps={}
    for key in sorted(required):
        c=matrix[key]
        if not c["observed"]:
            gaps[key]="source-unobserved"
        elif not c["eligible"]:
            gaps[key]="no-eligible-role/horizon-choice"
        elif not c[stage]:
            gaps[key]="eligible-but-uncovered"
        elif stage=="confirmation" and not c["informative"]:
            gaps[key]="confirmed-but-no-signed-effect"
    return dict(stage=stage,complete=not gaps,missing=gaps,matrix={k:dict(v) for k,v in sorted(matrix.items())})


def clean_manifest(path, model_hash, ranker_hash, native_hash=CLEAN_NATIVE, *, allow_v3=False):
    """Only a complete manifest/export and durable clean generation qualify."""
    from paired_fp32_eval import CLEAN_HARVEST_COHORTS, CLEAN_HARVEST_SEED

    path = Path(path)
    if path.parent != BASE or not path.is_file():
        raise ValueError("clean manifest must be a completed local corrected harvest")
    manifest = json.loads(path.read_text())
    meta = manifest["meta"]
    base, games = meta["base"], meta["games"]
    v3 = meta.get("coverage_version") == 3
    if v3:
        from harvest_coverage import V3_PARTITION, coverage_v3_schema, require_coverage_v3

        if not allow_v3:
            raise ValueError("coverage-v3 requires dedicated role-qualified plan builder")
        require_coverage_v3(native_hash, base, games)
        if ranker_hash is not None or meta.get("ranker") is not None:
            raise ValueError("coverage-v3 historical ranker prohibited")
        if (
            meta.get("schema") != "clean-public-harvest-v3"
            or meta.get("actor_schema") != coverage_v3_schema()
            or meta.get("source_partition") != V3_PARTITION
            or not manifest.get("role_groups")
        ):
            raise ValueError("coverage-v3 actor/source partition contract differs")
    elif native_hash != CLEAN_NATIVE:
        raise ValueError("historical clean manifest requires its exact native")
    prefix = f"clean_coverage_{native_hash[:16]}"
    if base != CLEAN_HARVEST_SEED:
        prefix += f"_{base}"
    source = BASE / f"{prefix}.jsonl.gz"
    journal = BASE / f"{prefix}.sqlite3"
    expected_counts = dict.fromkeys(DECKS, games // len(DECKS))
    if (
        path.name != f"{prefix}.manifest.json"
        or (not v3 and CLEAN_HARVEST_COHORTS.get(base) != games)
        or meta.get("native") != native_hash
        or meta.get("model") != model_hash
        or meta.get("ranker") != ranker_hash
        or (not v3 and (meta.get("schema") != "clean-public-harvest-v1" or meta.get("coverage_version") != 2))
        or meta.get("precision") != "FP32"
        or meta.get("device") not in ("cpu", "cuda")
        or meta.get("stake") != 8
        or meta.get("torch_threads") != 2
        or meta.get("native_threads") != (2 if meta["device"] == "cpu" else 6)
        or meta.get("terminal_labels") != "none; only newly harvested public own roots"
        or manifest.get("source_path") != source.name
        or manifest.get("source_groups") != games
        or manifest.get("deck_games") != expected_counts
        or not source.is_file()
        or not journal.is_file()
        or manifest.get("source_sha") != sha(source)
    ):
        raise ValueError("clean harvest provenance or completed cohort differs")
    verify_durable_source(manifest,source,journal)
    return manifest, source, journal


def verify_durable_source(manifest,source,journal):
    """Shared exact source export and durable cohort identity, no policy fallback."""
    meta=manifest["meta"]
    base,games=meta["base"],meta["games"]
    if not source.is_file() or not journal.is_file() or manifest.get("source_sha")!=sha(source):
        raise ValueError("clean harvest source export differs")
    expected = {(DECKS[i % len(DECKS)], base + i) for i in range(games)}
    generation = json.dumps(meta, sort_keys=True)
    with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db:
        if (
            db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]
            or db.execute("SELECT metadata FROM clean_generation").fetchall() != [(generation,)]
            or db.execute("SELECT DISTINCT run FROM games").fetchall() != [(generation,)]
            or set(db.execute("SELECT deck,seed FROM games WHERE run=?", (generation,))) != expected
        ):
            raise ValueError("clean harvest durable journal is incomplete or changed")


def clean_episodes(manifest, source, journal):
    """Stream exact exported own roots; compare byte-for-byte to durable payload."""
    generation = json.dumps(manifest["meta"], sort_keys=True)
    groups = set()
    role_groups = collections.Counter()
    v3 = manifest["meta"].get("coverage_version") == 3
    if v3:
        from harvest_coverage import (
            BalatroVecEnv,
            CoverageV3,
            coverage_v3_partition,
            mh,
            v3_replay_episode,
            validate_v3_root,
        )
        from successor_actor import exact_options
    with (
        contextlib.ExitStack() as stack,
        contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db,
        gzip.open(source, "rb") as stream,
    ):
        replay = stack.enter_context(contextlib.closing(BalatroVecEnv(1, threads=1, **exact_options({**mh.options(), "record": True})))) if v3 else None
        records = db.execute("SELECT deck,seed,payload FROM games WHERE run=? ORDER BY seed,deck", (generation,))
        for (deck, seed, payload), line in zip(records, stream, strict=True):
            raw = zlib.decompress(payload)
            if raw + b"\n" != line:
                raise ValueError("clean export differs from durable game")
            ep = json.loads(raw)
            outcome = ep["outcome"]
            lineage = ep["final_script"].splitlines()[0].split()[1]
            if (
                ep["deck"] != deck
                or ep["seed"] != seed
                or not outcome["terminated"]
                or outcome["truncated"]
                or lineage in groups
            ):
                raise ValueError("clean game identity or termination differs")
            groups.add(lineage)
            if v3:
                partition = coverage_v3_partition(ep["final_script"])
                if any(ep.get(k) != v for k, v in partition.items()):
                    raise ValueError("coverage-v3 role/split changed")
                role_groups[f"{deck}|{partition['role']}|{partition['split']}|{partition['horizon']}"] += 1
                visits = CoverageV3()
            for r in ep["roots"]:
                if (
                    r["seed"] != seed
                    or r["deck"] != deck
                    or r["outcome"] != outcome
                    or r["script"].splitlines()[0].split()[1] != lineage
                    or len(r["fingerprint"]) != 2
                ):
                    raise ValueError("clean public root identity differs")
                if v3:
                    validate_v3_root(r, ep["final_script"])
                    copy = dict(r)
                    visits.pack_visit(copy)
                    if copy.get("pack_shape") != r.get("pack_shape"):
                        raise ValueError("coverage-v3 pack visit history differs")
            if v3:
                config=None
                kind=manifest["meta"].get("policy_kind")
                if kind is not None:
                    from successor_bootstrap_receipt import SOURCE_SCHEMAS, policy_module
                    if kind not in SOURCE_SCHEMAS or manifest["meta"]["schema"]!=SOURCE_SCHEMAS[kind] or ep.get("approximate_rng_order") is not False:
                        raise ValueError("bootstrap source lacks exact policy/RNG-order evidence")
                    config=policy_module(kind).Config(**manifest["meta"]["policy_receipt"]["configuration"])
                v3_replay_episode(replay, ep,bootstrap_config=config,bootstrap_kind=kind)
            yield ep
    if len(groups) != manifest["source_groups"] or (v3 and role_groups != manifest["role_groups"]):
        raise ValueError("clean export incomplete or duplicate canonical lineage/role")


def clean_plan_source(plan, model_hash, ranker_hash, native_hash):
    """Prove every selected root is from the exact declared clean harvest."""
    name = plan.get("source_manifest", "")
    if not name or Path(name).name != name or not name.startswith("clean_coverage_"):
        raise ValueError("clean prepared plan has no exact manifest")
    manifest_path = BASE / name
    if plan.get("source_manifest_sha") != sha(manifest_path):
        raise ValueError("clean manifest hash changed")
    v3 = plan.get("coverage_version") == 3
    manifest, source, journal = clean_manifest(manifest_path, model_hash, ranker_hash, native_hash, allow_v3=v3)
    if v3 != (manifest["meta"].get("coverage_version") == 3):
        raise ValueError("coverage-v3 plan/source mismatch")
    if v3:
        if tuple(plan.get("stages", ())) != V3_ROLE_STAGES.get(plan.get("source_role")):
            raise ValueError("coverage-v3 role namespace differs")
    if tuple(plan.get("stages", ())) == PREPARED[CLEAN_OPENING_STEM]:
        from opening_clean_plan import validate_exclusion

        validate_exclusion(plan, BASE)
    if plan.get("source_path") != source.name or plan.get("source_sha") != manifest["source_sha"]:
        raise ValueError("clean prepared source changed")
    expected = {encode({k: v for k, v in e["root"].items() if k != "focus"}) for e in plan["roots"]}
    if len(expected) != len(plan["roots"]):
        raise ValueError("duplicate clean source roots")
    episodes = clean_episodes(manifest, source, journal)
    if v3:
        verify_v3_plan_source(plan,manifest,episodes)
        return manifest, source, journal
    for ep in episodes:
        for r in ep["roots"]:
            key = encode(r)
            expected.discard(key)
    if expected:
        raise ValueError("clean prepared root not found verbatim in own harvest")
    return manifest, source, journal


def clean_candidates(episodes):
    """Bounded public loss-root pool, round-robin by deck, mode and split."""
    from own_unified_preferences import split

    rng = np.random.default_rng(PREPARED[CLEAN_STEM][0])
    buckets = collections.defaultdict(list)
    counts = collections.Counter()
    weak = {"b_black", "b_painted", "b_plasma", "b_nebula", "b_erratic"}
    for ep in episodes:
        if ep["outcome"]["won"]:
            continue
        rescue = [
            r
            for r in ep["roots"]
            if r["family"] == "hand"
            and r["ante"] == ep["outcome"]["ante"]
            and (ACTIONS[r["action"]].startswith("PLAY") or ACTIONS[r["action"]] == "DISCARD")
        ]
        shops = [
            r
            for r in ep["roots"]
            if 1 <= r["ante"] <= 4
            and r["family"] in ("shop", "planet_pack")
            and any(
                k in r["opportunities"]
                for k in ("BUY", "BUY_USE", "OPEN", "USE_CONS", "SELL", "REDEEM", "REROLL", "PICK")
            )
        ]
        for mode, rows in (("rescue", rescue), ("build", shops)):
            if not rows:
                continue
            root = (
                max(rows, key=lambda r: len(r["script"]))
                if mode == "rescue"
                else max(rows, key=lambda r: (len(r["opportunities"]), r["ante"] in (2, 3), -len(r["script"])))
            )
            key = (root["deck"], mode, split(root), root["ante"] in (5, 6))
            counts[key] += 1
            keep = buckets[key]
            if len(keep) < 6:
                keep.append((mode, root))
            else:
                i = int(rng.integers(counts[key]))
                if i < 6:
                    keep[i] = mode, root
    keys = sorted(buckets, key=lambda k: (k[0] not in weak, not k[3], k[2] != "train", k))
    selected = []
    while keys and len(selected) < 480:
        for key in list(keys):
            if buckets[key]:
                selected.append(buckets[key].pop())
            else:
                keys.remove(key)
            if len(selected) == 480:
                break
    return selected


def select_clean_curriculum(possible, limit=96):
    """Balance independent lineages and decision families, not proxy wins alone."""
    from own_unified_preferences import seed_group, split

    weak = {"b_black", "b_painted", "b_plasma", "b_nebula", "b_erratic"}
    used, out = set(), []
    decks, splits, modes = collections.Counter(), collections.Counter(), collections.Counter()
    split_targets = {"train": 0.7, "val": 0.15, "test": 0.15}
    bank = list(possible)

    def priority(item):
        r, mode, evidence = item["root"], item["root"]["focus"], item["evidence"]
        d, part = r["deck"], split(r)
        positive = evidence.get("proxy_positive", evidence.get("probe_delta", 0) > 0)
        return (
            decks[d] != 0,
            modes[mode] / 0.5,
            splits[part] / split_targets[part],
            decks[d] / (2 if d in weak else 1),
            mode == "rescue" and r["ante"] not in (5, 6),
            not positive,
            r["seed"],
        )

    while bank and len(out) < limit:
        item = min(bank, key=priority)
        bank.remove(item)
        r = item["root"]
        group = seed_group(r)
        if group in used:
            continue
        used.add(group)
        out.append(item)
        decks[r["deck"]] += 1
        splits[split(r)] += 1
        modes[r["focus"]] += 1
    return out, decks, splits, modes


def verify_v3_plan_source(plan,manifest,episodes,*,require_coverage=True):
    """Shared exact replayed source roots/role/ante ledger for either policy kind."""
    source_counts={}
    requirements=v3_screening(episodes,plan["source_role"],plan["screening"],{v3_root_key(e["root"]) for e in plan["roots"]},source_counts=source_counts)
    if plan["pack_requirements"]!=sorted(map(list,requirements)) or plan.get("source_ante_counts")!={k:dict(v) for k,v in sorted(source_counts.items())}:
        raise ValueError("coverage-v3 reachable joint source quota/ante counts differ")
    validate_v3_plan(plan,manifest,raise_on_failure=require_coverage)


def build_clean_plan(manifest_path):
    """Prepare a fresh high-signal cohort; no labels or historical source reads."""
    from last_blind_rescue_teacher import candidate_arms
    from last_blind_rescue_teacher import nominate as rescue_nominate
    from nebula_loss_shop_teacher import nominate as shop_nominate
    from nebula_loss_shop_teacher import visible as shop_visible
    from own_unified_preferences import seed_group

    native_hash = sha(next(Path(sim.__file__).parent.glob("*.so")))
    model_hash, ranker_hash = sha(MODEL), sha(RANKER)
    manifest_path = Path(manifest_path)
    manifest, source, journal = clean_manifest(manifest_path, model_hash, ranker_hash, native_hash)
    candidates = clean_candidates(clean_episodes(manifest, source, journal))
    possible, checked = [], collections.Counter()
    vmap = None
    torch.set_num_threads(2)
    for start in range(0, len(candidates), 32):
        batch = candidates[start : start + 32]
        native = Native([r for _, r in batch], 32, threads=2)
        try:
            if vmap is None:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                vmap = model.sel_vmap.cpu().numpy().copy()
                del model
            inds = [i for i in range(len(batch)) if native.ids[i] >= 0]
            if not inds:
                continue
            on, b, c = native.input_rows(native.reset([(i, 0) for i in inds], False))
            for j, i in enumerate(inds):
                if not native.verify(on[j : j + 1], [i])[0]:
                    continue
                mode, root = batch[i]
                g = visible_game(native, i)
                base = macro(root["action"], root["picks"])
                if mode == "rescue":
                    arms = candidate_arms(root, c[2][j], c[3][j], b[2][j], b[3][j], vmap)
                    result = rescue_nominate(g, arms, seed_group(root)) if len(arms) >= 2 else None
                    if result is None:
                        continue
                    arms, evidence = result
                else:
                    facts = shop_visible(g, material=True)
                    result = shop_nominate(g, root, facts, start + i) if facts else None
                    if result is None:
                        continue
                    arms, gain, evidence = result
                    evidence = evidence | {"probe_delta": gain}
                arms = list(dict.fromkeys(arms))[:3]
                if len(arms) >= 2 and arms[0] == base:
                    possible.append({"root": dict(root, focus=mode), "actions": arms, "evidence": evidence})
                    checked[mode] += 1
        finally:
            native.close()
        if (
            len(possible) >= 210
            and {e["root"]["deck"] for e in possible} == set(DECKS)
            and min(checked["rescue"], checked["build"]) >= 55
        ):
            break
    if not possible:
        raise RuntimeError("no replay-verified material rescue/build alternatives")
    selected, _, _, _ = select_clean_curriculum(possible, 120)
    native = Native([e["root"] for e in selected], 32, threads=2)
    try:
        legal = actor_check(native, {i: e["actions"] for i, e in enumerate(selected)})
        eligible = [e for i, e in enumerate(selected) if all((i, a) in legal for a in e["actions"])]
    finally:
        native.close()
    out, decks, splits, modes = select_clean_curriculum(eligible)
    if (
        len(out) < 75
        or set(decks) != set(DECKS)
        or min(splits["val"], splits["test"]) < 8
        or min(modes["rescue"], modes["build"]) < 20
    ):
        raise RuntimeError(f"insufficient independent clean curriculum: {len(out)}, {decks}, {splits}, {modes}")
    plan = {
        "source_manifest": manifest_path.name,
        "source_manifest_sha": sha(manifest_path),
        "source_sha": manifest["source_sha"],
        "source_path": source.name,
        "stages": PREPARED[CLEAN_STEM],
        "model_sha": model_hash,
        "ranker_sha": ranker_hash,
        "wheel_sha": native_hash,
        "roots": out,
        "candidate_roots": len(candidates),
        "decks": decks,
        "splits": splits,
        "modes": modes,
    }
    path = BASE / f"{CLEAN_STEM}.plan.json"
    if path.exists():
        raise ValueError("clean immutable plan already exists")
    check_plan_collisions(path, [e["root"] for e in out], PREPARED[CLEAN_STEM])
    atomic(path, plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "roots"}, sort_keys=True), flush=True)


def prepared_plan(stem, args):
    if stem not in PREPARED:
        raise ValueError(f"unknown prepared curriculum {stem}")
    if args.slots is None or args.slots <= 0 or not (0 < args.discovery <= 100 and 0 < args.confirm <= 100):
        raise ValueError("prepared curricula require explicit positive slots and 1..100 worlds per stage")
    path = BASE / f"{stem}.plan.json"
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get("coverage_version") == 3:
        raise ValueError("coverage-v3 requires the exact successor journal route")
    stages = PREPARED[stem]
    if tuple(plan.get("stages", ())) != stages:
        raise ValueError("prepared plan has absent or conflicting world namespace")
    native_hash = sha(next(Path(sim.__file__).parent.glob("*.so")))
    model_hash, ranker_hash = sha(MODEL), sha(RANKER)
    clean = stem in CLEAN_STEMS
    if clean != (native_hash == CLEAN_NATIVE):
        raise ValueError("clean corrected native and historical plans may not mix")
    if clean:
        clean_plan_source(plan, model_hash, ranker_hash, native_hash)
    else:
        source = "overnight_coverage.jsonl.gz"
        if plan.get("source_path", source) != source or plan.get("source_sha") != sha(BASE / source):
            raise ValueError("prepared plan has unexpected source")
    for key, expected in (("model_sha", model_hash), ("ranker_sha", ranker_hash), ("wheel_sha", native_hash)):
        if plan.get(key) != expected:
            raise ValueError(f"prepared plan has absent or changed {key}")
    rows = [r["root"] for r in plan["roots"]]
    check_plan_collisions(path, rows, stages)
    arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
    if (
        not rows
        or len(rows) >= 1_000_000
        or len({r["seed"] for r in rows}) != len(rows)
        or len({tuple(r["fingerprint"]) for r in rows}) != len(rows)
    ):
        raise ValueError("prepared plan has missing or duplicate root identity")
    for i, r in enumerate(rows):
        cs = arms[i]
        if (
            len(r["fingerprint"]) != 2
            or not r["script"]
            or not r["deck"]
            or len(cs) < 2
            or len(set(cs)) != len(cs)
            or cs[0] != macro(r["action"], r["picks"])
            or any(
                not 0 <= a < len(ACTIONS)
                or len(p) > 5
                or len(set(p)) != len(p)
                or any(not 0 <= slot < 24 for slot in p)
                for a, p in cs
            )
        ):
            raise ValueError(f"invalid immutable root/actions at {i}")
    # Bind grouping/precision and counts to the complete plan, including source
    # provenance, rather than allowing a changed restart to form a new panel.
    digest = hashlib.sha256(raw).hexdigest()
    device = getattr(args, "device", "cuda")
    precision = {"cuda": "cuda-bf16", "cpu": "cpu-fp32"}.get(device)
    if precision is None:
        raise ValueError("unsupported prepared device")
    if clean:
        from label_journal import REFILL_NATIVE_SHA

        refill = REFILL_NATIVE_SHA == native_hash
        if refill and args.slots != 64:
            raise ValueError("qualified continuous grading uses exactly 64 resident lanes")
        version = f"prepared-{3 if refill else 2}:{device}-fp32:{args.slots}:{args.discovery}:{args.confirm}:{digest}:{torch.__version__}:2:{2 if device == 'cpu' else 6}"
    else:
        version = f"prepared-1:{precision}:{args.slots}:{args.discovery}:{args.confirm}:{digest}:{torch.__version__}"
    return plan, rows, arms, stages, version


def resume_guard(name, native, tasks, version, journal=None, dev="cuda"):
    """Reject incompatible restart and partial/non-prefix batch checkpoints."""
    journal = (
        (journal_path(name) if any(name.startswith(stem + "-") for stem in CLEAN_STEMS) else JOURNAL)
        if journal is None
        else journal
    )
    if not journal.exists():
        return
    meta = signature(tasks, native.rows, MODEL, RANKER, "grade", journal_version(version, dev))
    with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db:
        matches = [(n, m) for n, m in db.execute("SELECT name,metadata FROM runs") if n.startswith(name + ":")]
        if not matches:
            return
        if len(matches) != 1 or matches[0][1] != meta:
            raise ValueError(f"incompatible prepared journal for {name}")
        saved = {k for (k,) in db.execute("SELECT task FROM results WHERE name=?", (matches[0][0],))}
    count = len(saved)
    if (
        count > len(tasks)
        or (count != len(tasks) and count % journal_batch_size(version, native.n))
        or saved != {encode(t) for t in tasks[:count]}
    ):
        raise ValueError(f"incomplete or non-prefix prepared checkpoint for {name}")


def prepared_generation_guard(stem, version, journal=None):
    """Check BOTH stage identities before writing either stage."""
    journal = (journal_path(stem) if stem in CLEAN_STEMS else JOURNAL) if journal is None else journal
    found = []
    if journal.exists():
        with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro", uri=True)) as db:
            found = [
                (name, json.loads(meta))
                for name, meta in db.execute("SELECT name,metadata FROM runs")
                if name.startswith((f"{stem}-discovery:", f"{stem}-confirm:"))
            ]
    expected = json.loads(signature([], [], MODEL, RANKER, "grade", version))
    expected.pop("tasks")
    phases = {}
    for phase in ("discovery", "confirm"):
        runs = [(name, m) for name, m in found if name.startswith(f"{stem}-{phase}:")]
        if len(runs) > 1 or any(
            {k: v for k, v in m.items() if k != "tasks"} != expected
            or not isinstance(m.get("tasks"), str)
            or name != f"{stem}-{phase}:" + hashlib.sha256(encode(m).encode()).hexdigest()[:20]
            for name, m in runs
        ):
            raise ValueError(f"incompatible prepared generation for {stem}-{phase}")
        phases[phase] = bool(runs)
    if phases["confirm"] and not phases["discovery"]:
        raise ValueError("prepared confirmation exists without discovery generation")
    if not found and any((BASE / f"{stem}{suffix}").exists() for suffix in (".json", ".discovery.json")):
        raise ValueError("prepared report exists without matching journal generation")


def execute_plan(stem, rows, arms, native, model, args, stages, seed_fn, version=1, plan=None):
    if plan is not None and plan.get("coverage_version") == 3:
        raise ValueError("coverage-v3 requires the exact successor journal route")
    dev = torch.device(getattr(args, "device", "cuda") if version != 1 else "cuda")
    if version != 1:
        journal_version(version, dev)
        prepared_generation_guard(stem, version)
        if dev.type == "cpu" or stem in CLEAN_STEMS:
            model.float()
            model.eval_fp32 = True
            torch.set_float32_matmul_precision("highest")
            if stem in CLEAN_STEMS:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False

    def grade(phase, tasks):
        name = f"{stem}-{phase}"
        if version != 1:
            resume_guard(name, native, tasks, version, dev=dev)
        return run_batched(name, native, model, dev, tasks, "grade", MODEL, RANKER, version=version)

    for start in range(0, len(rows), native.n):
        inds = list(range(start, min(start + native.n, len(rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, _, comp = native.input_rows(active)
        if not all(native.verify(on, inds)):
            raise RuntimeError("immutable plan fingerprint mismatch")
        for j, i in enumerate(inds):
            native.public_computed[i] = tuple(z[j].copy() for z in comp)
    native.ranker = BlindRanker(str(RANKER))
    d = grade("discovery", stage_tasks(arms, stages[0], args.discovery, seed_fn))
    finals = {}
    records = []
    for i, cs in arms.items():
        w = seed_fn(i, stages[0], args.discovery)
        vals = [score(d, i, a, w) for a in cs]
        valid = [j for j in range(len(cs)) if all(x is not None for x in vals[j])]
        if 0 not in valid or len(valid) < 2:
            continue
        # Every nominated arm is retained for independent confirmation,
        # including worst and tied controls, not only discovery winners.
        finals[i] = [cs[j] for j in valid]
        records.append({"root_index": i, "root": rows[i], "actions": cs, "discovery": vals, "seeds": w})
    atomic(BASE / f"{stem}.discovery.json", records)
    c = grade("confirm", stage_tasks(finals, stages[1], args.confirm, seed_fn))
    gains = harms = 0
    for r in records:
        i = r["root_index"]
        w = seed_fn(i, stages[1], args.confirm)
        vals = [score(c, i, a, w) for a in finals[i]]
        r.update(confirmation_actions=finals[i], confirmation=vals, confirmation_seeds=w)
        for y in vals[1:]:
            good = [(a, b) for a, b in zip(vals[0], y, strict=True) if a is not None and b is not None]
            gains += sum(b[0] and not a[0] for a, b in good)
            harms += sum(a[0] and not b[0] for a, b in good)
    report = {"roots": records, "eligible": len(arms), "gains": gains, "harms": harms}
    if version != 1 and (dev.type == "cpu" or stem in CLEAN_STEMS):
        report["prepared_receipt"] = {"version": version}
    atomic(BASE / f"{stem}.json", report)


def nominate_bootstrap_pilot_root(root,receipt,*,max_arms=8):
    """One exact complete bounded catalog, or an explicit eligible shortage."""
    from harvest_coverage import coverage_v3_partition
    from own_terminal_teacher import SuccessorReplayNative
    from successor_mechanic_candidates import CandidateTargetShortage

    native=SuccessorReplayNative([root],1,receipt=receipt,threads=1)
    try:
        try:
            entries=v3_plan_entries(native,coverage_v3_partition(root["script"])["role"])
        except CandidateTargetShortage as exc:
            return None,str(exc)
        entry=entries[0]
        if len(entry["actions"])>max_arms:
            return None,f"complete catalog has {len(entry['actions'])} arms (pilot bound {max_arms})"
        return entry,None
    finally:
        native.close()


def build_bootstrap_pilot(manifest_path,receipt_path,policy_path,slots):
    """Pre-outcome 2 roots per role×split×horizon; shortage is explicit, never filled by other cells."""
    from harvest_coverage import require_v3_actor_contract
    from mechanic_requirements import HORIZONS
    from successor_actor import validate_native
    from successor_bootstrap_receipt import KIND, SCHEMA, stages_for, terminal_stem
    from successor_bootstrap_receipt import generation_identity as bootstrap_identity
    from successor_bootstrap_teacher import Config, validate_identity
    from successor_journal import _bootstrap_source, digest, require_bootstrap_purpose

    require_v3_actor_contract()
    require_bootstrap_purpose("qualification-pilot")
    native_sha=sha(next(Path(sim.__file__).parent.glob("*.so")))
    receipt=json.loads(receipt_path.read_bytes())
    validate_native(sim,V3_ACTIONS,tuple(receipt["selectors"]),receipt,native_sha)
    policy=json.loads(policy_path.read_bytes())
    validate_identity(native_sha,Config(**policy["configuration"]),policy)
    manifest=json.loads(manifest_path.read_bytes())
    meta=manifest["meta"]
    source_policy=meta["policy_receipt"]
    purpose="qualification-pilot"
    common=dict(coverage_version=3,purpose=purpose,continuation=KIND,ranker_sha=None,wheel_sha=native_sha,
                policy_receipt=policy,policy_sha=policy["policy_sha"],source_policy_receipt=source_policy,
                source_policy_sha=source_policy["policy_sha"],source_base=meta["base"],source_games=meta["games"],
                source_manifest=manifest_path.name,source_manifest_sha=sha(manifest_path),source_path=manifest["source_path"],
                source_sha=manifest["source_sha"],actor_schema=meta["actor_schema"])
    # Source manifest gate has no selected-root dependency; bind exact receipt,
    # reserved cohort, and bytes before opening the verified source stream.
    source_identity=dict(schema=SCHEMA,policy_kind=KIND,purpose=purpose,role="fatal",stages=list(stages_for(purpose)["fatal"]),
                         native=native_sha,policy_sha=policy["policy_sha"],source_policy_sha=source_policy["policy_sha"],
                         source_policy_receipt_sha=digest(source_policy),source_base=meta["base"],source_games=meta["games"],
                         source_manifest_sha=common["source_manifest_sha"],source_sha=common["source_sha"],
                         actor_schema=meta["actor_schema"],actor_receipt_sha=digest(receipt))
    verified,src,journal=_bootstrap_source(common,source_identity)
    episodes=list(clean_episodes(verified,src,journal))
    for role in V3_PHASES:
        selected=[]
        exclusions={}
        cell_counts=collections.Counter()
        groups=set()
        for ep in sorted(episodes,key=lambda e:e["seed"]):
            if ep["role"]!=role:
                continue
            cell=(ep["split"],ep["horizon"])
            if cell_counts[cell]>=2 or ep["source_group"] in groups:
                continue
            for root in sorted(ep["roots"],key=lambda r:r["decision_index"]):
                if not v3_role_root(ep,root) or root["disposition"].startswith("deterministic-"):
                    continue
                entry,reason=nominate_bootstrap_pilot_root(root,receipt)
                if entry is None:
                    exclusions[v3_root_key(root)]=reason
                    continue
                selected.append(entry)
                groups.add(ep["source_group"])
                cell_counts[cell]+=1
                break
        gaps={f"{split}|{horizon}":2-cell_counts[split,horizon] for split in ("train","val","test") for horizon in HORIZONS if cell_counts[split,horizon]<2}
        if not selected:
            print(json.dumps(dict(role=role,roots=0,gaps=gaps,nomination_shortages=len(exclusions))),flush=True)
            continue
        keys={v3_root_key(e["root"]) for e in selected}
        ledger={}
        for ep in episodes:
            for root in ep["roots"]:
                key=v3_root_key(root)
                if ep["role"]!=role or not v3_role_root(ep,root):
                    status="outside-role"
                elif root["disposition"].startswith("deterministic-"):
                    status=root["disposition"]
                else:
                    status="qualified" if key in keys else "quota-not-selected"
                ledger[key]=status
        source_counts={}
        required=v3_screening(episodes,role,ledger,keys,source_counts=source_counts)
        plan=dict(common,source_role=role,stages=list(stages_for(purpose)[role]),roots=selected,screening=ledger,
                  pack_requirements=sorted(map(list,required)),source_ante_counts={k:dict(v) for k,v in sorted(source_counts.items())},
                  pilot_gaps=gaps,pilot_nomination_shortages=exclusions)
        verify_v3_plan_source(plan,verified,iter(episodes),require_coverage=False)
        raw=json.dumps(plan).encode()
        identity=bootstrap_identity(raw,receipt,native_sha=native_sha,policy_receipt=policy,slots=slots)
        path=BASE/f"{terminal_stem(identity)}.plan.json"
        if path.exists():
            if path.read_bytes()!=raw:
                raise ValueError("immutable bootstrap pilot plan differs")
        else:
            atomic(path,plan)
            if path.read_bytes()!=raw:
                raise ValueError("bootstrap canonical plan encoding differs")
        print(json.dumps(dict(role=role,plan=path.name,roots=len(selected),arms=sum(len(e["actions"]) for e in selected),gaps=gaps,nomination_shortages=len(exclusions))),flush=True)


def bootstrap_qualification_smoke(receipt_path,policy_path,slots):
    """Exactly two predeclared early TRAIN seeds, one small complete real root.

    Temporary actual journal, never a production source or training report.
    No actor checkpoint, optimization, or historical data is opened.
    """
    import tempfile

    from harvest_coverage import (
        coverage_v3_partition,
        coverage_v3_schema,
        record_shard,
        require_v3_actor_contract,
        v3_replay_episode,
    )
    from own_terminal_teacher import BootstrapNative
    from paired_fp32_eval import all_clean_reserved_seeds, clean_seed_guard
    from successor_actor import exact_options, validate_native
    from successor_bootstrap_receipt import KIND, SCHEMA, SOURCE_SCHEMA, stages_for
    from successor_bootstrap_teacher import Config, validate_identity
    from successor_journal import (
        BOOTSTRAP_SOURCE_COHORT,
        _grade_panel,
        digest,
        reconstruct_report,
        require_bootstrap_approximation,
        require_bootstrap_purpose,
        writer_source_digest,
    )

    require_v3_actor_contract()
    require_bootstrap_purpose("qualification-smoke")
    if BOOTSTRAP_SOURCE_COHORT is None:
        raise ValueError("bootstrap smoke requires exact reserved source cohort")
    native_sha,source_policy_sha,base,games=BOOTSTRAP_SOURCE_COHORT
    actual=sha(next(Path(sim.__file__).parent.glob("*.so")))
    receipt=json.loads(receipt_path.read_bytes())
    policy=json.loads(policy_path.read_bytes())
    config=Config(**policy["configuration"])
    validate_identity(actual,config,policy)
    validate_native(sim,V3_ACTIONS,receipt["selectors"],receipt,actual)
    if actual!=native_sha or policy["policy_sha"]!=source_policy_sha:
        raise ValueError("bootstrap smoke source reservation differs")
    require_bootstrap_approximation(dict(native=actual))
    requested=set(range(base,base+games))
    headers=clean_seed_guard(requested,extra_reserved=all_clean_reserved_seeds()-requested)
    todo=[]
    for role in V3_PHASES:
        for seed in sorted(headers):
            deck=DECKS[(seed-base)%len(DECKS)]
            part=coverage_v3_partition(f"seed {headers[seed]} deck {deck} stake 8\n")
            if part["role"]==role and part["split"]=="train" and part["horizon"]=="early":
                todo.append((deck,seed))
                break
    if len(todo)!=2:
        raise ValueError("bootstrap smoke predeclared early TRAIN seeds unavailable")
    meta=dict(schema=SOURCE_SCHEMA,purpose="qualification-smoke",coverage_version=3,policy_kind=KIND,policy_receipt=policy,actor_receipt=receipt,
              native=actual,ranker=None,base=base,games=games,actor_schema=coverage_v3_schema(),rng_order="actual-fresh-no-reseed")
    group=json.dumps(meta,sort_keys=True)
    with contextlib.closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE games(run TEXT,deck TEXT,seed INTEGER,payload BLOB,PRIMARY KEY(run,deck,seed))")
        if record_shard(todo,db,group,None,None,2,"cpu",actor_receipt=receipt)!=2:
            raise ValueError("bootstrap smoke incomplete source")
        episodes=[json.loads(zlib.decompress(row[0])) for row in db.execute("SELECT payload FROM games ORDER BY seed")]
    from harvest_coverage import BalatroVecEnv, mh
    with contextlib.closing(BalatroVecEnv(1,threads=1,**exact_options({**mh.options(),"record":True}))) as env:
        for ep in episodes:
            v3_replay_episode(env,ep,bootstrap_config=config,bootstrap_kind=KIND)
    print(json.dumps(dict(smoke_sources=[dict(seed=e["seed"],deck=e["deck"],steps=e["native_steps"],roots=len(e["roots"])) for e in episodes])),flush=True)
    selected=None
    for ep in episodes:
        for root in sorted(ep["roots"],key=lambda r:r["decision_index"]):
            if not v3_role_root(ep,root) or root["disposition"].startswith("deterministic-"):
                continue
            entry,reason=nominate_bootstrap_pilot_root(root,receipt,max_arms=4)
            if entry is not None:
                selected=(ep,entry)
                break
        if selected is not None:
            break
    if selected is None:
        raise ValueError("bootstrap smoke no complete 2–4 arm strategic root; no labels")
    ep,entry=selected
    purpose="qualification-smoke"
    plan=dict(coverage_version=3,purpose=purpose,continuation=KIND,policy_sha=policy["policy_sha"],ranker_sha=None,
              roots=[entry],stages=list(stages_for(purpose)[ep["role"]]),source_role=ep["role"])
    identity=dict(schema=SCHEMA,purpose=purpose,policy_kind=KIND,native=actual,policy_sha=policy["policy_sha"],
                  source_policy_sha=source_policy_sha,source_base=base,source_games=games,source_subset=todo,
                  source_subset_sha=digest([meta,episodes]),actor_receipt_sha=digest(receipt),policy_receipt_sha=digest(policy),
                  writer_sha=writer_source_digest(),plan_sha=digest(plan),roots_sha=digest([entry["root"]]),
                  role=ep["role"],stages=plan["stages"],discovery=8,confirmation=24,precision="cpu-public-fp32",slots=slots)
    native=BootstrapNative([entry["root"]],slots,receipt=receipt,policy_receipt=policy,episodes=[ep],config=config)
    try:
        if encode(v3_plan_entries(native,ep["role"]))!=encode([entry]):
            raise ValueError("bootstrap smoke immutable catalog differs")
        with tempfile.TemporaryDirectory(prefix="barlo-bootstrap-smoke-") as temporary:
            path=Path(temporary)/"smoke.sqlite3"
            for phase in ("discovery","confirm"):
                _grade_panel(native,None,plan,identity,path,phase,"cpu")
            with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro",uri=True)) as db:
                if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
                    raise ValueError("bootstrap smoke journal integrity differs")
                report=reconstruct_report(db,plan,identity)
            row=report["roots"][0]
            print(json.dumps(dict(purpose=purpose,root=entry["root"]["fingerprint"],arms=row["actions"],
                       discovery=row["discovery"],confirmation=row["confirmation"],
                       discovery_approximate_rng_order=row["discovery_approximate_rng_order"],confirmation_approximate_rng_order=row["confirmation_approximate_rng_order"],
                       receipt=report["successor_receipt"],training_admitted=False)),flush=True)
    finally:
        native.close()


def successor_cli(args):
    from harvest_coverage import require_v3_actor_contract
    from own_terminal_teacher import BootstrapNative, SuccessorNative
    from successor_journal import (
        _bootstrap_source,
        _identity_arms,
        generation_identity,
        grade_successor_plan,
        load_verified_reader,
        require_aggregate_mechanic_prelabel,
        stem_for,
    )

    require_v3_actor_contract()
    boot=args.successor_bootstrap_policy is not None
    if not (boot and args.run):
        require_aggregate_mechanic_prelabel()
    if (args.prepared or args.clean_manifest or args.slots is None or args.slots <= 0
            or (args.discovery, args.confirm) != (8, 24)
            or boot == (args.successor_checkpoint is not None) or args.successor_receipt is None):
        raise ValueError("successor route requires explicit plan/one policy/receipt, slots and exact 8/24 panels")
    raw = args.successor_plan.read_bytes()
    plan=json.loads(raw)
    receipt = json.loads(args.successor_receipt.read_bytes())
    native_hash = sha(next(Path(sim.__file__).parent.glob("*.so")))
    if boot:
        from successor_bootstrap_receipt import generation_identity as bootstrap_identity
        from successor_bootstrap_teacher import Config
        if args.device!="cpu":
            raise ValueError("bootstrap labels require CPU exact policy")
        policy=json.loads(args.successor_bootstrap_policy.read_bytes())
        identity=bootstrap_identity(raw,receipt,native_sha=native_hash,policy_receipt=policy,slots=args.slots)
    else:
        identity = generation_identity(raw, receipt, native_sha=native_hash,
                                       model_sha=sha(args.successor_checkpoint), device=args.device, slots=args.slots)
    stem = stem_for(identity)
    plan_path = BASE / f"{stem}.plan.json"
    if args.successor_plan.resolve() != plan_path.resolve():
        raise ValueError("successor terminal plan has noncanonical path")
    rows, _ = _identity_arms(plan,identity)
    if boot:
        manifest,src,journal=_bootstrap_source(plan,identity)
        wanted={r["seed"] for r in rows}
        episodes={ep["seed"]:ep for ep in clean_episodes(manifest,src,journal) if ep["seed"] in wanted}
        if set(episodes)!=wanted:
            raise ValueError("bootstrap selected source episodes missing")
        native=BootstrapNative(rows,args.slots,receipt=receipt,policy_receipt=policy,
                               episodes=[episodes[r["seed"]] for r in rows],config=Config(**policy["configuration"]))
    else:
        native = SuccessorNative(rows, args.slots, receipt=receipt, model_path=args.successor_checkpoint,
                                 threads=2 if args.device == "cpu" else 6)
    try:
        route = grade_successor_plan if args.run else load_verified_reader
        result = route(native, plan_path, BASE / f"{stem}.json", BASE / f"{stem}.sqlite3", device=args.device)
        print(json.dumps({"successor": stem, "mode": "grade" if args.run else "verified-reader",
                          "roots": len(rows), "complete": result is not None}), flush=True)
    finally:
        native.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int)
    p.add_argument("--prepared", choices=tuple(PREPARED), help="execute an existing SHA-bound plan with explicit slots")
    p.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="prepared execution precision: CUDA BF16 or CPU FP32"
    )
    p.add_argument(
        "--clean-manifest", type=Path, help="prepare corrected terminal curriculum from a completed clean manifest"
    )
    p.add_argument("--successor-plan", type=Path, help="exact successor grade (--run) or verified reader")
    p.add_argument("--successor-checkpoint", type=Path)
    p.add_argument("--successor-bootstrap-policy", type=Path)
    p.add_argument("--bootstrap-pilot-manifest",type=Path)
    p.add_argument("--bootstrap-smoke",action="store_true")
    p.add_argument("--successor-receipt", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    args = p.parse_args()
    if args.bootstrap_smoke:
        if args.run or args.prepared or args.clean_manifest or args.successor_plan or args.successor_checkpoint or args.bootstrap_pilot_manifest or args.successor_receipt is None or args.successor_bootstrap_policy is None or args.device!="cpu" or not args.slots or args.slots>16:
            raise ValueError("bootstrap smoke requires explicit CPU actor/policy receipts and ≤16 slots")
        bootstrap_qualification_smoke(args.successor_receipt,args.successor_bootstrap_policy,args.slots)
        return
    if args.bootstrap_pilot_manifest is not None:
        if args.run or args.prepared or args.clean_manifest or args.successor_plan or args.successor_checkpoint or args.successor_receipt is None or args.successor_bootstrap_policy is None or args.device!="cpu" or not args.slots:
            raise ValueError("bootstrap pilot plan requires exact source/actor/policy, CPU and slots only")
        build_bootstrap_pilot(args.bootstrap_pilot_manifest,args.successor_receipt,args.successor_bootstrap_policy,args.slots)
        return
    if args.successor_plan is not None:
        successor_cli(args)
        return
    if args.successor_checkpoint is not None or args.successor_receipt is not None or args.successor_bootstrap_policy is not None:
        raise ValueError("successor checkpoint/receipt requires explicit successor plan")
    if args.device == "cpu" and not args.prepared:
        raise ValueError("CPU FP32 is supported only for explicit prepared curriculums")
    if args.clean_manifest is not None:
        if args.prepared not in CLEAN_STEMS or args.run:
            raise ValueError("clean manifest is for explicit clean plan preparation only; grade separately")
        require_clean_native(sha(next(Path(sim.__file__).parent.glob("*.so"))))
        if args.prepared == CLEAN_OPENING_STEM:
            from opening_clean_plan import plan

            plan(args.clean_manifest)
        else:
            build_clean_plan(args.clean_manifest)
        return
    if args.prepared:
        if args.run and args.prepared in CLEAN_STEMS:
            require_clean_native(sha(next(Path(sim.__file__).parent.glob("*.so"))))
        plan, rows, arms, stages, version = prepared_plan(args.prepared, args)
        print(
            json.dumps(
                {
                    "prepared": args.prepared,
                    "roots": len(rows),
                    "arms": sum(map(len, arms.values())),
                    "stages": stages,
                    "slots": args.slots,
                    "version": version,
                }
            ),
            flush=True,
        )
        if not args.run:
            return
        with (BASE / f"{args.prepared}.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"prepared curriculum already running: {args.prepared}") from exc
            torch.set_num_threads(2)
            if args.device == "cuda":
                cool()
            native = Native(rows, args.slots, threads=2 if args.device == "cpu" else 6)
            try:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                model.eval()
                execute_plan(args.prepared, rows, arms, native, model, args, stages, worlds, version, plan=plan)
            finally:
                native.close()
        return
    args.slots = 48 if args.slots is None else args.slots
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
            plan = {
                "source_sha": sha(SOURCE),
                "model_sha": sha(MODEL),
                "wheel_sha": sha(next(Path(sim.__file__).parent.glob("*.so"))),
                "roots": [{"root": rows[i], "actions": cs, "evidence": evidence[i]} for i, cs in arms.items()],
            }
            atomic(PLAN, plan)
            print(
                json.dumps(
                    {
                        "eligible": len(arms),
                        "arms": sum(map(len, arms.values())),
                        "focus": collections.Counter(rows[i]["focus"] for i in arms),
                    }
                ),
                flush=True,
            )
            return
        if not args.run:
            print(
                json.dumps(
                    {
                        "eligible": len(rows),
                        "arms": sum(len(r["actions"]) for r in plan["roots"]),
                        "focus": collections.Counter(r["focus"] for r in rows),
                    }
                ),
                flush=True,
            )
            return
        if plan["model_sha"] != sha(MODEL) or plan["wheel_sha"] != sha(next(Path(sim.__file__).parent.glob("*.so"))):
            raise RuntimeError("immutable plan was qualified for different model or simulator")
        arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
        execute_plan(STEM, rows, arms, native, model, args, (8270, 8271), worlds)
    finally:
        native.close()


if __name__ == "__main__":
    main()
