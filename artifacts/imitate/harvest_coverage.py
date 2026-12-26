"""Resumable native training games with action-opportunity coverage.

Record real public states for both actions the policy takes and less frequent
legal alternatives. Each completed game is committed durably before being
replaced; a pause or interruption only loses currently unfinished games.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import hashlib
import json
import sqlite3
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv
from blind_ranker import BlindRanker
from computed import Buffers, load_policy
from imitate import cool, gpu
from label_journal import PAUSE, known_clean_native, require_clean_native, sha
from own_terminal_teacher import BASE, MODEL
from paired_fp32_eval import (
    CLEAN_HARVEST_COHORTS,
    CLEAN_HARVEST_SEED,
    V3_HARVEST_GAMES,
    V3_HARVEST_NATIVE,
    V3_HARVEST_SEED,
    all_clean_reserved_seeds,
    clean_seed_guard,
)
from successor_actor import CANONICAL_ACTIONS as V3_ACTIONS
from successor_actor import CANONICAL_SELECTORS as V3_SELECTORS
from successor_actor import WIDTH

PHASES = (
    "blind",
    "hand",
    "cashout",
    "shop",
    "tarot_pack",
    "planet_pack",
    "spectral_pack",
    "standard_pack",
    "buffoon_pack",
)
FAMILIES = (
    "SELECT",
    "SKIP",
    "PLAY",
    "DISCARD",
    "BUY_USE",
    "BUY",
    "SELL",
    "REROLL",
    "REDEEM",
    "OPEN",
    "PICK",
    "USE_CONS",
    "REORDER",
    "END_SHOP",
)
ACTION_FAMILY = np.asarray([next((i for i, f in enumerate(FAMILIES) if a.startswith(f)), -1) for a in ACTIONS])
FAMILY_MASK = np.asarray([ACTION_FAMILY == i for i in range(len(FAMILIES))], np.uint8)


V3_ACTION_FAMILY = tuple(next((i for i, f in enumerate(FAMILIES) if a.startswith(f)), -1) for a in V3_ACTIONS)
V3_PARTITION = "coverage-v3-role:blake2b64%2;own-preference-v1:blake2b64%20;coverage-v3-horizon:blake2b64%4"


def v3_horizon(ante):
    from mechanic_requirements import HORIZONS

    if type(ante) is not int or not 0 <= ante <= 8:
        raise ValueError("coverage-v3 ante outside strategic horizons")
    return next(name for name, end in zip(HORIZONS, (2, 4, 7, 8), strict=True) if ante <= end)


def coverage_v3_partition(script):
    from mechanic_requirements import HORIZONS
    from own_unified_preferences import seed_group, split

    root = {"script": script}
    group = seed_group(root)
    role = int.from_bytes(hashlib.blake2b(("coverage-v3-role:" + group).encode(), digest_size=8).digest(), "little") % 2
    horizon = hashlib.blake2b(("coverage-v3-horizon:" + group).encode(), digest_size=8).digest()
    return dict(source_group=group, role="fatal" if role == 0 else "build", split=split(root),
                horizon=HORIZONS[int.from_bytes(horizon, "little") % 4])


def require_coverage_v3(native, base, games):
    if V3_HARVEST_NATIVE is None or native != V3_HARVEST_NATIVE or (base, games) != (V3_HARVEST_SEED, V3_HARVEST_GAMES):
        raise ValueError("coverage-v3 requires a qualified native and exact reserved cohort")
    require_v3_actor_contract()


# Exact engine binary and actor receipt that passed all four checks of
# successor_native_canary.py; any other build stays refused until it does too.
V3_ACTOR_QUALIFICATION=("8ed608f5836dbc42426038014baa62994e77700686e56cfc119d797e7056a5cb","30ac925e357b1f4708624ea5831a0fcb74841bf6e134366acad358099e4a30cd")


def require_v3_actor_contract():
    if V3_ACTOR_QUALIFICATION is None:
        raise ValueError("coverage-v3 successor ordered-width and overflow contract not qualified")
    from successor_actor import native_receipt_fields, validate_native
    native=sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    receipt=native_receipt_fields(native)
    actual=(native,hashlib.sha256(json.dumps(receipt,sort_keys=True,separators=(",",":")).encode()).hexdigest())
    if actual!=V3_ACTOR_QUALIFICATION:
        raise ValueError("coverage-v3 exact independently qualified actor/native receipt differs")
    validate_native(antezero_sim,V3_ACTIONS,V3_SELECTORS,receipt,native)


def v3_public_items(obs, legal):
    from mechanic_coverage_audit import family
    from nebula_loss_shop_teacher import ACTIONS as slots
    from nebula_loss_shop_teacher import BUILD_ZONES, public_build_item

    if tuple(slots) != V3_ACTIONS[:len(slots)]:
        raise ValueError("coverage-v3 public slot table differs")
    return {str(a): public_build_item(obs, a)[0] for a, *_ in legal if family(V3_ACTIONS[a]) in BUILD_ZONES}


def coverage_v3_schema():
    from successor_actor import LIMITS, VERSION, actor_code_sha, context_schema
    return hashlib.sha256(json.dumps(["complete-native-trace-ledger-v3", V3_ACTIONS, V3_SELECTORS, WIDTH, LIMITS, VERSION, context_schema(), actor_code_sha()], separators=(",", ":")).encode()).hexdigest()


def coverage_v3_legal(mask, spec):
    if len(mask) != len(V3_ACTIONS) or tuple(spec.shape) != (len(V3_SELECTORS), 3):
        raise ValueError("coverage-v3 actor schema differs")
    return [
        [int(a), *map(int, spec[V3_SELECTORS.index(V3_ACTIONS[a])])]
        if V3_ACTIONS[a] in V3_SELECTORS else [int(a), 0, -1, 0]
        for a in np.flatnonzero(mask)
    ]


def v3_disposition(root):
    """Recompute disposition from exact captured public native pointer inputs."""
    from successor_actor import N_ACTIONS, N_SELECTORS, SEL_ACTIONS, decision_disposition, pad_macro

    hctx, counts = root["hctx"], root["zone_counts"]
    if len(hctx) != 32 or len(counts) != 9 or any(type(v) is not int or not -(1 << 31) <= v < (1 << 31) for v in [*hctx, *counts]):
        raise ValueError("coverage-v3 invalid native HCTX/occupancy evidence")
    mask = np.zeros((1, N_ACTIONS), np.uint8)
    spec = np.zeros((1, N_SELECTORS, 3), np.int32)
    spec[:, :, 1] = -1
    for a, lo, hi, bits in root["legal"]:
        mask[0, a] = 1
        if a in SEL_ACTIONS:
            spec[0, SEL_ACTIONS.index(a)] = (lo, hi, bits)
    if type(root["action"]) is not int or any(type(p) is not int for p in root["picks"]):
        raise ValueError("coverage-v3 noninteger macro identity")
    picks = pad_macro(root["action"],root["picks"])[None]
    return decision_disposition(mask, spec, np.asarray([hctx], np.int32), np.asarray([counts], np.int32), np.asarray([root["action"]], np.int32), picks)[0]


def v3_capture_evidence(root, hctx, counts, pack_remaining):
    """Shared successor capture hook; no legacy-width or inferred occupancy."""
    root["hctx"] = list(map(int, hctx))
    root["zone_counts"] = list(map(int, counts))
    root["disposition"] = v3_disposition(root)
    if root["family"].endswith("_pack"):
        root["pack_current"] = [int(counts[6]), int(pack_remaining)]


def v3_capture_native(root, core, buf, lane, *, packet=None, row=0):
    from successor_actor import Buffers, require_public_core

    require_public_core(core)
    if packet is None:
        live=np.zeros(len(buf[0]),np.uint8)
        live[lane]=1
        packet=Buffers(core,len(live)).rows(live,[lane])
    packet.validate()
    root["public_context_sha"] = hashlib.sha256(packet.history[row].tobytes()).hexdigest()
    root["public_packet_sha"] = hashlib.sha256(b"".join(z[row].tobytes() for z in packet.arrays())).hexdigest()
    v3_capture_evidence(root, buf[4][lane], packet.zone_counts[row], buf[0][lane, 30])


def validate_v3_evidence(root):
    if root.get("disposition") != v3_disposition(root):
        raise ValueError("coverage-v3 captured disposition differs from exact pointer proof")
    if root["family"].endswith("_pack"):
        size, initial, remaining = root["pack_shape"]
        count, actual_remaining = root["pack_current"]
        if not (root["zone_counts"][6] == count and 1 <= remaining == actual_remaining <= initial <= size <= 8 and 0 <= count <= size):
            raise ValueError("coverage-v3 invalid public pack visit")


def validate_v3_root(root, script):
    copy = dict(root)
    CoverageV3.annotate(copy)
    if not script.startswith(root["script"]) or any(root.get(k) != copy[k] for k in ("blind_ordinal", "shop_visit", "pack_open")):
        raise ValueError("coverage-v3 root script/ordinal mismatch")
    legal = root.get("legal", [])
    if not legal or any(len(row) != 4 or any(type(v) is not int for v in row) for row in legal):
        raise ValueError("coverage-v3 missing native legal schema")
    ids = [row[0] for row in legal]
    if ids != sorted(set(ids)) or not all(0 <= a < len(V3_ACTIONS) for a in ids) or root["action"] not in ids:
        raise ValueError("coverage-v3 invalid native action mask")
    for a, lo, hi, bits in legal:
        if V3_ACTIONS[a] not in V3_SELECTORS and [lo, hi, bits] != [0, -1, 0]:
            raise ValueError("non-selection action has a target spec")
        if hi >= 0 and not (0 <= lo <= hi <= (24 if V3_ACTIONS[a] in ("REORDER_JOKERS", "REORDER_HAND") else 5) and 0 <= bits < (1 << WIDTH)):
            raise ValueError("coverage-v3 invalid selection spec")
    _, lo, hi, bits = next(x for x in legal if x[0] == root["action"])
    picks = root["picks"]
    if (hi < 0 and picks) or (hi >= 0 and not (lo <= len(picks) <= hi and len(set(picks)) == len(picks) and all(0 <= p < WIDTH and bits & (1 << p) for p in picks))):
        raise ValueError("coverage-v3 incumbent outside native mask/spec")
    validate_v3_evidence(root)


class CoverageV3:
    """Dormant bounded per-visit capture, separate from immutable v2 sources."""

    def __init__(self):
        self.first_last = {}
        self.material = []
        self.first_discard = {}
        self.pack_start = None
        self.trace = []
        self.policy_decisions=[]
        self.legacy = []
        self.tags = set()
        self.shop_active = False
        self.shop_serial = 0
        self.shop_ordinals = {}
        self.shops_by_ante = collections.Counter()

    @staticmethod
    def relevant(family, action):
        return (
            family in ("cashout", "shop", "blind", "hand") or family.endswith("_pack")
        )

    @staticmethod
    def annotate(root):
        lines = root["script"].splitlines()
        root["blind_ordinal"] = sum(v in ("select", "skip") for v in lines)
        root["shop_visit"] = sum(v == "cash_out" for v in lines)
        root["pack_open"] = sum(v.startswith("open ") for v in lines)

    def pack_visit(self, root):
        if root["family"].endswith("_pack") and "pack_current" in root:
            count, choices = root["pack_current"]
            key = (root["family"], root["pack_open"], root["blind_ordinal"], root["shop_visit"])
            if self.pack_start is None or self.pack_start[0] != key or choices > self.pack_start[1][1]:
                self.pack_start = key, (count, choices)
            root["pack_shape"] = [*self.pack_start[1], choices]
            if V3_ACTIONS[root["action"]] == "SKIP_PACK" or (V3_ACTIONS[root["action"]].startswith("PICK_") and choices == 1):
                self.pack_start = None
        else:
            self.pack_start = None
    def add(self, root):
        self.annotate(root)
        self.pack_visit(root)
        if root["family"] == "hand" and (V3_ACTIONS[root["action"]].startswith("PLAY") or V3_ACTIONS[root["action"]] == "DISCARD"):
            key = root["blind_ordinal"]
            if any(a == V3_ACTIONS.index("DISCARD") for a, *_ in root.get("legal", ())):
                self.first_discard.setdefault(key, root)
            self.first_last.setdefault(key, [root, root])[1] = root
        else:
            self.material.append(root)

    def capture(self, core, buf, lane, deck, seed, action, picks, *, packet=None, row=0):
        """Record actual macro sequence, derive required roots from native state."""
        phase = int(np.argmax(buf[0][lane, :10]))
        if phase >= len(PHASES):
            raise ValueError("coverage-v3 unknown actor phase")
        family = PHASES[phase]
        raw_ante = buf[0][lane, 10]
        ante = int(raw_ante)
        if raw_ante != ante:
            raise ValueError("coverage-v3 noninteger native ante")
        v3_horizon(ante)
        picks = list(map(int, picks))
        self.trace.append([int(action), picks])
        fingerprint = core.policy_fingerprints(np.asarray([lane], np.int64), *buf)[0]
        root = dict(deck=deck, seed=seed, ante=ante, family=family,
                    script=core.recorded_scripts([lane])[0], fingerprint=list(map(int, fingerprint)),
                    action=int(action), picks=picks, decision_index=len(self.trace)-1,
                    legal=coverage_v3_legal(buf[2][lane], buf[3][lane]))

        potential = {(ante, family, q) for a, *_ in root["legal"]
                     if (q := V3_ACTION_FAMILY[a]) >= 0}
        new = potential - self.tags
        self.tags.update(new)
        root["opportunities"] = [FAMILIES[q] for _, _, q in sorted(new or potential)]
        # Native phase transitions, including auto CashOut, determine visits;
        # returning from a pack does not start a new shop.
        if family in ("blind", "hand", "cashout"):
            self.shop_active = False
        elif family == "shop":
            if not self.shop_active:
                self.shop_serial += 1
                self.shop_active = True
            key = ante, self.shop_serial
            if key not in self.shop_ordinals:
                self.shops_by_ante[ante] += 1
                self.shop_ordinals[key] = self.shops_by_ante[ante]
            root["shop_in_ante"] = self.shop_ordinals[key]
        root["public_items"] = v3_public_items(buf[0][lane], root["legal"])
        v3_capture_native(root, core, buf, lane,packet=packet,row=row)
        if new:
            self.legacy.append(root)
        self.add(root)

    def finish(self, legacy):
        # First/last hand and first discard opportunity per blind, all material
        # shop/pack decisions, and the original first-opportunity coverage.
        unique = {}
        last_blind = max(self.first_last, default=None)
        for r in [*legacy, *(r for pair in self.first_last.values() for r in pair), *self.first_discard.values(), *self.material]:
            if "blind_ordinal" not in r:
                self.annotate(r)
            # Descriptive only. Never use the eventual last blind to select roots.
            if r["family"] == "hand":
                r["final_blind"] = r["blind_ordinal"] == last_blind
            key = (r["script"], tuple(r["fingerprint"]), r["action"], tuple(r["picks"]), r.get("decision_index"))
            unique[key] = r
        return sorted(unique.values(), key=lambda r: r.get("decision_index", len(r["script"])))


def v3_transition_check(info, active):
    for flag in ("capacity_overflow", "unsupported_public_evidence", "dead_end"):
        if flag not in info or np.asarray(info[flag]).shape != active.shape:
            raise ValueError(f"coverage-v3 native {flag} contract absent")
        if np.asarray(info[flag])[active.astype(bool)].any():
            raise ValueError(f"coverage-v3 {flag}; generation invalid, not a loss")


def verify_fresh_rng_order(core,info,active):
    lanes=np.flatnonzero(active).tolist()
    observed=np.asarray(info.get("approximate_rng_order"))
    exact=np.asarray(core.hypothetical_rng_order_approximations(lanes))
    if observed.shape!=active.shape or observed.dtype!=np.bool_ or exact.shape!=(len(lanes),) or exact.dtype!=np.bool_ or observed[lanes].any() or exact.any():
        raise ValueError("fresh source must preserve actual RNG order, never hypothetical approximation")


def v3_replay_episode(env, episode, *, bootstrap_config=None, bootstrap_kind=None):
    """Independently replay every actual macro, reconstruct all required roots.

    No policy/model execution and no inference from raw script internal moves.
    Exact native transition logging includes automatic phase advances.
    """
    from successor_actor import Buffers, pad_macro, require_public_core

    trace = episode.get("decision_trace", [])
    if not trace or not episode.get("roots"):
        raise ValueError("coverage-v3 empty episode or missing complete actor trace")
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    if env._cards.shape != (1, WIDTH) or tuple(env.actions) != V3_ACTIONS or tuple(env.sel_verbs) != V3_SELECTORS:
        raise ValueError("coverage-v3 replay requires exact successor actor")
    require_public_core(core)
    active = np.ones(1, np.uint8)
    env.set_deck(0, episode["deck"], 8)
    core.reset_active(np.asarray([episode["seed"]], np.uint64), active, *buf)
    capture = CoverageV3()
    seen=Buffers(core,1)
    if bootstrap_config is not None:
        from successor_bootstrap_receipt import policy_module
        choose=policy_module(bootstrap_kind).choose
        if episode.get("policy_kind")!=bootstrap_kind or len(episode.get("policy_decisions",()))!=len(trace):
            raise ValueError("bootstrap source decision receipt count differs")
    for i, (action, ordered) in enumerate(trace):
        if type(action) is not int or not isinstance(ordered, list) or any(type(p) is not int for p in ordered) or not 0 <= action < len(V3_ACTIONS) or not buf[2][0, action] or len(ordered) > env._cards.shape[1]:
            raise ValueError("coverage-v3 invalid actor trace macro")
        picks = pad_macro(action,ordered)[None]
        packet=seen.rows(active,[0])
        if bootstrap_config is not None:
            a,p,decision=choose(*buf,packet,bootstrap_config)
            if int(a[0])!=action or not np.array_equal(p,picks) or json.dumps(asdict(decision[0]),sort_keys=True)!=json.dumps(episode["policy_decisions"][i],sort_keys=True):
                raise ValueError("bootstrap source policy replay differs")
        capture.capture(core, buf, 0, episode["deck"], episode["seed"], action, ordered,packet=packet)
        info = core.step_active(np.asarray([action], np.int32), picks, active, *buf)
        v3_transition_check(info, active)
        if "approximate_rng_order" in episode:
            if episode["approximate_rng_order"] is not False:
                raise ValueError("fresh source episode cannot use approximate RNG order")
            verify_fresh_rng_order(core,info,active)
        if int(info["steps"][0]) != i + 1:
            raise ValueError("coverage-v3 native actor step count differs")
        terminal = bool(info["terminated"][0])
        if info["illegal"][0] or info["truncated"][0] or terminal != (i == len(trace)-1):
            raise ValueError("coverage-v3 actor trace illegal, overflow, or early/missing termination")
    outcome = dict(won=bool(info["won"][0]), ante=int(info["ante"][0]), terminated=terminal, truncated=False)
    roots = capture.finish(capture.legacy)
    for root in roots:
        root["outcome"] = outcome
    if len(trace) != episode.get("native_steps") or outcome != episode["outcome"] or core.recorded_scripts([0])[0] != episode["final_script"] or roots != episode["roots"]:
        raise ValueError("coverage-v3 native replay differs: omitted decision root/visit or changed trajectory")


def recovery_requests(episode, *, fatal=True, build=False):
    """Script positions only: never claim an internal move is an actor action."""
    lines = episode["final_script"].splitlines()
    if not lines or not lines[0].startswith("seed ") or any(not v or "#" in v for v in lines):
        raise ValueError("noncanonical harvest script")
    selects = [i for i, line in enumerate(lines) if line == "select"]
    fatal_start = selects[-1] if fatal and not episode["outcome"]["won"] and selects else len(lines)
    if "cash_out" in lines[fatal_start:]:
        fatal_start = len(lines)
    indexed = {
        "buy": "BUY",
        "buy_use": "BUY_USE",
        "sell_joker": "SELL_JOKER",
        "sell_cons": "SELL_CONS",
        "redeem": "REDEEM",
        "open": "OPEN",
        "pick": "PICK",
        "use": "USE_CONS",
    }
    plain = {"play": "PLAY", "discard": "DISCARD", "reroll": "REROLL", "end_shop": "END_SHOP", "skip_pack": "SKIP_PACK"}
    out = []
    for i, line in enumerate(lines[1:], 1):
        op, *args = line.split()
        hand = i > fatal_start and op in ("play", "discard")
        material = build and op in (*indexed, "reroll", "end_shop", "skip_pack")
        if not (hand or material):
            continue
        start = i
        # The recorder expands ordered picks into physical hand moves.
        while start > 1 and lines[start - 1].startswith("move_hand "):
            start -= 1
        name = f"{indexed[op]}_{args.pop(0)}" if op in indexed else plain[op]
        if name not in ACTIONS:
            continue
        out.append(
            dict(
                start=start,
                line=i,
                action=ACTIONS.index(name),
                targets=tuple(map(int, args)),
                focus="fatal" if hand else "build",
            )
        )
    return out


def recovery_picks(moves, targets, forced):
    """Invert physical moves; try both orders only for two-target ambiguity."""
    perm = list(range(24))
    for line in moves:
        op, a, b = line.split()
        a, b = int(a), int(b)
        if op != "move_hand" or not (0 <= a < 24 and 0 <= b < 24):
            return []
        perm.insert(b, perm.pop(a))
    if any(not 0 <= p < 24 for p in targets):
        return []
    picks = tuple(perm[p] for p in targets if perm[p] not in forced)
    if len(picks) > 5 or len(set(picks)) != len(picks):
        return []
    return list(dict.fromkeys((picks, picks[::-1]) if len(picks) == 2 else (picks,)))


def recover_episode(episode, requests, *, source_sha, source_manifest_sha, probe_seeds):
    """Replay once via existing native StartPool, then prove each exact macro.

    Not a policy rerun. Unknown declared PLAY ids and unordered target picks
    are script-equivalent only; invisible identity-reorder gates are rejected
    unless witnessed by an existing recorded public fingerprint. Callers must
    authenticate the episode against the exact durable source/manifest and
    provide independent predeclared probe seeds. Recovered roots must preserve
    all actor inputs under those hidden reseeds. Never modifies source episode.
    """
    from antezero_agent.env import StartPool

    if not requests:
        return [], {}
    if any(len(x) != 64 or any(c not in "0123456789abcdef" for c in x) for x in (source_sha, source_manifest_sha)):
        raise ValueError("recovery requires exact source hashes")
    probe_seeds = tuple(map(int, probe_seeds))
    if len(probe_seeds) != 2 or len(set(probe_seeds)) != 2 or min(probe_seeds) < 0:
        raise ValueError("recovery requires two independent public parity probes")
    native_sha = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    require_clean_native(native_sha)
    lines = episode["final_script"].splitlines()
    counts = sorted({r["start"] - 1 for r in requests})
    pool = StartPool()
    ids = dict(zip(counts, pool.add(episode["final_script"], counts), strict=True))
    env = BalatroVecEnv(1, threads=1, **{**mh.options(), "record": True})
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    computed = Buffers(core, 1)
    active = np.ones(1, np.uint8)
    seeds = np.asarray([episode["seed"]], np.uint64)
    lanes = np.asarray([0], np.int64)
    anchors = collections.defaultdict(list)
    for r in episode["roots"]:
        anchors[r["script"]].append(r)
    recovered, rejected = [], collections.Counter()

    def reset(req):
        env.set_start(0, pool, ids[req["start"] - 1], False)
        core.reset_active(seeds, active, *buf)
        return core.recorded_scripts([0])[0]

    def public_parity(prefix_count, observed, features):
        if prefix_count not in ids:
            ids[prefix_count] = pool.add(episode["final_script"], [prefix_count])[0]
        for seed in probe_seeds:
            env.set_start(0, pool, ids[prefix_count], True)
            core.reset_active(np.asarray([seed], np.uint64), active, *buf)
            if not all(np.array_equal(a, b) for a, b in zip(buf, observed, strict=True)):
                return False
            if not all(np.array_equal(a, b) for a, b in zip(computed.rows(active, lanes), features, strict=True)):
                return False
        return True

    try:
        for req in requests:
            prefix = reset(req)
            n = len(prefix.splitlines())
            if n > req["line"] or prefix.splitlines() != lines[:n]:
                rejected["auto_or_prefix"] += 1
                continue
            phase = int(np.argmax(buf[0][0, :10]))
            if phase >= len(PHASES):
                rejected["phase"] += 1
                continue
            family = PHASES[phase]
            if (req["focus"] == "fatal" and family != "hand") or (
                req["focus"] == "build" and family != "shop" and not family.endswith("_pack")
            ):
                rejected["phase"] += 1
                continue
            fp = list(map(int, core.policy_fingerprints(lanes, *buf)[0]))
            known = [r for r in anchors[prefix] if list(r["fingerprint"]) == fp]
            if anchors[prefix] and not known:
                rejected["anchor_mismatch"] += 1
                continue
            if not known and buf[2][0, ACTIONS.index("REORDER_JOKERS")]:
                rejected["invisible_identity_reorder"] += 1
                continue
            forced = {i for i, h in enumerate(buf[4][0, :24]) if (int(h) >> 9) & 1}
            moves = lines[n : req["line"]]
            if any(not line.startswith("move_hand ") for line in moves):
                rejected["internal_move"] += 1
                continue
            candidates = [(r["action"], tuple(r["picks"]), "recorded") for r in known]
            candidates += [
                (req["action"], p, "script_equivalent") for p in recovery_picks(moves, req["targets"], forced)
            ]
            observed = tuple(z.copy() for z in buf)
            features = tuple(z.copy() for z in computed.rows(active, lanes))
            accepted = False
            for a, picks, mode in candidates:
                if (
                    reset(req) != prefix
                    or not all(np.array_equal(a, b) for a, b in zip(buf, observed, strict=True))
                    or not buf[2][0, a]
                ):
                    continue
                opportunities = [FAMILIES[j] for j in np.flatnonzero((buf[2] @ FAMILY_MASK.T)[0] > 0)]
                ante = min(8, max(1, int(buf[0][0, 10])))
                act = np.asarray([a], np.int32)
                pk = np.full((1, 5), -1, np.int32)
                pk[0, : len(picks)] = picks
                info = core.step_active(act, pk, active, *buf)
                end = core.recorded_scripts([0])[0].splitlines()
                if info["illegal"][0] or len(end) <= req["line"] or end != lines[: len(end)]:
                    continue
                if info["terminated"][0] or info["truncated"][0]:
                    expected = episode["outcome"]
                    if (
                        len(end) != len(lines)
                        or bool(info["won"][0]) != expected["won"]
                        or bool(info["terminated"][0]) != expected["terminated"]
                        or bool(info["truncated"][0]) != expected["truncated"]
                        or int(info["ante"][0]) != expected["ante"]
                    ):
                        continue
                if not public_parity(n - 1, observed, features):
                    rejected["public_hidden_parity"] += 1
                    accepted = True  # reason already accounted for; no alternate macro can repair state parity
                    break
                digest = hashlib.sha256(b"".join(z.tobytes() for z in features)).hexdigest()
                recovered.append(
                    dict(
                        deck=episode["deck"],
                        seed=episode["seed"],
                        ante=ante,
                        family=family,
                        opportunities=opportunities,
                        script=prefix,
                        fingerprint=fp,
                        action=a,
                        picks=list(picks),
                        outcome=episode["outcome"],
                        recovery=dict(
                            line=req["line"],
                            macro=mode,
                            source_group=lines[0].split()[1],
                            source_sha=source_sha,
                            source_manifest_sha=source_manifest_sha,
                            native_sha=native_sha,
                            probes=list(probe_seeds),
                            computed_sha=digest,
                        ),
                        blind_ordinal=sum(line in ("select", "skip") for line in lines[:n]),
                    )
                )
                accepted = True
                break
            if not accepted:
                rejected["macro_mismatch"] += 1
    finally:
        env.close()
    return recovered, dict(rejected)


def record_shard(todo, db, group, model, ranker, slots, device="cuda", *, actor_receipt=None):
    n = min(slots, len(todo))
    generation = json.loads(group)
    v3 = generation.get("coverage_version") == 3
    from successor_bootstrap_receipt import SOURCE_SCHEMAS, policy_module
    boot=generation.get("schema") in SOURCE_SCHEMAS.values()
    clean = boot or generation.get("schema") in ("clean-public-harvest-v1", "clean-public-harvest-v3")
    dev = torch.device(device)
    opts = {**mh.options(), "record": True}
    if v3:
        from successor_actor import Buffers as ExactBuffers
        from successor_actor import actor, exact_options, validate_model_mapping

        require_v3_actor_contract()
        if ranker is not None or generation.get("ranker") is not None or not clean or generation.get("actor_schema") != coverage_v3_schema():
            raise ValueError("coverage-v3 requires exact successor actor, no historical ranker")
        native_sha = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
        if boot:
            from successor_journal import (
                PILOT_SOURCE_LIMIT,
                _require_bootstrap_cohort,
                require_active_bootstrap_policy,
                require_bootstrap_purpose,
            )
            kind=generation["policy_kind"]
            require_active_bootstrap_policy(kind)
            if SOURCE_SCHEMAS.get(kind)!=generation["schema"]:
                raise ValueError("bootstrap source policy/schema differs")
            policy=policy_module(kind)
            require_bootstrap_purpose(generation.get("purpose","source-harvest"))
            if generation.get("purpose")=="qualification-pilot-source" and (slots>16 or len(todo)>PILOT_SOURCE_LIMIT or any(not generation["base"]<=seed<generation["base"]+PILOT_SOURCE_LIMIT or deck!=DECKS[(seed-generation["base"])%15] for deck,seed in todo)):
                raise ValueError("pilot source exceeds approved exact prefix or slot/deck scope")
            if generation.get("purpose")=="qualification-smoke" and (len(todo)>2 or any(not generation["base"]<=seed<generation["base"]+generation["games"] for _,seed in todo)):
                raise ValueError("bootstrap smoke exceeds predeclared two-seed scope")
            _require_bootstrap_cohort(dict(native=native_sha,source_policy_sha=generation["policy_receipt"]["policy_sha"],source_base=generation["base"],source_games=generation["games"]))
            if model is not None or device!="cpu" or actor_receipt is None:
                raise ValueError("bootstrap source requires exact CPU public actor receipt, no model")
            config=policy.Config(**generation["policy_receipt"]["configuration"])
            policy.validate_identity(native_sha,config,generation["policy_receipt"])
        else:
            require_coverage_v3(native_sha,generation["base"],generation["games"])
        if generation.get("native")!=native_sha:
            raise ValueError("coverage-v3 capture native receipt differs")
        if not boot:
            validate_model_mapping(model)
        opts = exact_options(opts)
    env = BalatroVecEnv(n, threads=2 if dev.type == "cpu" else 6, **opts)
    if v3 and (env._cards.shape != (n,WIDTH) or tuple(env.actions)!=V3_ACTIONS or tuple(env.sel_verbs)!=V3_SELECTORS):
        env.close()
        raise ValueError("coverage-v3 capture requires exact successor actor")
    if boot:
        from successor_actor import validate_native
        validate_native(antezero_sim,env.actions,env.sel_verbs,actor_receipt,native_sha)
    core, seen = env._core, (ExactBuffers(env._core,n) if v3 else Buffers(env._core,n))
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    roots = [[] for _ in range(n)]
    tags = [set() for _ in range(n)]
    extra_roots = [CoverageV3() for _ in range(n)] if v3 else None
    game = np.zeros(n, int)
    live = np.zeros(n, np.uint8)
    seeds = np.zeros(n, np.uint64)
    queue = iter(range(len(todo)))
    completed = 0

    def start(free):
        live[free] = 0
        fresh = np.zeros(n, np.uint8)
        for i, k in zip(free, queue):
            game[i], seeds[i], fresh[i] = k, todo[k][1], 1
            env.set_deck(int(i), todo[k][0], 8)
            roots[i] = []
            tags[i] = set()
            if v3:
                extra_roots[i] = CoverageV3()
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    try:
        with gpu() if dev.type == "cuda" else contextlib.nullcontext(), torch.no_grad():
            if not boot:
                model.to(dev).eval()
            start(np.arange(n))
            try:
                while live.any():
                    on = np.flatnonzero(live)
                    b = [z[on] for z in buf]
                    comp = seen.rows(live, on)
                    if boot:
                        from successor_bootstrap_teacher import record_selection
                        a,p,decisions=policy.choose(*b,comp,config)
                        record_selection(on,a,p,decisions,lambda lane,decision:extra_roots[lane].policy_decisions.append(asdict(decision)))
                    elif v3:
                        a,p,*_ = actor(model,dev,*b,comp)
                        a,p = a.cpu().numpy().astype(np.int32),p.cpu().numpy().astype(np.int32)
                    else:
                        decks = [DECKS.index(todo[game[i]][0]) for i in on]
                        a, p = ranker.act(model, dev, *b, comp, decks)
                    act = np.full(n, -1, np.int32)
                    picks = np.full_like(env._cards, -1)
                    act[on] = a
                    picks[on] = p
                    if not v3:
                        avail = (b[2] @ FAMILY_MASK.T) > 0
                    selected = {}
                    for j, i in enumerate(on):
                        if v3:
                            deck, seed = todo[game[i]]
                            extra_roots[i].capture(core, buf, i, deck, seed, act[i], picks[i][picks[i] >= 0],packet=comp,row=j)
                            continue
                        phase = int(np.argmax(b[0][j, :10]))
                        if phase >= len(PHASES):
                            continue
                        ante = min(8, max(1, int(b[0][j, 10])))
                        family = PHASES[phase]
                        # Record first actual opportunity for each action family,
                        # whether or not the current policy chooses it, per ante.
                        potential = {(ante, family, int(q)) for q in np.flatnonzero(avail[j])}
                        new = potential - tags[i]
                        if not new:
                            continue
                        tags[i].update(new)
                        selected[int(i)] = (
                            ante,
                            family,
                            [FAMILIES[q] for _, _, q in sorted(new)],
                        )
                    if selected:
                        idx = list(selected)
                        scripts = core.recorded_scripts(idx)
                        fps = core.policy_fingerprints(np.asarray(idx, np.int64), *buf)
                        for i, s, fp in zip(idx, scripts, fps, strict=True):
                            ante, family, opportunities = selected[i]
                            deck, seed = todo[game[i]]
                            root = dict(
                                deck=deck,
                                seed=seed,
                                ante=ante,
                                family=family,
                                opportunities=opportunities,
                                script=s,
                                fingerprint=[int(v) for v in fp],
                                action=int(act[i]),
                                picks=[int(c) for c in picks[i] if c >= 0],
                            )
                            roots[i].append(root)
                    info = core.step_active(act, picks, live, *buf)
                    if v3:
                        v3_transition_check(info, live)
                        if boot:
                            verify_fresh_rng_order(core,info,live)
                        if any(int(info["steps"][i]) != len(extra_roots[i].trace) for i in on):
                            raise ValueError("coverage-v3 native actor step count differs")
                    if info["illegal"][on].any():
                        raise RuntimeError("illegal native decision")
                    over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                    if len(over):
                        scripts = core.recorded_scripts(over.tolist())
                        batch = []
                        for i, s in zip(over, scripts, strict=True):
                            deck, seed = todo[game[i]]
                            outcome = dict(
                                won=bool(info["won"][i]),
                                ante=int(info["ante"][i]),
                                terminated=bool(info["terminated"][i]),
                                truncated=bool(info["truncated"][i]),
                            )
                            if clean and (not outcome["terminated"] or outcome["truncated"]):
                                raise RuntimeError("unresolved game in clean harvest")
                            if v3:
                                roots[i] = extra_roots[i].finish(extra_roots[i].legacy)
                            for r in roots[i]:
                                r["outcome"] = outcome
                            payload = dict(deck=deck, seed=seed, outcome=outcome, final_script=s, roots=roots[i])
                            if v3:
                                payload.update(coverage_v3_partition(s), decision_trace=extra_roots[i].trace, native_steps=int(info["steps"][i]))
                            if boot:
                                payload["approximate_rng_order"]=False
                                payload["policy_kind"]=kind
                                payload["policy_decisions"]=extra_roots[i].policy_decisions
                            batch.append((group, deck, seed, zlib.compress(json.dumps(payload).encode(), 3)))
                            completed += 1
                        # One transaction over completed games; never replay completed games after interrupt.
                        with db:
                            db.executemany("INSERT OR REPLACE INTO games VALUES (?,?,?,?)", batch)
                        start(over)
            finally:
                if not boot:
                    model.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        env.close()
    return completed


def verified_pilot_checkpoint(db,group,done,actor_receipt,policy_receipt,headers,t0):
    """Independent exact replay/receipt of the approved durable prefix, no export/label admission."""
    from mechanic_terminal_teacher import v3_role_root
    from successor_actor import exact_options, validate_native
    from successor_bootstrap_receipt import policy_module

    if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
        raise ValueError("pilot source journal integrity differs")
    kind=policy_receipt["policy_kind"]
    config=policy_module(kind).Config(**policy_receipt["configuration"])
    reach=collections.Counter()
    eligible=collections.Counter()
    strata=collections.Counter()
    uncertainty=collections.Counter()
    stamps=[]
    with contextlib.closing(BalatroVecEnv(1,threads=1,**exact_options({**mh.options(),"record":True}))) as env:
        validate_native(antezero_sim,env.actions,env.sel_verbs,actor_receipt,actor_receipt["native"])
        seen=set()
        for deck,seed,blob in db.execute("SELECT deck,seed,payload FROM games WHERE run=? ORDER BY seed,deck",(group,)):
            raw=zlib.decompress(blob)
            ep=json.loads(raw)
            if (deck,seed) not in done or (deck,seed) in seen or ep["deck"]!=deck or ep["seed"]!=seed or ep["source_group"]!=headers[seed]:
                raise ValueError("pilot durable source identity differs")
            v3_replay_episode(env,ep,bootstrap_config=config,bootstrap_kind=kind)
            seen.add((deck,seed))
            outcome=ep["outcome"]
            if outcome["truncated"] or not outcome["terminated"] or ep["approximate_rng_order"] is not False:
                raise ValueError("pilot source unresolved or approximate")
            reach[str(outcome["ante"])]+=1
            reach["wins"]+=int(outcome["won"])
            strata[f'{ep["role"]}|{ep["split"]}|{ep["horizon"]}']+=1
            for root in ep["roots"]:
                uncertainty["roots"]+=1
                if v3_role_root(ep,root) and not root["disposition"].startswith("deterministic-"):
                    eligible[f'{ep["role"]}|{ep["split"]}|{ep["horizon"]}|{root["family"]}']+=1
            for d in ep["policy_decisions"]:
                uncertainty["decisions"]+=1
                uncertainty["unknown_alternatives"]+=len(d["unknown"])
                uncertainty["behavior_only"]+=int(d["evidence"]=="behavior-only-public-uncertain")
                uncertainty["typed_shortages"]+=int(bool(d["shortage"]))
            stamps.append((deck,seed,hashlib.sha256(raw).hexdigest()))
        if seen!=done:
            raise ValueError("pilot exact checked prefix differs")
    print(json.dumps(dict(purpose="qualification-pilot-source",verified_games=len(stamps),terminal_reach=dict(reach),
        source_strata=dict(strata),eligible_roots=dict(eligible),uncertainty=dict(uncertainty),
        source_payload_sha=hashlib.sha256(json.dumps(stamps,separators=(",",":")).encode()).hexdigest(),
        seconds=time.monotonic()-t0,unsupported=0,terminal_labels=0,training_admitted=False)),flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--games", type=int, default=3600)
    q.add_argument("--seed-base", type=int, default=77000000000)
    q.add_argument("--shard", type=int, default=150)
    q.add_argument("--ranker", default=str(BASE / "own_blind_ranker_extended_last.pt"))
    q.add_argument("--export-only", action="store_true")
    q.add_argument("--clean-native-sha", help="exact qualified public wheel; new isolated FP32 harvest")
    q.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    q.add_argument("--coverage-version", type=int, choices=(2, 3), default=2)
    q.add_argument("--bootstrap-receipt", type=Path, help="exact fresh no-model bootstrap teacher receipt")
    q.add_argument("--actor-receipt", type=Path, help="independently qualified exact public successor actor receipt")
    q.add_argument("--pilot-source-limit",type=int,help="approved absolute completed pilot-source checkpoint")
    q.add_argument("--pilot-slots",type=int,default=8)
    args = q.parse_args()
    if args.games % 15 or args.shard < 15:
        raise ValueError("use deck-balanced games and shards")
    t0 = time.monotonic()
    clean = args.clean_native_sha is not None
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    native = sha(wheel)
    v3 = args.coverage_version == 3
    boot=args.bootstrap_receipt is not None
    if boot:
        from successor_bootstrap_receipt import SOURCE_SCHEMAS, policy_module, source_stem
        from successor_journal import (
            PILOT_RESERVED_BASE,
            PILOT_RESERVED_GAMES,
            PILOT_SOURCE_LIMIT,
            _require_bootstrap_cohort,
            require_active_bootstrap_policy,
            require_bootstrap_purpose,
        )
        require_v3_actor_contract()
        require_bootstrap_purpose("qualification-pilot-source")
        if args.pilot_source_limit!=PILOT_SOURCE_LIMIT or args.shard!=15 or not 1<=args.pilot_slots<=16 or args.export_only:
            raise ValueError("pilot source requires exact approved absolute checkpoint, 15-game shards and bounded slots")
        if not v3 or not clean or args.clean_native_sha!=native or args.device!="cpu" or args.actor_receipt is None:
            raise ValueError("bootstrap source requires exact clean V3 CPU native and actor receipt")
        policy_receipt=json.loads(args.bootstrap_receipt.read_bytes())
        kind=policy_receipt["policy_kind"]
        require_active_bootstrap_policy(kind)
        if (args.seed_base,args.games)!=(PILOT_RESERVED_BASE,PILOT_RESERVED_GAMES):
            raise ValueError("wrong predeclared V2 pilot source tranche")
        policy=policy_module(kind)
        policy.validate_identity(native,policy.Config(**policy_receipt["configuration"]),policy_receipt)
        actor_receipt=json.loads(args.actor_receipt.read_bytes())
        _require_bootstrap_cohort(dict(native=native,source_policy_sha=policy_receipt["policy_sha"],source_base=args.seed_base,source_games=args.games))
        from successor_actor import validate_native
        validate_native(antezero_sim,V3_ACTIONS,V3_SELECTORS,actor_receipt,native)
    elif args.actor_receipt is not None or args.pilot_source_limit is not None:
        raise ValueError("bootstrap actor receipt/pilot checkpoint requires explicit bootstrap policy receipt")
    elif v3:
        require_coverage_v3(native, args.seed_base, args.games)
        raise ValueError("coverage-v3 successor checkpoint loader/receipt not yet registered; historical ranker prohibited")
    if not boot and (clean or (known_clean_native(native) and not args.export_only)):
        require_clean_native(native)
    if not boot and clean and (native != args.clean_native_sha or (not v3 and CLEAN_HARVEST_COHORTS.get(args.seed_base) != args.games)):
        raise ValueError("clean harvest requires exact qualified wheel and predeclared seed/game cohort")
    if not clean and args.device != "cuda":
        raise ValueError("CPU FP32 harvest is available only in clean mode")
    if not args.export_only and args.device == "cuda":
        cool()
    torch.set_num_threads(2)
    meta = dict(base=args.seed_base, ranker=None, native=native, coverage_version=3) if boot else dict(base=args.seed_base, model=sha(MODEL), ranker=sha(args.ranker), native=native, coverage_version=1)
    stem = "overnight_coverage"
    if clean:
        # Keep the first cohort's already durable identity and filenames.
        # Subsequent predeclared cohorts are isolated by native AND source seed.
        stem = f"clean_coverage_{native[:16]}"
        if args.seed_base != CLEAN_HARVEST_SEED:
            stem += f"_{args.seed_base}"
        meta.update(
            coverage_version=3 if v3 else 2,
            schema="clean-public-harvest-v3" if v3 else "clean-public-harvest-v1",
            precision="FP32",
            device=args.device,
            games=args.games,
            shard=args.shard,
            stake=8,
            torch=str(torch.__version__),
            torch_threads=2,
            native_threads=2 if args.device == "cpu" else 6,
            terminal_labels="none; only newly harvested public own roots",
        )
        if boot:
            stem=source_stem(native,policy_receipt["policy_sha"],args.seed_base)
            meta.update(schema=SOURCE_SCHEMAS[kind],purpose="qualification-pilot-source",policy_kind=policy_receipt["policy_kind"],policy_receipt=policy_receipt,actor_receipt=actor_receipt,rng_order="actual-fresh-no-reseed",pilot_slots=args.pilot_slots)
        if v3:
            meta["source_partition"] = V3_PARTITION
            meta["actor_schema"] = coverage_v3_schema()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    group = json.dumps(meta, sort_keys=True)
    path = BASE / f"{stem}.sqlite3"
    dest = BASE / f"{stem}.jsonl.gz"
    manifest = dest.with_suffix("").with_suffix(".manifest.json")
    headers = {}
    if clean:
        # Never silently append another model/wheel/device/range to this
        # corrected harvest. An exact resumable generation is the only one.
        if path.exists():
            with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as prior:
                identity = [r[0] for r in prior.execute("SELECT metadata FROM clean_generation")]
                gens = {r[0] for r in prior.execute("SELECT DISTINCT run FROM games")}
                if identity != [group] or (gens and gens != {group}):
                    raise ValueError("clean harvest journal identity mismatch")
        if dest.exists() and not path.exists():
            raise ValueError("clean harvest export exists without durable own journal")
        if manifest.exists():
            stamped = json.loads(manifest.read_text())
            if (
                stamped.get("meta") != meta
                or stamped.get("source_path") != dest.name
                or stamped.get("source_sha") != sha(dest)
            ):
                raise ValueError("clean harvest manifest/export identity mismatch")
        requested = set(range(args.seed_base, args.seed_base + args.games))
        headers = clean_seed_guard(requested, own_harvest=dest, extra_reserved=(all_clean_reserved_seeds() | (set(range(80400000000,80400001200)) if boot else set())) - requested)
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS games(run TEXT,deck TEXT,seed INTEGER,payload BLOB,PRIMARY KEY(run,deck,seed))"
    )
    if clean:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS clean_generation(id INTEGER PRIMARY KEY CHECK(id=1),metadata TEXT NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO clean_generation VALUES(1,?)", (group,))
            if db.execute("SELECT metadata FROM clean_generation").fetchall() != [(group,)]:
                raise ValueError("clean harvest generation identity mismatch")
    todo = [(DECKS[i % 15], args.seed_base + i) for i in range(args.games)]
    done = set(db.execute("SELECT deck,seed FROM games WHERE run=?", (group,)))
    if boot:
        allowed=set(todo[:args.pilot_source_limit])
        if not done<=allowed:
            raise ValueError("pilot source journal exceeds exact approved checkpoint")
        missing=[t for t in todo[:args.pilot_source_limit] if t not in done]
    else:
        missing = [t for t in todo if t not in done]
    print(json.dumps(dict(resumed=len(done), total=len(todo))), flush=True)
    if not args.export_only:
        model=ranker=None
        if not boot:
            probe = BalatroVecEnv(1, threads=1, **mh.options())
            model, _ = load_policy(str(MODEL), probe.groups, "cpu")
            probe.close()
            if clean:
                model.eval_fp32 = True
            ranker = BlindRanker(args.ranker)
        for start in range(0, len(missing), args.shard):
            pause = BASE / "pause_clean_harvest" if clean else PAUSE
            while pause.exists():
                time.sleep(2)
            shard = missing[start : start + args.shard]
            record_shard(shard, db, group, model, ranker, args.pilot_slots if boot else len(shard), args.device,actor_receipt=actor_receipt if boot else None)
            done.update(shard)
            print(json.dumps(dict(games=len(done), total=len(todo), seconds=time.monotonic() - t0)), flush=True)
            time.sleep(0.5)
    if boot and len(done)==args.pilot_source_limit and done!=set(todo):
        verified_pilot_checkpoint(db,group,done,actor_receipt,policy_receipt,headers,t0)
        db.close()
        return
    if clean and done != set(todo):
        db.close()
        raise RuntimeError("clean export requires all newly harvested games")
    if clean and manifest.exists():
        db.close()
        print(json.dumps(dict(games=len(done), verified_existing_export=dest.name)), flush=True)
        return
    tmp = dest.with_suffix(".tmp.gz")
    counts = {}
    strata = collections.Counter()
    deck_games = collections.Counter()
    role_groups = collections.Counter()
    expected = set(todo)
    with gzip.open(tmp, "wt") as f:
        for deck, seed, payload in db.execute(
            "SELECT deck,seed,payload FROM games WHERE run=? ORDER BY seed,deck", (group,)
        ):
            if (deck, seed) not in expected:
                continue
            raw = zlib.decompress(payload).decode()
            ep = json.loads(raw)
            if clean:
                if (
                    not ep["outcome"]["terminated"]
                    or ep["outcome"]["truncated"]
                    or int(ep["seed"]) != seed
                    or ep["deck"] != deck
                    or ep["final_script"].splitlines()[0].split()[1] != headers[seed]
                ):
                    raise RuntimeError("unresolved or mismatched game in clean harvest")
                deck_games[deck] += 1
                if v3:
                    partition = coverage_v3_partition(ep["final_script"])
                    if any(ep.get(k) != v for k, v in partition.items()):
                        raise ValueError("coverage-v3 source partition mismatch")
                    role_groups[f"{deck}|{partition['role']}|{partition['split']}|{partition['horizon']}"] += 1
            for root in ep["roots"]:
                if clean:
                    if (
                        int(root["seed"]) != seed
                        or root["deck"] != deck
                        or len(root["fingerprint"]) != 2
                        or root["script"].splitlines()[0].split()[1] != headers[seed]
                    ):
                        raise RuntimeError("clean root public identity mismatch")
                    if v3:
                        validate_v3_root(root, ep["final_script"])
                    strata[f"{deck}|{root['ante']}|{root['family']}"] += 1
                for k in root["opportunities"]:
                    counts[k] = counts.get(k, 0) + 1
            f.write(raw + "\n")
    tmp.replace(dest)
    db.close()
    if clean:
        raw = json.dumps(
            dict(
                meta=meta,
                source_path=dest.name,
                source_sha=sha(dest),
                opportunity_roots=counts,
                root_strata=strata,
                deck_games=deck_games,
                source_groups=len(headers),
                **({"role_groups": role_groups} if v3 else {}),
            ),
            sort_keys=True,
        )
        out = manifest.with_suffix(".tmp")
        out.write_text(raw)
        out.replace(manifest)
    print(json.dumps(dict(games=len(done), opportunity_roots=counts, seconds=time.monotonic() - t0)), flush=True)


if __name__ == "__main__":
    main()
