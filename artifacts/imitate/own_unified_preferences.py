"""Unified own-policy terminal-preference distillation (research only).

The exact current native actor is replayed for every root; no cached old model
features enter training. Terminal wins, not blind clears/score, distinguish
good and bad choices. Optional ending-ante auxiliary evidence is isolated
from win labels. Legacy reports without exact provenance are audit or
candidate nomination only. Test split is untouched until validation selects an
epoch; source RNG seed (including different decks) is held out as a unit.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import itertools
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from inspect import getfile
from pathlib import Path

import antezero_sim as sim
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from computed import (
    DIRECT_CONTRACT,
    DIRECT_NATIVE_SHA,
    DIRECT_PATCH_SHA,
    RESEARCH_CONTRACTS,
    RESIDUAL_CONTRACT,
    Buffers,
    adapter_shapes,
    direct_checkpoint_contract,
    load_policy,
    research_adapter,
)
from imitate import cool, gpu
from label_journal import (
    CLEAN_NATIVE,
    CLEAN_STEM,
    CLEAN_STEMS,
    JOURNAL,
    encode,
    journal_path,
    known_clean_native,
    require_clean_native,
    sha,
    task_hash,
)
from mechanic_terminal_teacher import PREPARED, check_plan_collisions, clean_episodes, clean_plan_source, stage_tasks
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from selfplay_own import add_win_head
from train_blind_preferences import canonical, logps, macro

STEMS = (
    "own_blind_teacher",
    "own_blind_teacher_extended",
    "own_blind_teacher_weak",
    "black_opening_teacher",
    "anaglyph_tag_teacher",
    "nebula_shop_teacher",
    "boss_reroll_teacher",
    "sticker_economy_teacher",
    "seal_terminal_teacher",
    "voucher_terminal_teacher",
    "v8_relabel_teacher",
    "shop_joint_followup_teacher",
    "consumable_terminal_teacher",
    "coverage_teacher",
    "strategic_racing",
    "strategic_shop_diverse",
    "mechanic_terminal_teacher",
    "skip_terminal_teacher",
    "strategic_pairs",
    "strategic_value_teacher",
    "early_strategic_teacher",
    "own_action_teacher",
    "rescue_disagreement",
    *PREPARED,
)


def arm(x):
    return macro(x, ()) if isinstance(x, int) else macro(*x)


def seed_group(root):
    # The canonical game seed in the recorded script groups identical RNG
    # lineages across decks and across different harvests.
    head = next(s for s in root["script"].splitlines() if s.strip())
    words = head.split()
    if words[0] != "seed" or len(words) < 2:
        raise ValueError("invalid native seed header")
    return words[1]


def split(root):
    k = (
        int.from_bytes(
            hashlib.blake2b(("own-preference-v1:" + seed_group(root)).encode(), digest_size=8).digest(), "little"
        )
        % 20
    )
    return "train" if k < 14 else "val" if k < 17 else "test"


def paired(x, y):
    if len(x) != len(y) or len(x) < 8 or any(z is None for z in [*x, *y]):
        return None
    if not all(
        isinstance(z, list) and len(z) >= 2 and type(z[0]) is bool and type(z[1]) is int and 1 <= z[1] <= 9
        for z in [*x, *y]
    ):
        return None
    gains = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
    harms = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
    n = len(x)
    discordant = gains + harms
    # Confidence from exact symmetric sign test on discordant pairs, weighted
    # by effect size on ALL paired worlds. No promotion for 1 lucky result.
    p = (
        sum(math.comb(discordant, k) for k in range(max(gains, harms), discordant + 1)) / 2**discordant
        if discordant
        else 1.0
    )
    weight = abs(gains - harms) / n * max(0.0, 1 - 2 * p)
    return gains, harms, n, weight


def paired_survival(x, y):
    """Ordinal ending-ante contrast only when both outcomes are true losses.

    All paired terminal worlds count in the denominator, even wins and equal
    losses. Integer sufficient statistics preserve exact evidence; the fixed
    eight-ante scale avoids inflating late-root effects by shorter horizons.
    Ending ante is not elapsed survival or cleared blinds (vouchers can reduce it).
    """
    if paired(x, y) is None:
        return None
    d = [b[1] - a[1] if not a[0] and not b[0] else 0 for a, b in zip(x, y, strict=True)]
    return sum(d), sum(v * v for v in d), sum(not a[0] and not b[0] for a, b in zip(x, y, strict=True))


def terminal(stem, r):
    # A blind-clear result has an identical boolean first column to a full
    # win! Never infer its meaning just from the row shape.
    if stem.startswith(("own_blind_teacher", "own_boss_teacher", "discard_curriculum")):
        return r.get("actions"), r.get("terminal"), r.get("terminal_seeds")
    return r.get("confirmation_actions", r.get("actions")), r.get("confirmation"), r.get("confirmation_seeds")


def journal_prefix(stem, report):
    if stem.startswith("own_blind_teacher"):
        return f"blind-{report.get('args', {}).get('seed')}-terminal"
    return {
        "coverage_teacher": "coverage-confirm",
        "strategic_racing": "strategic-racing-confirm",
        "black_opening_teacher": "black_opening_teacher-confirmation",
        "anaglyph_tag_teacher": "anaglyph_tag_teacher-confirmation",
        "boss_reroll_teacher": "boss_reroll_teacher-confirmation",
        "skip_terminal_teacher": "skip_terminal_teacher-confirmation",
        "consumable_terminal_teacher": "consumable_terminal_teacher-confirm",
        "mechanic_terminal_teacher": "mechanic_terminal_teacher-confirm",
        "strategic_shop_diverse": "strategic_shop_diverse-confirm",
    }.get(stem, stem + "-confirm")


class Provenance:
    def __init__(self, model, native, ranker, qualified=()):
        self.model, self.native, self.ranker = model, native, ranker
        self.clean = native == CLEAN_NATIVE
        if self.clean and qualified:
            raise ValueError("clean training cannot qualify historical native wheels")
        self.qualified = {native, *qualified}
        journal = journal_path(CLEAN_STEM) if self.clean else JOURNAL
        self.db = sqlite3.connect(f"file:{journal}?mode=ro", uri=True) if journal.is_file() else None
        self.runs = (
            []
            if self.db is None
            else [(n, json.loads(m)) for n, m in self.db.execute("select name,metadata from runs")]
        )
        self.cache = {}
        self.prepared_cache = {}

    def bank(self, name):
        if name not in self.cache:
            self.cache[name] = {
                k: json.loads(v) for k, v in self.db.execute("select task,value from results where name=?", (name,))
            }
        return self.cache[name]

    def prepared(self, stem, report, plan, digest):
        """Verify the complete prepared manifest, both panels and journal generations.

        A legacy/other-wheel journal with coincident task rows is not evidence
        for this exact manifest, even if its native wheel was otherwise qualified.
        """
        stages = PREPARED[stem]
        if (
            tuple(plan.get("stages", ())) != stages
            or plan.get("model_sha") != self.model
            or plan.get("ranker_sha") != self.ranker
            or plan.get("wheel_sha") != self.native
        ):
            return {}
        rows = [r["root"] for r in plan["roots"]]
        arms = {i: [macro(*a) for a in r["actions"]] for i, r in enumerate(plan["roots"])}
        found = [
            [(name, meta) for name, meta in self.runs if name.startswith(f"{stem}-{stage}:")]
            for stage in ("discovery", "confirm")
        ]
        if any(len(g) != 1 for g in found):
            return {}
        (dn, dm), (cn, cm) = [g[0] for g in found]
        version = dm.get("version")
        if not isinstance(version, str) or version != cm.get("version"):
            return {}
        parts = version.split(":")
        if stem in CLEAN_STEMS:
            from label_journal import REFILL_NATIVE_SHA

            if (
                self.native != CLEAN_NATIVE
                or (parts[0] == "prepared-3" and REFILL_NATIVE_SHA != self.native)
                or len(parts) != 9
                or parts[0] not in ("prepared-2", "prepared-3")
                or parts[1] not in ("cuda-fp32", "cpu-fp32")
                or parts[5] != digest
                or parts[7:] != ["2", "6" if parts[1] == "cuda-fp32" else "2"]
            ):
                return {}
        elif (
            len(parts) != 7
            or parts[0] != "prepared-1"
            or parts[1] not in ("cuda-bf16", "cpu-fp32")
            or parts[5] != digest
            or self.native == CLEAN_NATIVE
        ):
            return {}
        receipt = report.get("prepared_receipt")
        if (stem in CLEAN_STEMS or parts[1] == "cpu-fp32" or receipt is not None) and receipt != {"version": version}:
            return {}
        slots, discovery, confirm = map(int, parts[2:5])
        v3 = plan.get("coverage_version") == 3
        if v3 and (stem not in CLEAN_STEMS or (discovery, confirm) != (8, 24)):
            return {}
        if slots <= 0 or not (0 < discovery <= 100 and 0 < confirm <= 100) or not parts[6]:
            return {}

        def panel(name, meta, stage, tasks):
            required = dict(
                tasks=task_hash(tasks, rows),
                model=self.model,
                ranker=self.ranker,
                native=self.native,
                method="grade",
                version=version,
            )
            if meta != required or name != f"{stem}-{stage}:" + hashlib.sha256(encode(meta).encode()).hexdigest()[:20]:
                return None
            bank = self.bank(name)
            keys = {encode(t) for t in tasks}
            if keys != bank.keys() or len(keys) != len(tasks):
                return None
            # The journal is terminal evidence only; never reinterpret score,
            # blind-clear, or truncated values as an actual won/ante result.
            if any(
                v is not None
                and (
                    not isinstance(v, list)
                    or len(v) != 2
                    or type(v[0]) is not bool
                    or type(v[1]) is not int
                    or not 1 <= v[1] <= 9
                )
                for v in bank.values()
            ):
                return None
            return {t: bank[encode(t)] for t in tasks}

        d = panel(dn, dm, "discovery", stage_tasks(arms, stages[0], discovery))
        if d is None:
            return {}
        finals, records = {}, {}
        for i, cs in arms.items():
            w = worlds(i, stages[0], discovery)
            vals = [score(d, i, a, w) for a in cs]
            valid = [j for j in range(len(cs)) if all(x is not None for x in vals[j])]
            if v3 and len(valid) != len(cs):
                return {}
            if 0 not in valid or len(valid) < 2:
                continue
            finals[i] = [cs[j] for j in valid]
            records[i] = dict(root_index=i, root=rows[i], actions=cs, discovery=vals, seeds=w)
        c = panel(cn, cm, "confirm", stage_tasks(finals, stages[1], confirm))
        if c is None:
            return {}
        for i, r in records.items():
            w = worlds(i, stages[1], confirm)
            r.update(
                confirmation_actions=finals[i],
                confirmation=[score(c, i, a, w) for a in finals[i]],
                confirmation_seeds=w,
            )
        expected = json.loads(encode(list(records.values())))
        if report.get("roots") != expected:
            return {}
        if v3:
            from mechanic_terminal_teacher import validate_v3_plan

            manifest = json.loads((BASE / plan["source_manifest"]).read_text())
            receipt = validate_v3_plan(plan, manifest, report, raise_on_failure=False)
            if not receipt["complete"] or report.get("coverage_v3_receipt") != receipt:
                return {}
        elif "coverage_v3_receipt" in report:
            return {}
        return {r["root_index"]: r for r in expected}

    def prepared_label(self, stem, report, r, actions, values, seeds):
        if not hasattr(self, "prepared_cache"):
            self.prepared_cache = {}
        if stem not in self.prepared_cache or self.prepared_cache[stem][0] is not report:
            try:
                path = BASE / f"{stem}.plan.json"
                raw = path.read_bytes()
                plan = json.loads(raw)
                check_plan_collisions(path, [e["root"] for e in plan["roots"]], PREPARED[stem])
                if stem in CLEAN_STEMS:
                    clean_plan_source(plan, self.model, self.ranker, self.native)
                else:
                    source = "overnight_coverage.jsonl.gz"
                    if plan.get("source_path", source) != source or plan.get("source_sha") != sha(BASE / source):
                        raise ValueError("prepared source differs")
                prepared = self.prepared(stem, report, plan, hashlib.sha256(raw).hexdigest())
            except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
                prepared = {}
            self.prepared_cache[stem] = (report, prepared)
        row = self.prepared_cache[stem][1].get(r.get("root_index"))
        if row == r and row is not None and (actions, values, seeds) == terminal(stem, row):
            # The complete receipt above already established a single,
            # exact generation across both device-bound stages.
            version = next(m["version"] for name, m in self.runs if name.startswith(f"{stem}-discovery:"))
            mode = {"cpu-fp32": "cpu-fp32", "cuda-fp32": "gpu-fp32", "cuda-bf16": "gpu"}[version.split(":")[1]]
            return f"verified:{mode}:{self.native}"
        return "unverified"

    def label(self, stem, report, r, actions, values, seeds):
        if stem == "typed_capacity_targets":
            return "auxiliary_not_terminal"
        if (self.native == CLEAN_NATIVE) != (stem in CLEAN_STEMS):
            return "historical_not_clean"
        if known_clean_native(self.native):
            try:
                require_clean_native(self.native)
            except ValueError:
                return "retired_native"
        if stem in PREPARED:
            return self.prepared_label(stem, report, r, actions, values, seeds)
        prefix = journal_prefix(stem, report) + ":"
        # Current writer's config is useful metadata, but the definitive
        # provenance is the durable journal row matching these actual outcomes.
        if not seeds or len(set(seeds)) != len(seeds) or any(len(ys) != len(seeds) for ys in values):
            return "unverified"
        idx = r.get("root_index")
        if idx is None:
            # worlds(i, stage, n) encodes i*100 in the low 8 digits.
            ix = {int(s) % 100_000_000 // 100 for s in seeds}
            idx = next(iter(ix)) if len(ix) == 1 else None
        if idx is None:
            return "unverified"
        expected = {
            encode((idx, a, w)): v
            for a, ys in zip(actions, values, strict=True)
            for w, v in zip(seeds, ys, strict=True)
        }
        if len(expected) != len(actions) * len(seeds):
            return "unverified"
        matches, conflicts, different = {}, set(), False
        for name, meta in self.runs:
            if not name.startswith(prefix):
                continue
            bank = self.bank(name)
            if not expected.keys() <= bank.keys():
                continue
            same = all(bank[k] == v for k, v in expected.items())
            native = meta.get("native")
            if meta.get("model") != self.model or meta.get("ranker") != self.ranker or native not in self.qualified:
                different |= same
                continue
            if same:
                mode = "cpu-fp32" if "cpu" in str(meta.get("version", "")) else "gpu"
                matches[native] = mode
            else:
                conflicts.add(native)
        # Multiple journal generations may share the same prefix and keys.
        # Prefer the exact current wheel; never accept conflicting outcomes
        # under the same qualified identity merely because one report matches.
        for native in (self.native, *sorted(self.qualified - {self.native})):
            if native in matches:
                if native in conflicts:
                    return "ambiguous_journal"
                return f"verified:{matches[native]}:{native}"
            if native == self.native and native in conflicts:
                return "unverified"
        return "different_model_native_or_ranker" if different else "unverified"

    def close(self):
        if self.db is not None:
            self.db.close()


def clean_winner_controls(proof, excluded):
    """Own winner retention only from the same corrected complete source."""
    plan = json.loads((BASE / f"{CLEAN_STEM}.plan.json").read_text())
    manifest, source, journal = clean_plan_source(plan, proof.model, proof.ranker, proof.native)
    from winner_retention import balanced, family

    def catalogue():
        for ep in clean_episodes(manifest, source, journal):
            if not ep["outcome"]["won"]:
                continue
            seen = set()
            for r in ep["roots"]:
                group, number = seed_group(r), str(r["seed"])
                if group in excluded or number in excluded:
                    break
                kind = family(r["action"])
                if kind is None or kind in seen:
                    continue
                seen.add(kind)
                yield dict(
                    root=r, group=group, number=number, deck=r["deck"], ante=r["ante"], family=kind, part=split(r)
                )

    chosen = balanced(list(catalogue()), {"train": 157, "val": 34, "test": 34})
    rows = [e["root"] for e in chosen]
    parts = collections.Counter(e["part"] for e in chosen)
    if parts["train"] < 8 or min(parts["val"], parts["test"]) < 3:
        raise RuntimeError("insufficient exact corrected winner-retention controls")
    coverage = collections.Counter(f"{e['part']}:{e['family']}" for e in chosen)
    return rows, {
        "source_sha": manifest["source_sha"],
        "manifest_sha": plan["source_manifest_sha"],
        "groups": len({seed_group(r) for r in rows}),
        "splits": dict(parts),
        "families": dict(coverage),
        "roots_sha": hashlib.sha256(encode(rows).encode()).hexdigest(),
    }


def load(stems, proof, audit, uncertainty=False, survival=False):
    clean = proof.native == CLEAN_NATIVE
    if survival and (not uncertainty or not clean or proof.qualified != {proof.native}):
        raise ValueError("ending-ante auxiliary requires exact current clean terminal evidence")
    if clean and (not stems or len(set(stems)) != len(stems) or not set(stems).issubset(CLEAN_STEMS)):
        raise ValueError("clean corrected training requires only its own terminal curriculum")
    if not clean and set(stems).intersection(CLEAN_STEMS):
        raise ValueError("clean terminal curriculum requires corrected native")
    roots = []
    indices = {}
    pref = []
    tie = []
    seen = set()
    seen_worlds = {}
    status = collections.Counter()
    source_hashes = {}

    def add(root):
        key = (seed_group(root), root["script"], tuple(root["fingerprint"]))
        if key not in indices:
            indices[key] = len(roots)
            roots.append(root)
        return indices[key]

    for stem in stems:
        path = BASE / (stem + ".json")
        if not path.is_file():
            status[stem, "pending"] += 1
            continue
        report_bytes = path.read_bytes()
        source_hashes[stem] = hashlib.sha256(report_bytes).hexdigest()
        report = json.loads(report_bytes)
        for r in report.get("roots", []):
            root = r.get("root", {})
            if not all(k in root for k in ("script", "fingerprint", "deck", "seed")):
                status[stem, "no_native_root"] += 1
                continue
            actions, vals, seeds = terminal(stem, r)
            if actions is None or vals is None or len(actions) != len(vals):
                status[stem, "no_terminal_evidence"] += 1
                continue
            if seeds is not None and (len(set(seeds)) != len(seeds) or set(seeds) & set(r.get("seeds", []))):
                status[stem, "nonindependent_seed_panel"] += 1
                continue
            if not any(paired(x, y) is not None for x, y in itertools.combinations(vals, 2)):
                status[stem, "incomplete_or_nonterminal"] += 1
                continue
            tag = proof.label(stem, report, r, actions, vals, seeds)
            status[stem, tag] += 1
            if (clean or not audit) and not tag.startswith("verified:"):
                continue
            if uncertainty and not (tag.startswith("verified:") and tag.endswith(proof.native)):
                continue
            i = add(root)
            for a, b in itertools.combinations(range(len(actions)), 2):
                x, y = arm(actions[a]), arm(actions[b])
                if canonical(x) == canonical(y):
                    continue
                stat = paired(vals[a], vals[b])
                if stat is None:
                    continue
                g, h, n, w = stat
                # A report copied under another stem cannot double count an
                # identical root, exact actions and future panel.
                key = (i, tuple(sorted((x, y))), tuple(seeds or (stem,)))
                if key in seen and not uncertainty:
                    continue
                seen.add(key)
                if uncertainty:
                    # Deduplicate individual future worlds, not just complete
                    # panels. A repeated or conflicting world cannot create
                    # greater confidence under another report.
                    pair_key = (i, tuple(sorted((x, y))))
                    bank = seen_worlds.setdefault(pair_key, {})
                    sign = 1 if x < y else -1
                    keep = []
                    for j, seed in enumerate(seeds):
                        if survival:
                            # Exact ordered terminal outcomes, including ending
                            # ante and the win bit, must match a repeated world.
                            v = tuple(tuple(z) for z in (vals[a][j], vals[b][j])[::sign])
                        else:
                            v = sign * (int(vals[b][j][0]) - int(vals[a][j][0]))
                        if seed in bank:
                            if bank[seed] != v:
                                raise ValueError("conflicting repeated terminal world")
                        else:
                            bank[seed] = v
                            keep.append(j)
                    stat = paired([vals[a][j] for j in keep], [vals[b][j] for j in keep])
                    if stat is None:
                        continue
                    g, h, n, w = stat
                    # Preserve original orientation and every valid signed
                    # outcome, including discordant but inconclusive evidence.
                    row = (i, x, y, w, stem, tag, g, h, n)
                    if survival:
                        row += paired_survival([vals[a][j] for j in keep], [vals[b][j] for j in keep])
                    pref.append(row)
                elif w > 0:
                    lo, hi = (x, y) if g > h else (y, x)
                    pref.append((i, lo, hi, w, stem, tag, g, h, n))
                else:
                    tie.append((i, x, y, stem, tag))
    # Own successful and strategic actions retain incumbent behaviour. No
    # external imitation banks; group selection uses entire source game.
    controls = []
    if clean:
        # Refuse even a clean winner-only run with no verified terminal rows.
        if not pref and not tie:
            raise RuntimeError("no exact corrected terminal evidence")
        excluded = {seed_group(r) for r in roots} | {str(r["seed"]) for r in roots}
        rows, control_meta = clean_winner_controls(proof, excluded)
        controls.extend((add(r), macro(r["action"], r["picks"])) for r in rows)
        source_hashes["clean_winner_retention"] = hashlib.sha256(encode(control_meta).encode()).hexdigest()
        status["clean_winner_retention", "verified"] = len(controls)
        return roots, pref, tie, controls, {"|".join(k): v for k, v in status.items()}, source_hashes
    if uncertainty:
        from winner_retention import load_verified_controls

        excluded = {seed_group(r) for r in roots} | {str(r["seed"]) for r in roots}
        rows, control_meta = load_verified_controls(proof.model, proof.native, excluded)
        if not rows or control_meta.get("status") != "verified":
            raise RuntimeError("uncertainty objective requires exact-native verified winner controls")
        controls.extend((add(r), macro(r["action"], r["picks"])) for r in rows)
        source_hashes["winner_retention"] = hashlib.sha256(encode(control_meta).encode()).hexdigest()
        status["winner_retention", "verified"] = len(controls)
        return roots, pref, tie, controls, {"|".join(k): v for k, v in status.items()}, source_hashes
    groups = set()
    for name in ("own_risk_harvest_extended.jsonl.gz", "own_risk_harvest.jsonl.gz", "own_harvest_69000.jsonl.gz"):
        path = BASE / name
        if not path.is_file():
            continue
        with gzip.open(path, "rt") as f:
            for line in f:
                e = json.loads(line)
                if not e["outcome"]["terminated"] or not e["outcome"]["won"]:
                    continue
                for r in e["roots"]:
                    if not all(k in r for k in ("script", "fingerprint", "deck", "seed", "action", "picks")):
                        continue
                    group = seed_group(r)
                    if group in groups:
                        continue
                    groups.add(group)
                    controls.append((add(r), macro(r["action"], r["picks"])))
                    break
                if len(groups) >= 300:
                    break
        if len(groups) >= 300:
            break
    return roots, pref, tie, controls, {"|".join(k): v for k, v in status.items()}, source_hashes


def validate(native, model, roots, pref, ties, controls):
    # Historical five-slot validation is NOT a fallback for successor data.
    from own_terminal_teacher import SuccessorNative
    if isinstance(native, SuccessorNative) or len(model.actions) != 152:
        raise ValueError("historical reader cannot accept successor action contract")
    arms = collections.defaultdict(set)
    for i, a, b, *_ in [*pref, *ties]:
        arms[i].update((a, b))
    for i, a in controls:
        arms[i].add(a)
    data = {}
    valid = set()
    vmap = model.sel_vmap.cpu().numpy()
    for start in range(0, len(roots), native.n):
        ids = [i for i in range(start, min(start + native.n, len(roots))) if native.ids[i] >= 0 and arms[i]]
        if not ids:
            continue
        active = native.reset([(i, 0) for i in ids], False)
        on, b, c = native.input_rows(active)
        fingerprints = native.verify(on, ids)
        actor_obs = np.concatenate(b[:2], 1)
        for j, i in enumerate(ids):
            if not fingerprints[j]:
                continue
            data[i] = [actor_obs[j].copy(), *[z[j].copy() for z in b[2:]], *[z[j].copy() for z in c]]
            native.public_computed[i] = tuple(z[j].copy() for z in c)
    work = [(i, a) for i in sorted(data) for a in sorted(arms[i]) if 0 <= a[0] < len(ACTIONS)]
    for start in range(0, len(work), native.n):
        batch = work[start : start + native.n]
        active = native.reset([(i, 93_200_000_000 + i) for i, _ in batch], True)
        on, b, c = native.input_rows(active)
        ok = native.verify(on, [i for i, _ in batch])
        act = np.full(native.n, -1, np.int32)
        picks = np.full((native.n, 5), -1, np.int32)
        for j, (i, a) in enumerate(batch):
            if (
                not ok[j]
                or not allowed(*a, b[2][j], b[3][j], vmap)
                or not all(np.array_equal(z[j], ref) for z, ref in zip(c, native.public_computed[i], strict=True))
            ):
                active[j] = 0
                continue
            act[j] = a[0]
            picks[j, : len(a[1])] = a[1]
        info = native.core.step_active(act, picks, active, *native.buf)
        valid.update(batch[j] for j in np.flatnonzero(active & ~info["illegal"]))
    pp = [r for r in pref if (r[0], r[1]) in valid and (r[0], r[2]) in valid]
    tt = [r for r in ties if (r[0], r[1]) in valid and (r[0], r[2]) in valid]
    cc = [r for r in controls if r in valid]
    used = sorted({r[0] for r in pp + tt + cc})
    if not used:
        raise RuntimeError("no replay-verified own terminal labels or controls")
    remap = {i: j for j, i in enumerate(used)}
    arrays = [np.stack([data[i][k] for i in used]) for k in range(len(data[used[0]]))]

    def rem(rows):
        return [(remap[r[0]], *r[1:]) for r in rows]

    print(
        json.dumps(
            {"candidate_macros": len(work), "native_valid_macros": len(valid), "rejected": len(work) - len(valid)}
        ),
        flush=True,
    )
    return [roots[i] for i in used], arrays, rem(pp), rem(tt), rem(cc)



@dataclass(frozen=True)
class SuccessorRows:
    """Replay-proven public inputs, separate from historical five-slot tensors."""
    native_inputs: tuple
    packet: object
    receipt: dict

    def at(self, ids):
        from successor_actor import Packet

        return (*[v[ids] for v in self.native_inputs], Packet(*(v[ids] for v in self.packet.arrays())))


def successor_arm_arrays(arms):
    """Strict ordered IDs, no declared-hand aliasing or set-equivalent labels."""
    from successor_actor import pad_macro

    if not arms:
        raise ValueError("empty successor arm batch")
    actions, picks = [], []
    for a, p in arms:
        if type(a) is not int:
            raise ValueError("successor action must be an exact integer")
        actions.append(a)
        picks.append(pad_macro(a, p))
    return np.asarray(actions, np.int32), np.stack(picks)


def successor_root_evidence(root, native_inputs, packet, row):
    """Full exact stored actor and ordered incumbent legality; no skipped roots."""
    from harvest_coverage import coverage_v3_legal
    from successor_actor import decision_disposition

    _, _, mask, spec, hctx = native_inputs
    a, p = successor_arm_arrays([(root["action"], root["picks"])])
    counts = packet.zone_counts[row:row+1]
    actual = decision_disposition(mask[row:row+1],spec[row:row+1],hctx[row:row+1],counts,a,p)[0]
    if (coverage_v3_legal(mask[row],spec[row]) != root["legal"] or hctx[row].tolist() != root["hctx"]
            or counts[0].tolist() != root["zone_counts"] or actual != root["disposition"]
            or hashlib.sha256(packet.history[row:row+1].tobytes()).hexdigest() != root["public_context_sha"]
            or hashlib.sha256(b"".join(z[row].tobytes() for z in packet.arrays())).hexdigest()!=root.get("public_packet_sha")):
        raise ValueError("successor root ordered public evidence differs")


def validate_successor(native, model, roots, pref, ties, controls, receipt):
    """Learned reader retains exact actor model mapping in addition to row proof."""
    from harvest_coverage import require_v3_actor_contract
    from own_terminal_teacher import SuccessorNative
    from successor_actor import validate_model_mapping, validate_native

    require_v3_actor_contract()
    if not isinstance(native,SuccessorNative):
        raise ValueError("successor learned reader requires exact model generation")
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    validate_native(sim,model.actions,model.sel_verbs,receipt,sha(wheel))
    validate_model_mapping(model)
    return validate_successor_rows(native,roots,pref,ties,controls,receipt)


def validate_successor_rows(native,roots,pref,ties,controls,receipt):
    """Exact shared native replay rows; no model required, no fitting admitted."""
    from harvest_coverage import require_v3_actor_contract
    from own_terminal_teacher import SuccessorReplayNative
    from successor_actor import Packet, validate_native

    require_v3_actor_contract()
    if not isinstance(native,SuccessorReplayNative) or native.receipt!=receipt or native.rows!=roots:
        raise ValueError("successor replay reader requires exact native generation/receipt")
    wheel=next(Path(sim.__file__).parent.glob("*.so"))
    validate_native(sim,native.env.actions,native.env.sel_verbs,receipt,sha(wheel))
    arms = collections.defaultdict(set)
    for i, a, b, *_ in [*pref,*ties]:
        if a == b:
            raise ValueError("duplicate successor preference arm")
        successor_arm_arrays([a,b])
        arms[i].update((a,b))
    for i,a in controls:
        successor_arm_arrays([a])
        arms[i].add(a)
    if not roots or set(arms) != set(range(len(roots))) or any(x<0 for x in native.ids):
        raise ValueError("successor reader requires every root and its exact macro")
    parts, packets = [], []
    for start in range(0,len(roots),native.n):
        ids = list(range(start,min(start+native.n,len(roots))))
        active = native.reset([(i,0) for i in ids],False)
        on,b,c = native.input_rows(active)
        if len(on)!=len(ids) or not all(native.verify(on,ids)):
            raise ValueError("successor reader native fingerprint differs")
        c.validate()
        for j,i in enumerate(ids):
            successor_root_evidence(roots[i],b,c,j)
            native.public_computed[i] = tuple(z[j].copy() for z in c.arrays())
        parts.append(b)
        packets.append(c.arrays())
    # Shared checked_step validates every ordered prefix, STOP and the actual
    # transition status. A single illegal/overflow/truncated/unsupported result
    # vetoes the entire dataset, not just its inconvenient pair.
    work = [(i,a) for i in sorted(arms) for a in sorted(arms[i])]
    for start in range(0,len(work),native.n):
        batch = work[start:start+native.n]
        active = native.reset([(i,93_200_000_000+i) for i,_ in batch],True)
        on,b,c = native.verify_packet(active,[i for i,_ in batch])
        for j,(i,_) in enumerate(batch):
            successor_root_evidence(roots[i],b,c,j)
        native.checked_step(active,*native.forced_arms(active,batch),c)
    data = SuccessorRows(tuple(np.concatenate(v,axis=0) for v in zip(*parts,strict=True)),
                         Packet(*(np.concatenate(v,axis=0) for v in zip(*packets,strict=True))).validate(),
                         json.loads(encode(receipt)))
    return roots,data,pref,ties,controls


def successor_logps(model,device,data,ids,arms):
    """Exact shared learner likelihood of full ordered successor macros."""
    from successor_actor import ACTION_TABLE_SHA, DECK_ENCODING, PREFIX_KIND, VERSION, actor

    if (not isinstance(data,SuccessorRows) or len(ids)!=len(arms)
            or data.receipt.get("version") != VERSION or data.receipt.get("action_table_sha") != ACTION_TABLE_SHA
            or data.receipt.get("picks") != 24 or data.receipt.get("flags") != 6
            or data.receipt.get("ordered_prefix") != PREFIX_KIND or data.receipt.get("deck_encoding") != DECK_ENCODING):
        raise ValueError("not exact successor learner rows")
    a,p = successor_arm_arrays(arms)
    b = data.at(ids)
    forced = (torch.from_numpy(a).long().to(device),torch.from_numpy(p).long().to(device))
    return actor(model,device,*b,forced=forced)[2]


def durable_save(value, path):
    """An interrupted write never replaces the last completed epoch."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def preference_loss(margin, reference, weight, objective):
    # The arms are already ordered inferior -> superior by paired terminal
    # wins. Absolute supervision corrects wrong incumbent rankings rather than
    # merely moving their odds relative to the reference.
    if objective == "relative":
        margin = margin - reference
    elif objective != "absolute":
        raise ValueError(f"unknown preference objective: {objective}")
    return (torch.nn.functional.softplus(-margin) * weight).sum() / weight.sum()


def grouped_means(keys, values):
    groups = collections.defaultdict(list)
    for key, value in zip(keys, values, strict=True):
        groups[key].append(value)
    return {key: float(np.mean(rows)) for key, rows in groups.items()}


def grouped_validation_change(sources, seeds, changes):
    # Each source-game contributes one estimate, regardless of how many
    # correlated macro variants were measured. Pool each seed once across
    # sources, then shrink small source estimates toward that common mean.
    source_seed = grouped_means(zip(sources, seeds, strict=True), changes)
    pooled = np.mean(list(grouped_means([seed for _, seed in source_seed], source_seed.values()).values()))
    by_source = collections.defaultdict(list)
    for (source, _), value in source_seed.items():
        by_source[source].append(value)
    return float(np.mean([(sum(values) + 16 * pooled) / (len(values) + 16) for values in by_source.values()]))


def validation_change(val, objective, selection="legacy"):
    if selection == "grouped":
        return val["grouped_logistic_loss_change"]
    if selection != "legacy":
        raise ValueError(f"unknown preference selection: {selection}")
    strata = val["strata"].values()
    if objective == "relative":
        return np.mean([v["logistic_loss_change"] for v in strata])
    if objective != "absolute":
        raise ValueError(f"unknown preference objective: {objective}")
    # Shrink sparse source estimates toward the pooled change with 16
    # independent source-game equivalents. Correlated pairs from one seed
    # cannot inflate its source support. This fixed prior uses validation only.
    pooled = val["logistic_loss_change"]
    return np.mean(
        [(v["seed_groups"] * v["logistic_loss_change"] + 16 * pooled) / (v["seed_groups"] + 16) for v in strata]
    )


def latent_utilities(pref, survival=False):
    """Project paired terminal evidence onto coherent root action utilities.

    A symmetric Dirichlet(1/2,1/2,1/2) prior gives signed mean/variance.
    Normalize pair precision by root degree: correlated comparisons from a
    multi-arm panel must not pretend to be independent extra games.
    Gaussian zero-centred utility prior (std 0.25 win probability).
    """
    byroot = collections.defaultdict(list, {})
    for row in pref:
        byroot[row[0]].append(row)
    result = []
    for i, rows in sorted(byroot.items()):
        arms = sorted({a for r in rows for a in r[1:3]})
        index = {a: k for k, a in enumerate(arms)}
        design = np.zeros((len(rows), len(arms)), dtype=np.float64)
        y, precision = [], []
        for j, r in enumerate(rows):
            design[j, index[r[1]]] = -1
            design[j, index[r[2]]] = 1
            g, h, n = r[6:9]
            if min(g, h) < 0 or g + h > n or n < 8:
                raise ValueError("invalid paired terminal counts")
            if survival:
                d, dsq, losses = r[9:12]
                if (
                    len(r) != 12 or not 0 <= losses <= n - g - h or abs(d) > 8 * losses
                    or not 0 <= dsq <= 64 * losses or d * d > dsq * losses
                ):
                    raise ValueError("invalid paired ending-ante moments")
                total, squares = d / 8, dsq / 64
            else:
                total, squares = g - h, g + h
            # Same conservative zero-centred pseudomoments as win utility;
            # auxiliary posterior is estimated separately, never pooled as wins.
            mean = total / (n + 1.5)
            variance = ((squares + 1) / (n + 1.5) - mean**2) / (n + 2.5)
            y.append(mean)
            precision.append(1 / variance)
        # One root can be measured by multiple pair panels. Conservative
        # degree normalization prevents a large complete graph from inflating
        # precision relative to a two-arm comparison.
        degree = np.maximum(1, np.abs(design).sum(0))
        w = np.asarray(precision) / np.max(degree)
        covariance = np.linalg.inv(16 * np.eye(len(arms)) + design.T @ (w[:, None] * design))
        utility = covariance @ (design.T @ (w * np.asarray(y)))
        result.append((i, arms, utility, covariance))
    return result


SURVIVAL_OBJECTIVE = "uncertainty-survival"
GREEDY_OBJECTIVE = "uncertainty-greedy"
SURVIVAL_WEIGHT = 0.1
UNCERTAINTY_OBJECTIVES = ("uncertainty", "uncertainty-relative", SURVIVAL_OBJECTIVE, GREEDY_OBJECTIVE)


def relative_utility_loss(logits, reference, utility):
    """Learn posterior log-odds change even for saturated incumbent macros.

    Fixed scale matches the existing KL-proximal target's 8× utility tilt.
    Centering removes the irrelevant common logit shift; the posterior already
    shrinks uncertain/tied comparisons toward zero. Smooth L1 bounds influence.
    """
    change = logits - reference
    change = change - change.mean()
    target = torch.as_tensor(utility, dtype=logits.dtype, device=logits.device)
    target = 8 * (target - target.mean())
    return torch.nn.functional.smooth_l1_loss(change, target)


def survival_utility_loss(logits, reference, terminal, survival):
    """90% terminal-only target, 10% terminal plus ordinal progress target.

    If auxiliary evidence is zero this is exactly the terminal objective, not
    an extra equality anchor on the actor. Win utility retains its own scale.
    """
    primary = relative_utility_loss(logits, reference, terminal)
    combined = relative_utility_loss(logits, reference, terminal + survival)
    return primary + SURVIVAL_WEIGHT * (combined - primary)


def survival_selection_quality(metrics):
    """Auxiliary gains cannot compensate for negative terminal or retention quality."""
    terminal = metrics["gain_lcb"] - max(v["kl"] for v in metrics["control_families"].values())
    auxiliary = metrics["ending_ante_gain_lcb"]
    if not math.isfinite(terminal) or not math.isfinite(auxiliary) or terminal < 0 or auxiliary <= 0:
        return None
    return terminal + SURVIVAL_WEIGHT * auxiliary


def covered_macro_flip(arms, reference, candidate, utility, covariance):
    """Observed greedy macro change, not a teacher-candidate softmax proxy.

    Call with actual full actor greedy action+ordered picks. Uncovered choices
    have no counterfactual estimate; report unknown instead of scoring zero.
    """
    if reference == candidate:
        # Identity requires no counterfactual, even if neither arm was graded.
        return dict(changed=False, gain=0.0, sd=0.0)
    if reference not in arms or candidate not in arms:
        return None
    a, b = arms.index(reference), arms.index(candidate)
    delta = np.zeros(len(arms))
    delta[a] -= 1
    delta[b] += 1
    return dict(changed=a != b, gain=float(delta @ utility), sd=float(np.sqrt(max(0., delta @ covariance @ delta))))


def bounded_near_tie_loss(margin, reference, signed_utility):
    """Dormant actor objective: linear utility only around frozen near-tie odds.

    Factor-two odds defines both eligibility and maximum shift, fixed before
    training. Sign retains adverse evidence; far-away/unknown pairs don't
    become artificial equality anchors. Pair this with independent control KL.
    """
    bound = math.log(2)
    shift = (margin - reference).clamp(-bound, bound)
    eligible = reference.abs() <= bound
    return -(signed_utility * shift * eligible).mean()


def root_terminal_advantage(logits, reference, utility):
    """One root vote regardless of variable candidate count; all signed edges."""
    a, b = torch.triu_indices(len(logits), len(logits), 1, device=logits.device)
    u = torch.as_tensor(utility, dtype=logits.dtype, device=logits.device)
    return bounded_near_tie_loss(logits[b] - logits[a], reference[b] - reference[a], u[b] - u[a])


@torch.no_grad()
def actual_greedy_macros(model, device, data, ids):
    """The real actor's sequential greedy action and ordered picks, not a slate argmax."""
    from computed import greedy

    out = {}
    if isinstance(data, SuccessorRows):
        from successor_actor import actor, unpack_macro
        for start in range(0,len(ids),64):
            q = ids[start:start+64]
            a,p,*_ = actor(model,device,*data.at(q))
            for i,k,row in zip(q,a.cpu().numpy(),p.cpu().numpy().astype(np.int32),strict=True):
                out[int(i)] = (int(k),unpack_macro(int(k),row))
        return out
    for start in range(0, len(ids), 64):
        q = ids[start : start + 64]
        x = data[0][q]
        if not 0 < model.n_sel < x.shape[1]:
            raise ValueError("unknown exact actor input split")
        a, picks = greedy([model], device, x[:, :-model.n_sel], x[:, -model.n_sel:],
                          *(v[q] for v in data[1:4]), [v[q] for v in data[4:]])
        out.update((int(i), macro(k, p[p >= 0])) for i, k, p in zip(q, a, picks, strict=True))
    return out


def greedy_evidence(roots, latent, controls, reference, candidate):
    """Fixed root groups, unchanged identities and explicit unknown counterfactuals.

    Never drop a changed uncovered root from the denominator or call it zero.
    Winning controls retain their exact recorded macro probability (KL reported
    separately) and all actual incumbent greedy decisions.
    """
    groups = collections.defaultdict(list)
    uncovered = changes = unknown_base = control_changes = recorded_matches = lost_recorded = 0
    for i, arms, utility, covariance in latent:
        a, b = reference[i], candidate[i]
        unknown_base += a not in arms
        effect = covered_macro_flip(arms, a, b, utility, covariance)
        if effect is None:
            uncovered += 1
            continue
        changes += effect["changed"]
        groups[seed_group(roots[i])].append((effect["gain"], effect["sd"]))
    for i, recorded in controls:
        a, b = reference[i], candidate[i]
        control_changes += a != b
        recorded_matches += a == recorded
        lost_recorded += a == recorded and b != recorded
    gain, lcb = uncertainty_gain(groups) if not uncovered else (None, None)
    return dict(actual_greedy_gain=gain, actual_greedy_gain_lcb=lcb, actual_greedy_changes=changes,
                uncovered_greedy_changes=uncovered, uncovered_baseline_roots=unknown_base,
                control_greedy_changes=control_changes, control_recorded_matches=recorded_matches,
                control_recorded_lost=lost_recorded)


def greedy_selection_quality(metrics):
    if (metrics["uncovered_greedy_changes"] or metrics["control_greedy_changes"]
        or not metrics["actual_greedy_changes"] or metrics["actual_greedy_gain_lcb"] is None):
        return None
    q = metrics["actual_greedy_gain_lcb"] - max(v["kl"] for v in metrics["control_families"].values())
    return q if math.isfinite(q) and q > 0 else None


def control_kl(current, reference):
    """Exact binary KL of the recorded macro event versus frozen actor."""
    a, b = reference.clamp(-30, -1e-6), current.clamp(-30, -1e-6)
    p = a.exp()
    return (p * (a - b) + (1 - p) * (torch.log1p(-p) - torch.log1p(-b.exp()))).clamp_min(0)


def uncertainty_gain(groups):
    """Equal seed vote and approximate conservative posterior + seed LCB.

    This is a research selection diagnostic, not a significance guarantee:
    actual full-game performance still requires fresh independent evaluation.
    """
    if len(groups) < 2:
        return 0.0, 0.0
    values = np.asarray([np.mean([g for g, _ in rows]) for rows in groups.values()])
    # Roots on one source seed may be correlated; within-seed deviations
    # are averaged conservatively before pooling independent lineages.
    sd = np.asarray([np.mean([z for _, z in rows]) for rows in groups.values()])
    mean = float(values.mean())
    se = float(np.sqrt(values.var(ddof=1) / len(values) + (sd**2).sum() / len(values) ** 2))
    return mean, mean - 1.645 * se


def training_identity(data, roots, pref, ties, controls, args, metadata, device):
    # Hash actual validated arrays (including controls), ordered root identity,
    # legal ordered arms and exact deck/seed-group partition. Counts alone
    # cannot authorize resuming on a different batch or split.
    h = hashlib.sha256()
    h.update(
        encode([(r["deck"], r["seed"], seed_group(r), split(r), r["script"], r["fingerprint"]) for r in roots]).encode()
    )
    h.update(encode([pref, ties, controls]).encode())
    arrays = data
    if isinstance(data,SuccessorRows):
        h.update(encode(data.receipt).encode())
        arrays = (*data.native_inputs,*data.packet.arrays())
    for arr in arrays:
        arr = np.ascontiguousarray(arr)
        h.update(encode([arr.shape, arr.dtype.str]).encode())
        h.update(memoryview(arr).cast("B"))
    return {
        "version": 2 if isinstance(data,SuccessorRows) else 1,
        "inputs": h.hexdigest(),
        "metadata": metadata,
        "epochs": args.epochs,
        "lr": args.lr,
        "objective": getattr(args, "objective", "relative"),
        "selection": getattr(args, "selection", "legacy"),
        "device": str(device),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "precision": torch.get_float32_matmul_precision(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "sources": {str(Path(x).name): sha(Path(x)) for x in (__file__, getfile(logps), getfile(load_policy))},
    }


def train(model, data, roots, pref, ties, controls, args, metadata, device, save=True):
    # One independently sampled source-game pair per epoch: prevent
    # high-volume families/variants from drowning rare mechanics.
    if isinstance(data,SuccessorRows):
        raise ValueError("successor learner generation not independently qualified; fit disabled")
    if known_clean_native(metadata.get("native")):
        require_clean_native(metadata["native"])
    elif known_clean_native(metadata.get("label_native")):
        require_clean_native(metadata["label_native"])
    objective = getattr(args, "objective", "relative")
    selection = getattr(args, "selection", "legacy")
    cohort = [split(r) for r in roots]
    rng = np.random.default_rng(42)

    def ix(rows, part):
        return np.array([j for j, r in enumerate(rows) if cohort[r[0]] == part], int)

    def lp(rows, j, col):
        return logps(model, device, data, np.asarray([rows[k][0] for k in j]), [rows[k][col] for k in j])

    def diff(rows, j):
        return lp(rows, j, 2) - lp(rows, j, 1)

    def reference(rows, f):
        with torch.no_grad():
            return (
                torch.cat([f(rows, np.arange(k, min(k + 64, len(rows)))) for k in range(0, len(rows), 64)])
                if rows
                else torch.empty(0, device=device)
            )

    uncertain = objective in UNCERTAINTY_OBJECTIVES
    survival = objective == SURVIVAL_OBJECTIVE
    greedy_mode = objective == GREEDY_OBJECTIVE
    if (survival or greedy_mode) and metadata.get("native") != CLEAN_NATIVE:
        raise ValueError("new terminal objective requires exact current clean native")
    if uncertain and (selection != "grouped" or ties):
        raise ValueError("uncertainty uses grouped selection and all signed pairs, no tie anchors")
    rp = reference(pref, diff) if not uncertain else None
    rt = reference(ties, diff) if not uncertain else None
    rc = reference(controls, lambda r, j: lp(r, j, 1))
    bygroup = collections.defaultdict(list)
    if uncertain:
        latent = latent_utilities(pref)
        progress = {}

        def progress_for(part):
            expected = [(i, a) for i, a, *_ in latent if cohort[i] == part]
            rows = latent_utilities([r for r in pref if cohort[r[0]] == part], survival=True)
            if expected != [(i, a) for i, a, *_ in rows]:
                raise ValueError("ending-ante and win action sets differ")
            progress.update({r[0]: r for r in rows})

        if survival:
            progress_for("train")
            progress_for("val")
        flat = [(i, a) for i, arms, _, _ in latent for a in arms]
        sizes = np.array([len(r[1]) for r in latent])
        starts = np.concatenate(([0], np.cumsum(sizes)))
        ref = reference(flat, lambda r, j: lp(r, j, 1)).split(sizes.tolist())
        targets = [
            (r + 8 * torch.tensor(u, device=device, dtype=r.dtype)).softmax(0)
            for r, (_, _, u, _) in zip(ref, latent, strict=True)
        ]

        def root_logits(q):
            ids = np.concatenate([np.arange(starts[j], starts[j + 1]) for j in q])
            return lp(flat, ids, 1).split(sizes[q].tolist())

        for j, (i, *_) in enumerate(latent):
            if cohort[i] == "train":
                bygroup[seed_group(roots[i])].append(j)
    else:
        for j in ix(pref, "train"):
            bygroup[seed_group(roots[pref[j][0]])].append(j)
    if uncertain and len({seed_group(roots[r[0]]) for r in pref if cohort[r[0]] == "val"}) < 2:
        raise RuntimeError("uncertainty validation requires independent own source seeds")
    if not bygroup or any(not len(ix(pref, p)) for p in ("val", "test")):
        raise RuntimeError("not enough separate seed groups with preferences for train/val/test")
    ctl = ix(controls, "train")
    neutral = ix(ties, "train")
    if len(ctl) < 8 or any(len(ix(controls, p)) < 3 for p in ("val", "test")):
        raise RuntimeError("need independent own-winner retention controls in all three splits")
    if uncertain:
        from winner_retention import family

        required = {family(a[0]) for r in pref if cohort[r[0]] == "train" for a in r[1:3]}
        for part in ("train", "val", "test"):
            support = collections.defaultdict(set)
            for i, a in controls:
                if cohort[i] == part:
                    support[family(a[0])].add(seed_group(roots[i]))
            if any(len(support[f]) < 3 for f in required):
                raise RuntimeError(f"insufficient independent winner controls by family: {part}")
        if {seed_group(roots[r[0]]) for r in pref} & {seed_group(roots[i]) for i, _ in controls}:
            raise RuntimeError("winner controls overlap preference source seeds")
    families = collections.Counter(pref[j][4] for j in ix(pref, "train"))
    median = np.median(list(families.values()))
    weights = np.array([r[3] * min(2.0, float(np.sqrt(median / max(1, families[r[4]])))) for r in pref])
    heads = (
        "glob_head.",
        "verb_head.",
        "jmove_gate.",
        "sel_q.",
        "sel_k.",
        "sel_cond.",
        "sel_verb.",
        "sel_stop",
        "sel_he",
        "hand_emb.",
        "computed.pick.",
    )
    contract = metadata.get("direct_scoring_contract")
    direct = contract in RESEARCH_CONTRACTS
    expected = adapter_shapes(contract, model.d) if direct else {}
    for name, q in model.named_parameters():
        q.requires_grad_(name in expected if direct else name.startswith(heads))
    if direct and {name for name, q in model.named_parameters() if q.requires_grad} != set(expected):
        raise ValueError("direct-feature training must freeze the entire original actor")
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.01)
    greedy_ref = {}

    def greedy_rows(part):
        lr = [r for r in latent if cohort[r[0]] == part]
        cr = [r for r in controls if cohort[r[0]] == part]
        ids = np.asarray(sorted({r[0] for r in lr + cr}), int)
        return lr, cr, ids

    def greedy_snapshot(part):
        _, _, ids = greedy_rows(part)
        return actual_greedy_macros(model, device, data, ids)

    if greedy_mode:
        greedy_ref["val"] = greedy_snapshot("val")

    def metrics(part):
        if uncertain:
            if survival and part == "test":
                progress_for(part)
            q = np.array([j for j, (i, *_) in enumerate(latent) if cohort[i] == part], int)
            cc = ix(controls, part)
            groups = collections.defaultdict(list)
            progress_groups = collections.defaultdict(list)
            progress_bands = collections.defaultdict(lambda: collections.defaultdict(list))
            kl_groups = collections.defaultdict(list)
            family_kl = collections.defaultdict(list)
            target_kl = collections.defaultdict(list)
            with torch.no_grad():
                for start in range(0, len(q), 16):
                    ids = q[start : start + 16]
                    for j, logits in zip(ids, root_logits(ids), strict=True):
                        i, _, u, cov = latent[j]
                        delta = (logits.softmax(0) - ref[j].softmax(0)).cpu().numpy()
                        seed = seed_group(roots[i])
                        groups[seed].append((float(delta @ u), float(np.sqrt(max(0.0, delta @ cov @ delta)))))
                        if survival:
                            _, _, pu, pc = progress[i]
                            effect = (float(delta @ pu), float(np.sqrt(max(0.0, delta @ pc @ delta))))
                            progress_groups[seed].append(effect)
                            ante = roots[i]["ante"]
                            band = "1-3" if ante <= 3 else "4-6" if ante <= 6 else "7-8"
                            progress_bands[band][seed].append(effect)
                        target_kl[seed].append(
                            float((targets[j] * (targets[j].clamp_min(1e-30).log() - logits.log_softmax(0))).sum())
                        )
                for j, k in zip(cc, control_kl(lp(controls, cc, 1), rc[cc]).cpu().tolist(), strict=True):
                    i = controls[j][0]
                    kl_groups[seed_group(roots[i])].append(k)
                    family_kl[family(controls[j][1][0]) or "unknown"].append(k)
            mean, lcb = uncertainty_gain(groups)
            retention = float(np.mean([np.mean(x) for x in kl_groups.values()]))
            result = dict(
                roots=len(q),
                seed_groups=len(groups),
                expected_gain=mean,
                gain_lcb=lcb,
                target_kl=float(np.mean([np.mean(x) for x in target_kl.values()])),
                control_kl=retention,
                control_families={k: dict(n=len(v), kl=float(np.mean(v))) for k, v in family_kl.items()},
            )
            if greedy_mode:
                lr, cr, ids = greedy_rows(part)
                actual = actual_greedy_macros(model, device, data, ids)
                result.update(greedy_evidence(roots, lr, cr, greedy_ref[part], actual))
            if survival:
                am, al = uncertainty_gain(progress_groups)
                # Display normalized ordinal effect separately from win probability.
                result.update(ending_ante_gain=am, ending_ante_gain_lcb=al, ending_ante_by_start={
                    k: dict(seed_groups=len(v), mean=uncertainty_gain(v)[0], lcb=uncertainty_gain(v)[1])
                    for k, v in progress_bands.items()
                })
            return result
        pp = ix(pref, part)
        cc = ix(controls, part)
        tt = ix(ties, part)
        with torch.no_grad():
            margin = diff(pref, pp)
            ds = margin - rp[pp]
            retention = lp(controls, cc, 1) - rc[cc] if len(cc) else torch.zeros(1, device=device)
            td = diff(ties, tt) - rt[tt] if len(tt) else torch.zeros(1, device=device)
        strata = {}
        for source in sorted({(pref[j][4], pref[j][5]) for j in pp}):
            keep = torch.tensor([(pref[j][4], pref[j][5]) == source for j in pp], device=device, dtype=torch.bool)
            strata["|".join(source)] = {
                "pairs": int(keep.sum()),
                "seed_groups": len({seed_group(roots[pref[j][0]]) for j in pp if (pref[j][4], pref[j][5]) == source}),
                "mean_shift": float(ds[keep].mean()),
                "accuracy": float((margin[keep] > 0).float().mean()),
                "baseline_accuracy": float((rp[pp][keep] > 0).float().mean()),
                "logistic_loss_change": float(
                    (torch.nn.functional.softplus(-margin[keep]) - torch.nn.functional.softplus(-rp[pp][keep])).mean()
                ),
            }
        result = {
            "pairs": len(pp),
            "mean_shift": float(ds.mean()),
            "preference_accuracy": float((margin > 0).float().mean()),
            "baseline_preference_accuracy": float((rp[pp] > 0).float().mean()),
            "logistic_loss": float(torch.nn.functional.softplus(-margin).mean()),
            "logistic_loss_change": float(
                (torch.nn.functional.softplus(-margin) - torch.nn.functional.softplus(-rp[pp])).mean()
            ),
            "strata": strata,
            "positive": float((ds > 0).float().mean()),
            "retention_rms": float(retention.square().mean().sqrt()),
            "tie_rms": float(td.square().mean().sqrt()),
        }
        if selection == "grouped":

            def seed_keys(rows, indices):
                return [seed_group(roots[rows[j][0]]) for j in indices]

            def rms(rows, indices, values):
                if not len(indices):
                    return 0.0
                means = grouped_means(seed_keys(rows, indices), values.square().cpu().tolist())
                return float(np.sqrt(np.mean(list(means.values()))))

            changes = torch.nn.functional.softplus(-margin) - torch.nn.functional.softplus(-rp[pp])
            result.update(
                grouped_logistic_loss_change=grouped_validation_change(
                    [(pref[j][4], pref[j][5]) for j in pp], seed_keys(pref, pp), changes.cpu().tolist()
                ),
                grouped_retention_rms=rms(controls, cc, retention),
                grouped_tie_rms=rms(ties, tt, td),
            )
        return result

    base_val = metrics("val")

    def actor_state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("terminal_win.")}

    # Zero change is the safe alternative. Nothing must be fitted solely
    # because the optimizer ran; negative validation utility cannot beat it.
    baseline_actor = actor_state() if selection == "grouped" else None
    best = (0.0, baseline_actor, 0, base_val) if selection == "grouped" else None
    first_epoch = 0
    resume_path = args.out.with_suffix(args.out.suffix + ".resume") if save else None
    identity = training_identity(data, roots, pref, ties, controls, args, metadata, device) if save else None
    if resume_path is not None and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved.get("identity") != identity:
            raise ValueError(f"training resume identity mismatch: {resume_path}")
        first_epoch = saved["completed_epochs"]
        if not 0 < first_epoch <= args.epochs:
            raise ValueError("invalid completed epoch in training resume")
        # Actor baseline/reference tensors above are always rebuilt from the
        # original checkpoint, not from the resumed student.
        model.load_state_dict(saved["current_state"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        best, base_val = saved["best"], saved["baseline_validation"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        print(json.dumps({"resumed_epochs": first_epoch, "epochs": args.epochs}), flush=True)
        del saved
    for epoch in range(first_epoch, args.epochs):
        chosen = np.array(
            [rng.choice(v) if uncertain else rng.choice(v, p=weights[v] / weights[v].sum()) for v in bygroup.values()]
        )
        for q in np.array_split(rng.permutation(chosen), max(1, (len(chosen) + 15) // 16)):
            c = rng.choice(ctl, size=min(32, len(ctl)), replace=False)
            t = rng.choice(neutral, size=min(16, len(neutral)), replace=False) if len(neutral) else []
            if uncertain:
                # KL-proximal policy improvement on the complete candidate
                # set. A zero posterior utility leaves the baseline intact;
                # no individual uncertain pair is an equality constraint.
                loss = torch.stack(
                    [
                        root_terminal_advantage(z, ref[j], latent[j][2]) if greedy_mode
                        else survival_utility_loss(z, ref[j], latent[j][2], progress[latent[j][0]][2])
                        if survival else relative_utility_loss(z, ref[j], latent[j][2])
                        if objective == "uncertainty-relative" else -(targets[j] * z.log_softmax(0)).sum()
                        for j, z in zip(q, root_logits(q), strict=True)
                    ]
                ).mean()
                loss += control_kl(lp(controls, c, 1), rc[c]).mean()
            else:
                la, lb = lp(pref, q, 1), lp(pref, q, 2)
                w = torch.tensor(weights[q], device=device, dtype=torch.float32)
                loss = preference_loss(lb - la, rp[q], w, objective) - 0.02 * (w * lb).sum() / w.sum()
                loss += 0.5 * (lp(controls, c, 1) - rc[c]).square().mean()
                if len(t):
                    loss += 0.25 * (diff(ties, t) - rt[t]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        val = metrics("val")
        if greedy_mode:
            quality = greedy_selection_quality(val)
        elif survival:
            quality = survival_selection_quality(val)
        elif uncertain:
            quality = val["gain_lcb"] - max(v["kl"] for v in val["control_families"].values())
        else:
            macro_change = validation_change(val, objective, selection)
            prefix = "grouped_" if selection == "grouped" else ""
            quality = -macro_change - 0.8 * val[prefix + "retention_rms"] - 0.4 * val[prefix + "tie_rms"]
        print(json.dumps({"epoch": epoch + 1, "validation": val, "quality": quality}), flush=True)
        if quality is not None and (best is None or quality > best[0]):
            best = (
                float(quality),
                actor_state(),
                epoch + 1,
                val,
            )
        if resume_path is not None:
            durable_save(
                {
                    "identity": identity,
                    "completed_epochs": epoch + 1,
                    "current_state": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "best": best,
                    "baseline_validation": base_val,
                    "numpy_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                },
                resume_path,
            )
    # Test was never inspected during epoch selection.
    current = model.state_dict()
    if greedy_mode and best[2] > 0:
        # Do not evaluate test greedy behavior until validation froze the epoch.
        for k, v in baseline_actor.items():
            current[k] = v.to(device)
        model.load_state_dict(current)
        greedy_ref["test"] = greedy_snapshot("test")
    for k, v in best[1].items():
        current[k] = v.to(device)
    model.load_state_dict(current)
    test = None if objective in ("uncertainty-relative", SURVIVAL_OBJECTIVE, GREEDY_OBJECTIVE) and best[2] == 0 else metrics("test")
    survival_held_gate = not survival or (test is not None and survival_selection_quality(test) is not None)
    greedy_held_gate = not greedy_mode or (test is not None and greedy_selection_quality(test) is not None)
    held_gate = survival_held_gate and greedy_held_gate
    if not save:
        print(
            json.dumps(
                {
                    "cpu_training_smoke": True,
                    "epoch": best[2],
                    "validation": best[3],
                    "test": test,
                    "checkpoint_written": False,
                }
            ),
            flush=True,
        )
        return
    ck = torch.load(args.start, map_location="cpu", weights_only=True)
    # A failed auxiliary held gate cannot leave an altered deployable actor.
    # Retain the original checkpoint exactly and record the attempted epoch.
    if held_gate:
        ck["model"] = best[1]
    if direct:
        ck["direct_scoring_contract"] = direct_checkpoint_contract(contract)
    ck["distill"] = {
        **metadata,
        "objective": objective,
        "selection": selection,
        "selected_baseline": best[2] == 0 or not held_gate,
        "epoch": best[2] if held_gate else 0,
        "baseline_validation": base_val,
        "validation": best[3],
        "test": test,
        "not_promoted": True,
        "requires_independent_fresh_gold_eval": True,
    }
    if greedy_mode:
        ck["distill"].update(actual_greedy_held_gate_passed=greedy_held_gate, attempted_epoch=best[2],
            greedy_scope="full sequential actor only; matched ranker deployment requires independent evaluation")
    if survival:
        ck["distill"].update(ending_ante_weight=SURVIVAL_WEIGHT, attempted_epoch=best[2],
            ending_ante_held_gate_passed=survival_held_gate,
            requires_matched_terminal_only_noninferiority=True)
    durable_save(ck, args.out)
    # Partial states have no `model` or config fields and are not loadable as
    # policy checkpoints. Remove resume state only after the final artifact
    # and its directory entry are durable.
    if resume_path is not None:
        resume_path.unlink()
        sync_directory(resume_path.parent)
    print(json.dumps(ck["distill"]), flush=True)


def selftest():
    win, lose = [True, 9], [False, 3]
    assert paired([lose] * 8, [win] * 8)[:3] == (8, 0, 8)
    assert paired([win] * 8, [lose] * 8)[:3] == (0, 8, 8)
    assert paired([lose] * 8, [lose] * 8)[3] == 0
    assert paired([lose] * 7 + [None], [win] * 8) is None
    assert paired([[True, 1.0, 2.0]] * 8, [win] * 8) is None
    blind = {"actions": [1, 2], "confirmation": [[win] * 8, [lose] * 8]}
    assert terminal("own_blind_teacher_weak", blind)[1] is None
    assert split({"script": "seed ABC deck b_red stake 8"}) == split({"script": "seed ABC deck b_black stake 8"})
    proof = Provenance.__new__(Provenance)
    proof.model, proof.native, proof.ranker = "m", "n", "r"
    proof.qualified = {"n"}
    proof.db = None
    prefix = "consumable_terminal_teacher-confirm:test"
    proof.runs = [(prefix, {"model": "m", "native": "n", "ranker": "r", "version": "1:cpu-fp32"})]
    seeds = list(range(100, 108))
    actions = [[71, []], [61, []]]
    vals = [[win] * 8, [lose] * 8]
    proof.cache = {
        prefix: {
            encode((1, a, w)): v for a, ys in zip(actions, vals, strict=True) for w, v in zip(seeds, ys, strict=True)
        }
    }
    assert (
        proof.label("consumable_terminal_teacher", {}, dict(root_index=1), actions, vals, seeds)
        == "verified:cpu-fp32:n"
    )
    assert (
        proof.label("consumable_terminal_teacher", {}, dict(root_index=1), actions, vals[::-1], seeds) == "unverified"
    )
    proof.runs[0][1]["native"] = "other"
    assert (
        proof.label("consumable_terminal_teacher", {}, dict(root_index=1), actions, vals, seeds)
        == "different_model_native_or_ranker"
    )
    # An older equal report must not mask a verified exact-wheel report.
    current = prefix + "-current"
    proof.runs.append((current, {"model": "m", "native": "n", "ranker": "r", "version": "1:cpu-fp32"}))
    proof.cache[current] = dict(proof.cache[prefix])
    assert (
        proof.label("consumable_terminal_teacher", {}, dict(root_index=1), actions, vals, seeds)
        == "verified:cpu-fp32:n"
    )
    conflict = prefix + "-conflict"
    proof.runs.append((conflict, dict(proof.runs[-1][1])))
    proof.cache[conflict] = dict(proof.cache[current])
    proof.cache[conflict][encode((1, actions[0], seeds[0]))] = lose
    assert (
        proof.label("consumable_terminal_teacher", {}, dict(root_index=1), actions, vals, seeds) == "ambiguous_journal"
    )
    for stem in ("voucher_terminal_teacher", "v8_relabel_teacher"):
        assert stem in STEMS and journal_prefix(stem, {}) == stem + "-confirm"
    # Prepared reports require the exact whole manifest and both complete
    # journals: neither qualified prior wheels nor prior wrapper labels count.
    stem = "chance_consumable_teacher"
    stages = PREPARED[stem]
    r = dict(deck="b_red", seed=1, script="seed ABC deck b_red stake 8", fingerprint=[1, 2])
    cs = [macro(*a) for a in actions]
    plan = dict(stages=stages, model_sha="m", ranker_sha="r", wheel_sha="n", roots=[dict(root=r, actions=actions)])
    digest = hashlib.sha256(encode(plan).encode()).hexdigest()
    v = f"prepared-1:cuda-bf16:64:2:2:{digest}:fixture"
    proof.runs, proof.cache = [], {}
    arms = {0: cs}
    for phase, stage in zip(("discovery", "confirm"), stages, strict=True):
        tasks = stage_tasks(arms, stage, 2)
        meta = dict(tasks=task_hash(tasks, [r]), model="m", ranker="r", native="n", method="grade", version=v)
        name = f"{stem}-{phase}:" + hashlib.sha256(encode(meta).encode()).hexdigest()[:20]
        proof.runs.append((name, meta))
        proof.cache[name] = {encode(t): win if t[1] == cs[0] else lose for t in tasks}
    report = json.loads(
        encode(
            dict(
                roots=[
                    dict(
                        root_index=0,
                        root=r,
                        actions=cs,
                        discovery=[[win] * 2, [lose] * 2],
                        seeds=worlds(0, stages[0], 2),
                        confirmation_actions=cs,
                        confirmation=[[win] * 2, [lose] * 2],
                        confirmation_seeds=worlds(0, stages[1], 2),
                    )
                ]
            )
        )
    )
    assert proof.prepared(stem, report, plan, digest)
    assert not proof.prepared(stem, report, plan, "changed-manifest")
    proof.qualified.add("old")
    assert not proof.prepared(stem, report, dict(plan, wheel_sha="old"), digest)
    name, meta = proof.runs[1]
    proof.runs[1] = (name, dict(meta, version=1))
    assert not proof.prepared(stem, report, plan, digest)
    proof.runs[1] = (name, dict(meta, tasks="different-order"))
    assert not proof.prepared(stem, report, plan, digest)
    proof.runs[1] = (name, dict(meta, native="old"))
    assert not proof.prepared(stem, report, plan, digest)
    proof.runs[1] = (name, meta)
    saved = proof.cache[name].pop(next(iter(proof.cache[name])))
    assert saved is not None and not proof.prepared(stem, report, plan, digest)
    assert all(s in STEMS and journal_prefix(s, {}) == s + "-confirm" for s in PREPARED)
    print("terminal evidence, paired signs, grouped split and strict journal provenance regression passed", flush=True)


def direct_label_receipt(proof):
    """Immutable V8 logical evidence receipt, independent of SQLite WAL layout."""
    if proof.native != CLEAN_NATIVE or proof.qualified != {CLEAN_NATIVE}:
        raise ValueError("direct label receipt requires exact corrected native")
    path = BASE / f"{CLEAN_STEM}.plan.json"
    report_path = BASE / f"{CLEAN_STEM}.json"
    plan, report = json.loads(path.read_text()), json.loads(report_path.read_text())
    digest = sha(path)
    check_plan_collisions(path, [e["root"] for e in plan["roots"]], PREPARED[CLEAN_STEM])
    clean_plan_source(plan, proof.model, proof.ranker, proof.native)
    rows = proof.prepared(CLEAN_STEM, report, plan, digest)
    if not rows or len(rows) != len(report["roots"]):
        raise ValueError("direct label receipt requires complete verified terminal report")
    runs = [
        (name, meta)
        for name, meta in proof.runs
        if name.startswith((f"{CLEAN_STEM}-discovery:", f"{CLEAN_STEM}-confirm:"))
    ]
    if len(runs) != 2:
        raise ValueError("direct label receipt has ambiguous generations")
    h = hashlib.sha256()
    for name, meta in sorted(runs):
        h.update(encode([name, meta]).encode())
        for task, result in sorted(proof.bank(name).items()):
            h.update(encode([task, result]).encode())
            h.update(b"\n")
    return dict(
        plan_sha=digest,
        report_sha=sha(report_path),
        logical_journal_sha=h.hexdigest(),
        source_manifest_sha=plan["source_manifest_sha"],
        source_sha=plan["source_sha"],
        native=CLEAN_NATIVE,
        roots=len(rows),
        stages=plan["stages"],
    )


def direct_training_contract(args, metadata):
    """The new wheel changes only the sidecar input; clean labels stay V8-proven.

    This is not a generic qualified-native bypass, or authorization to deploy
    a new tensor contract through the ordinary PPO candidate evaluator.
    """
    from computed import require_direct_native
    from own_curriculum import CLEAN_ACTOR

    direct = getattr(args, "direct_scoring", False)
    residual = getattr(args, "action_residual", False)
    if direct and residual:
        raise ValueError("choose exactly one research adapter")
    if not direct and not residual:
        if args.out.name.startswith(("clean_direct_", "clean_residual_")):
            raise ValueError("research adapter namespace requires its explicit mode")
        return metadata["native"]
    contract = RESIDUAL_CONTRACT if residual else DIRECT_CONTRACT
    if residual and getattr(args, "objective", None) != "uncertainty-relative":
        raise ValueError("action residual requires the predeclared uncertainty-relative objective")
    if metadata["native"] != DIRECT_NATIVE_SHA:
        raise ValueError("direct scoring requires exact V18 native")
    require_direct_native()
    if (
        metadata["model"] != CLEAN_ACTOR
        or args.qualified_native
        or (args.sources is not None and list(args.sources) != [CLEAN_STEM])
        or sha(Path("patches/antezero-direct-scoring-v16.patch")) != DIRECT_PATCH_SHA
    ):
        raise ValueError("direct scoring requires exact corrected native patch, own b25, and clean labels only")
    args.sources = [CLEAN_STEM]
    args.selection = "grouped"
    if args.run and (
        args.out.parent.resolve() != BASE.resolve()
        or not args.out.name.startswith("clean_residual_" if residual else "clean_direct_")
        or args.out.exists()
    ):
        raise ValueError("direct scoring candidate must have a new isolated research checkpoint")
    metadata.update(
        label_native=CLEAN_NATIVE,
        direct_scoring_contract=contract,
        direct_patch_sha=DIRECT_PATCH_SHA,
        direct_input_size=direct_checkpoint_contract(contract)["input_size"],
        training_parameters="zero-initialized direct adapter only; original b25 actor frozen",
    )
    return CLEAN_NATIVE


def main():
    selftest()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+")
    p.add_argument("--start", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, default=BASE / "own_unified_preferences.pt")
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--direct-scoring", action="store_true", help="unpublished V18 direct adapter tensor contract")
    p.add_argument("--action-residual", action="store_true", help="unpublished V18 shared action/pointer residual")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=7e-5)
    p.add_argument(
        "--objective",
        choices=("relative", "absolute", *UNCERTAINTY_OBJECTIVES),
        default="relative",
        help="Research objective: relative/absolute pair ranking or uncertainty-aware root utility",
    )
    p.add_argument(
        "--selection",
        choices=("legacy", "grouped"),
        default="legacy",
        help="Evaluate each source seed once and admit unchanged incumbent as epoch zero",
    )
    p.add_argument("--run", action="store_true", help="train; default CPU audit only")
    p.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="train on the selected device; CPU does not acquire the GPU lock",
    )
    p.add_argument(
        "--smoke-train",
        action="store_true",
        help="Run one tiny CPU optimizer/selection smoke; never save or promote weights",
    )
    p.add_argument(
        "--qualified-native",
        nargs="*",
        default=(),
        help="Additional native SHA-256 values explicitly qualified for matching action/obs/environment contracts; default exact wheel only",
    )
    args = p.parse_args()
    if args.objective in UNCERTAINTY_OBJECTIVES:
        args.selection = "grouped"
    if args.objective in (SURVIVAL_OBJECTIVE, GREEDY_OBJECTIVE) and (
        args.direct_scoring or args.action_residual or args.qualified_native
    ):
        raise ValueError("new terminal objective uses only exact current clean actor/native evidence")
    if args.run and args.smoke_train:
        raise ValueError("choose training or CPU smoke, not both")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    wheel = next(Path(sim.__file__).parent.glob("*.so"))
    metadata = {
        "model": sha(args.start),
        "native": sha(wheel),
        "actions": hashlib.sha256(encode(ACTIONS).encode()).hexdigest(),
    }
    if any(len(x) != 64 or any(c not in "0123456789abcdef" for c in x) for x in args.qualified_native):
        raise ValueError("qualified native values must be full SHA-256 hashes")
    label_native = direct_training_contract(args, metadata)
    contract = metadata.get("direct_scoring_contract")
    direct = contract in RESEARCH_CONTRACTS
    if (args.run or args.smoke_train) and known_clean_native(metadata["native"]):
        require_clean_native(metadata["native"])
    if (args.run or args.smoke_train) and known_clean_native(label_native):
        require_clean_native(label_native)
    if args.sources is None:
        args.sources = [CLEAN_STEM] if label_native == CLEAN_NATIVE else [s for s in STEMS if s not in CLEAN_STEMS]
    metadata["ranker"] = sha(BASE / "own_blind_ranker_extended_last.pt")
    metadata["qualified_native"] = list(args.qualified_native)
    metadata["audit_only"] = not args.run
    if args.run:
        metadata["training_device"] = args.device
    if args.objective == SURVIVAL_OBJECTIVE:
        metadata["ending_ante_auxiliary"] = dict(weight=SURVIVAL_WEIGHT, denominator=8,
            definition="both losses only, all paired worlds retained; ending ante is ordinal not cleared blinds")
    proof = Provenance(metadata["model"], label_native, metadata["ranker"], args.qualified_native)
    try:
        options = {"survival": True} if args.objective == SURVIVAL_OBJECTIVE else {}
        roots, pref, ties, controls, status, source_hashes = load(
            args.sources, proof, not args.run, args.objective in UNCERTAINTY_OBJECTIVES, **options
        )
        if direct:
            receipt = direct_label_receipt(proof)
            if receipt["report_sha"] != source_hashes.get(CLEAN_STEM):
                raise ValueError("clean terminal evidence changed during direct input load")
            metadata["direct_label_receipt"] = receipt
    finally:
        proof.close()
    if not roots:
        raise RuntimeError("no own labels/controls")
    native = Native(roots, args.slots)
    try:
        model, _ = load_policy(str(args.start), native.env.groups, "cpu")
        model = add_win_head(model, str(args.start)).eval()
        if label_native == CLEAN_NATIVE:
            model.float()
            model.eval_fp32 = True
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if contract == DIRECT_CONTRACT:
            native.computed = Buffers(native.core, native.n, direct=True)
        roots, data, pref, ties, controls = validate(native, model, roots, pref, ties, controls)
        if direct:
            sample = [(r[0], a) for r in pref[:8] for a in r[1:3]] + controls[:8]
            if not sample or not pref:
                raise RuntimeError("no replay-verified clean terminal choices for direct features")
            ids = np.asarray([i for i, _ in sample])
            arms = [a for _, a in sample]
            with torch.no_grad():
                before = logps(model, torch.device("cpu"), data, ids, arms)
                research_adapter(model, contract)
                after = logps(model, torch.device("cpu"), data, ids, arms)
            if not torch.equal(before, after):
                raise RuntimeError("zero direct-feature adapter changed initial actor choices")
    finally:
        native.close()
    counts = collections.Counter((split(roots[r[0]]), r[4], r[5]) for r in pref)
    metadata.update(
        preferences=len(pref),
        controls=len(controls),
        retained_ties=len(ties),
        by_source={"|".join(k): v for k, v in counts.items()},
        qualification=status,
        report_sha256=source_hashes,
        input_shapes=[list(x.shape[1:]) for x in data],
        verified_preferences=sum(r[5].startswith("verified:") for r in pref),
        reversed_preferences=sum(r[7] > r[6] for r in pref),
        source_groups={p: len({seed_group(r) for r in roots if split(r) == p}) for p in ("train", "val", "test")},
    )
    print(json.dumps(metadata), flush=True)
    if not args.run and pref:
        # Real own-data CPU forward/backward smoke without updating or saving.
        sample = pref[: min(4, len(pref))]
        ids = np.asarray([r[0] for r in sample])
        la = logps(model, torch.device("cpu"), data, ids, [r[1] for r in sample])
        lb = logps(model, torch.device("cpu"), data, ids, [r[2] for r in sample])
        loss = (
            (lb - la).square().mean()
            if args.objective in UNCERTAINTY_OBJECTIVES
            else torch.nn.functional.softplus(la - lb).mean()
        )
        loss.backward()
        grads = [q.grad for q in model.parameters() if q.grad is not None]
        assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)
        model.zero_grad()
        print(
            json.dumps(
                dict(
                    cpu_preference_smoke=len(sample),
                    loss=float(loss.detach()),
                    finite_grad_tensors=len(grads),
                    checkpoint_written=False,
                )
            ),
            flush=True,
        )
    if args.smoke_train:

        def limited(rows, n):
            return [r for part in ("train", "val", "test") for r in [x for x in rows if split(roots[x[0]]) == part][:n]]

        args.epochs = 1
        train(
            model,
            data,
            roots,
            limited(pref, 4),
            limited(ties, 3),
            limited(controls, 8),
            args,
            metadata,
            torch.device("cpu"),
            save=False,
        )
    if args.run:
        if not pref:
            raise RuntimeError("no exact-provenance terminal preferences; audit-only old labels are nominations")
        device = torch.device(args.device)
        if device.type == "cuda":
            cool()
            with gpu():
                train(model.to(device), data, roots, pref, ties, controls, args, metadata, device)
        else:
            model.eval_fp32 = True
            train(model, data, roots, pref, ties, controls, args, metadata, device)


if __name__ == "__main__":
    main()
