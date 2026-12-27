"""Strict recorded identity-reorder labels; never writes/edits original shards.

Only an actual complete native permutation, no auto-advance, next ordinary
move already legal, and a jointly verified original/edited native suffix may
produce a deletion. Retain the original source for actor training and shift
its next meaningful action label onto the certified pre-gate root.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import sha
from successor_mechanic_candidates import group

from barlo.eval import research_options

SCHEMA = "strict-identity-trace-v2"
LEDGER = Path("artifacts/imitate/seed_ledger.json")
BAD = ("illegal", "truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end")
RJ, RH = exact.JOKER_ACTION, exact.HAND_ACTION


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def canonical_lineage(ledger, seed):
    values = {bank.get("groups", {}).get(str(seed)) for bank in ledger["banks"].values()} - {None}
    if len(values) != 1:
        raise ValueError("unregistered or conflicting own source lineage")
    return values.pop()


def static_identity(row):
    n = int(np.count_nonzero(row[1:] >= 0))
    return int(row[0]) == RJ and n >= 2 and np.array_equal(row[1 : n + 1], np.arange(n)) and np.all(row[n + 1 :] == -1)


def eligible(row, next_row, mask, spec, count):
    """Necessary native evidence; ≥3 actions prevents sole-action auto-advance."""
    if next_row is None or not static_identity(row) or int(next_row[0]) in (RJ, RH):
        return False
    n = int(np.count_nonzero(row[1:] >= 0))
    lo, hi, bits = map(int, spec[exact.JOKER_SELECTOR])
    return bool(
        n == count
        and lo == hi == count
        and bits == (1 << count) - 1
        and mask[RJ]
        and mask.sum() >= 3
        and mask[int(next_row[0])]
    )


def gate_differences(buf):
    """All physical actor input fields equal; only explicit RJ gate may differ."""
    if any(not np.array_equal(buf[i][0], buf[i][1]) for i in (0, 1, 4)):
        raise ValueError("physical public state changed")
    mask = np.flatnonzero(buf[2][0] != buf[2][1])
    spec = np.unique(np.argwhere(buf[3][0] != buf[3][1])[:, 0])
    if set(mask) - {RJ} or set(spec) - {exact.JOKER_SELECTOR}:
        raise ValueError("non-reorder legal/selection mask changed")
    return bool(len(mask) or len(spec))


def exact_gate_delta(before, after):
    # Never strip another marker, physical reorder, draw, or ordinary action.
    return after == [*before, "dbg_reorder_identity"]


def replay_dump_equal(scripts):
    """Diagnostic physical/RNG equality before the final ordinary decision.

    Compare complete native game dumps; retain only a digest, never hidden
    observations/cards in the manifest or actor input.
    """
    pool = antezero_sim.StartPool()
    ids = [pool.add("\n".join(s) + "\n", [len(s) - 1])[0] for s in scripts]
    dumps = [json.loads(pool.state_json(i)) for i in ids]
    if dumps[0] != dumps[1]:
        raise ValueError("physical/RNG checkpoint differs")
    return hashlib.sha256(json.dumps(dumps[0], sort_keys=True).encode()).hexdigest()


def source_games(path, native, held_out, limit=None):
    """Select own training roots, balancing deck/outcome before proof when capped."""
    with np.load(path) as z:
        h = json.loads(str(z["head"]))
        sha_npz = sha(path)
        if h["native"] != native or h["stake"] != 8 or not valid_sha(h.get("model")):
            raise ValueError("source receipt differs")
        off = np.r_[0, np.cumsum(z["n"])]
        all_moves = z["moves"]
        drawn = z["drawn"]
        ix = z["index"]
        won = z["won"]
        ante = z["ante"]
        if all_moves.shape != (off[-1], exact.WIDTH + 1) or drawn.shape != (off[-1],):
            raise ValueError("bad source ABI")
        pools = collections.defaultdict(list)
        for i, index in enumerate(ix):
            if held_out(int(index)):
                continue
            seed = h["first"] + int(index)
            deck = DECKS[seed % 15]
            seq = all_moves[off[i] : off[i + 1]]
            if any(static_identity(row) for row in seq):
                pools[deck, bool(won[i])].append(
                    dict(
                        source_sha=sha_npz,
                        source_row=i,
                        index=int(index),
                        seed=seed,
                        deck=deck,
                        won=bool(won[i]),
                        terminal_ante=int(ante[i]),
                        moves=seq.copy(),
                        drawn=drawn[off[i] : off[i + 1]].copy(),
                    )
                )
    picked = []
    while pools and (limit is None or len(picked) < limit):
        for key in sorted(tuple(pools)):
            if limit is not None and len(picked) == limit:
                break
            picked.append(pools[key].pop(0))
            if not pools[key]:
                del pools[key]
    return h, sha_npz, picked


def prove(env, game, lineage):
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    both = np.ones(2, np.uint8)
    orig = np.array([1, 0], np.uint8)
    edited = np.array([0, 1], np.uint8)
    moves = game["moves"]
    stats = collections.Counter()
    removed = []
    script_lines = []
    proof = hashlib.sha256()
    for i in range(2):
        env.set_deck(i, game["deck"], 8)
    core.reset_active(np.asarray([game["seed"]] * 2, np.uint64), both, *buf)
    scripts = lambda: [s.splitlines() for s in core.recorded_scripts([0, 1])]  # noqa: E731
    expected = ["seed", lineage, "deck", game["deck"], "stake", "8"]
    if any(s[0].split() != expected for s in scripts()):
        raise ValueError("source lineage differs")

    def step(active, t):
        a, p = np.full(2, -1, np.int32), np.full((2, exact.WIDTH), -1, np.int32)
        for i in np.flatnonzero(active):
            a[i] = moves[t, 0]
            p[i] = moves[t, 1:]
            if not buf[2][i, a[i]]:
                raise ValueError("recorded action masked")
        info = core.step_active(a, p, active, *buf)
        enabled = active.astype(bool)
        if any(np.asarray(info[k])[enabled].any() for k in BAD) or info["approximate_rng_order"][enabled].any():
            raise ValueError("unsupported actual path")
        return info

    def paired(first, second=None):
        other = first if second is None else second
        for key in first:
            # Step count and rewards can differ solely because redundant
            # action cost was removed. All actual game step evidence stays exact.
            if key in ("steps", "reward"):
                continue
            a, b = np.asarray(first[key][0]), np.asarray(other[key][1])
            if not np.array_equal(a, b):
                raise ValueError("physical step info differs: " + key)
            proof.update(np.ascontiguousarray(a).view(np.uint8))
        stats["gate_only_differences"] += int(gate_differences(buf))
        for i in (0, 1, 4):
            proof.update(np.ascontiguousarray(buf[i][0]).view(np.uint8))

    gate_differences(buf)
    for t, row in enumerate(moves):
        if t == len(moves) - 1:
            preterminal = scripts()
        if static_identity(row):
            stats["candidate"] += 1
            nxt = moves[t + 1] if t + 1 < len(moves) else None
            c0 = int(np.count_nonzero(group(buf[0][0], "jokers")[:, 0]))
            if eligible(row, nxt, buf[2][0], buf[3][0], c0) and eligible(row, nxt, buf[2][1], buf[3][1], c0):
                before = scripts()[0]
                root_fps = core.policy_fingerprints(np.asarray([0, 1], np.int64), *buf)
                root_resources = buf[0][0, :48].copy()
                first = step(orig, t)
                after = scripts()[0]
                try:
                    gate_differences(buf)
                    safe = (
                        exact_gate_delta(before, after)
                        and np.array_equal(root_resources, buf[0][0, :48])
                        and not first["terminated"][0]
                        and all(
                            float(first[k][0]) == 0
                            for k in ("hand_score", "score", "blinds", "earned", "played_cards", "softlocks_avoided")
                        )
                        and not first["round_start"][0]
                        and int(first["actor_joker_count"][0]) == c0
                    )
                except ValueError:
                    safe = False
                if safe:
                    removed.append(
                        dict(
                            ordinal=t,
                            macro=row.tolist(),
                            next_ordinal=t + 1,
                            next_macro=nxt.tolist(),
                            root_fingerprint=list(map(int, root_fps[0])),
                            original_script_line=len(before),
                        )
                    )
                    script_lines.append(len(before))
                    stats["proposed_removed"] += 1
                    continue
                second = step(edited, t)
                paired(first, second)
                stats["retained_auto_or_physical"] += 1
                continue
            stats["retained_guard"] += 1
        info = step(both, t)
        paired(info)
        if info["terminated"].any() and t != len(moves) - 1:
            raise ValueError("premature terminal with unused source moves")
    if (
        not info["terminated"].all()
        or bool(info["won"][0]) != game["won"]
        or int(info["ante"][0]) != game["terminal_ante"]
    ):
        raise ValueError("terminal receipt differs")
    original, alternative = scripts()
    # More strict than stripping every debug marker: strip the EXACT marker
    # associated with each proved deletion, retaining all other gate markers.
    if [line for i, line in enumerate(original) if i not in set(script_lines)] != alternative:
        raise ValueError("complete physical/retained script differs")
    checkpoint = replay_dump_equal(preterminal) if removed else None
    ordinals = [r["ordinal"] for r in removed]
    receipt = {k: v for k, v in game.items() if k not in ("moves", "drawn")}
    receipt.update(
        lineage=lineage,
        source_split="train",
        original_steps=len(moves),
        original_moves_sha=digest(moves),
        original_drawn_sha=digest(game["drawn"]),
        deleted_ordinals=ordinals,
        deletions=removed,
        edited_steps=len(moves) - len(ordinals),
        edited_moves_sha=digest(np.delete(moves, ordinals, axis=0)),
        edited_drawn_sha=digest(np.delete(game["drawn"], ordinals)),
        scope="exact_recorded_trace_equivalent",
        joint_full_trace_sha=proof.hexdigest(),
        original_script_sha=digest(np.frombuffer("\n".join(original).encode(), np.uint8)),
        edited_script_sha=digest(np.frombuffer("\n".join(alternative).encode(), np.uint8)),
        preterminal_physical_rng_sha=checkpoint,
        stats=stats,
    )
    return receipt


def training_view(receipt, original, drawn, source_sha, lineage, held):
    """Explicit original-ordinal target replacement, no physical rewrite."""
    if (
        receipt["source_sha"] != source_sha
        or receipt["lineage"] != lineage
        or receipt["source_split"] != "train"
        or held
        or receipt["scope"] != "exact_recorded_trace_equivalent"
        or receipt["original_steps"] != len(original)
        or receipt["original_moves_sha"] != digest(original)
        or receipt["original_drawn_sha"] != digest(drawn)
        or not receipt["preterminal_physical_rng_sha"]
    ):
        raise ValueError("source/trace receipt differs")
    labels = {}
    removed = []
    for d in receipt["deletions"]:
        t, u = d["ordinal"], d["next_ordinal"]
        if (
            not 0 <= t < u < len(original)
            or u != t + 1
            or t in labels
            or u in labels
            or not static_identity(original[t])
            or int(original[u, 0]) in (RJ, RH)
        ):
            raise ValueError("bad/overlapping identity witness")
        if original[t].tolist() != d["macro"] or original[u].tolist() != d["next_macro"]:
            raise ValueError("source macro witness mismatch")
        labels[t] = original[u].copy()
        labels[u] = None
        removed.append(t)
    if (
        removed != receipt["deleted_ordinals"]
        or len(original) - len(removed) != receipt["edited_steps"]
        or digest(np.delete(original, removed, axis=0)) != receipt["edited_moves_sha"]
        or digest(np.delete(drawn, removed)) != receipt["edited_drawn_sha"]
    ):
        raise ValueError("bad shortened source receipt")
    return labels


class CleanViews:
    """Explicit, fail-closed view of authenticated source tapes and label ordinals.

    Original NPZs remain immutable. A qualified shop tape can shorten actual replay; held rows never change.
    """

    def __init__(self, paths, *, native, ledger_path=LEDGER):
        self.hashes, self.records, self.heads, self.consumed = [], {}, {}, set()
        self.ledger = None
        self.shop_records, self.shop_consumed = {}, set()
        self.policy_records, self.policy_consumed, self.shop_removed = {}, set(), {}
        if not paths:
            return
        self.ledger = json.loads(ledger_path.read_text())
        for path in paths:
            raw = Path(path).read_bytes()
            stamp = hashlib.sha256(raw).hexdigest()
            if stamp in self.hashes:
                raise ValueError("duplicate clean manifest")
            m = json.loads(raw)
            if m.get("schema") == "strict-counterfactual-policy-view-v1":
                from policy_corrections import records

                for row in records(m, native, self.ledger):
                    key = row["source_sha"], row["source_index"], row["source_step"]
                    if key in self.policy_records:
                        raise ValueError("duplicate counterfactual policy root")
                    self.policy_records[key] = row
                self.hashes.append(stamp)
                continue
            if m.get("schema") == "strict-shop-tape-deletion-v1":
                self._add_shop(m, native)
                self.hashes.append(stamp)
                continue
            if (
                m.get("schema") != SCHEMA
                or m.get("scope") != "original_source_label_view_only"
                or m.get("proof_native") != native
                or m.get("source_native") != native
                or not valid_sha(m.get("ledger_sha"))
            ):
                raise ValueError("unqualified clean manifest schema/native")
            self.hashes.append(stamp)
            for source, head in m["source_heads"].items():
                if (
                    not valid_sha(source)
                    or head.get("native") != native
                    or head.get("stake") != 8
                    or not valid_sha(head.get("model"))
                ):
                    raise ValueError("invalid clean source receipt")
                if source in self.heads and self.heads[source] != head:
                    raise ValueError("conflicting clean source headers")
                self.heads[source] = head
            for row in m["verified_deletions"]:
                source = row["source_sha"]
                head = self.heads.get(source)
                if head is None or any(
                    not valid_sha(row.get(k))
                    for k in (
                        "original_moves_sha",
                        "original_drawn_sha",
                        "edited_moves_sha",
                        "edited_drawn_sha",
                        "joint_full_trace_sha",
                        "original_script_sha",
                        "edited_script_sha",
                        "preterminal_physical_rng_sha",
                    )
                ):
                    raise ValueError("invalid clean full-trace receipt")
                if (
                    row["seed"] != head["first"] + row["index"]
                    or not 0 <= row["index"] < head["games"]
                    or row["deck"] != DECKS[row["seed"] % len(DECKS)]
                    or row["lineage"] != canonical_lineage(self.ledger, row["seed"])
                ):
                    raise ValueError("clean source lineage differs")
                key = source, row["index"]
                if key in self.records:
                    raise ValueError("multiple clean receipts for same source game require joint proof")
                self.records[key] = row
        self.hashes.sort()

    def _add_shop(self, manifest, native):
        """Use only completed, immutable, actual paired shop replay receipts."""
        counts = manifest["counts"]
        if (
            manifest["native"] != native
            or not valid_sha(manifest["model"])
            or counts["complete_source_games"] + counts.get("withheld", 0) != manifest["selected_games"]
            or counts["fully_verified_deletion"] != len(manifest["games"])
        ):
            raise ValueError("unqualified or partial shop tape manifest")
        for source, value in manifest["source_files"].items():
            head = value["head"]
            if (
                not valid_sha(source)
                or head.get("native") != native
                or head.get("stake") != 8
                or head.get("model") != manifest["model"]
            ):
                raise ValueError("invalid shop source header")
            if source in self.heads and self.heads[source] != head:
                raise ValueError("conflicting shop source header")
            self.heads[source] = head
        for row in manifest["games"]:
            source, index = row["source_sha"], row["index"]
            head = self.heads[source]
            key = source, index
            if (
                source not in manifest["source_files"]
                or key in self.shop_records
                or row["scope"] != "exact_shop_exit_and_full_suffix_replay"
                or row["seed"] != head["first"] + index
                or not 0 <= index < head["games"]
                or row["deck"] != DECKS[row["seed"] % len(DECKS)]
                or row["lineage"] != canonical_lineage(self.ledger, row["seed"])
                or not all(
                    valid_sha(row.get(k))
                    for k in (
                        "original_moves_sha",
                        "edited_moves_sha",
                        "edited_shop_exit_sha",
                        "preterminal_sha",
                        "original_script_sha",
                        "edited_script_sha",
                        "suffix_trace_sha",
                    )
                )
            ):
                raise ValueError("invalid or duplicate shop tape receipt")
            self.shop_records[key] = row

    def policy_source(self, path, z, held, original, labels, fingerprints):
        """Keep the original counterfactual root and value; only policy weight changes."""
        from policy_corrections import row_view

        if not self.policy_records:
            return {}
        source = sha(path)
        wanted = collections.defaultdict(list)
        for (f, i, step), r in self.policy_records.items():
            if f == source:
                wanted[i].append(r)
        if not wanted:
            return {}
        if "good" in z:
            raise ValueError("policy correction must use own source")
        offsets = np.r_[0, np.cumsum(z["n"])]
        values = {}
        for i, index in enumerate(z["index"]):
            for row in wanted[int(index)]:
                key = source, int(index), row["source_step"]
                if key in self.policy_consumed:
                    raise ValueError("counterfactual source row loaded twice")
                t, value = row_view(row, z, i, int(offsets[i]), bool(held[i]), original)
                if t in labels:
                    # If exact identity cleanup moved this action to the previous
                    # gate, keep the actual root for value and suppress the duplicate
                    # identity instead. Never move a counterfactual across a gate.
                    if (
                        labels[t] is not None
                        or not np.array_equal(labels.get(t - 1), original[t])
                        or t - 1 not in fingerprints
                    ):
                        raise ValueError("counterfactual conflicts with a nonidentity label")
                    labels[t - 1] = None
                    del labels[t], fingerprints[t - 1]
                values[t] = value
                self.policy_consumed.add(key)
        return values

    def remap_policy(self, path, policy):
        removed = self.shop_removed.get(sha(path)) if policy else None
        if removed is None:
            return policy
        return {t - int(np.searchsorted(removed, t)): r for t, r in policy.items()}

    def shorten(self, path, z, held, original, labels, fingerprints, policy_keys=()):
        """Replay edited tapes, recomputing every retained observation. Never alter source arrays.

        Identity labels beyond unchanged shop exit are remapped by original
        ordinal; a touching interval conservatively retains that shop's tape.
        The existing stream fingerprint/legality checks still run after remap.
        """
        from successor_mechanic_candidates import family

        lengths = z["n"].copy()
        if not self.shop_records:
            return original, lengths, labels, fingerprints
        source = sha(path)
        selected = {i: row for (s, i), row in self.shop_records.items() if s == source}
        if not selected:
            return original, lengths, labels, fingerprints
        if "good" in z or json.loads(str(z["head"])) != self.heads[source]:
            raise ValueError("shop source header/type changed")
        offsets = np.r_[0, np.cumsum(lengths)]
        remove = []
        for i, index in enumerate(z["index"]):
            index = int(index)
            if index not in selected:
                continue
            key, row = (source, index), selected[index]
            at, end = map(int, offsets[i : i + 2])
            tape = original[at:end]
            if (
                key in self.shop_consumed
                or held[i]
                or row["source_row"] != i
                or bool(z["won"][i]) != row["won"]
                or int(z["ante"][i]) != row["terminal_ante"]
                or row["original_steps"] != len(tape)
                or digest(tape) != row["original_moves_sha"]
            ):
                raise ValueError("shop tape source row/split differs")
            a, b = row["deleted_ordinals"]
            c = row["shop_exit_ordinal"]
            if not 0 <= a < b - 1 < c - 1 < len(tape) - 1:
                raise ValueError("bad shop interval")
            verbs = [family(exact.CANONICAL_ACTIONS[int(r[0])]) for r in tape[a : c + 1]]
            if (
                verbs[0] != "BUY"
                or verbs[b - a] not in ("SELL_JOKER", "SELL_CONS")
                or verbs[-1] != "END_SHOP"
                or any(
                    v not in ("BUY", "OPEN", "PICK", "REDEEM", "SELL_JOKER", "SELL_CONS", "REROLL", "SKIP_PACK")
                    for v in verbs[:-1]
                )
                or np.any(tape[a:c, 1:] >= 0)
            ):
                raise ValueError("shop tape physical macro witness differs")
            edited = np.delete(tape, [a, b], axis=0)
            if len(edited) != row["edited_steps"] or digest(edited) != row["edited_moves_sha"]:
                raise ValueError("edited shop tape receipt differs")
            self.shop_consumed.add(key)
            if any(at + a - 1 <= t <= at + c for t in (*labels, *policy_keys)):
                continue  # no unverified joint proof over a changed identity root
            remove.extend((at + a, at + b))
            lengths[i] -= 2
        if not remove:
            return original, lengths, labels, fingerprints
        removed = np.asarray(remove, np.int64)
        self.shop_removed[source] = removed
        assert np.all(np.diff(removed) > 0)

        def remap(values):
            return {t - int(np.searchsorted(removed, t)): v for t, v in values.items()}

        return np.delete(original, removed, axis=0), lengths, remap(labels), remap(fingerprints)

    def for_source(self, path, z, held):
        if not self.records:
            return {}, {}
        source = sha(path)
        wanted = {k[1]: r for k, r in self.records.items() if k[0] == source}
        if not wanted:
            return {}, {}
        h = json.loads(str(z["head"]))
        if h != self.heads[source] or "good" in z:
            raise ValueError("clean source header/type changed")
        moves, drawn, indices = z["moves"], z["drawn"], z["index"]
        off = np.r_[0, np.cumsum(z["n"])]
        labels, fingerprints = {}, {}
        for i, index in enumerate(indices):
            index = int(index)
            if index not in wanted:
                continue
            key = source, index
            row = wanted[index]
            if (
                key in self.consumed
                or row["source_row"] != i
                or bool(z["won"][i]) != row["won"]
                or int(z["ante"][i]) != row["terminal_ante"]
            ):
                raise ValueError("clean source row differs or was loaded twice")
            at, end = int(off[i]), int(off[i + 1])
            view = training_view(
                row, moves[at:end], drawn[at:end], source, canonical_lineage(self.ledger, row["seed"]), bool(held[i])
            )
            for t, target in view.items():
                if at + t in labels:
                    raise ValueError("overlapping clean source label ordinals")
                labels[at + t] = target
            for d in row["deletions"]:
                fp = d["root_fingerprint"]
                if len(fp) != 2 or any(type(v) is not int or not 0 <= v < 1 << 64 for v in fp):
                    raise ValueError("invalid clean root fingerprint")
                fingerprints[at + d["ordinal"]] = tuple(fp)
            self.consumed.add(key)
        return labels, fingerprints

    def finish(self):
        if (
            self.policy_consumed != set(self.policy_records)
            or self.shop_consumed != set(self.shop_records)
            or self.consumed != set(self.records)
        ):
            raise ValueError("one or more clean source receipts not in loaded corpus")


def main():
    from train_games import held_out

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="new manifest (never a rewritten shard)")
    parser.add_argument("--limit", type=int, help="bounded deck/outcome-balanced proof sample")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("proof limit must be positive")
    if args.out.exists() or any(args.out.resolve() == p.resolve() for p in args.shards):
        raise ValueError("clean manifest must be a new separate file")
    native = exact.native_binary_sha(antezero_sim)
    ledger = json.loads(LEDGER.read_text())
    env = BalatroVecEnv(2, threads=1, **exact.exact_options({**research_options(), "record": True}))
    receipts, stats, refused, heads, seeds = [], collections.Counter(), [], {}, set()
    games_count = 0
    try:
        for shard in args.shards:
            limit = None if args.limit is None else args.limit - games_count
            if limit == 0:
                break
            head, source, games = source_games(shard, native, held_out, limit)
            if source in heads:
                raise ValueError("duplicate source shard")
            heads[source] = head
            for game in games:
                if game["seed"] in seeds:
                    raise ValueError("duplicate source seed")
                seeds.add(game["seed"])
                games_count += 1
                lineage = canonical_lineage(ledger, game["seed"])
                try:
                    row = prove(env, game, lineage)
                    stats.update(row["stats"])
                    stats["verified_games"] += 1
                    if row["deleted_ordinals"]:
                        training_view(row, game["moves"], game["drawn"], source, lineage, False)
                        receipts.append(row)
                except (ValueError, exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    refused.append(dict(seed=game["seed"], reason=str(e)))
                    stats["withheld_games"] += 1
        data = dict(
            schema=SCHEMA,
            scope="original_source_label_view_only",
            source_native=native,
            proof_native=native,
            source_heads=heads,
            ledger_sha=sha(LEDGER),
            games=games_count,
            counts=stats,
            verified_deletions=receipts,
            withheld=refused,
        )
        with args.out.open("x") as f:
            json.dump(data, f)
        print(
            json.dumps(
                dict(
                    output=str(args.out),
                    games=games_count,
                    counts=stats,
                    withheld=refused,
                    deletion_games=len(receipts),
                    removed=sum(len(r["deleted_ordinals"]) for r in receipts),
                ),
                sort_keys=True,
            ),
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
