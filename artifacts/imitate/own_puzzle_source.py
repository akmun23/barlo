"""Convert reserved own-game trajectories to matched, replayed puzzle positions.

A cleared blind is a sampling opportunity, NOT an action target. label_batch
must still independently test alternatives with the selected current policy.
This converter never reserves seeds, invents labels, or uses held/dev runs.
"""
import argparse
import collections
import gzip
import json
from hashlib import blake2b
from pathlib import Path

import antezero_sim
import label_batch as lb
import numpy as np
import puzzle_bank as bank
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import sha
from seed_ledger import load, portable_path
from selfplay_own import atomic
from short_contract import SOURCE_SCHEMA, check_header, check_source
from successor_mechanic_candidates import family

from barlo.eval import research_options

NAMES = exact.CANONICAL_ACTIONS
PHASE = {phase: kind for kind, phases in lb.PHASES.items() for phase in phases}
RARE_ACTIONS = {NAMES.index("PLAY_FLUSH_FIVE"): "c_eris",
                NAMES.index("PLAY_FLUSH_HOUSE"): "c_ceres",
                NAMES.index("PLAY_FIVE_OF_A_KIND"): "c_planet_x"}
RARE_MANDATORY = {"c_eris", "c_planet_x"}


def original_hold(index):
    """Preserve own-game experiment's deck-balanced holdout, never a new training root."""
    return index // len(DECKS) % 20 == 0


def reserved_groups(head, name, ledger):
    """Only output banks with the complete original seed range pre-reserved."""
    entry = ledger["banks"].get(name)
    if entry is None or type(head["first"]) is not int or type(head["games"]) is not int or head["first"] < 0 or head["games"] <= 0 or len(entry["seeds"]) != head["games"]:
        raise ValueError("unregistered own source range: require explicit canonical-lineage audit/reservation")
    seeds = set(range(head["first"], head["first"] + head["games"]))
    if set(entry["seeds"]) != seeds:
        raise ValueError("unregistered own source range: require explicit canonical-lineage audit/reservation")
    groups = entry["groups"]
    if set(map(int, groups)) != seeds or len(set(groups.values())) != len(seeds):
        raise ValueError("incomplete or duplicate canonical seed lineage")
    if seeds.intersection(ledger["history"]) or set(groups.values()).intersection(ledger["lineages"]):
        raise ValueError("source overlaps historical training/held lineage")
    for run in ledger["runs"].values():
        lo, hi = run["seed_range"]
        if (head["first"] < hi and lo < head["first"] + head["games"]
                or seeds.intersection(run["bank_seeds"]) or set(groups.values()).intersection(run["groups"].values())):
            raise ValueError("source overlaps reserved training/evaluation run")
    for other, value in ledger["banks"].items():
        if other != name and (seeds.intersection(value["seeds"]) or set(groups.values()).intersection(value["groups"].values())):
            raise ValueError("source overlaps another reserved bank")
    return groups


def priority(lineage, step):
    return int.from_bytes(blake2b(f"{lineage}:{step}".encode(), digest_size=8).digest(), "big")


def matched_controls(roots, quota):
    """Same deck × native ante × action family, equal lost/won, one per lineage/cell."""
    buckets = collections.defaultdict(dict)
    for root in roots:
        cell = root["deck"], root["ante"], root["source_family"], root["source_won"]
        key = root["lineage"]
        old = buckets[cell].get(key)
        if old is None or priority(key, root["source_step"]) < priority(key, old["source_step"]):
            buckets[cell][key] = root
    result, report = [], {}
    for deck, ante, action in sorted({c[:3] for c in buckets}):
        arms = [list(buckets.get((deck, ante, action, won), {}).values()) for won in (False, True)]
        count = min(quota, *(len(a) for a in arms))
        report[f"{deck}|{ante}|{action}"] = dict(lost=len(arms[0]), won=len(arms[1]), matched=count)
        for arm in arms:
            result.extend(sorted(arm, key=lambda r: priority(r["lineage"], r["source_step"]))[:count])
    return result, report


def select_corpus_games(entries, per_deck):
    """Global deck/outcome balance with terminal-ante mix; inherited held roots excluded."""
    grouped = collections.defaultdict(list)
    for entry in entries:
        shard, row, index, seed, won, ante = entry
        if not original_hold(index):
            grouped[(seed % len(DECKS), bool(won), ante)].append(entry)
    for d in range(len(DECKS)):
        for w in (False, True):
            available = {ante: v for (deck, outcome, ante), v in grouped.items() if deck == d and outcome == w}
            order = []
            # Long losing trajectories contain early AND late decisions. Start
            # with the latest loss, then the earliest, then maximize distance
            # to represented terminal antes rather than taking the lowest N.
            while available.keys() - set(order):
                remaining = available.keys() - set(order)
                ante = max(remaining, key=lambda a: (min(abs(a - x) for x in order) if order else 0, a))
                order.append(ante)
            cols = [sorted(available[a], key=lambda e: priority(str(e[3]), 0), reverse=True) for a in order]
            picked = 0
            while any(cols) and picked < per_deck:
                for col in cols:
                    if col and picked < per_deck:
                        picked += 1
                        yield col.pop()


def corpus_manifest(paths, receipt, source_model):
    """Read metadata, immutable digests and complete contiguous requested ranges."""
    files, entries = [], []
    expected = dict(native=receipt["native"], stake=8, model=sha(source_model))
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            check_header(head, expected)
            if head.get("voters") or head.get("finish"):
                raise ValueError("source behavior is not a single own policy")
            index, won, ante, n = (z[k] for k in ("index", "won", "ante", "n"))
            if (not len(index) or len(set(index)) != len(index) or any(np.asarray(v).shape != index.shape for v in (won, ante, n))
                    or not np.issubdtype(index.dtype, np.integer) or index.min() < 0 or index.max() >= head["games"]
                    or np.any(n <= 0) or not np.isin(won, (0, 1)).all()):
                raise ValueError("malformed own source trajectory archive")
            files.append(dict(path=portable_path(path), sha=sha(path), head=head, completed=len(index)))
            entries.extend((len(files)-1, i, int(idx), head["first"]+int(idx), bool(w), int(a))
                           for i, (idx, w, a) in enumerate(zip(index, won, ante, strict=True)))
    spans = sorted((f["head"]["first"], f["head"]["games"]) for f in files)
    if not spans or any(n <= 0 for _, n in spans) or any(a+n != b for (a,n), (b,_) in zip(spans, spans[1:])):
        raise ValueError("source shards must have contiguous nonoverlapping requested ranges")
    head = dict(expected, first=spans[0][0], games=sum(n for _, n in spans))
    return head, files, entries


def rare_declarations(files, entries):
    """Read only source action identities; never infer a hidden hand/card."""
    by_shard = collections.defaultdict(dict)
    for entry in entries:
        shard, row, index, seed, _, _ = entry
        if not original_hold(index):
            by_shard[shard][row] = seed
    found = collections.defaultdict(set)
    for shard, receipt in enumerate(files):
        path = Path(receipt["path"])
        if sha(path) != receipt["sha"]:
            raise ValueError("source shard changed during rare scan")
        with np.load(path, allow_pickle=False) as z:
            actions, ends = z["moves"][:, 0], np.cumsum(z["n"])
            rare = np.flatnonzero(np.isin(actions, tuple(RARE_ACTIONS)))
            for step, row in zip(rare, np.searchsorted(ends, rare, side="right"), strict=True):
                seed = by_shard[shard].get(int(row))
                if seed is not None:
                    found[seed].add(RARE_ACTIONS[int(actions[step])])
    return found


def rare_source_games(entries, declarations):
    """All scarce Eris/X trajectories and one Ceres game per available deck/outcome.

    Among Ceres choices favor the least covered terminal ante, then a late ante.
    This is only an opportunity source, never a successful-action label.
    """
    eligible = [e for e in entries if not original_hold(e[2]) and e[3] in declarations]
    chosen = {e[3]: e for e in eligible if declarations[e[3]] & RARE_MANDATORY}
    cells = collections.defaultdict(list)
    for e in eligible:
        if "c_ceres" in declarations[e[3]]:
            cells[e[3] % len(DECKS), e[4]].append(e)
    covered = collections.Counter()
    for (_, won), options in sorted(cells.items()):
        best = min(options, key=lambda e: (covered[won, e[5]], -e[5], priority(str(e[3]), 0)))
        covered[won, best[5]] += 1
        chosen[best[3]] = best
    return list(chosen.values())


def rare_opportunities(obs, mask, action, planets):
    """Actual declared hand and visible matching Planet buy/pick/use/sell opportunities.

    Keys distinguish affordable/legal opportunity changes from mere availability.
    No alternative is selected here, and a face-down card is never inferred.
    """
    if not planets and action not in RARE_ACTIONS:
        return []
    items = set()
    if action in RARE_ACTIONS:
        items.add(("declared", RARE_ACTIONS[action], -1, True))
    phase = int(obs[:10].argmax())
    zones = [("consumables", ("USE_CONS", "SELL_CONS"))]
    if phase == 3:
        zones.append(("shop", ("BUY", "BUY_USE")))
    elif PHASE.get(phase) == "pack":
        zones.append(("pack", ("PICK",)))
    for zone, verbs in zones:
        for slot, item, _ in bank.shown(obs, zone):
            if item in planets:
                legal = any(mask[NAMES.index(f"{verb}_{slot}")] for verb in verbs)
                items.add((zone, item, slot, bool(legal)))
    return sorted(items)


def merge_rare(matched, roots):
    """Distinct lineage/fingerprint only; rare roots need no matched control."""
    merged = {(r["lineage"], tuple(r["fingerprint"])): dict(r) for r in matched}
    for r in roots:
        if not r.get("source_rare"):
            continue
        key = r["lineage"], tuple(r["fingerprint"])
        previous = merged.setdefault(key, dict(r))
        previous["source_rare"] = sorted(set(previous.get("source_rare", ())) | set(r["source_rare"]))
        previous["cells"] = sorted(set(previous["cells"]) | set(r["cells"]))
    return list(merged.values())


def failure_suffix_start(actions):
    """Cheap conservative lower bound: last explicit blind boundary only.

    Automatic select/cashout can make the true failed round start later;
    native clear/round proof below, not this raw action heuristic, defines it.
    """
    boundaries = {NAMES.index("SELECT_BLIND"), NAMES.index("CASH_OUT")}
    return max((i for i, action in enumerate(actions) if action in boundaries), default=-1) + 1


def merge_failure(game, roots):
    """Add latest failed-blind roots without changing existing source choices."""
    known = {tuple(r["fingerprint"]): r for r in game["decisions"]}
    counts = collections.Counter()
    for root in roots:
        key = tuple(root["fingerprint"])
        previous = known.get(key)
        if previous is None:
            clean = {k: v for k, v in root.items() if k not in ("seed", "deck", "lineage")}
            game["decisions"].append(clean)
            known[key] = clean
            counts["added"] += 1
        elif previous["source_step"] == root["source_step"]:
            # The same archived root (e.g. rare final play) gains an occurrence
            # tag, but its original action and provenance remain unchanged.
            if not previous.get("source_failure_adjacent"):
                previous.update({k: v for k, v in root.items() if k.startswith("source_failure")})
                previous["cells"] = sorted(set(previous["cells"]) | set(root["cells"]))
                counts["tagged_existing"] += 1
        else:
            # Observable no-op repeats must not turn a different archived
            # source step into a falsely attributed failure witness.
            counts["duplicate_other_step"] += 1
    return counts


def replay(env, seed, deck, lineage, moves, won, terminal_ante, planets=(), *, normal=True, failure=False):
    """Exact source execution; no prefix is retained if its whole game is unqualified."""
    core, seen = env._core, exact.Buffers(env._core, 1)
    buf = env._obs, env._sel, env._masks, env._specs, env._hctx
    live = np.ones(1, np.uint8)
    env.set_deck(0, deck, 8)
    core.reset_active(np.array([seed], np.uint64), live, *buf)
    name = core.recorded_scripts([0])[0].splitlines()[0].split()
    if name != ["seed", lineage, "deck", deck, "stake", "8"]:
        raise ValueError("native lineage differs from reserved source")
    nominated, rare_seen = set(), set()
    if failure and (won or normal or planets):
        raise ValueError("failure replay is an exclusive losing-source mode")
    suffix = failure_suffix_start(moves[:, 0]) if failure else 0
    roots, clear, terminal, script = [], [], None, ""
    failure_withheld = 0
    for step, move in enumerate(moves):
        a, picks = move[:1].astype(np.int32), move[1:].astype(np.int32)[None, :]
        if not buf[2][0, a[0]]:
            raise ValueError("recorded action no longer legal")
        phase = int(buf[0][0, :10].argmax())
        verb = family(NAMES[a[0]])
        cell = int(buf[0][0, 10]), int(buf[0][0, 11]), verb
        # Do not rely on explicit actor CASH_OUT: native auto-advances some
        # cashouts. The later actual info.blinds proof filters every nominee.
        rare = []
        if not failure and phase in PHASE:
            for role, item, slot, legal in rare_opportunities(buf[0][0], buf[2][0], int(a[0]), planets):
                key = (cell[0], cell[1], role, item, slot, legal, verb)
                if role == "declared" or key not in rare_seen:
                    rare.append((key, f"rare {role}:{item}@{cell[0]}"))
        failing_choice = failure and step >= suffix and phase == 1 and verb in ("PLAY", "DISCARD")
        if phase in PHASE and ((normal and cell not in nominated) or rare or failing_choice):
            try:
                packet = seen.rows(live, np.array([0], np.int64))
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
                if not failure:
                    raise
                failure_withheld += 1
                packet = None
            if packet is not None:
                disposition = exact.decision_disposition(buf[2], buf[3], buf[4], packet.zone_counts, a, picks)[0]
                if disposition in ("action-choice", "pointer-choice"):
                    nominated.add(cell)
                    rare_seen.update(key for key, _ in rare)
                    rare_tags = sorted({tag for _, tag in rare})
                    script = core.recorded_scripts([0])[0]
                    fp = core.policy_fingerprints(np.array([0], np.int64), *buf)[0]
                    row = lb.root_at(buf, a, picks, packet, fp, 0)
                    roots.append(dict(row, deck=deck, seed=seed, lineage=lineage, source_won=bool(won),
                                      source_terminal_ante=int(terminal_ante), source_family=verb, source_step=step,
                                      cells=sorted(bank.cells(buf[0][0], deck) | set(rare_tags)), source_rare=rare_tags,
                                      length=len(script), script_prefix=script))
                    if failure:
                        roots[-1]["source_failure_round"] = cell[1]
                        del roots[:-3]  # most recent branching choices, not arbitrary terminal actions
        info = core.step_active(a, picks, live, *buf)
        if info["dead_end"][0]:
            raise ValueError("source game dead-end")
        if roots and roots[-1]["source_step"] == step and int(a[0]) in RARE_ACTIONS:
            actual = int(info["hand_played"][0])
            roots[-1]["source_rare_actual_hand"] = exact.NATIVE_HAND_NAMES[actual] if actual >= 0 else None
        if info["blinds"][0] > 0:
            clear.append(step)
            if failure:
                roots.clear()  # a genuine clear disproves a failed-blind witness
        terminal = exact.successor_terminal_status(info, live)
        if terminal and step != len(moves) - 1:
            raise ValueError("source replay ended early")
    if terminal != [(0, [bool(won), int(terminal_ante)])]:
        raise ValueError("source replay outcome differs")
    final = core.recorded_scripts([0])[0]
    if failure and (phase != 1 or info["blinds"][0] > 0):
        return dict(seed=seed, deck=deck, pursued=False, script=final, failure_withheld=failure_withheld), []
    kept = []
    for row in roots:
        if not final.startswith(row.pop("script_prefix")):
            raise ValueError("source replay changed its past")
        later = next((t for t in clear if t >= row["source_step"]), None)
        if failure:
            if later is not None or row["source_failure_round"] != int(info["round"][0]):
                raise ValueError("failure-adjacent root is not in the actual final failed blind")
            row.update(source_clear_step=None, source_failure_adjacent=True, source_failure_step=len(moves)-1,
                       source_failure_distance=len(moves)-1-row["source_step"])
            row["cells"].append(f"failure-adjacent {row['source_family']}:{deck}@{row['ante']}")
            kept.append(row)
            continue
        if later is None and not row["source_rare"]:
            continue
        row["source_clear_step"] = later
        if later is not None:
            row["cells"].append(f"trajectory {'won' if won else 'lost'} {row['source_family']}:{deck}@{row['ante']}")
        kept.append(row)
    record = dict(seed=seed, deck=deck, pursued=False, script=final)
    if failure:
        record["failure_withheld"] = failure_withheld
    return record, kept


def convert(paths, out, source_model, per_deck, quota):
    if out.exists():
        raise FileExistsError(out)
    receipt = exact.native_receipt_fields(exact.native_binary_sha(antezero_sim))
    exact.require_actor_contract(receipt)
    head, files, entries = corpus_manifest(paths, receipt, source_model)
    groups = reserved_groups(head, portable_path(out), load())
    declarations = rare_declarations(files, entries)
    base = list(select_corpus_games(entries, per_deck))
    rare_entries = rare_source_games(entries, declarations)
    base_seeds = {e[3] for e in base}
    chosen = collections.defaultdict(list)
    for shard, row, _, seed, won, ante in {e[3]: e for e in (*base, *rare_entries)}.values():
        chosen[shard].append((row, seed, won, ante))
    all_roots, games, refused = [], {}, collections.Counter()
    env = BalatroVecEnv(1, threads=1, **exact.exact_options({**research_options(), "record": True}))
    try:
        for shard, rows in chosen.items():
            path, receipt_file = Path(files[shard]["path"]), files[shard]
            if sha(path) != receipt_file["sha"]:
                raise ValueError("source shard changed during conversion")
            with np.load(path, allow_pickle=False) as z:
                n, moves = z["n"], z["moves"]
                if (moves.shape != (sum(n), exact.WIDTH + 1) or not np.issubdtype(moves.dtype, np.integer)
                        or np.any(moves[:, 0] < 0) or np.any(moves[:, 0] >= len(NAMES))):
                    raise ValueError("malformed own source action archive")
                offsets = np.r_[0, np.cumsum(n)]
                for i, seed, won, ante in rows:
                    deck = DECKS[seed % len(DECKS)]
                    try:
                        record, roots = replay(env, seed, deck, groups[str(seed)], moves[offsets[i]:offsets[i+1]], won, ante, declarations.get(seed, ()), normal=seed in base_seeds)
                    except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                        refused[type(e).__name__] += 1
                        continue
                    games[seed] = record
                    all_roots.extend(roots)
    finally:
        env.close()
    matched, coverage = matched_controls([r for r in all_roots if r["seed"] in base_seeds and r["source_clear_step"] is not None], quota)
    roots = merge_rare(matched, all_roots)
    if not roots:
        raise ValueError("no replay-qualified matched or rare opportunities")
    selected = collections.defaultdict(list)
    for root in roots:
        selected[root["seed"]].append({k: v for k, v in root.items() if k not in ("seed", "deck", "lineage")})
    header = dict(native=receipt["native"], actor_receipt=receipt, source_schema=SOURCE_SCHEMA,
                  model=head["model"], stake=8, seed_base=head["first"], games=head["games"],
                  origin_manifest=files, source_selection="matched-plus-rare-v1", selected_lineages=sorted(groups[str(seed)] for seed in selected),
                  origin_split="original-own-training-only; lineage-held metrics are label-stage-only")
    with atomic(out) as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb") as f:
            f.write((json.dumps(header) + "\n").encode())
            for seed, decisions in sorted(selected.items()):
                f.write((json.dumps(dict(games[seed], decisions=decisions)) + "\n").encode())
    rare_coverage = collections.Counter(tag for r in roots for tag in r.get("source_rare", ()))
    print(json.dumps(dict(source_games=len(games), matched_roots=len(matched), total_roots=len(roots),
                          rare_roots=sum(bool(r.get("source_rare")) for r in roots), rare_games=len(rare_entries),
                          rare_coverage=rare_coverage, selected_lineages=len(selected), withheld=refused, coverage=coverage)))


def augment_failed_roots(out):
    """Replay only archived losing games and atomically append failed-blind opportunities.

    Uses the existing origin manifest and reservation. Do not call after any
    labels were generated against the old archive digest.
    """
    torch.set_num_threads(1)
    receipt = exact.native_receipt_fields(exact.native_binary_sha(antezero_sim))
    exact.require_actor_contract(receipt)
    old_sha = sha(out)
    with gzip.open(out, "rt") as f:
        head = json.loads(next(f))
        games = list(map(json.loads, f))
    if head.get("failure_augmentation"):
        raise ValueError("archive already has a failure augmentation")
    proofs, selected = bank.qualified_sources([out], dict(native=receipt["native"], stake=8, actor_receipt=receipt))
    proof = proofs[portable_path(out)]
    if proof["sha"] != old_sha or proof["header"] != head:
        raise ValueError("source archive changed before qualification")
    losing, observed = {}, set()
    for game in games:
        proof_root = check_source(game, proof, proof["groups"])
        lineage = proof_root["lineage"]
        if lineage in observed or lineage not in selected:
            raise ValueError("archive selected lineage mismatch")
        observed.add(lineage)
        decisions = game["decisions"]
        outcomes = {(r["source_won"], r["source_terminal_ante"]) for r in decisions}
        if len(outcomes) != 1:
            raise ValueError("inconsistent source trajectory outcomes")
        won, ante = outcomes.pop()
        if not won:
            losing[game["seed"]] = game, ante
    if observed != set(selected):
        raise ValueError("archive selected lineage mismatch")

    count, processed = collections.Counter(), set()
    env = BalatroVecEnv(1, threads=1, **exact.exact_options({**research_options(), "record": True}))
    try:
        for origin in head["origin_manifest"]:
            source = origin["head"]
            seeds = [s for s in losing if source["first"] <= s < source["first"] + source["games"]]
            if not seeds:
                continue
            path = Path(origin["path"])
            if sha(path) != origin["sha"]:
                raise ValueError("source shard digest changed")
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["head"])) != source:
                    raise ValueError("source shard header changed")
                check_header(source, dict(native=receipt["native"], stake=8, model=head["model"]))
                index, won, ante, n, moves = (z[k] for k in ("index", "won", "ante", "n", "moves"))
                offsets = np.r_[0, np.cumsum(n)]
                by_seed = {source["first"]+int(ix): i for i, ix in enumerate(index)}
                for seed in seeds:
                    if seed in processed:
                        raise ValueError("duplicate archived source seed")
                    i = by_seed[seed]
                    game, expected_ante = losing[seed]
                    if original_hold(int(index[i])) or won[i] or int(ante[i]) != expected_ante:
                        raise ValueError("source split or terminal outcome differs")
                    record, roots = replay(env, seed, game["deck"], proof["groups"][str(seed)], moves[offsets[i]:offsets[i+1]],
                                           False, expected_ante, normal=False, failure=True)
                    if record["script"] != game["script"]:
                        raise ValueError("archived full source script differs")
                    count.update(merge_failure(game, roots))
                    count["replayed_games"] += 1
                    count["qualified_roots"] += len(roots)
                    count["withheld_candidates"] += record["failure_withheld"]
                    processed.add(seed)
    finally:
        env.close()
    if processed != set(losing) or sha(out) != old_sha:
        raise ValueError("incomplete or changed source during failure augmentation")
    # Same reservation/selected lineages; only the archive contents/digest change.
    head["failure_augmentation"] = dict(schema="actual-final-failed-blind-v1", parent_sha=old_sha, **count)
    with atomic(out) as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb") as f:
            f.write((json.dumps(head) + "\n").encode())
            for game in games:
                f.write((json.dumps(game) + "\n").encode())
    print(json.dumps(dict(count, selected_lineages=len(selected), total_roots=sum(len(g["decisions"]) for g in games))))
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-model", type=Path, required=True)
    p.add_argument("--per-deck", type=int, default=3, help="maximum games per deck and outcome")
    p.add_argument("--quota", type=int, default=3, help="maximum matched controls per deck/ante/family/outcome")
    args = p.parse_args()
    if args.per_deck < 1 or args.quota < 1:
        p.error("positive bounds required")
    torch.set_num_threads(1)
    convert(args.npz, args.out, args.source_model, args.per_deck, args.quota)


if __name__ == "__main__":
    main()
