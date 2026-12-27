"""Verified public counterfactual policy credit, never terminal value credit."""

import json
from pathlib import Path

import numpy as np
import successor_actor as exact
from clean_own_replay import BAD, canonical_lineage, valid_sha
from computed import sha
from short_contract import held

SCHEMA = "strict-counterfactual-policy-view-v1"
PROOF = "own-public-boss-blind-survival-v1"


def content(ref):
    p = Path(ref["path"])
    if not valid_sha(ref["sha"]) or sha(p) != ref["sha"]:
        raise ValueError("counterfactual receipt content changed")
    return p


def arm(value):
    return int(value[0]), tuple(value[1])


def exact_outcome(outcome, target, clear):
    if not outcome or not outcome["trace"] or arm(outcome["trace"][0]) != target or bool(outcome["clear"]) != clear:
        return False
    step = outcome["step"]
    if any(step[k] for k in BAD):
        return False
    if clear:
        return len(outcome["trace"]) == 1 and step["blind_clear_prefix_count"] == 1 and step["blind_clear_prefix_exact"]
    return (
        step["terminated"]
        and not step["won"]
        and not step["approximate_rng_order"]
        and step["blind_clear_prefix_count"] == 0
    )


def qualified_credit(row):
    """All independent worlds must distinguish source-vs-alt survival, no ties.

    Source negative = suppress only source policy; source positive = local
    progression credit even in a terminal loss. Neither changes value target.
    """
    if row.get("status") != "qualified" or row.get("objective") != "actual-exact-local-blind-survival" or row["held"]:
        return None
    source = row["source"]
    target = arm(source["source_arm"])
    incumbent, alternate = arm(row["incumbent"]["arm"]), arm(row["alternative"]["arm"])
    if incumbent == alternate or row["incumbent"]["score"] != [0.0, 0] or row["alternative"]["score"][1] != 1:
        raise ValueError("counterfactual local scoring receipt differs")
    worlds = row["worlds"]
    if len(worlds) != 8 or len({w["world"] for w in worlds}) != 8:
        raise ValueError("invalid independent local world bank")
    if row.get("recorded_source_qualified"):
        if arm(row["recorded_source"]) != target or row["recorded_source_score"] != [0.0, 0] or target == alternate:
            raise ValueError("invalid recorded source loss receipt")
        if row["recorded_source_paired_gains"] == [1] * 8 and all(
            exact_outcome(w["recorded_source"], target, False) and exact_outcome(w["alternative"], alternate, True)
            for w in worlds
        ):
            return 0.0
    elif (
        target == alternate
        and row.get("incumbent_role") == "current_greedy"
        and arm(row["current_greedy"]) == incumbent
    ):
        if row["paired_gains"] == [1] * 8 and all(
            exact_outcome(w["incumbent"], incumbent, False) and exact_outcome(w["alternative"], target, True)
            for w in worlds
        ):
            return 1.0
    return None


def records(manifest, native, ledger):
    """Authenticate fixed source plan, distinct native proof and reserved worlds."""
    if manifest["schema"] != SCHEMA or manifest["native"] != native:
        raise ValueError("policy correction native differs")
    plan_path, proof_path = content(manifest["plan"]), content(manifest["proof"])
    plan = json.loads(plan_path.read_text())
    lines = [json.loads(x) for x in proof_path.read_text().splitlines()]
    h, rows = lines[0], lines[1:]
    if (
        h["schema"] != PROOF
        or plan["schema"] != PROOF
        or h["plan_sha"] != sha(plan_path)
        or plan["source_native"] != native
        or h["model"] != plan["source_model"]
        or h["native"] != manifest["proof_native"]
        or h["actor_receipt"] != exact.native_receipt_fields(h["native"])
        or not valid_sha(h["model"])
    ):
        raise ValueError("incompatible source/proof actor receipt")
    lo, hi = h["world_range"]
    run = ledger["runs"].get(str(lo))
    if (
        not run
        or run["seed_range"] != [lo, hi]
        or run["bank_seeds"]
        or Path(run["owner"]).resolve() != proof_path.resolve()
    ):
        raise ValueError("unregistered exact independent counterfactual worlds")
    expected = {(r["lineage"], r["source_step"]): r for r in plan["roots"]}
    if len(rows) != len(expected) or len(expected) * 8 != hi - lo:
        raise ValueError("incomplete counterfactual proof cohort")
    seen, used, out = set(), set(), []
    for r in rows:
        if "source" not in r:
            continue
        s = r["source"]
        key = s["lineage"], s["source_step"]
        if (
            key in seen
            or expected.get(key) != s
            or r["lineage"] != s["lineage"]
            or r["seed"] != s["seed"]
            or r["root_packet"] != s["packet_hash"]
        ):
            raise ValueError("counterfactual source plan differs")
        seen.add(key)
        if (
            s["held"] != held(s["lineage"], 10)
            or r["held"] != s["held"]
            or canonical_lineage(ledger, s["seed"]) != s["lineage"]
        ):
            raise ValueError("counterfactual source lineage/split differs")
        worlds = {w["world"] for w in r.get("worlds", [])}
        if worlds & used or any(w < lo or w >= hi or str(w) not in run["groups"] for w in worlds):
            raise ValueError("counterfactual world overlap or unregistered world")
        used.update(worlds)
        weight = qualified_credit(r)
        if weight is not None:
            out.append(dict(s, policy_weight=weight, model=h["model"], source_native=native))
    return out


def row_view(record, z, i, offset, held_out, original):
    """Bind credit to the actual original ordinal and macro; no source mutation."""
    head = json.loads(str(z["head"]))
    t = record["source_step"]
    if (
        held_out
        or head["native"] != record["source_native"]
        or head["model"] != record["model"]
        or record["source_row"] != i
        or int(z["index"][i]) != record["source_index"]
        or record["seed"] != head["first"] + int(z["index"][i])
        or not 0 <= t < int(z["n"][i])
        or not np.array_equal(original[offset + t], [record["source_arm"][0], *exact.pad_macro(*record["source_arm"])])
        or len(record["fingerprint"]) != 2
        or len(record["packet_hash"]) != 16
    ):
        raise ValueError("counterfactual original source macro/held differs")
    return offset + t, (record["policy_weight"], tuple(record["fingerprint"]), record["packet_hash"])
