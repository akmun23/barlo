"""Dormant from-scratch successor learning primitives (no fit/optimizer entrypoint).

Only independently verified same-world terminal outcomes are primary targets.
This is not a label-generation prerequisite. The future caller must admit the
exact native/source/reader/actor receipts before using any actual roots.
"""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from harvest_coverage import coverage_v3_partition
from mechanic_requirements import source
from own_terminal_teacher import worlds
from successor_bootstrap_receipt import KIND, SCHEMA, require_production_identity
from successor_journal import ordered_arm, paired_terminal, stem_for, terminal_value
from successor_prefix import KIND as PREFIX_KIND

CE_WEIGHT = 0.25
CE_ALPHA = 0.05  # conservative multiplicity-adjusted optional absolute anchors
DECK_ENCODING = "public-modified-copy-tokens-v1"


@dataclass(frozen=True)
class RootSignal:
    index: int
    arms: tuple
    means: np.ndarray
    covariance: np.ndarray
    endpoints: np.ndarray
    signs: np.ndarray
    weights: np.ndarray  # exact reader w / all root pairs, zero for ties
    absolute_mass: np.ndarray  # confirmed winner support, not a slate softmax
    approximate_count: int


def root_signal(index, root, entry, pairs, retained_weights, generation):
    """Re-derive signed direction, root weights and common-world covariance.

    Call per selected split only. The reader's complete ordered bank and
    actual signed rows must agree; no latent imputation or zero-tie anchor.
    """
    if (
        generation.get("schema") != SCHEMA
        or generation.get("policy_kind") != KIND
        or generation.get("purpose") != "production-labels"
    ):
        raise ValueError("fresh learner qualification pilot or non-bootstrap schema is not production evidence")
    require_production_identity(generation)
    stem = stem_for(generation)
    tag = f"verified:{generation['precision']}:{generation['native']}"
    if coverage_v3_partition(root["script"])["role"] != generation["role"]:
        raise ValueError("fresh learner source role differs from generation")
    arms = tuple(map(ordered_arm, entry["confirmation_actions"]))
    if (
        entry["root_index"] != index
        or entry["root"] != root
        or tuple(map(ordered_arm, entry["actions"])) != arms
        or len(arms) < 2
        or len(set(arms)) != len(arms)
        or arms[0] != ordered_arm((root["action"], root["picks"]))
        or entry["confirmation_seeds"] != worlds(index, generation["stages"][1], 24)
        or entry["seeds"] != worlds(index, generation["stages"][0], 8)
        or set(entry["seeds"]) & set(entry["confirmation_seeds"])
    ):
        raise ValueError("fresh learner ordered common-world root differs")
    outcomes = entry["confirmation"]
    if len(outcomes) != len(arms) or any(len(row) != 24 for row in outcomes):
        raise ValueError("fresh learner incomplete terminal world bank")
    approx = entry.get("confirmation_approximate_rng_order")
    if (
        type(approx) is not list
        or len(approx) != len(arms)
        or any(type(row) is not list or len(row) != 24 or any(type(x) is not bool for x in row) for row in approx)
    ):
        raise ValueError("fresh learner exact terminal approximation provenance missing")
    approximate_count = sum(sum(row) for row in approx)
    wins = np.array([[float(terminal_value(v)[0]) for v in row] for row in outcomes], dtype=np.float64).T
    centered = wins - wins.mean(1, keepdims=True)
    means = wins.mean(0)
    cov = np.cov(centered, rowvar=False, ddof=1) / len(wins)
    endpoints = np.array(list(combinations(range(len(arms)), 2)), dtype=np.int64)
    signs = []
    weights = []
    strong = np.zeros(len(arms), np.float64)
    dominated = np.zeros(len(arms), bool)
    expected = {}
    pairs = tuple(pairs)
    if len(pairs) != len(endpoints):
        raise ValueError("fresh learner incomplete signed pair graph")
    for (a, b), row in zip(endpoints, pairs, strict=True):
        g, h, n, w = paired_terminal(outcomes[a], outcomes[b])
        if (
            len(row) != 9
            or type(row[0]) is not int
            or row[0] != index
            or row[1] != arms[a]
            or row[2] != arms[b]
            or type(row[3]) is not float
            or any(type(v) is not int for v in row[6:9])
            or (row[4], row[5]) != (stem, tag)
            or (row[3], *row[6:9]) != (w, g, h, n)
        ):
            raise ValueError("fresh learner signed pair orientation/evidence differs")
        sign = (g > h) - (g < h)
        signs.append(sign)
        weight = w / len(endpoints)
        weights.append(weight)
        if w > 0:
            expected[index, tuple(sorted((arms[a], arms[b])))] = weight
        # Optional absolute CE anchor only from independently confirmed strong
        # directed outcomes. Bonferroni limits selection across a large slate;
        # all weaker positive-confidence pairs still train the signed loss.
        discordant = g + h
        p = (
            2 * sum(math.comb(discordant, k) for k in range(max(g, h), discordant + 1)) / 2**discordant
            if discordant
            else 1.0
        )
        if sign and w > 0 and p <= CE_ALPHA / len(endpoints):
            better, worse = (b, a) if sign > 0 else (a, b)
            strong[better] += weight
            dominated[worse] = True
    strong[dominated] = 0  # don't anchor a confirmed inferior alternative
    actual = {k: v for k, v in retained_weights.items() if k[0] == index}
    if source(root["script"])[1] == "train":
        if actual != expected:
            raise ValueError("fresh learner reader edge weights differ")
    elif actual:
        raise ValueError("fresh learner held edge has training weight")
    return RootSignal(
        index, arms, means, cov, endpoints, np.asarray(signs), np.asarray(weights), strong, approximate_count
    )


def split_signals(roots, entries, pairs, retained_weights, generation, part):
    """Only one admitted split's material; reject extra/held training weights."""
    if part not in ("train", "val", "test") or not roots or set(entries) != set(roots):
        raise ValueError("fresh learner split root/entry set differs")
    if any(source(r["script"])[1] != part for r in roots.values()) or len(
        {source(r["script"])[0] for r in roots.values()}
    ) != len(roots):
        raise ValueError("fresh learner split source lineage differs")
    if any(k[0] not in roots for k in retained_weights) or (part != "train" and retained_weights):
        raise ValueError("fresh learner foreign or held training edge")
    grouped = {i: [] for i in roots}
    for row in pairs:
        if row[0] not in grouped:
            raise ValueError("fresh learner foreign pair")
        grouped[row[0]].append(row)
    return [root_signal(i, roots[i], entries[i], grouped[i], retained_weights, generation) for i in sorted(roots)]


def greedy_effect(signal, arm):
    """Actual greedy macro must be graded; unknown is not a negative label."""
    arm = ordered_arm(arm)
    if arm not in signal.arms:
        return None
    a = signal.arms.index(arm)
    delta = np.zeros(len(signal.arms), np.float64)
    delta[a] += 1
    delta[0] -= 1
    return dict(gain=float(delta @ signal.means), sd=float(np.sqrt(max(0.0, delta @ signal.covariance @ delta))))


def root_loss(logp, signal):
    """Absolute joint ordered macro LP; never divide by selection length.

    Root denominator includes all pairs (ties receive weight exactly zero),
    and caller uses fixed root-balanced mass, not a positive-weight sum that
    erases the absolute confidence. Absolute supervision is not normalized
    over the proposed slate, so it cannot hide mass moving to unknown arms.
    """
    if signal.approximate_count:
        raise ValueError("fresh learner approximate worlds require independent qualification; no silent drop")
    if (
        logp.shape != (len(signal.arms),)
        or not torch.is_floating_point(logp)
        or not torch.isfinite(logp).all()
        or (logp > 1e-6).any()
        or torch.logsumexp(logp, 0) > 1e-5
    ):
        raise ValueError("fresh learner invalid joint ordered macro likelihood")
    ix = torch.as_tensor(signal.endpoints, device=logp.device)
    signs = torch.as_tensor(signal.signs, dtype=logp.dtype, device=logp.device)
    w = torch.as_tensor(signal.weights, dtype=logp.dtype, device=logp.device)
    mass = torch.as_tensor(signal.absolute_mass, dtype=logp.dtype, device=logp.device)
    margin = logp[ix[:, 1]] - logp[ix[:, 0]]
    pair = (w * torch.nn.functional.softplus(-signs * margin)).sum()
    absolute = -(mass * logp).sum()
    return pair + CE_WEIGHT * absolute, pair, absolute


def weighted_objective(logps, signals, root_weights):
    """Fixed root mass, not renormalized by number of arms or batch support.

    Pass predeclared global root weights (or their deterministic subset).
    An all-zero-confidence root remains zero, not an equality objective.
    """
    weights = np.asarray(root_weights, dtype=np.float64)
    if (
        not signals
        or len(logps) != len(signals)
        or weights.shape != (len(signals),)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
        or weights.sum() > 1 + 1e-12
        or len({s.index for s in signals}) != len(signals)
    ):
        raise ValueError("fresh learner invalid independent root mass")
    rows = [root_loss(lp, signal) for lp, signal in zip(logps, signals, strict=True)]
    values = torch.stack([torch.stack(row) for row in rows])
    mass = torch.as_tensor(weights, dtype=values.dtype, device=values.device)
    return tuple((values * mass[:, None]).sum(0).unbind())


def root_metrics(logp, signal):
    """No unweighted tie/zero-confidence accuracy or invented unseen utility."""
    x = np.asarray(logp)
    if x.shape != (len(signal.arms),) or not np.isfinite(x).all() or (x > 1e-6).any() or np.exp(x).sum() > 1 + 1e-5:
        raise ValueError("fresh learner invalid metric likelihood")
    a, b = signal.endpoints.T
    supported = signal.weights > 0
    mass = float(signal.weights.sum())
    return dict(
        informative_pairs=int(supported.sum()),
        zero_weight_pairs=int((~supported).sum()),
        weight=mass,
        weighted_accuracy=float(signal.weights @ ((x[b] - x[a]) * signal.signs > 0)) / mass if mass else None,
        absolute_support=float(signal.absolute_mass.sum()),
        approximate_worlds=signal.approximate_count,
    )


def balanced_root_weights(roots):
    """Equal deck, then observed raw ante, then role, then independent root.

    Missing mandatory cells are a separate coverage gate; an unobserved cell
    is never invented. Raw Ante0 stays distinct, if present.
    """
    from collections import defaultdict

    from harvest_coverage import v3_horizon
    from mechanic_terminal_teacher import DECKS

    nested = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    groups, seeds = set(), set()
    for i, r in enumerate(roots):
        group, part = source(r["script"])
        partition = coverage_v3_partition(r["script"])
        role = partition["role"]
        if (
            group in groups
            or type(r["seed"]) is not int
            or r["seed"] in seeds
            or part != "train"
            or r["deck"] not in DECKS
            or type(r["ante"]) is not int
            or not 0 <= r["ante"] <= 8
            or v3_horizon(r["ante"]) != partition["horizon"]
        ):
            raise ValueError("fresh learner balance requires independent train source roots")
        groups.add(group)
        seeds.add(r["seed"])
        nested[r["deck"]][r["ante"]][role].append(i)
    if not groups:
        raise ValueError("fresh learner empty training source")
    weights = np.zeros(len(roots), np.float64)
    for antes in nested.values():
        for roles in antes.values():
            for ids in roles.values():
                weights[ids] = 1 / (len(nested) * len(antes) * len(roles) * len(ids))
    return weights


class SplitAccess:
    """Only structural root identities are visible before validation freezes.

    Actual split-specific feature/outcome loading must use the qualified
    reader at the future call site; this object cannot load any material.
    """

    def __init__(self, roots):
        self._indices = {p: [] for p in ("train", "val", "test")}
        groups, seeds = set(), set()
        for i, r in enumerate(roots):
            group, part = source(r["script"])
            if (
                group in groups
                or type(r["seed"]) is not int
                or r["seed"] in seeds
                or ("split" in r and r["split"] != part)
            ):
                raise ValueError("fresh learner canonical source split overlap/differs")
            groups.add(group)
            seeds.add(r["seed"])
            self._indices[part].append(i)
        if any(not ids for ids in self._indices.values()):
            raise ValueError("fresh learner missing source split")
        self.frozen = None
        self._held_read = False

    def freeze(self, selection_identity):
        if (
            self.frozen is not None
            or type(selection_identity) is not str
            or len(selection_identity) != 64
            or set(selection_identity) - set("0123456789abcdef")
        ):
            raise ValueError("fresh learner invalid/repeated validation freeze")
        self.frozen = selection_identity

    def materialize(self, part, reader):
        if (
            part not in self._indices
            or (part == "test") != (self.frozen is not None)
            or (part == "test" and self._held_read)
        ):
            raise ValueError("fresh learner split access outside selection phase")
        if part == "test":
            self._held_read = True
        return reader(tuple(self._indices[part]))


def assert_fresh_trainable(parameters, actor_receipt, *, checkpoint):
    """Structural admission only; exact qualified fresh constructor is separate."""
    from successor_actor import native_receipt_fields

    if (
        checkpoint is not None
        or type(actor_receipt) is not dict
        or type(actor_receipt.get("native")) is not str
        or len(actor_receipt["native"]) != 64
        or set(actor_receipt["native"]) - set("0123456789abcdef")
        or actor_receipt != native_receipt_fields(actor_receipt["native"])
        or actor_receipt.get("ordered_prefix") != PREFIX_KIND
        or actor_receipt.get("deck_encoding") != DECK_ENCODING
        or actor_receipt.get("picks") != 24
    ):
        raise ValueError("fresh learner rejects predecessor checkpoint/actor schema")
    items = list(parameters)
    params = dict(items)
    if len(params) != len(items):
        raise ValueError("fresh learner duplicate parameter names")
    required = (
        "enc.",
        "slot.",
        "center.",
        "rank.",
        "suit.",
        "edition.",
        "seal.",
        "num.",
        "glob.",
        "deck.",
        "computed.history.",
        "computed.ordered_prefix.",
        "computed.successor_order.",
        "computed.glob.",
        "computed.item.",
        "computed.pick.",
        "glob_head.",
        "verb_head.",
        "sel_q.",
        "sel_k.",
        "sel_cond.",
        "sel_verb.",
        "sel_stop",
    )
    if any(not any(k.startswith(prefix) for k in params) for prefix in required) or not all(
        p.requires_grad for p in params.values()
    ):
        raise ValueError("fresh learner actor/context parameter set missing or frozen")
    try:
        d, columns = params["computed.history.weight"].shape
        if (
            columns != actor_receipt["context_columns"]
            or tuple(params["computed.ordered_prefix.position"].shape) != (24, d)
            or tuple(params["computed.ordered_prefix.ordinal.weight"].shape) != (d, 24)
        ):
            raise ValueError("fresh learner exact context/prefix parameter shape differs")
    except (KeyError, AttributeError) as exc:
        raise ValueError("fresh learner required context/prefix parameter missing") from exc


def assert_no_fresh_retention(controls):
    """Scratch learning has no incumbent KL target; winner paths aren't labels."""
    if controls:
        raise ValueError("fresh learner has no independently trained retention baseline")


def check_retention_lineage(used_roots, controls):
    """Structural future guard only, after independently verified baseline/control source.

    Does not authorize a KL loss or infer that all moves in a winning game
    were good. Actual baseline identity and completed own-source proof must
    be separately qualified before controls can be materialized.
    """
    groups = {source(r["script"])[0] for r in used_roots}
    seeds = {r["seed"] for r in used_roots}
    if not controls:
        raise ValueError("retention independent successful roots missing")
    for root in controls:
        group, _ = source(root["script"])
        if (
            group in groups
            or root["seed"] in seeds
            or type(root["seed"]) is not int
            or root.get("outcome", {}).get("won") is not True
        ):
            raise ValueError("retention source overlap or unverified successful root")
        groups.add(group)
        seeds.add(root["seed"])
        ordered_arm((root["action"], root["picks"]))
