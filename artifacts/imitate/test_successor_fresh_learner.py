"""Pure fresh successor loss/admission tests; logits only, no fitted model."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from harvest_coverage import coverage_v3_partition, v3_horizon
from mechanic_terminal_teacher import DECKS
from own_terminal_teacher import worlds
from successor_bootstrap_receipt import KIND, SCHEMA
from successor_fresh_learner import (
    DECK_ENCODING,
    SplitAccess,
    assert_fresh_trainable,
    assert_no_fresh_retention,
    balanced_root_weights,
    check_retention_lineage,
    greedy_effect,
    root_loss,
    root_metrics,
    root_signal,
    split_signals,
    weighted_objective,
)
from successor_journal import paired_terminal, reader_edge_weights, stem_for
from successor_prefix import KIND as PREFIX_KIND

GENERATION = dict(
    stages=[8580, 8581],
    purpose="production-labels",
    schema=SCHEMA,
    policy_kind=KIND,
    native="a" * 64,
    policy_sha="b" * 64,
    source_policy_sha="c" * 64,
    source_base=90100000000,
    role="fatal",
    precision="cpu-public-fp32",
)


def root(part="train", role="fatal", ante=1, deck=DECKS[0], seed=0):
    for i in range(1000):
        script = f"seed SYN{seed}_{i}"
        p = coverage_v3_partition(script)
        if p["split"] == part and p["role"] == role and p["horizon"] == v3_horizon(ante):
            return dict(script=script, seed=seed, deck=deck, ante=ante, action=0, picks=[0], **p)
    raise AssertionError("synthetic root not found")


def bank(vectors, source_root=None):
    rr = source_root or root()
    arms = tuple((0, (i,)) for i in range(len(vectors)))
    values = [[[bool(x), 9 if x else 4] for x in v] for v in vectors]
    entry = dict(
        root_index=0,
        root=rr,
        actions=arms,
        confirmation_actions=arms,
        confirmation=values,
        confirmation_approximate_rng_order=[[False] * 24 for _ in arms],
        seeds=worlds(0, 8580, 8),
        confirmation_seeds=worlds(0, 8581, 24),
    )
    pref = []
    for a, b in combinations(range(len(arms)), 2):
        g, h, n, w = paired_terminal(values[a], values[b])
        pref.append(
            (
                0,
                arms[a],
                arms[b],
                w,
                stem_for(GENERATION),
                f"verified:{GENERATION['precision']}:{GENERATION['native']}",
                g,
                h,
                n,
            )
        )
    weights = reader_edge_weights([rr], pref)
    return rr, entry, pref, weights


@pytest.mark.parametrize("reverse", [False, True])
def test_signed_direction_absolute_support_and_joint_logp(reverse):
    vectors = ([True] * 24, [False] * 24) if not reverse else ([False] * 24, [True] * 24)
    r, e, p, w = bank(vectors)
    signal = root_signal(0, r, e, p, w, GENERATION)
    wrong = torch.tensor([-2.0, -0.2] if not reverse else [-0.2, -2.0], requires_grad=True)
    right = wrong.detach().flip(0)
    loss, pair, ce = root_loss(wrong, signal)
    assert loss > root_loss(right, signal)[0] and pair > 0 and ce > 0
    loss.backward()
    better = 1 if reverse else 0
    assert wrong.grad[better] < 0 < wrong.grad[1 - better]
    assert root_metrics(right.numpy(), signal)["weighted_accuracy"] == 1
    assert root_metrics(wrong.detach().numpy(), signal)["weighted_accuracy"] == 0
    with pytest.raises(ValueError, match="joint ordered"):
        root_loss(torch.tensor([-0.1, -0.1]), signal)  # impossible macro total >1


def test_true_ties_zero_and_correlated_world_covariance():
    r, e, p, w = bank(([False] * 24, [False] * 24))
    signal = root_signal(0, r, e, p, w, GENERATION)
    x = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, *_ = root_loss(x, signal)
    loss.backward()
    assert loss.item() == 0 and torch.equal(x.grad, torch.zeros_like(x))
    assert root_metrics(x.detach().numpy(), signal)["weighted_accuracy"] is None
    a = [False, True] * 12
    r, e, p, w = bank((a, a, [True] * 24))
    signal = root_signal(0, r, e, p, w, GENERATION)
    assert signal.weights[0] == 0 and signal.signs[0] == 0
    assert greedy_effect(signal, (0, (1,))) == dict(gain=0.0, sd=0.0)
    assert greedy_effect(signal, (0, (2,)))["gain"] == 0.5
    assert greedy_effect(signal, (0, (3,))) is None


def test_exact_reader_edge_orientation_normalization_and_split():
    r, e, p, w = bank(([True] * 24, [False] * 24, [False] * 24))
    assert len(w) == 2 and all(v == p[0][3] / 3 for v in w.values())
    assert len(split_signals({0: r}, {0: e}, p, w, GENERATION, "train")) == 1
    bad = list(p)
    q = list(bad[0])
    q[6], q[7] = q[7], q[6]
    bad[0] = tuple(q)
    with pytest.raises(ValueError, match="orientation"):
        root_signal(0, r, e, bad, w, GENERATION)
    with pytest.raises(ValueError, match="weights differ"):
        root_signal(0, r, e, p, {k: v * 2 for k, v in w.items()}, GENERATION)
    with pytest.raises(ValueError, match="foreign"):
        split_signals({0: r}, {0: e}, p, {**w, (4, ((0, (1,)), (0, (2,)))): 1}, GENERATION, "train")
    held = root("test")
    h, entry, pairs, weights = bank(([True] * 24, [False] * 24), held)
    assert not weights
    with pytest.raises(ValueError, match="held edge"):
        root_signal(0, h, entry, pairs, {(0, tuple(sorted(entry["actions"]))): 1}, GENERATION)


def test_balanced_deck_ante_role_and_raw_ante_zero():
    rr = [
        root(role="fatal", ante=0, seed=1),
        root(role="fatal", ante=0, seed=2),
        root(role="build", ante=0, seed=3),
        root(role="build", ante=5, seed=4),
        root(deck=DECKS[1], role="fatal", ante=8, seed=5),
    ]
    w = balanced_root_weights(rr)
    assert np.allclose(w, [0.0625, 0.0625, 0.125, 0.25, 0.5]) and np.isclose(w.sum(), 1.0)
    with pytest.raises(ValueError, match="independent train"):
        balanced_root_weights(rr + [rr[0]])
    with pytest.raises(ValueError, match="independent train"):
        balanced_root_weights([root("val")])


def test_held_opaque_until_freeze_and_no_overlap():
    rr = [root(part, seed=i) for i, part in enumerate(("train", "val", "test"))]
    gate = SplitAccess(rr)
    seen = []

    def read(ids):
        return seen.append(ids)

    gate.materialize("train", read)
    gate.materialize("val", read)
    with pytest.raises(ValueError, match="selection phase"):
        gate.materialize("test", read)
    assert seen == [(0,), (1,)]
    gate.freeze("d" * 64)
    gate.materialize("test", read)
    assert seen[-1] == (2,)
    for part in ("train", "val", "test"):
        with pytest.raises(ValueError, match="selection phase"):
            gate.materialize(part, read)
    with pytest.raises(ValueError, match="overlap"):
        SplitAccess(rr + [rr[0]])


def test_fresh_parameter_admission_shape_and_checkpoint_rejection():
    names = "enc slot center rank suit edition seal num glob deck computed.successor_order computed.glob computed.item computed.pick glob_head verb_head sel_q sel_k sel_cond sel_verb".split()
    params = {n + ".weight": SimpleNamespace(requires_grad=True, shape=(8, 8)) for n in names}
    params["sel_stop"] = SimpleNamespace(requires_grad=True, shape=(8,))
    params["computed.history.weight"] = SimpleNamespace(requires_grad=True, shape=(8, 673))
    params["computed.ordered_prefix.position"] = SimpleNamespace(requires_grad=True, shape=(24, 8))
    params["computed.ordered_prefix.ordinal.weight"] = SimpleNamespace(requires_grad=True, shape=(8, 24))
    from successor_actor import native_receipt_fields

    receipt = native_receipt_fields("a" * 64)
    assert (
        receipt["ordered_prefix"] == PREFIX_KIND
        and receipt["deck_encoding"] == DECK_ENCODING
        and receipt["context_columns"] == 673
    )
    assert_fresh_trainable(params.items(), receipt, checkpoint=None)
    with pytest.raises(ValueError, match="checkpoint"):
        assert_fresh_trainable(params.items(), receipt, checkpoint="old")
    params["computed.history.weight"].requires_grad = False
    with pytest.raises(ValueError, match="frozen"):
        assert_fresh_trainable(params.items(), receipt, checkpoint=None)
    params["computed.history.weight"].requires_grad = True
    params["computed.history.weight"].shape = (8, 658)
    with pytest.raises(ValueError, match="shape differs"):
        assert_fresh_trainable(params.items(), receipt, checkpoint=None)


def test_pilot_never_learner_and_approximation_not_silently_discarded():
    r, e, p, w = bank(([True] * 24, [False] * 24))
    with pytest.raises(ValueError, match="pilot"):
        root_signal(0, r, e, p, w, dict(GENERATION, purpose="qualification-pilot"))
    bad = dict(e)
    del bad["confirmation_approximate_rng_order"]
    with pytest.raises(ValueError, match="approximation provenance"):
        root_signal(0, r, bad, p, w, GENERATION)
    e["confirmation_approximate_rng_order"][0][0] = True
    signal = root_signal(0, r, e, p, w, GENERATION)
    assert signal.approximate_count == 1 and root_metrics(np.array([-1.0, -2.0]), signal)["approximate_worlds"] == 1
    with pytest.raises(ValueError, match="independent qualification"):
        root_loss(torch.tensor([-1.0, -2.0]), signal)


def test_no_scratch_retention_and_independent_winner_lineage():
    used = [root("train", seed=0), root("test", seed=1)]
    independent = dict(root("train", seed=2), outcome={"won": True, "ante": 9})
    assert_no_fresh_retention([])
    with pytest.raises(ValueError, match="baseline"):
        assert_no_fresh_retention([independent])
    check_retention_lineage(used, [independent])
    for bad in (
        dict(used[0], outcome={"won": True}),
        dict(independent, seed=1),
        dict(independent, outcome={"won": False}),
    ):
        with pytest.raises(ValueError, match="overlap or unverified"):
            check_retention_lineage(used, [bad])


def test_weighted_objective_keeps_absolute_root_mass_and_zero_ties():
    from dataclasses import replace

    r, e, p, w = bank(([True] * 24, [False] * 24))
    strong = root_signal(0, r, e, p, w, GENERATION)
    r, e, p, w = bank(([False] * 24, [False] * 24, [False] * 24))
    ties = replace(root_signal(0, r, e, p, w, GENERATION), index=1)
    a = torch.tensor([-2.0, -0.3])
    b = torch.tensor([-2.0, -2.0, -2.0])
    total = weighted_objective([a, b], [strong, ties], [0.2, 0.3])
    expected = root_loss(a, strong)
    assert all(torch.equal(x, 0.2 * y) for x, y in zip(total, expected, strict=True))
    with pytest.raises(ValueError, match="root mass"):
        weighted_objective([a, a], [strong, strong], [0.2, 0.3])
