import numpy as np
import pytest
from skip_capacity_ranker import ON_DECK, SELECT, SKIP, TAG_NAMES, tag_columns


def test_orbital_uses_current_offer_and_only_values_skip():
    obs = np.zeros((3, 8282))
    obs[:, ON_DECK] = [1, 2, 2]
    tags = np.zeros((3, 96))
    tags[:, 10] = 1  # small offers Pair
    tags[:, 18] = 1  # big offers Flush
    tags[:, 24 + 17] = 2  # two active Double tags
    result = tag_columns(obs, np.array([SKIP, SKIP, SELECT]), tags)
    assert result.shape == (3, len(TAG_NAMES))
    assert result[0, 10] == 1 and result[0, 6] == 0
    assert result[1, 6] == 1 and result[1, 10] == 0
    assert result[0, 12 + 17] == np.log1p(2)
    assert not result[2].any()


def test_active_and_triggered_tag_counts_are_distinct():
    obs = np.zeros((2, 8282))
    tags = np.zeros((2, 96))
    tags[0, 24 + 17] = 1
    tags[1, 24 + 24 + 17] = 1
    result = tag_columns(obs, np.array([SKIP, SKIP]), tags)
    assert result[0, 12 + 17] > 0
    assert result[1, 12 + 17] == 0
    assert result[1, 12 + 24 + 17] > 0
    with pytest.raises(ValueError):
        tag_columns(obs, np.array([SKIP, SKIP]), tags[:, :-1])


def test_exact_public_hand_probabilities_match_hypergeometric_and_bruteforce():
    import math
    from itertools import combinations

    from capacity_budget import _flush_chance, _rank_chances

    p = (4,) * 13
    v = _rank_chances(p, 5)
    assert v[0] == pytest.approx(1 - math.comb(13, 5) * 4**5 / math.comb(52, 5), abs=1e-12)
    assert v[-1] == pytest.approx(10 * 4**5 / math.comb(52, 5), abs=1e-12)
    suit = tuple(13 if i in (1, 2, 4, 8) else 0 for i in range(16))
    assert _flush_chance(suit, 5) == pytest.approx(4 * math.comb(13, 5) / math.comb(52, 5), abs=1e-12)
    assert _rank_chances(p, 20)[0] == 1
    rng = np.random.default_rng(42)
    for _ in range(12):
        ranks = rng.integers(0, 14, 12)
        pop = tuple(np.bincount(ranks, minlength=14))
        expected = np.zeros(7)
        for ix in combinations(range(12), 6):
            v = np.bincount(ranks[list(ix)], minlength=14)[:13]
            pairs, top = sum(v >= 2), max(v)
            patterns = [set(range(i, i + 5)) for i in range(9)] + [{12, 0, 1, 2, 3}]
            straight = any(all(v[i] for i in pat) for pat in patterns)
            expected += [pairs >= 1, pairs >= 2, top >= 3, top >= 4, top >= 5, top >= 3 and pairs >= 2, straight]
        np.testing.assert_allclose(_rank_chances(pop, 6), expected / math.comb(12, 6), atol=1e-12)
        masks = rng.choice([0, 1, 2, 4, 8, 3, 12, 15], 12)
        pop = tuple(np.bincount(masks, minlength=16))
        n = sum(
            any(sum(bool(masks[i] & (1 << s)) for i in ix) >= 4 for s in range(4)) for ix in combinations(range(12), 6)
        )
        assert _flush_chance(pop, 6, 4) == pytest.approx(n / math.comb(12, 6), abs=1e-12)


def test_joint_four_fingers_hands_and_native_planet_delta():
    import antezero_sim as sim
    from capacity_budget import _joint_perfect, expected_structure_delta, structural_chances, structure_vector

    r = [1, 1, 1, 1, 1] + [0] * 8
    s = [[1, 1, 1, 0, 1] + [0] * 8] + [[0] * 13 for _ in range(3)]
    assert _joint_perfect(r, s, 5, True, False)["Straight Flush"]
    assert not _joint_perfect(r, s, 4, True, False)["Straight Flush"]
    assert not _joint_perfect(r, s, 5, False, False)["Straight Flush"]
    g = sim.Game("PLANETPROOF", "b_checkered", 8)
    g.inject("inject_cons 1 0 0")
    use = expected_structure_delta(g, ["use 0 0"])
    sale = expected_structure_delta(g, ["sell_consumable 0"])
    assert use[0] == sale[0] == 1
    assert np.any(use[1:] != 0) and not sale[1:].any()
    assert not expected_structure_delta(g, ["sell_consumable 100"]).any()
    assert len(structural_chances(g)["perfect_draw_possible"]) == 12
    g.step("select")
    v = g.clone()
    v.resample_hidden("PUBLICTEST")
    np.testing.assert_array_equal(structure_vector(g), structure_vector(v))


def test_typed_auxiliary_omits_unknown_scores_and_invalid_panels():
    import torch
    from strategic_capacity import TypedCapacityHead, typed_loss, typed_targets

    v = np.zeros((3, 63), np.float32)
    v[:, 0] = [1, 0.5, 1]
    v[2, 3:8] = [0.5, 2, 1, 0, 0.25]
    t, m = typed_targets(v)
    assert m[0, :, 0].all() and not m[0, :, 1].any() and not m[1].any() and m[2, 0].all()
    target, mask = torch.tensor(t), torch.tensor(m)
    target[~mask] = float("nan")
    pred = torch.zeros_like(target, requires_grad=True)
    typed_loss(pred, target, mask).backward()
    assert torch.isfinite(pred.grad).all() and not pred.grad[~mask].any() and pred.grad[0, 0, 0] != 0
    torch.manual_seed(42)
    head = TypedCapacityHead(8, 2)
    readout, target_slot, cards = torch.randn(1, 8), torch.randn(1, 8), torch.randn(1, 5, 8)
    present = torch.tensor([[True, True, False, False, False]])
    a = head(readout, target_slot, cards, torch.tensor([0]), present)
    b = head(readout, target_slot, cards[:, [1, 0, 2, 3, 4]], torch.tensor([0]), present)
    assert a.shape == (1, 12, 5) and not torch.equal(a, b)


def test_typed_export_preserves_missing_order_and_rejects_hidden_leak(tmp_path, monkeypatch):
    import json

    import strategic_capacity as s
    from antezero_agent.env import ACTIONS
    from label_journal import sha

    source = tmp_path / "overnight_coverage.jsonl.gz"
    source.write_bytes(b"own source fixture")
    root = dict(deck="b_red", seed=1, script="seed SAME deck b_red stake 8", fingerprint=[1, 2])
    actions = [[ACTIONS.index("END_SHOP"), []], [ACTIONS.index("BUY_0"), []], [ACTIONS.index("USE_CONS_0"), [1, 0]]]
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            dict(
                source_sha=sha(source),
                model_sha="model",
                ranker_sha="ranker",
                wheel_sha="wheel",
                roots=[dict(root=root, actions=actions)],
            )
        )
    )

    class Fake:
        core = None
        n = 1
        rows = [root]
        change = False

        def __init__(self):
            self.core = self

        def reset(self, rs, redeal):
            self.redeal = redeal
            return np.ones(len(rs), np.uint8)

        def verify(self, on, ids):
            return [True] * len(ids)

        def typed_previews(self, on, seqs, worlds):
            assert worlds == 24 and len(seqs[0]) == 2
            x = [1.0, 4.0, 2.0] + [0.0] * 60
            if self.change and self.redeal:
                x[3] = 0.25
            return [[x[:] for _ in cs] for cs in seqs]

    monkeypatch.setattr(s, "BASE", tmp_path)
    monkeypatch.setattr(s, "actor_check", lambda _, d: {(i, a) for i, cs in d.items() for a in cs})
    fake = Fake()
    result = s.typed_records(fake, path)
    assert [r["status"] for r in result["records"]] == ["valid", "valid", "unsupported_or_illegal_macro"]
    assert result["records"][-1]["values"] is None and result["plan_sha"] == sha(path)
    fake.change = True
    with pytest.raises(RuntimeError, match="hidden"):
        s.typed_records(fake, path)


def test_typed_root_checkpoint_resume_and_manifest_change(tmp_path, monkeypatch):
    import json

    import strategic_capacity as s
    from label_journal import sha

    source = tmp_path / "overnight_coverage.jsonl.gz"
    source.write_bytes(b"own source fixture")
    rows = [dict(deck="b_red", seed=i, script=f"seed G{i} deck b_red stake 8", fingerprint=[i, 1]) for i in range(6)]
    actions = [[0, []], [1, []]]
    manifest = dict(
        source_sha=sha(source),
        model_sha="model",
        ranker_sha="ranker",
        wheel_sha="wheel",
        roots=[dict(root=r, actions=actions) for r in rows],
    )
    path = tmp_path / "typed_capacity_targets.plan.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(s, "BASE", tmp_path)
    monkeypatch.setattr(s, "PAUSE", tmp_path / "pause")
    monkeypatch.setattr(s.os, "sched_getaffinity", lambda _: {0})

    class Fake:
        def __init__(self, rows, slots):
            self.rows = rows

        def close(self):
            pass

    monkeypatch.setattr(s, "Native", Fake)
    encountered = []
    fail = [True]

    def generate(native, manifest, ids):
        if ids[0] == 4 and fail[0]:
            raise RuntimeError("interrupted")
        encountered.extend(ids)
        return [
            dict(
                root_index=i,
                deck=rows[i]["deck"],
                seed=rows[i]["seed"],
                fingerprint=rows[i]["fingerprint"],
                action=a,
                values=None,
                status="invalid_worlds",
            )
            for i in ids
            for a in actions
        ]

    monkeypatch.setattr(s, "typed_records_for", generate)
    with pytest.raises(RuntimeError, match="interrupted"):
        s.run_typed_targets()
    assert encountered == [0, 1, 2, 3]
    fail[0] = False
    s.run_typed_targets()
    s.run_typed_targets()
    assert encountered == list(range(6))
    manifest["changed"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="immutable manifest"):
        s.run_typed_targets()


def test_typed_selection_is_validation_only_and_head_is_separate():
    import torch
    from strategic_capacity import TypedCapacityHead, typed_validation_quality

    assert typed_validation_quality("val", 0.1, {"shop": 0.02, "pack": 0.03}) == pytest.approx(0.13)
    for forbidden in ("train", "test"):
        with pytest.raises(ValueError, match="validation"):
            typed_validation_quality(forbidden, 0.0, {})
    actor = torch.nn.Linear(8, 8)
    frozen = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    head = TypedCapacityHead(8, 2)
    ro = actor(torch.zeros(1, 8)).detach()
    loss = head(ro, ro, torch.zeros(1, 5, 8), torch.tensor([0]), torch.zeros(1, 5, dtype=torch.bool)).sum()
    loss.backward()
    assert tuple(actor.state_dict()) == tuple(frozen)
    assert all(torch.equal(v, frozen[k]) for k, v in actor.state_dict().items())
    assert all(p.grad is None for p in actor.parameters())


def test_paired_typed_delta_shrinks_tiny_effect_and_masks_incumbent():
    import torch
    from strategic_capacity import paired_typed_targets

    t = torch.zeros(3, 12, 5)
    t[0, 0, 0], t[1, 0, 0], t[2, 0, 0] = 0.5, 0.51, 1.0
    t[1, 0, 1], t[2, 0, 1] = 0.02, 0.5
    m = torch.ones_like(t, dtype=torch.bool)
    m[0, 0, 1] = False
    d, shrunk, comparable = paired_typed_targets(t, m, [0, 0], [1, 2])
    assert shrunk[0, 0, 0] == 0 and shrunk[1, 0, 0] > 0
    assert not comparable[:, 0, 1].any() and comparable[:, 0, 0].all()
    assert (shrunk.abs() <= d.abs()).all() and (shrunk * d >= 0).all()


def test_clean_common_world_effect_preserves_covariance_and_missingness():
    from strategic_capacity import common_world_effect

    a = np.ones((24, 15))
    b = a.copy()
    a[:, 3] = np.tile([1.0, 3.0], 12)
    b[:, 3] = 2 * (1 + a[:, 3]) - 1
    a[5:, 4] = -1
    b[5:, 4] = -1
    x = dict(world_ids=list(range(24)), samples=a.tolist())
    y = dict(world_ids=list(range(24)), samples=b.tolist())
    mean, shrunk, mask, se = common_world_effect(x, y)
    assert np.isclose(mean[0, 1], np.log(2)) and np.isclose(shrunk[0, 1], mean[0, 1])
    assert se[0, 1] < 1e-6 and not mask[1, 1] and mask[1, 0]
    assert np.all(mean[2:] == 0) and np.all(se[2:] == 0)
    b[0] = 0
    y["samples"] = b.tolist()
    assert common_world_effect(x, y) is None
