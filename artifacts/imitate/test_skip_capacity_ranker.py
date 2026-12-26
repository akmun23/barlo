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
