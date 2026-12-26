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
