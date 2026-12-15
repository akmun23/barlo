from __future__ import annotations

from barlo.eval import wilson
from barlo.play.runner import normalize_deck, normalize_stake


def test_wilson():
    lo, hi = wilson(181, 500)
    assert 0.32 < lo < 181 / 500 < hi < 0.41
    assert wilson(0, 0) == (0.0, 0.0)
    assert abs(wilson(10, 10)[1] - 1.0) < 1e-9
    mid = 0.5
    lo, hi = wilson(500, 1000)
    assert abs((lo + hi) / 2 - mid) < 0.01


def test_normalize_deck_stake():
    assert normalize_deck("green") == "b_green"
    assert normalize_deck("b_blue") == "b_blue"
    assert normalize_stake("gold") == 8
    assert normalize_stake(3) == 3
    assert normalize_stake("1") == 1
