from __future__ import annotations

import pytest

from barlo.eval import _episode_record, _panel_stats, main, wilson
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

def test_panel_accounts_for_every_seed():
    rows = [
        _episode_record(99, {"won": True, "ante": 8, "steps": 17}, True, False, 20),
        _episode_record(100, {"ante": 2}, True, False, 8),
        _episode_record(101, {"won": True, "ante": 3}, False, True, 20),
        _episode_record(102, {"dead_end": True, "ante": 3}, True, False, 10),
        _episode_record(103, {"ante": 5}, False, False, 20),
    ]
    stats = _panel_stats(rows, 5, 99)
    assert rows[0]["steps"] == 17
    assert stats["episodes"] == 5
    assert stats["wins"] == 1
    assert stats["win_rate"] == 0.2
    assert stats["win_ci95"] == list(wilson(1, 5))
    assert stats["outcomes"] == {"won": 1, "lost": 1, "truncated": 1, "dead_end": 1, "unfinished": 1}
    with pytest.raises(RuntimeError, match="one result per requested seed"):
        _panel_stats(rows[:-1], 5, 99)
    with pytest.raises(RuntimeError, match="one result per requested seed"):
        _panel_stats(rows[:-1] + rows[:1], 5, 99)


@pytest.mark.parametrize("args", [["--episodes", "0"], ["--batch", "-1"],
                                 ["--seed-mode", "canonical", "--seed-base", "-1"]])
def test_invalid_panel_rejected_before_backend_load(args):
    with pytest.raises(SystemExit) as exc:
        main(["--model", "unused", *args])
    assert exc.value.code == 2
