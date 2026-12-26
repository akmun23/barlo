"""Pure panel and outcome tests; no native games or weights."""

from dataclasses import replace

import numpy as np
import pytest
from successor_actor import CANONICAL_ACTIONS
from successor_macro_probe import _SIZE, Budget, UnavailableProbe, complete, design, observe, visible

PLAY, DISCARD, ORDER = map(CANONICAL_ACTIONS.index, ('PLAY', 'DISCARD', 'REORDER_JOKERS'))
ROOT = dict(action=PLAY, picks=[1, 0], script='seed EXAMPLE', fingerprint=[0, 1])
ARMS = ((PLAY, (1, 0)), (PLAY, (0, 1)), (DISCARD, (0,)), (ORDER, (6, 5, 4, 3, 2, 1, 0)))


def obs(phase=1):
    row = np.zeros(_SIZE, np.float32)
    row[phase] = 1
    row[10:17] = (2, 4, 8, 2, 1, 90, 300)
    return row


def test_same_worlds_order_and_budget():
    arms, worlds = design(ROOT, ARMS)
    assert arms == ARMS and len(worlds) == len(set(worlds)) == 4
    assert all(w >= 1 << 63 for w in worlds)
    assert design(ROOT, (ARMS[0], ARMS[2], ARMS[1]))[1] == worlds
    assert design(dict(ROOT, fingerprint=[2, 3]), ARMS)[1] != worlds
    with pytest.raises(UnavailableProbe, match='budget'):
        design(ROOT, ARMS, Budget(max_arms=3))
    for bad in ((ARMS[1], ARMS[0]), (ARMS[0], ARMS[0]), (ARMS[0], (PLAY, (1, 1)))):
        with pytest.raises(ValueError):
            design(ROOT, bad)


def panel():
    active = np.array([1, 0, 1], np.uint8)
    on = np.flatnonzero(active)
    info = {name: np.zeros(3, np.int32) for name in ('illegal', 'capacity_overflow', 'unsupported_public_evidence',
            'truncated', 'dead_end', 'terminated', 'won', 'ante', 'round', 'blinds', 'dollars', 'played_cards')}
    info.update(ante=np.array([2, -1, 2]), round=np.array([4, -1, 4]), dollars=np.array([8, -1, 8]),
                hand_score=np.array([120., -1, 0.]), score=np.array([210., -1, 0.]), played_cards=np.array([2, -1, 0]))
    post = np.stack((obs(), obs(), obs()))
    post[0] = np.nan  # terminated lane cannot read stale or invalid obs
    info['terminated'][0] = 1
    before = [visible(obs())] * 2
    return info, active, on, before, post


def read(info, active, on, before, post):
    return observe(info, active, on, (ARMS[0], ARMS[2]), (7, 7), before, post, ['action-choice'] * 2)


def test_actual_terminal_no_stale_resources_and_nonplay_no_score():
    info, active, on, before, post = panel()
    played, discarded = read(info, active, on, before, post)
    assert played.terminated and not played.won and played.after is None and played.hand_score == 120 and played.terminal_round_chips == 210
    assert discarded.after.hands == 2 and discarded.after.discards == 1 and discarded.hand_score is None
    assert discarded.dollars_whole == 8 and discarded.strategic_value.startswith('unresolved')
    assert discarded.before == before[1]


@pytest.mark.parametrize('bad', ['illegal', 'capacity_overflow', 'unsupported_public_evidence', 'truncated', 'dead_end'])
def test_abort_entire_invalid_panel(bad):
    info, active, on, before, post = panel()
    info[bad][2] = 1
    with pytest.raises(ValueError, match=bad.replace('_', '[-_]')):
        read(info, active, on, before, post)


def test_missing_or_mismatched_metric():
    info, active, on, before, post = panel()
    del info['hand_score']
    with pytest.raises(ValueError, match='hand_score'):
        read(info, active, on, before, post)
    info, active, on, before, post = panel()
    post[2, 10] = 3
    with pytest.raises(ValueError, match='mismatch'):
        read(info, active, on, before, post)
    info, active, on, before, post = panel()
    info['played_cards'][2] = 1
    with pytest.raises(UnavailableProbe, match='inconsistent'):
        read(info, active, on, before, post)


def test_complete_exact_cartesian_rows():
    outcomes = read(*panel())
    arms = ARMS[0], ARMS[2]
    both = outcomes + tuple(replace(o, world=8) for o in outcomes)
    assert [o.world for o in complete(arms, (7, 8), both[::-1])] == [7, 8, 7, 8]
    with pytest.raises(ValueError, match="incomplete"):
        complete((*arms, arms[0]), (7, 8), both)
    for bad in (both[:-1], (*both[:-1], both[0]), (*both[:-1], replace(both[-1], world=9))):
        with pytest.raises(ValueError, match='incomplete'):
            complete(arms, (7, 8), bad)
