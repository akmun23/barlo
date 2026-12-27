import json

import numpy as np
from short_contract import (
    VERSION,
    capture_survival,
    cash_differences,
    check_header,
    check_source,
    confirmation_receipt,
    differences,
    estimate,
    held,
    milestone,
    rank,
    scout_keep,
    scout_summary,
    strata,
    target_identity,
    withheld_short,
    world_seed,
)


def short_row(row):
    return [*row, [int(row[4]), int(row[3]), 1, "blind_clear" if row[4] else "terminal_loss"], True]


def test_equal_public_milestone_and_terminal():
    assert not milestone("blind", 3, 3, 3, False, False, 0)
    assert not milestone("blind", 3, 2, 4, False, False, 0)  # voucher reversal
    assert milestone("blind", 3, 4, 2, False, False, 0)
    assert not milestone("blind", 3, 5, 2, False, False, 0)  # overjump
    assert not milestone("blind", 3, 4, 2, False, False, 2)
    assert not milestone("blind", 3, 4, 2, False, False, 3)
    assert not milestone("play", 3, 3, 1, False, False, 2)  # unpaid RoundEval
    assert milestone("play", 3, 3, 1, False, False, 3)  # settled shop
    assert milestone("play", 3, 3, 1, False, False, 0)  # auto-advanced shop; no cash endpoint
    assert not milestone("play", 3, 3, 2, False, False, 3)
    assert milestone("play", 8, 8, 1, True, True, 2)
    assert not milestone("blind", 3, 4, 2, False, True, 9)
    assert milestone("blind", 8, 8, 2, True, True, 9)


def test_fixed_bank_and_auxiliary_contract():
    endpoint = [0, 4, 1, 13, 7.0, 8.0]
    a = short_row([0, 4, 2, 0, 1, 6, 0.2, 0.3, endpoint])
    b = short_row([0, 4, 2, 0, 1, 4, 0.7, 0.4, endpoint])
    c = short_row([0, 3, 1, 0, 0, 20, None, None, None])
    assert differences([a], [b], "terminal", 1) == [0]
    assert differences([a], [b], "survival", 1) == [0]
    assert differences([a], [b], "capacity", 1) == [1]
    assert differences([a], [c], "capacity", 1) == []
    assert rank([b], True) > rank([a], True) > rank([c], True)
    assert differences([a], [None], "terminal", 1) == []
    assert estimate([a] * 8, [b] * 8, "capacity", 8)["direction"] == "rival"
    assert estimate([b] * 8, [a] * 8, "capacity", 8)["direction"] == "own"
    assert estimate([a] * 8, [b] * 7 + [None], "capacity", 8)["direction"] == "abstain"
    assert estimate([a] * 8, [b] * 7 + [None], "survival", 8)["direction"] == "abstain"
    assert estimate([a] * 8, [b] * 7, "capacity", 8)["direction"] == "abstain"
    approximate = [*b[:3], 1, *b[4:]]
    assert strata([a] * 8, [b] * 6 + [approximate, None], 8) == dict(expected=8, observed=8, exact=6, approximate=1, withheld=1)
    assert estimate([a] * 8, [b] * 7 + [approximate], "capacity", 8)["direction"] == "abstain"
    assert differences([a], [[*b[:8], [0, 4, 1, 14, 7.0, 8.0], *b[9:]]], "capacity", 1) == []
    assert differences([a], [[*b[:6], 0.22, *b[7:]]], "capacity", 1) == [0]
    assert differences([a], [[1, *b[1:8], None, *b[9:]]], "capacity", 1) == []


def test_target_identity_uses_public_observation():
    obs = [0.0] * 100
    obs[0], obs[26], obs[27] = 1.0, 1.0, 13.0
    obs[90], obs[92] = 7.0, 8.0
    assert target_identity(obs, 4, 50) == [0, 4, 1, 13, 7.0, 8.0]
    obs[26] = 2
    assert target_identity(obs, 4, 50) is None


def test_group_split_all_decks():
    assert set(i % 15 for i in range(3000) if held(i, 10)) == set(range(15))
    assert held(123, 10) == held(123, 10)



def test_exact_small_discordance_is_not_significant():
    a, b = [0, 3, 0, 0], [1, 8, 0, 0]
    assert estimate([a] * 8, [b] * 5 + [a] * 3, "terminal", 8)["direction"] == "abstain"
    assert estimate([a] * 8, [b] * 6 + [a] * 2, "terminal", 8)["p"] == 2 / 64
    assert estimate([a] * 8, [b] * 6 + [a] * 2, "terminal", 8)["direction"] == "rival"


def test_provenance_and_nonoverlapping_redraws():
    def rejects(f, *args):
        try:
            f(*args)
        except ValueError:
            return
        raise AssertionError("invalid receipt accepted")

    check_header({"native": "x", "model": "a"}, {"native": "x"})
    rejects(check_header, {"native": "x"}, {"native": "y"})
    rejects(check_header, {"native": "x"}, {"schema": "v1"})
    root = {"seed": 91, "deck": "b_red", "script": "seed XYZ deck b_red stake 8\n"}
    assert check_source(root, {"sha": "q"}, {"91": "XYZ"}) == {"source_sha": "q", "lineage": "XYZ"}
    rejects(check_source, root, {"sha": "q"}, {"91": "VW"})
    rejects(check_source, root, {"sha": "q"}, {"92": "XYZ"})
    assert len({world_seed(900, 12, i, j) for i in range(50) for j in range(12)}) == 600
    rejects(world_seed, 900, 12, 0, 12)



def test_play_cash_endpoint_uses_next_slot_and_same_round():
    obs = [0.0] * 100
    obs[3], obs[11], obs[26], obs[27] = 1.0, 9.0, 1.0, 13.0
    obs[90], obs[91], obs[92] = 7.0, 7.5, 8.0
    assert target_identity(obs, 3, 50, play_root=(3, 9, 1)) == [3, 3, 2, 13, 7.5, 8.0, 9]
    obs[26] = 2
    assert target_identity(obs, 3, 50, play_root=(3, 9, 2)) == [3, 3, 3, 13, 8.0, 8.0, 9]
    obs[26] = 1
    assert target_identity(obs, 4, 50, play_root=(3, 9, 3)) == [3, 4, 1, 13, 7.0, 8.0, 9]
    assert target_identity(obs, 3, 50, play_root=(3, 9, 3)) is None
    assert target_identity(obs, 4, 50, play_root=(3, 10, 3)) is None
    obs[3], obs[0] = 0., 1.
    assert target_identity(obs, 4, 50, play_root=(3, 9, 3)) is None


def test_cash_scout_retains_incumbent_and_economic_arm_under_same_budget():
    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    own = short_row([0, 3, 1, 0, 1, 4., .2, .3, endpoint])
    capacity = short_row([0, 3, 1, 0, 1, 2., .7, .8, endpoint])
    economic = short_row([0, 3, 1, 0, 1, 7., .19, .29, endpoint])
    assert rank([capacity], True) > rank([own], True) > rank([economic], True)
    arms = [10, 11, 12, 13]
    bank = {10: [own]*8, 11: [capacity]*8, 12: [economic]*8, 13: [own]*8}
    assert scout_keep(arms, bank, 3) == [10, 11, 12]
    assert scout_keep([10, 11, 12], bank, 2) == [10, 12]
    assert scout_summary(bank[10], bank[12])["economic"]
    # A scout is not a new confirmation/training objective.
    assert differences(bank[10], bank[12], "capacity", 8) == [0]*8
    assert cash_differences(bank[10], bank[12], 8) == [3.]*8


def test_cash_scout_excludes_unmatched_quality_and_real_tradeoffs():
    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    a = short_row([0, 3, 1, 0, 1, 4., .2, .3, endpoint])
    b = short_row([0, 3, 1, 0, 1, 7., .19, .29, endpoint])
    for invalid in (None, [*b[:3], 1, *b[4:]], [*b[:4], 0, *b[5:]],
                    [*b[:8], [0, 4, 1, 13, 7.0, 8.0], *b[9:]], [*b[:6], None, *b[7:]]):
        assert not scout_summary([a]*8, [b]*7 + [invalid])["economic"]
    # Negative aggregate cash, and large mean capacity losses on either axis,
    # lose the economy reservation (not a verdict against the move).
    assert not scout_summary([a]*8, [b]*5 + [[*b[:5], -10., *b[6:]]]*3)["economic"]
    for adverse in ([*b[:7], .1, endpoint, *b[9:]], [*b[:6], .0, *b[7:]]):
        q = scout_summary([a]*8, [adverse]*8)
        assert q["cash_candidate"] and not q["economic"]
    # A survival win is real progress even if it is less economical.
    fail = short_row([0, 3, 1, 0, 0, None, None, None, None])
    bank = {0: [a]*7 + [fail], 1: [b]*7 + [fail], 2: [a]*8}
    assert scout_keep([0, 1, 2], bank, 2) == [0, 2]


def test_cash_scout_keeps_stochastic_tradeoff_and_reports_downside():
    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    a = short_row([0, 3, 1, 0, 1, 4., .2, .3, endpoint])
    b = short_row([0, 3, 1, 0, 1, 7., .19, .29, endpoint])
    adverse = short_row([0, 3, 1, 0, 1, 2., .1, .2, endpoint])
    q = scout_summary([a]*8, [b]*7 + [adverse])
    assert q["economic"] and q["cash"] == 19/8
    assert q["cash_better"] == 7 and q["cash_worse"] == 1 and q["cash_worst"] == -2
    assert q["next_adverse"] == q["boss_adverse"] == 1
    assert abs(q["next_worst"] + .1) < 1e-8 and abs(q["boss_worst"] + .1) < 1e-8
    assert scout_keep([0, 1], {0: [a]*8, 1: [b]*7 + [adverse]}, 2) == [0, 1]


def test_cash_requires_complete_exact_same_endpoint_both_survive():
    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    a = short_row([0, 3, 1, 0, 1, 4., None, None, endpoint])
    b = short_row([0, 3, 1, 0, 1, 7., None, None, endpoint])
    assert cash_differences([a], [b], 1) == [3.]
    assert differences([a], [b], "survival", 1) == [0]
    assert differences([a], [b], "capacity", 1) == []
    assert cash_differences([a], [None], 1) == []
    assert cash_differences([a], [[*b[:3], 1, *b[4:]]], 1) == []
    assert cash_differences([a], [[*b[:4], 0, *b[5:]]], 1) == []
    assert cash_differences([a], [[*b[:8], None, *b[9:]]], 1) == []
    assert cash_differences([a], [[*b[:8], [*endpoint[:-1], 10], *b[9:]]], 1) == []
    assert rank([a], True) == rank([b], True)  # cash is record-only
    try:
        check_header({"short_schema": "public-milestone-v3"}, {"short_schema": VERSION})
    except ValueError:
        pass
    else:
        raise AssertionError("old short labels accepted")


def test_native_numpy_cash_scout_roundtrips_json():
    a = short_row([0, 3, 1, 0, np.int32(1), np.float64(3), np.float32(.2), np.float32(.3), [3, 3, 2, 13, 7.5, 8.0, 9]])
    b = [*a[:5], np.float64(6), *a[6:]]
    summary = scout_summary([a] * 8, [b] * 8)
    assert summary["economic"] and summary["cash_better"] == 8
    assert json.loads(json.dumps(summary)) == summary



def test_exact_clear_prefix_survives_later_approximation_but_not_for_economy():
    loss = short_row([0, 1, 0, 0, 0, None, None, None, None])
    proof = capture_survival(None, kind="play", clears=1, won=False, terminated=False, reached=False,
                             invalid=False, approximate=False, step=2)
    assert proof == [1, 0, 2, "blind_clear"]
    assert capture_survival(proof, kind="play", clears=0, won=False, terminated=False, reached=True,
                            invalid=False, approximate=True, step=3) == proof
    endpoint = [3, 1, 2, 13, 7., 8., 1]
    clear = [0, 1, 1, 1, 1, 4., .2, .3, endpoint, proof, True]
    bad_after = withheld_short(proof)
    assert estimate([loss]*8, [clear]*8, "survival", 8)["direction"] == "rival"
    assert estimate([loss]*8, [bad_after]*8, "survival", 8)["direction"] == "rival"
    assert estimate([loss]*8, [bad_after]*8, "terminal", 8)["direction"] == "abstain"
    assert cash_differences([clear]*8, [clear]*8, 8) == []
    assert estimate([clear]*8, [clear]*8, "capacity", 8)["direction"] == "abstain"
    receipt = confirmation_receipt([loss]*8, [bad_after]*8, 8, 10, True)
    assert receipt["withheld"] == 8 and receipt["objectives"]["survival"]["exact"] == 8
    assert receipt["objectives"]["capacity"]["withheld"] == 8
    summary = scout_summary([loss]*8, [bad_after]*8)
    assert summary["complete"] and summary["survival"] == 1 and not summary["economic"]


def test_invalid_clear_and_full_path_milestone_are_not_exact_prefixes():
    import pytest

    base = dict(kind="play", clears=1, won=False, terminated=False, reached=True, step=1)
    assert capture_survival(None, **base, invalid=True, approximate=False) is None
    approximate = capture_survival(None, **base, invalid=False, approximate=True)
    assert approximate == [1, 1, 1, "blind_clear"]
    assert estimate([withheld_short(approximate)]*8, [withheld_short(approximate)]*8, "survival", 8)["n"] == 0
    nonplay = capture_survival(None, **dict(base, kind="shop"), invalid=False, approximate=True)
    assert nonplay == [1, 1, 1, "milestone"] and withheld_short(nonplay) is None
    assert capture_survival(None, **dict(base, kind="shop"), invalid=True, approximate=False) is None
    with pytest.raises(ValueError):
        strata([[0, 3, 1, 0, 1, None, None, None, None]], [None], 1, "survival")
