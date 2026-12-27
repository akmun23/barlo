from short_contract import (
    VERSION,
    cash_differences,
    check_header,
    check_source,
    differences,
    estimate,
    held,
    milestone,
    rank,
    strata,
    target_identity,
    world_seed,
)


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
    a = [0, 4, 2, 0, 1, 6, 0.2, 0.3, endpoint]
    b = [0, 4, 2, 0, 1, 4, 0.7, 0.4, endpoint]
    c = [0, 3, 1, 0, 0, 20, None, None, None]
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
    assert differences([a], [[*b[:8], [0, 4, 1, 14, 7.0, 8.0]]], "capacity", 1) == []
    assert differences([a], [[*b[:6], 0.22, *b[7:]]], "capacity", 1) == [0]
    assert differences([a], [[1, *b[1:8], None]], "capacity", 1) == []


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


def test_cash_requires_complete_exact_same_endpoint_both_survive():
    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    a = [0, 3, 1, 0, 1, 4., None, None, endpoint]
    b = [0, 3, 1, 0, 1, 7., None, None, endpoint]
    assert cash_differences([a], [b], 1) == [3.]
    assert differences([a], [b], "survival", 1) == [0]
    assert differences([a], [b], "capacity", 1) == []
    assert cash_differences([a], [None], 1) == []
    assert cash_differences([a], [[*b[:3], 1, *b[4:]]], 1) == []
    assert cash_differences([a], [[*b[:4], 0, *b[5:]]], 1) == []
    assert cash_differences([a], [[*b[:8], None]], 1) == []
    assert cash_differences([a], [[*b[:8], [*endpoint[:-1], 10]]], 1) == []
    assert rank([a], True) == rank([b], True)  # cash is record-only
    try:
        check_header({"short_schema": "public-milestone-v2"}, {"short_schema": VERSION})
    except ValueError:
        pass
    else:
        raise AssertionError("old short labels accepted")
