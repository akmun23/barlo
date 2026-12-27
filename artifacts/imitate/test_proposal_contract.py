from proposal_contract import PROPOSAL_SCHEMA, select_orders, select_plays
from short_contract import check_header


def test_keep_other_hand_classes_and_order_contrast():
    own = (1, (0, 1, 2, 3, 4))
    arms = [own, (1, (0, 1, 2, 4, 3)), (1, (0, 1, 3, 4, 5)), (1, (0, 1)), (1, (0, 2)), (1, (1,))]
    worth = {31: (1., 5.), 59: (1., 4.), 3: (0.5, 1.), 5: (0.1, 0.5)}
    names = {31: "flush", 59: "flush", 3: "pair", 5: "high", 2: None}
    out, receipt = select_plays(own, arms, worth, names, 1)
    assert (1, (0, 1, 2, 4, 3)) in out
    assert (1, (0, 1)) in out and (1, (0, 2)) in out
    assert own not in out and receipt["classes"] == 3
    assert (1, (1,)) not in out


def test_neutral_or_unmeasured_order_still_screened():
    own = (0, ())
    legal = [(13, (0, 1, 2)), (13, (2, 1, 0)), (13, (1, 0, 2))]
    out, receipt = select_orders(own, 13, legal, [((2, 1, 0), 0.)])
    assert out == [(13, (2, 1, 0)), (13, (1, 0, 2))]
    assert receipt == dict(legal=2, neutral=1, unmeasured=1)
    assert (13, (0, 1, 2)) not in out


def test_proposal_schema_must_match_for_label_reuse():
    expected = {"proposal_schema": PROPOSAL_SCHEMA}
    check_header(expected, expected)
    for older in ({}, {"proposal_schema": "pre-diversity"}):
        try:
            check_header(older, expected)
        except ValueError:
            continue
        raise AssertionError("incompatible proposal schema accepted")
