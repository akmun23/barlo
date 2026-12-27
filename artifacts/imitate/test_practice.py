from types import SimpleNamespace

import numpy as np
import pytest
from antezero_agent.env import DECKS
from practice import advantages
from train_games import SUPERVISION_SCHEMA, held_out, require_resume_receipt, supervision_receipt


def test_advantages_end_with_the_game_and_ignore_what_was_given_up():
    value = np.array([[.5, .5, .5, .5], [.6, .4, .9, .7], [.7, .2, .3, .8]])
    gone = np.array([[0, 2, 3, 0], [1, 0, 0, 0]])
    gain = advantages(value, gone, .5)
    np.testing.assert_allclose(gain[1], [.4, -.2, -.6, .1])
    np.testing.assert_allclose(gain[0], [.1 + .5 * .4, -.5, 0, .2 + .5 * .1])


def test_every_deck_is_held_out_alike():
    index = np.arange(20 * 300)
    np.testing.assert_array_equal(np.bincount(index[held_out(index)] % len(DECKS)), np.full(len(DECKS), 20))


def test_ordered_supervision_resume_receipt_is_objective_and_corpus_bound():
    games = SimpleNamespace(start=[("b_red", 7)], moves=np.array([[0, 3, 1, -1]], np.int16),
                            won=np.array([1.], np.float32), held=np.array([False]), at=np.array([0, 1]),
                            source=np.array(["own"]), good=np.array([True]), deck=np.array(["b_red"]),
                            teach=np.array([1.], np.float32))
    make = lambda: supervision_receipt(games, {"native": "receipt-native"}, "start-sha", False, .1)  # noqa: E731
    receipt = make()
    assert receipt["schema"] == SUPERVISION_SCHEMA and receipt == make()
    require_resume_receipt({"supervision": receipt}, receipt)
    with pytest.raises(ValueError, match="missing ordered-supervision"):
        require_resume_receipt({"step": 5}, receipt)  # legacy free-prefix optimizer state
    with pytest.raises(ValueError, match="ordered-supervision"):
        require_resume_receipt({"supervision": dict(receipt, schema="free-prefix")}, receipt)
    games.moves[0, 1:3] = [1, 3]  # same set, different ordered witness
    changed_order = make()
    assert changed_order["corpus"] != receipt["corpus"]
    with pytest.raises(ValueError, match="ordered-supervision"):
        require_resume_receipt({"supervision": changed_order}, receipt)
    games.moves[0, 1:3] = [3, 1]
    games.held[0] = True
    assert make()["corpus"] != receipt["corpus"]
    games.held[0] = False
    assert supervision_receipt(games, {"native": "receipt-native"}, "start-sha", True, .1) != receipt
    assert supervision_receipt(games, {"native": "receipt-native"}, "start-sha", False, .2) != receipt
    assert supervision_receipt(games, {"native": "other-native"}, "start-sha", False, .1) != receipt
    assert supervision_receipt(games, {"native": "receipt-native"}, "other-start", False, .1) != receipt


def test_behavior_counts_only_physical_identity_order_macros():
    from antezero_agent.env import ACTIONS
    from compare_games import behavior

    joker, hand = (ACTIONS.index(x) for x in ("REORDER_JOKERS", "REORDER_HAND"))
    moves = np.array([[joker, 0, 1, -1], [joker, 1, 0, -1], [0, 0, 1, -1],
                      [hand, 0, 1, 2], [hand, 1, 0, 2], [joker, -1, -1, -1]])
    identity, order = behavior(moves, [3, 3])
    np.testing.assert_array_equal(identity, [1, 1])
    np.testing.assert_array_equal(order, [2, 3])
    with pytest.raises(ValueError, match="lengths"):
        behavior(moves, [5])


def test_training_policy_validation_rejects_inactive_and_corrupt_picks():
    import successor_actor as exact
    from train_games import DISCARD, SELECTOR_MAP, validate_policy_targets

    action = exact.CANONICAL_ACTIONS.index("END_SHOP")
    play = exact.CANONICAL_ACTIONS.index("PLAY")
    a = np.array([action, play, DISCARD])
    spec = np.zeros((3, exact.N_SELECTORS, 3), np.int32)
    spec[:, :, 1] = -1
    spec[2, SELECTOR_MAP[DISCARD]] = [0, 5, 255]
    mask = np.zeros((3, exact.N_ACTIONS), bool)
    mask[np.arange(3), a] = True
    picks = np.full((3, exact.WIDTH), -1, np.int32)
    picks[2, :2] = [3, 1]
    discard = np.array([False, False, True])
    validate_policy_targets(mask, spec, a, picks, discard)
    for i, j, v in ((0, 0, 1), (1, 0, 2), (2, 2, -2), (2, 3, 4)):
        bad = picks.copy()
        bad[i, j] = v
        with pytest.raises(ValueError, match="inactive/padded"):
            validate_policy_targets(mask, spec, a, bad, discard)
    with pytest.raises(ValueError, match="discard set certificate"):
        validate_policy_targets(mask, spec, a, picks, np.zeros(3, bool))
