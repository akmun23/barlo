import numpy as np
from antezero_agent.env import DECKS
from practice import advantages
from train_games import held_out


def test_advantages_end_with_the_game_and_ignore_what_was_given_up():
    value = np.array([[.5, .5, .5, .5], [.6, .4, .9, .7], [.7, .2, .3, .8]])
    gone = np.array([[0, 2, 3, 0], [1, 0, 0, 0]])
    gain = advantages(value, gone, .5)
    np.testing.assert_allclose(gain[1], [.4, -.2, -.6, .1])
    np.testing.assert_allclose(gain[0], [.1 + .5 * .4, -.5, 0, .2 + .5 * .1])


def test_every_deck_is_held_out_alike():
    index = np.arange(20 * 300)
    np.testing.assert_array_equal(np.bincount(index[held_out(index)] % len(DECKS)), np.full(len(DECKS), 20))
