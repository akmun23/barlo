import numpy as np
from practice import advantages


def test_advantages_end_with_the_game_and_ignore_what_was_given_up():
    value = np.array([[.5, .5, .5, .5], [.6, .4, .9, .7], [.7, .2, .3, .8]])
    gone = np.array([[0, 2, 3, 0], [1, 0, 0, 0]])
    gain = advantages(value, gone, .5)
    np.testing.assert_allclose(gain[1], [.4, -.2, -.6, .1])
    np.testing.assert_allclose(gain[0], [.1 + .5 * .4, -.5, 0, .2 + .5 * .1])
