"""Two recorded cases that an earlier version listed wrongly, and Campfire. Needs the recorded games (night/) and their engine."""

import json
from pathlib import Path

import numpy as np
import pytest

own = Path("artifacts/imitate/night/own_all")
if not own.exists():
    pytest.skip("the recorded games are not here", allow_module_level=True)

from antezero_agent.env import DECKS, BalatroVecEnv  # noqa: E402
from nonsense import VERB, exact, examine, research_options, scripts  # noqa: E402


def found(file, row):
    with np.load(own / f"{file}.npz") as z:
        first, off, index = json.loads(str(z["head"]))["first"], np.r_[0, np.cumsum(z["n"])], z["index"]
        moves = z["moves"][off[row] : off[row + 1]]
    seed = first + int(index[row])
    env = BalatroVecEnv(1, threads=1, **exact.exact_options({**research_options(), "record": True}))
    head, lines = scripts(env, [dict(seed=seed, deck=DECKS[seed % len(DECKS)], moves=moves)])
    env.close()
    return (moves, *examine(head[0], lines[0], moves))


def test_money_lost_for_a_vagabond_bought_later_in_the_shop():
    moves, out, why = found(44, 220)
    assert VERB[moves[148][0]] == "BUY" and VERB[moves[149][0]].startswith("SELL")
    assert not [f for f in out if f[0] == 148] and why["resale: less money can help a Vagabond"] >= 1


def test_three_moves_in_a_circle_are_no_pair():
    _, out, _ = found(14, 165)
    assert not [f for f in out if f[1] == "undone" and f[0] == 272]


def test_ordered_public_candidates_natural_first():
    from ordered_clear import candidates

    p = np.array([[7, 24, 0, 0]], dtype=np.int32)
    v = np.array([[[1.0, 1.0], [0.7, 0.9], [0.0, 0.0], [0.0, 0.0]]], dtype=np.float32)
    mask = np.ones((1, len(exact.CANONICAL_ACTIONS)), dtype=np.bool_)
    data = {"a7": p, "a8": v, "a2": mask}
    incumbent = (exact.CANONICAL_ACTIONS.index("PLAY"), (5,))
    natural = candidates(data, 0, incumbent, natural=True)
    complete = candidates(data, 0, incumbent)
    assert len(natural) == 3 and len(complete) == 9
    assert natural[0] == complete[0] == incumbent
    assert (incumbent[0], (2, 1, 0)) in complete
