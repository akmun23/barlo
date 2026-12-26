"""Real native inputs for the compute tests: each game's first blind choice and its first hand."""
import research_config as mh
import numpy as np
from antezero_agent.env import ACTIONS, BalatroVecEnv


def first_views(decks, seed=1205):
    """The env's token groups, and (obs, sel, mask, spec, hctx) per view: blind choice, hand, blind choice..."""
    env = BalatroVecEnv(len(decks), threads=2, **mh.options())
    try:
        for i, deck in enumerate(decks):
            env.set_deck(i, deck, 8)
        buffers = env._obs, env._sel, env._masks, env._specs, env._hctx
        env.reset(np.arange(len(decks), dtype=np.uint64) + seed)
        blind = [tuple(z[i].copy() for z in buffers) for i in range(len(decks))]
        env.step(np.full(len(decks), ACTIONS.index("SELECT_BLIND"), np.int32))
        hand = [tuple(z[i].copy() for z in buffers) for i in range(len(decks))]
        return env.groups, [v for pair in zip(blind, hand, strict=True) for v in pair]
    finally:
        env.close()
