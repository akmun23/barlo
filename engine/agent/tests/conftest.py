"""Shared helpers of the agent's tests."""
from antezero_agent.env import ACTIONS, SEL_VERBS

REORDER_JOKERS = ACTIONS.index("REORDER_JOKERS")
SINGLE_CHOICES = [ACTIONS.index("CASH_OUT"), ACTIONS.index("SELECT_BLIND")]


def step_recorded(env, action, picks):
    """One step of a recording made when the environment itself took a cash-out or
    a boss blind that was the only way on; both are the player's own steps now.
    It named at most five jokers of an order, the others staying behind them."""
    for only in SINGLE_CHOICES:
        masks = env.action_masks()
        if not masks[action] and masks[only]:
            env.step((only, []))
    if action == REORDER_JOKERS:
        owned = int(env.sel_specs()[SEL_VERBS.index("REORDER_JOKERS")][1])
        picks = [*picks, *(i for i in range(owned) if i not in picks)]
    return env.step((action, picks))
