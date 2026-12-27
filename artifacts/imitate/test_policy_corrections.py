import copy

import numpy as np
import pytest
from policy_corrections import exact_outcome, qualified_credit


def outcome(target, clear):
    step = dict(
        illegal=False,
        dead_end=False,
        truncated=False,
        capacity_overflow=False,
        unsupported_public_evidence=False,
        terminated=not clear,
        won=False,
        approximate_rng_order=clear,
        blind_clear_prefix_count=int(clear),
        blind_clear_prefix_exact=clear,
    )
    return dict(trace=[target], clear=clear, step=step)


def test_exact_source_suppression_and_positive_local_credit_distinct():
    bad, good = [151, [0, 1]], [0, [2]]
    row = dict(
        status="qualified",
        objective="actual-exact-local-blind-survival",
        held=False,
        source=dict(source_arm=bad),
        incumbent=dict(arm=bad, score=[0.0, 0]),
        alternative=dict(arm=good, score=[100.0, 1]),
        recorded_source_qualified=True,
        recorded_source=bad,
        recorded_source_score=[0.0, 0],
        recorded_source_paired_gains=[1] * 8,
        incumbent_role="current_greedy",
        current_greedy=bad,
        paired_gains=[1] * 8,
        worlds=[
            dict(
                world=i,
                recorded_source=outcome(bad, False),
                incumbent=outcome(bad, False),
                alternative=outcome(good, True),
            )
            for i in range(8)
        ],
    )
    assert qualified_credit(row) == 0
    positive = copy.deepcopy(row)
    positive.update(recorded_source_qualified=False, source=dict(source_arm=good))
    assert qualified_credit(positive) == 1
    withheld = copy.deepcopy(row)
    withheld["held"] = True
    assert qualified_credit(withheld) is None
    uncertain = copy.deepcopy(row)
    uncertain["worlds"][0]["alternative"]["step"]["blind_clear_prefix_exact"] = False
    assert qualified_credit(uncertain) is None
    uncertain = copy.deepcopy(row)
    uncertain["worlds"][0]["recorded_source"]["step"]["approximate_rng_order"] = True
    assert qualified_credit(uncertain) is None
    duplicate = copy.deepcopy(row)
    duplicate["worlds"][1]["world"] = 0
    with pytest.raises(ValueError, match="independent"):
        qualified_credit(duplicate)


def test_policy_credit_never_changes_terminal_value_targets():
    import torch
    from train_games import mixed

    # Mixed stream retains exact terminal labels and game IDs separately from
    # the scoped policy weight, including a positive action in a lost game.
    game = np.array([0, 1, 2])
    won = np.array([1.0, 0.0, 0.0], np.float32)
    policy = np.array([0.0, 1.0, 0.0], np.float32)
    got = next(mixed([(policy, won, game)], 3, 1))
    np.testing.assert_array_equal(got[-2], won[got[-1]])
    lp = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    value = torch.tensor([0.4, 0.4, 0.4], requires_grad=True)
    learn = -(lp * torch.from_numpy(policy)).sum()
    worth = ((value - torch.from_numpy(won)) ** 2).sum()
    (learn + worth).backward()
    assert lp.grad.tolist() == [0.0, -1.0, 0.0]
    assert torch.all(value.grad != 0)


def test_exact_clear_prefix_does_not_consider_skip_or_approximate_loss():
    x = outcome([0, [0]], True)
    x["step"]["blind_clear_prefix_count"] = 0
    assert not exact_outcome(x, (0, (0,)), True)
    x = outcome([0, [0]], False)
    x["step"]["approximate_rng_order"] = True
    assert not exact_outcome(x, (0, (0,)), False)
