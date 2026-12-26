"""Small deterministic invariants for the frozen shop residual experiment."""

import numpy as np
import torch
from shop_terminal_residual import CAP, grouped_weights, residual, select


def test_nonshop_and_zero_residual_are_identity():
    net = torch.nn.Linear(2, 1)
    x = torch.ones(3, 2)
    assert torch.equal(residual(net, x, "blind"), torch.zeros(3))
    with torch.no_grad():
        net.weight.zero_()
        net.bias.zero_()
    assert torch.equal(residual(net, x, "shop"), torch.zeros(3))
    base = np.array([-0.5, -0.5, -2.0])
    assert select(base, np.zeros(3), 1) == 1
    assert select(base, np.array([9.0, 0.0, 0.0]), 1, enabled=False) == 1


def test_bounded_correction_and_retention():
    net = torch.nn.Linear(2, 1)
    with torch.no_grad():
        net.weight.fill_(100)
        net.bias.zero_()
    assert residual(net, torch.ones(3, 2), "shop").abs().max() <= CAP
    assert select(np.array([0.0, -0.1]), np.array([-0.1, 0.1]), 0) == 1
    assert select(np.array([0.0, -2.0]), np.array([-CAP, CAP]), 0) == 0


def test_source_group_weight_invariant():
    roots = [
        {"script": "seed AA deck b_red stake 8"},
        {"script": "seed AA deck b_blue stake 8"},
        {"script": "seed BB deck b_red stake 8"},
    ]
    w = grouped_weights([0, 1, 1, 2], roots)
    assert torch.isclose(w[:3].sum(), torch.tensor(1.0))
    assert w[3] == 1
