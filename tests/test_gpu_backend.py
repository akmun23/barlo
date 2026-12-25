"""The packed encoder is the stock policy without the padding work."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("antezero_agent")

from antezero_agent.models.layers import FastEncoder, FastEncoderLayer  # noqa: E402
from puzzle_gpu_backend import PackedEncoder  # noqa: E402


def test_packed_tokens_have_the_stock_outputs_and_gradients():
    torch.manual_seed(2026)
    ref = FastEncoder(FastEncoderLayer(32, 4), 2)
    packed = PackedEncoder(ref)
    lengths = np.array([4, 9, 6, 12])
    x = torch.randn(4, 12, 32, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    pad = torch.arange(12)[None] >= torch.tensor(lengths)[:, None]
    packed.configure(lengths, 12, x.device)
    a, b = ref(x, pad), packed(z, pad)
    torch.testing.assert_close(a[~pad], b[~pad], atol=2e-6, rtol=2e-5)
    a[~pad].square().mean().backward()
    grads = [p.grad.clone() for p in ref.parameters()]
    ref.zero_grad()
    b[~pad].square().mean().backward()
    torch.testing.assert_close(x.grad, z.grad, atol=2e-6, rtol=2e-5)
    for g, p in zip(grads, ref.parameters(), strict=True):
        torch.testing.assert_close(g, p.grad, atol=2e-6, rtol=2e-5)
