"""The policy's encoder on a processor alone, run by OpenVINO: the same numbers as PyTorch, faster.

RESEARCH ONLY. Precision is f32 (exact), bf16 (AMD Zen 4 and later, Intel Sapphire Rapids and later) or
i8 (weights and activations in 8 bits, activations scaled per group of 32 numbers).
"""

import computed
import numpy as np
import openvino as ov
import torch
from openvino import opset13 as op


def _graph(layers, precision):
    h, dh = layers[0].self_attn.h, layers[0].self_attn.dh
    d = h * dh
    tokens = z = op.parameter([-1, d], np.float32)
    real, back = op.parameter([-1], np.int64), op.parameter([-1], np.int64)
    mask = op.parameter([-1, 1, 1, -1], bool)
    shape = op.shape_of(mask)
    batch, length = (op.gather(shape, [k], 0) for k in (0, 3))

    def linear(x, weight, bias):
        w = weight.detach().numpy()
        if precision == "i8":
            scale = np.abs(w).max(1, keepdims=True) / 127
            w = op.multiply(op.convert(op.constant(np.round(w / scale).astype(np.int8)), np.float32), scale.astype(np.float32))
        return op.add(op.matmul(x, w, False, True), bias.detach().numpy()[None])

    def norm(x, layer):
        x = op.mvn(x, np.array([-1]), True, layer.eps, "inside_sqrt")
        return op.add(op.multiply(x, layer.weight.detach().numpy()[None]), layer.bias.detach().numpy()[None])

    for layer in layers:
        attn = layer.self_attn
        q = linear(norm(z, layer.norm1), attn.in_proj_weight, attn.in_proj_bias)
        # Place 0 holds zeros, for the places without a token.
        q = op.gather(op.concat([np.zeros((1, 3 * d), np.float32), q], 0), back, 0)
        q = op.transpose(op.reshape(q, op.concat([batch, length, np.array([3, h, dh])], 0), False), [2, 0, 3, 1, 4])
        q, k, v = (op.gather(q, np.int64(i), 0) for i in range(3))
        a = op.scaled_dot_product_attention(q, k, v, mask)
        a = op.gather(op.reshape(op.transpose(a, [0, 2, 1, 3]), [-1, d], False), real, 0)
        z = op.add(z, linear(a, attn.out_proj.weight, attn.out_proj.bias))
        a = op.relu(linear(norm(z, layer.norm2), layer.linear1.weight, layer.linear1.bias))
        z = op.add(z, linear(a, layer.linear2.weight, layer.linear2.bias))
    return ov.Model([z], [tokens, real, back, mask])


def encoder(model, precision="f32", threads=1):
    """A stand-in for `computed.WithTokens`, compiled for this model."""
    # OpenVINO would bind its thread to a processor, and separate processes all to the same one.
    options = {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1, "ENABLE_CPU_PINNING": False,
               "INFERENCE_PRECISION_HINT": "bf16" if precision == "bf16" else "f32"}
    if precision == "i8":
        options["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = 32
    request = ov.Core().compile_model(_graph(model.enc.layers, precision), "CPU", options).create_infer_request()

    class Encoder(computed.WithTokens):
        def forward(self, x, src_key_padding_mask):
            x = self.add(x) if self.add is not None else x
            b, length, d = x.shape
            flat, real = x.reshape(b * length, d), self.real
            back = np.zeros(b * length, np.int64)
            back[real.numpy()] = np.arange(1, len(real) + 1)
            out = request.infer([flat.index_select(0, real).numpy(), real.numpy(), back, ~src_key_padding_mask[:, None, None].numpy()], share_inputs=True)[0]
            return x.new_zeros(b * length, d).index_copy(0, real, torch.from_numpy(out.copy())).view(b, length, d)

    return Encoder
