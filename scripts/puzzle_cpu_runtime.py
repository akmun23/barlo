"""Frozen CPU encoder; PyTorch policy and native card legality stay unchanged."""

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from puzzle_gpu_backend import PackedEncoder
from puzzle_rollout_compute import host_token_lengths
from torch import nn


class Export(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = PackedEncoder(encoder)

    def forward(self, tokens, pad, indices):
        self.encoder.real = indices
        return self.encoder(tokens, pad)


class OpenVinoEncoder(nn.Module):
    def __init__(self, model, threads):
        super().__init__()
        os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
        import openvino as ov

        tokens = torch.zeros(4, 17, model.d)
        pad = torch.arange(17)[None] >= torch.tensor([4, 12, 17, 7])[:, None]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "encoder.onnx"
            torch.onnx.export(
                Export(model.enc).eval(),
                (tokens, pad, (~pad).flatten().nonzero()[:, 0]),
                file,
                input_names=["tokens", "pad", "indices"],
                output_names=["out"],
                dynamic_axes={
                    "tokens": {0: "batch", 1: "length"},
                    "pad": {0: "batch", 1: "length"},
                    "indices": {0: "real_tokens"},
                    "out": {0: "batch", 1: "length"},
                },
                opset_version=17,
                dynamo=False,
            )
            core = ov.Core()
            self.compiled = core.compile_model(
                core.read_model(str(file)),
                "CPU",
                {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1},
            )

    def forward(self, x, src_key_padding_mask):
        pad = src_key_padding_mask.detach().numpy()
        inputs = [x.detach().numpy(), pad, np.flatnonzero(~pad.reshape(-1)).astype(np.int64)]
        return torch.from_numpy(self.compiled(inputs)[self.compiled.output(0)])


class OpenVinoRows:
    def __init__(self, model, threads):
        self.model = model
        self.original = model.enc
        self.encoder = OpenVinoEncoder(model, threads)

    def __call__(self, model, x, obs):
        if model is not self.model or model.enc is not self.original or x.device.type != "cpu":
            raise ValueError("frozen CPU encoder bound to its model")
        model.enc = self.encoder
        try:
            return model._rows(x, True, int(host_token_lengths(model, obs).max()))
        finally:
            model.enc = self.original


def fingerprint():
    from antezero_agent.models import layers, policy

    names = (
        Path(__file__),
        Path(__file__).with_name("puzzle_gpu_backend.py"),
        Path(__file__).with_name("puzzle_rollout_compute.py"),
        Path(layers.__file__),
        Path(policy.__file__),
    )
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in names}


def cpu_signature():
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        names = sorted({line.split(":", 1)[1].strip() for line in f if line.startswith("model name")})
    return {"cpu": names, "torch": str(torch.__version__)}


def qualified_cpu_threshold(root, model_sha):
    """Use the locally qualified library only on this device/model/thread count."""
    site = Path(root) / "artifacts/lab/cpu-runtime"
    path = site / "qualification.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    row = report.get("threads", {}).get(str(torch.get_num_threads()))
    if (
        report["device"] != cpu_signature()
        or report["model_sha"] != model_sha
        or report.get("source") != fingerprint()
        or not row
    ):
        return None
    if row["actions_diff"] or row["picks_diff"] or row["critic_max"] > 1e-5 or row["packed_s"] <= row["openvino_s"]:
        return None
    if str(site) not in sys.path:
        sys.path.insert(0, str(site))
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    import openvino as ov

    if report["openvino"] != ov.__version__:
        return None
    return math.ceil(row["roots"] * row["setup_s"] / (row["packed_s"] - row["openvino_s"]))
