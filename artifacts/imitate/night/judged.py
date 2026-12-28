"""One model in one file: the network and the judge that corrects its moves in a blind. RESEARCH ONLY, not a format any client can load.

  join   judged.py join OUT NETWORK JUDGE MARGIN     two files -> one
  split  judged.py split FILE NETWORK JUDGE          the same two files' contents back, bit for bit

The file has no "model" entry, so load_successor refuses it: loaded as a plain network it would play without the judge and nobody would notice.
Playing needs the game engine (REQUIRES): before a sale or a new joker order is weighed, the best hand afterwards is looked up in a redrawn world.
"""

import hashlib
import json
import pathlib
import sys

import torch

FORMAT = "barlo-judged-v1"
REQUIRES = ["engine-preview-v1"]


def digest(state):
    """Of names, shapes, types and contents: two states with one digest are the same numbers."""
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].contiguous().cpu()
        h.update(f"{k}|{tuple(v.shape)}|{v.dtype}|".encode())
        h.update(v.flatten().view(torch.uint8).numpy().tobytes() if v.numel() else b"")
    return h.hexdigest()


def join(network, judge, margin):
    ck, ju = (torch.load(p, map_location="cpu", weights_only=True) for p in (network, judge))
    nets = {f"{i}.{k}": v for i, w in enumerate(ju["nets"]) for k, v in w.items()}
    head = dict(
        format=FORMAT,
        requires=REQUIRES,
        margin=float(margin),
        judge_state=int(ju["s"]),
        judge_move=int(ju["f"]),
        judges=len(ju["nets"]),
        positions=int(ju["positions"]),
        network_sha=digest(ck["model"]),
        judge_sha=digest(nets),
    )
    return dict(
        head=head, config=ck["config"], successor_contract=ck["successor_contract"], network=ck["model"], judge=nets
    )


def read(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if set(ck) != {"head", "config", "successor_contract", "network", "judge"} or ck["head"].get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file")
    if ck["head"]["requires"] != REQUIRES:
        raise ValueError(f"this model needs {ck['head']['requires']}, this code offers {REQUIRES}")
    if digest(ck["network"]) != ck["head"]["network_sha"] or digest(ck["judge"]) != ck["head"]["judge_sha"]:
        raise ValueError("the numbers in the file are not those it was made with")
    return ck


def is_judged(path):
    return "head" in torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def judge_part(ck):
    h = ck["head"]
    nets = [
        {k.split(".", 1)[1]: v for k, v in ck["judge"].items() if k.split(".", 1)[0] == str(i)}
        for i in range(h["judges"])
    ]
    return dict(nets=nets, s=h["judge_state"], f=h["judge_move"], positions=h["positions"])


def network_part(ck, groups, native, receipt, device="cpu"):
    """The network alone, for searches that ask it many questions. It is NOT the player: it lacks the judge."""
    import successor_actor as exact
    from antezero_agent.models import _make

    model = _make(ck["config"], groups)
    exact.validate_native(native, model.actions, model.sel_verbs, receipt, exact.native_binary_sha(native))
    if exact.model_schema(ck["successor_contract"]) != exact.model_schema(receipt):
        raise ValueError("the model was made for another contract")
    return exact.initialize_model(model, ck["network"]).float().to(device).eval()


class Judged(torch.nn.Module):
    """act() is the whole player: the network's likeliest move, never one that changes nothing, and the judge's move where it expects more."""

    def __init__(self, path, groups, native, receipt, device="cuda"):
        super().__init__()
        import judge

        ck = read(path)
        self.network = network_part(ck, groups, native, receipt, device)
        self.judge = judge.Judge(judge_part(ck), ck["head"]["margin"], device)
        self.nets = torch.nn.ModuleList(self.judge.nets)  # the judge's numbers are parameters of this one model
        self.device, self.useful, self.head = device, judge.useful, ck["head"]
        self.encoder_type = None

    def act(self, b, packet, preview):
        """b: the raw arrays of the engine; preview(rows, moves): whatif.best_after for them. -> actions, picks, number of moves the judge replaced"""
        import numpy as np
        import successor_actor as exact
        from label_batch import HalfPrecision

        if preview is None:
            raise ValueError("this model cannot play without the engine's preview")
        c = packet.device(self.device, b[4])
        legal, spec = torch.from_numpy(b[2]).to(self.device).bool(), torch.from_numpy(b[3]).to(self.device).long()
        x = torch.from_numpy(np.concatenate(b[:2], 1)).to(self.device)
        o = exact.successor_forward(
            self.network,
            x,
            b[0],
            c,
            encoder_type=HalfPrecision if self.device == "cuda" else self.encoder_type,
            amp=self.device == "cuda",
        )
        a, p, *_ = exact.macros(self.network, o, c, legal, spec, b[4])
        a, p = a.cpu().numpy().copy(), p.cpu().numpy().astype(np.int32).copy()
        for j, m in self.useful(self.network, b, packet, c, o, legal, spec, a, p).items():
            a[j], p[j] = m[1], m[2]
        swap = self.judge(self.network, b, packet, c, o, legal, spec, a, p, preview)
        for j, m in swap.items():
            a[j], p[j] = m[1], m[2]
        return a, p, len(swap)


def main():
    if sys.argv[1] == "join":
        out = pathlib.Path(sys.argv[2])
        torch.save(join(*sys.argv[3:6]), out)
        print(out, json.dumps(read(out)["head"], indent=1))
    elif sys.argv[1] == "split":
        ck = read(sys.argv[2])
        torch.save(
            dict(model=ck["network"], config=ck["config"], successor_contract=ck["successor_contract"]), sys.argv[3]
        )
        torch.save(judge_part(ck), sys.argv[4])


if __name__ == "__main__":
    main()
