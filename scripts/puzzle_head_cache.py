"""Frozen-encoder features for training only policy/selection heads.

This is a research acceleration for head specialists, not a way to train full
models. Preserve original encoder dtype and its padded token outputs.
"""

from __future__ import annotations

import numpy as np
import torch
from antezero_agent.models.policy import C_BASE
from puzzle_gpu_backend import packed_forward
from puzzle_rollout_compute import host_token_lengths
from puzzle_train_compute import observation_rows


def inverse_layout(model, obs, length):
    n = len(obs)
    cards = obs[:, model.card_off : model.card_off + model.card_rows * model.cf].reshape(n, model.card_rows, model.cf)

    def part(name):
        off, r, c = model.g[name]
        return obs[:, off : off + r * c].reshape(n, r, c)

    tags = part("tags")[:, :, 0].astype(np.int64)
    deck = part("deck")
    center, edition, seal = (deck[:, :, i].astype(np.int64) for i in (1, 4, 5))
    special = (deck[:, :, 0] > 0) & ((center != C_BASE) | (edition > 0) | (seal > 0))
    keep = np.concatenate([np.ones((n, 4), bool), cards[:, :, 0] > 0, tags > 0, special], axis=1)
    order = np.argsort(~keep, axis=1, kind="stable")[:, :length]
    inv = np.zeros((n, keep.shape[1]), np.int16)
    np.put_along_axis(inv, order, np.broadcast_to(np.arange(length, dtype=np.int16), order.shape), axis=1)
    return torch.from_numpy(inv)


class FrozenHeadBank:
    """Store frozen h and inverse token maps on CPU, gathered for any row ordering."""

    def __init__(self, model, data, rows, batch=128, max_bytes=2 * 1024**3):
        self.model = model
        self.h = {}
        self.inv = {}
        self.nbytes = 0
        self.device = next(model.parameters()).device
        # Any trainable encoder parameter would make the cache stale.
        if any(
            p.requires_grad and not n.startswith(("verb_head", "glob_head", "sel_", "extras"))
            for n, p in model.named_parameters()
        ):
            raise ValueError("head cache requires the encoder and all other weights frozen")
        model.eval()
        captured = []
        handle = model.norm.register_forward_hook(lambda m, i, out: captured.append(out.detach()))
        try:
            with torch.no_grad():
                for rr in rows.split(batch):
                    host = observation_rows(data, rr)
                    obs = host.numpy()
                    ln = int(host_token_lengths(model, obs).max())
                    length = ln
                    x = host.to(self.device)
                    with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
                        packed_forward(model, x, torch.from_numpy(host_token_lengths(model, obs)))
                    h = captured.pop().cpu().contiguous()
                    inv = inverse_layout(model, obs, length)
                    lengths = host_token_lengths(model, obs)
                    self.nbytes += int(lengths.sum()) * h.shape[-1] * h.element_size() + inv.numel() * inv.element_size()
                    if self.nbytes > max_bytes:
                        raise MemoryError("frozen head cache exceeds its host memory budget")
                    for i, k in enumerate(rr.tolist()):
                        self.h[k] = h[i, :int(lengths[i])].clone()
                        self.inv[k] = inv[i]
        finally:
            handle.remove()

    def forward(self, model, x, rows):
        if model is not self.model:
            raise ValueError("features bound to original frozen encoder")
        rr = rows.tolist()
        hs = [self.h[i] for i in rr]
        length = max(t.shape[0] for t in hs)
        h = torch.zeros((len(rr), length, hs[0].shape[-1]), dtype=hs[0].dtype)
        for i, v in enumerate(hs):
            h[i, : len(v)] = v
        h = h.to(self.device)
        inv = torch.stack([self.inv[i] for i in rr]).long().to(self.device)
        n = h.shape[0]
        ro = h[:, 0]
        tok = inv[:, model.atok]
        logits_v = model.verb_head(h)
        card = logits_v[torch.arange(n, device=x.device)[:, None], tok, model.verb.clamp(min=0)]
        glob_l = model.glob_head(ro)[:, model.aslot.clamp(max=model.n_glob_act - 1)]
        logits = torch.where(model.verb >= 0, card, glob_l)
        v = model.v(ro).view(n, *model.v_shape)

        def gather(pos):
            return h.gather(1, pos[..., None].expand(-1, -1, h.shape[2]))

        from antezero_agent.models.hand_select import MAX_HAND

        off = model.tok_off["hand"]
        joff = model.tok_off["jokers"]
        hc = gather(inv[:, off : off + MAX_HAND])
        sel = gather(inv[:, model.sel_vtok])
        joker = gather(inv[:, joff : joff + 20])
        jc = model.part(x, "jokers")[..., 1].long()
        mods = (jc[..., None] == model.mod_centers).any(1)
        return logits, v, hc, sel, (model.part(x, "hand")[..., 1:4].long(), mods), joker

    def encoder(self, rows):
        return lambda model, x, _obs: self.forward(model, x, rows)


def select_head_cache(model, data, rows, source, joint, args, params):
    """Use head caching only when this device and actual training rows justify it."""
    import json
    import time

    if len(rows) < args.batch or args.epochs < 2:
        return None
    device = next(model.parameters()).device
    probe = rows[:min(len(rows), args.batch * 2)]
    parts = list(probe.split(args.batch))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def evaluate(cache):
        outputs = []
        sync()
        start = time.perf_counter()
        for r in parts:
            b = source.batch(r)
            lp, lpa = joint(model, b, source.route(r), source.lens[r],
                            cache.encoder(r) if cache else None)
            loss = lp[b["act"] >= 0].mean() + lpa[b["mask"]].mean()
            grad = torch.autograd.grad(loss, params, allow_unused=True)
            outputs.append((lp.detach(), lpa.detach(), tuple(g.detach() if g is not None else None for g in grad)))
        sync()
        return time.perf_counter() - start, outputs

    sync()
    start = time.perf_counter()
    pilot = FrozenHeadBank(model, data, probe)
    sync()
    build = time.perf_counter() - start
    evaluate(None)
    evaluate(pilot)
    old_times, new_times = [], []
    for _ in range(3):
        old, reference = evaluate(None)
        new, candidate = evaluate(pilot)
        old_times.append(old)
        new_times.append(new)
        try:
            for a, b in zip(reference, candidate, strict=True):
                for x, y in zip(a[:2], b[:2], strict=True):
                    torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)
                for x, y in zip(a[2], b[2], strict=True):
                    if x is None or y is None:
                        if x is not y:
                            raise AssertionError("head gradient availability changed")
                    else:
                        torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-5)
        except AssertionError:
            print(json.dumps({"head_cache": "device parity not established"}), flush=True)
            return None
    old, new = sorted(old_times)[1], sorted(new_times)[1]
    estimated = int(pilot.nbytes * len(rows) / len(probe))
    del pilot
    if build + args.epochs * new >= args.epochs * old:
        print(json.dumps({"head_cache": "no amortized speed gain", "old_s": old, "new_s": new}), flush=True)
        return None
    try:
        # Keep the cache below the actually available host memory, leaving room
        # for the dataset, other processes, and the next training batches.
        with open("/proc/meminfo", encoding="utf-8") as f:
            available = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
        budget = available // 2
        if estimated > budget:
            print(json.dumps({"head_cache": "insufficient available memory", "estimated_bytes": estimated}), flush=True)
            return None
        cache = FrozenHeadBank(model, data, rows, max_bytes=budget)
    except (MemoryError, OSError, StopIteration):
        print(json.dumps({"head_cache": "memory unavailable"}), flush=True)
        return None
    print(json.dumps({"head_cache": "enabled", "bytes": cache.nbytes, "pilot_speedup": old / new}), flush=True)
    return cache
