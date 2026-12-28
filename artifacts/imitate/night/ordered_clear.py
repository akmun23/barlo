"""Research-only exact public ordered-clear candidate and learned ranking.

No data or model weights are embedded; default released policy is unchanged.
"""

from __future__ import annotations

import collections
import itertools
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import seed_ledger
import successor_actor as exact
from own_terminal_teacher import SuccessorNative


def preview_pair(root, arms, receipt, model, worlds, expected):
    n = len(worlds) * 2
    lanes = list(range(n))
    ordered = [arm for _ in worlds for arm in arms]
    with closing(SuccessorNative([root], n, receipt=receipt, model_path=model, threads=1)) as native:
        on, b, p = native.input_rows(native.reset([(0, 0)], False))
        assert native.verify(on, [0])[0]
        if any(not np.array_equal(a[0], x) for a, x in zip((*b, *p.arrays()), expected, strict=True)):
            raise ValueError("exact root packet changed")
        native.public_computed[0] = tuple(x[0].copy() for x in p.arrays())
        bad = native.redraw([(0, w) for w in worlds for _ in arms], lanes)
        if bad:
            raise ValueError("public redraw unavailable")
        live = np.ones(n, np.uint8)
        on, b, p = native.verify_packet(live, [0] * n)
        a = np.array([v[0] for v in ordered], np.int32)
        q = np.stack([exact.pad_macro(v[0], v[1]) for v in ordered]).astype(np.int32)
        exact.decision_disposition(b[2], b[3], b[4], p.zone_counts, a, q)
        info = native.core.step_active(a, q, live, *native.buf)
        if info["illegal"].any() or any(
            info[k].any()
            for k in (
                "truncated",
                "unsupported_public_evidence",
                "capacity_overflow",
                "dead_end",
            )
        ):
            raise ValueError("illegal or unsupported immediate transition")
        clear = (info["blind_clear_prefix_count"] > 0) & info["blind_clear_prefix_exact"].astype(bool)
        fail = info["terminated"].astype(bool) & ~info["won"].astype(bool)
        valid = (~info["approximate_rng_order"].astype(bool)) | clear
        if not valid.all():
            raise ValueError("approximate immediate transition")
        return {
            "immediate_clear": clear.reshape(-1, 2).astype(int).tolist(),
            "terminal_loss": fail.reshape(-1, 2).astype(int).tolist(),
        }


def features(d, i, arm):
    name = exact.CANONICAL_ACTIONS[arm[0]]
    mask = sum(1 << int(k) for k in arm[1])
    tab = {int(k): v for k, v in zip(d["a7"][i], d["a8"][i], strict=True) if k > 0}
    v = tab.get(mask) if name.startswith("PLAY") else None
    return np.array(
        [
            float(v is not None),
            float(v[0]) if v is not None else 0.0,
            float(v[1]) if v is not None else 0.0,
            float(name.startswith("PLAY")),
            float(name == "DISCARD"),
            len(arm[1]) / 5,
        ],
        np.float32,
    )


def candidates(data, index, current, top=8, natural=False):
    p, v = data["a7"][index], data["a8"][index]
    valid = np.flatnonzero(p > 0)
    order = valid[np.lexsort((-v[valid, 0], -v[valid, 1]))][:top]
    generic = exact.CANONICAL_ACTIONS.index("PLAY")
    out = [current]
    if not data["a2"][index, generic]:
        return out
    for k in order:
        q = tuple(i for i in range(exact.WIDTH) if int(p[k]) >> i & 1)
        if 1 <= len(q) <= 5:
            out.extend((generic, x) for x in ([q] if natural else itertools.permutations(q)))
    return list(dict.fromkeys(out))


def preview_many(root, arms, receipt, model, world, expected):
    out = []
    with closing(SuccessorNative([root], min(128, len(arms)), receipt=receipt, model_path=model, threads=2)) as native:
        on, b, p = native.input_rows(native.reset([(0, 0)], False))
        if not native.verify(on, [0])[0] or any(
            not np.array_equal(a[0], e) for a, e in zip((*b, *p.arrays()), expected, strict=True)
        ):
            raise ValueError("original root packet differs")
        native.public_computed[0] = tuple(x[0].copy() for x in p.arrays())
        for start in range(0, len(arms), native.n):
            job = arms[start : start + native.n]
            lanes = list(range(len(job)))
            live = np.zeros(native.n, np.uint8)
            live[lanes] = 1
            bad = native.redraw([(0, world)] * len(job), lanes)
            if bad:
                raise ValueError("public redraw unavailable")
            on, b, packet = native.verify_packet(live, [0] * len(job))
            act = np.array([a for a, _ in job], np.int32)
            picks = np.stack([exact.pad_macro(a, q) for a, q in job]).astype(np.int32)
            # Exact selector legality, not hand-name guessing. Withhold an
            # individual illegal macro rather than penalize it as a valid move.
            try:
                exact.decision_disposition(b[2], b[3], b[4], packet.zone_counts, act, picks)
            except ValueError:
                for i in range(len(job)):
                    try:
                        exact.decision_disposition(
                            b[2][i : i + 1],
                            b[3][i : i + 1],
                            b[4][i : i + 1],
                            packet.zone_counts[i : i + 1],
                            act[i : i + 1],
                            picks[i : i + 1],
                        )
                    except ValueError:
                        live[i] = 0
            aa = np.full(native.n, -1, np.int32)
            qq = np.full((native.n, exact.WIDTH), -1, np.int32)
            aa[lanes], qq[lanes] = act, picks
            info = native.core.step_active(aa, qq, live, *native.buf)
            clear = (info["blind_clear_prefix_count"] > 0) & info["blind_clear_prefix_exact"].astype(bool)
            fail = info["terminated"].astype(bool) & ~info["won"].astype(bool)
            valid = (
                live.astype(bool)
                & (~info["approximate_rng_order"].astype(bool) | clear)
                & ~info["illegal"].astype(bool)
            )
            for k in (
                "truncated",
                "unsupported_public_evidence",
                "capacity_overflow",
                "dead_end",
            ):
                valid &= ~info[k].astype(bool)
            out.extend((float(clear[i]), float(fail[i])) if valid[i] else None for i in lanes)
    return out


def search(root, current, data, index, receipt, model, worlds, weight, *, fast=False):
    expected = [data[f"a{k}"][index] for k in range(len(data))]
    # Only a one-hand-left state can activate this diagnostic. The learned
    # comparison is directionally trained on this scope, not whole-game gain.
    if int(expected[0][13]) != 1:
        return {"status": "out_of_scope"}
    own = preview_many(root, [current], receipt, model, worlds[0], expected)[0]
    if own is None:
        return {"status": "withheld_current"}
    if own[0] == 1:
        return {"status": "preserve_current_clear", "screened_arms": 1}
    arms = candidates(data, index, current, natural=fast)
    observed = preview_many(root, arms, receipt, model, worlds[0], expected)
    if fast and not any(x is not None and x[0] == 1 for x in observed):
        arms = candidates(data, index, current)
        observed = preview_many(root, arms, receipt, model, worlds[0], expected)
    ranked = []
    for i, (arm, value) in enumerate(zip(arms, observed, strict=True)):
        if value is not None:
            x = np.r_[features(data, index, arm), value]
            ranked.append((float(x @ weight), -i, arm))
    if not ranked:
        return {"status": "withheld_candidates"}
    best = max(ranked)[2]
    if best == current:
        return {"status": "preserve_learned_choice", "screened_arms": len(arms)}
    confirm = preview_pair(root, [current, best], receipt, model, worlds[1:], expected)
    prob = np.mean(confirm["immediate_clear"], axis=0)
    loss = np.mean(confirm["terminal_loss"], axis=0)
    delta = (
        np.r_[features(data, index, best), prob[1], loss[1]] - np.r_[features(data, index, current), prob[0], loss[0]]
    ) @ weight
    return {
        "status": "propose" if delta > 0 else "preserve_confirmed_choice",
        "screened_arms": len(arms),
        "proposed": best,
        "clear_probability": prob.tolist(),
        "terminal_loss_probability": loss.tolist(),
        "learned_margin": float(delta),
        "confirm": confirm,
    }


class RuntimeOrderedClear:
    """Optional research component, full-policy test required before promotion.

    Learned ranking selects legal ordered candidates; this only intervenes on
    an exact losing last-hand play with an exact clearing replacement in all
    checked public worlds. No change to weights in the merged base model.
    """

    def __init__(self, path, model, receipt, lo, hi):
        import hashlib

        self.weight = np.array(json.loads(Path(path).read_text())["actual_ordered_clear"]["weights"])
        self.model = model
        self.receipt = receipt
        self.lo, self.hi = lo, hi
        self.counts = collections.Counter()
        self.preview_seconds = 0.0
        if self.weight.shape != (8,) or not np.isfinite(self.weight).all() or hi - lo < 10:
            raise ValueError("bad learned head or preview bank")
        run = seed_ledger.load()["runs"].get(str(lo))
        if run is None or run["seed_range"] != [lo, hi] or not run["owner"].startswith("ordered-clear-policy-bank"):
            raise ValueError("missing dedicated ordered preview bank")
        self.provenance = {
            "head_sha": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "preview_bank": [lo, hi],
            "rule": "learned-ordered-v1-public; strict exact last-hand loss-to-clear guard; fast natural-first",
        }

    def apply(self, b, packet, a, p, on, core, buf, decks):
        import hashlib

        swaps = 0
        possible = (
            (b[0][:, 1] > 0) & (b[0][:, 13] == 1) & ((packet.values[:, :, 1] * (packet.plays > 0)).max(1) >= 0.98)
        )
        for j in np.flatnonzero(possible):
            if not exact.CANONICAL_ACTIONS[int(a[j])].startswith("PLAY"):
                continue
            self.counts["checked"] += 1
            t = time.monotonic()
            lane = int(on[j])
            current = (int(a[j]), tuple(int(k) for k in p[j] if k >= 0))
            script = core.recorded_scripts([lane])[0]
            fp = core.policy_fingerprints(np.asarray([lane], np.int64), *buf)[0]
            root = {
                "script": script,
                "fingerprint": [int(x) for x in fp],
                "deck": decks[j],
                "kind": "play",
                "ante": int(b[0][j, 10]),
            }
            data = {f"a{k}": x[j : j + 1].copy() for k, x in enumerate((*b, *packet.arrays()))}
            h = hashlib.sha256()
            for x in data.values():
                h.update(np.ascontiguousarray(x).tobytes())
            first = self.lo + int.from_bytes(h.digest()[:8], "little") % (self.hi - self.lo - 8)
            worlds = list(range(first, first + 9))
            try:
                rec = search(
                    root,
                    current,
                    data,
                    0,
                    self.receipt,
                    self.model,
                    worlds,
                    self.weight,
                    fast=True,
                )
                self.counts[rec["status"]] += 1
                if (
                    rec["status"] == "propose"
                    and rec["clear_probability"] == [0.0, 1.0]
                    and rec["terminal_loss_probability"] == [1.0, 0.0]
                ):
                    move = rec["proposed"]
                    a[j] = move[0]
                    p[j] = exact.pad_macro(*move)
                    swaps += 1
                    self.counts["applied"] += 1
            except (
                ValueError,
                RuntimeError,
                exact.UnsupportedPublicEvidence,
                exact.CapacityOverflow,
            ):
                self.counts["withheld"] += 1
            self.preview_seconds += time.monotonic() - t
        return swaps
