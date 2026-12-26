"""Replay recorded decisions and verify the full public input after reseeding."""

from collections import defaultdict
from pathlib import Path

from barlo.eval import research_options
import numpy as np
from antezero_agent.env import BalatroVecEnv, StartPool
from successor_actor import CANONICAL_ACTIONS, CANONICAL_SELECTORS, WIDTH, Buffers, exact_options
from successor_actor import require_actor_contract


def _count(script):
    return sum(bool(line.split('#')[0].strip()) for line in script.splitlines()) - 1


def _prefix(short, long):
    # Never match a partially written action (for instance `play 1` vs `play 10`).
    return long.startswith(short) and (len(short) == len(long) or short.endswith('\n')
                                      or long[len(short)] == '\n')


def checkpoint_plan(records):
    """Return longest scripts with their exact action counts and original record indices.

    Sharing the initial seed is not enough: two played branches can diverge.
    Partition every group by verified full-script prefixes.
    """
    groups = defaultdict(list)
    for i, record in enumerate(records):
        script = record['script']
        header = next((line for line in script.splitlines() if line.split('#')[0].strip()), '')
        groups[header].append((i, script, _count(script)))
    for entries in groups.values():
        branches = []
        for i, script, count in sorted(entries, key=lambda x: -len(x[1])):
            if count < 0:
                raise ValueError('record has no seed header')
            for longest, requests in branches:
                if _prefix(script, longest):
                    requests.append((i, count))
                    break
            else:
                branches.append((script, [(i, count)]))
        yield from branches


class SuccessorNative:
    def __init__(self, rows, slots, *, receipt, model_path, threads=2):
        if not Path(model_path).is_file():
            raise ValueError("successor terminal checkpoint absent")
        require_actor_contract(receipt)
        self.rows = rows
        self.pool = StartPool()
        self.ids = [-1] * len(rows)
        for script, req in checkpoint_plan(rows):
            counts = sorted({c for _, c in req})
            ids = dict(zip(counts, self.pool.add(script, counts), strict=True))
            for i, count in req:
                self.ids[i] = ids[count]
        self.env = BalatroVecEnv(slots, threads=threads, **exact_options(research_options()))
        self.core = self.env._core
        self.buf = (self.env._obs, self.env._sel, self.env._masks, self.env._specs, self.env._hctx)
        self.computed = Buffers(self.core, slots)
        self.n = slots
        self.public_computed = {}
        if (
            self.env._cards.shape != (slots, WIDTH)
            or tuple(self.env.actions) != CANONICAL_ACTIONS
            or tuple(self.env.sel_verbs) != CANONICAL_SELECTORS
        ):
            self.close()
            raise ValueError("successor terminal env actor contract differs")

    def reset(self, requests, reseed, lanes=None):
        active = np.zeros(self.n, np.uint8)
        seeds = np.zeros(self.n, np.uint64)
        lanes = range(len(requests)) if lanes is None else list(lanes)
        if (
            len(lanes) != len(requests)
            or len(set(lanes)) != len(lanes)
            or any(not 0 <= lane < self.n for lane in lanes)
        ):
            raise ValueError("bad native reset lane allocation")
        for lane, (r, seed) in zip(lanes, requests, strict=True):
            if self.ids[r] < 0:
                raise ValueError("unreplayable root")
            self.env.set_start(int(lane), self.pool, self.ids[r], reseed)
            active[lane] = 1
            seeds[lane] = seed
        self.core.reset_active(seeds, active, *self.buf)
        return active

    def redraw(self, requests, lanes):
        """Start each lane in a new world; returns the lanes whose hidden cards the engine cannot redraw exactly."""
        try:
            self.reset(requests, True, lanes=lanes)
            return []
        except ValueError:
            refused = []
            for request, lane in zip(requests, lanes, strict=True):
                try:
                    self.reset([request], True, lanes=[lane])
                except ValueError as e:
                    if not str(e).startswith("public hidden"):
                        raise
                    refused.append(lane)
            return refused

    def input_rows(self, active, *, snapshot=True):
        on = np.flatnonzero(active)
        inputs = self.buf if not snapshot and len(on) == self.n else [a[on] for a in self.buf]
        return on, inputs, self.computed.rows(active, on, snapshot=snapshot)

    def verify(self, on, r):
        fingerprints = self.core.policy_fingerprints(np.asarray(on, np.int64), *self.buf)
        return [list(fp) == self.rows[i]["fingerprint"] for fp, i in zip(fingerprints, r, strict=True)]

    def close(self):
        self.env.close()

    def verify_packet(self, active, root_ids):
        on, b, packet = self.input_rows(active)
        if len(on) != len(root_ids) or not all(self.verify(on, root_ids)):
            raise ValueError("successor terminal replayed public root differs")
        for j, i in enumerate(root_ids):
            if i not in self.public_computed or not all(
                np.array_equal(z[j], ref) for z, ref in zip(packet.arrays(), self.public_computed[i], strict=True)
            ):
                raise ValueError("successor terminal public packet differs after reset/reseed")
        return on, b, packet
