"""Construct native puzzle checkpoints once per recorded game prefix."""
import hashlib
import json
from collections import defaultdict

import numpy as np


def root_keys(records):
    """Stable identity of the exact snapshot and edit, independent of the action labels."""
    keys = ("seed", "game", "step", "script", "edit", "reorder_locked")
    out = b"".join(hashlib.blake2b(
        json.dumps({k: r.get(k) for k in keys}, sort_keys=True, separators=(",", ":")).encode(),
        digest_size=16).digest() for r in records)
    return np.frombuffer(out, dtype=np.uint8).copy().reshape(-1, 16)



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


def build_points(pool, records, apply_edit):
    """Build starts in native batches, keeping record order and edit semantics.

    `pool` is the AnteZero Python StartPool wrapper. IDs are local to it.
    An edit gets its own native state, never mutating the shared base point.
    """
    points = [None] * len(records)
    for script, requests in checkpoint_plan(records):
        counts = sorted({count for _, count in requests})
        ids = pool.add(script, counts)
        if len(ids) != len(counts) or any(p < 0 for p in ids):
            raise RuntimeError(pool.error() or 'failed to reconstruct a checkpoint')
        by_count = dict(zip(counts, ids, strict=True))
        for i, count in requests:
            p = by_count[count]
            record = records[i]
            if 'edit' in record:
                edit = record['edit']
                p = pool._p.add_state(apply_edit(pool._p.state_json(p), edit), edit['inject'])
                if p < 0:
                    raise RuntimeError('failed to construct edited checkpoint')
            if 'reorder_locked' in record:
                p = pool._p.with_reorder_lock(p, bool(record['reorder_locked']))
            points[i] = p
    return points
