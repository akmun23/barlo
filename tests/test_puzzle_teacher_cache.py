"""Frozen teacher disk cache must never reuse scores across changed data/split."""

import torch
from puzzle_teacher_cache import get_or_compute


def test_exact_teacher_cache_and_invalidation(tmp_path):
    p = tmp_path / "teacher-scores.pt"
    rows = {"train": torch.tensor([1, 4, 0]), "val": torch.tensor([2])}
    calls = []

    def compute(r):
        calls.append(r.clone())
        return r[:, None].float().expand(-1, 13).clone()

    first, hit = get_or_compute(p, {"digest": "fixed"}, rows, 13, compute)
    assert not hit and len(calls) == 2
    second, hit = get_or_compute(p, {"digest": "fixed"}, rows, 13, compute)
    assert hit and len(calls) == 2
    assert all(torch.equal(first[k], second[k]) for k in first)
    _, hit = get_or_compute(p, {"digest": "changed"}, rows, 13, compute)
    assert not hit and len(calls) == 4
    p.write_bytes(b"corrupted")
    _, hit = get_or_compute(p, {"digest": "changed"}, rows, 13, compute)
    assert not hit and len(calls) == 6
