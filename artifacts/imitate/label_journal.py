"""Resumable native labeling with durable per-batch results and cooperative GPU access."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import antezero_sim
import torch
from imitate import gpu

ROOT = Path("artifacts/imitate")
JOURNAL = ROOT / "label_journal.sqlite3"
PAUSE = ROOT / "pause_labeling"


@dataclass(frozen=True)
class CleanGeneration:
    native: str | None
    qualified: bool
    harvest_cohorts: tuple[tuple[int, int], ...]
    baseline_seed: int
    pair_panels: tuple[tuple[int, str], ...]
    main_stages: tuple[int, int]
    opening_stages: tuple[int, int]

    @property
    def stem(self):
        if self.native is None:
            raise ValueError("unqualified clean generation has no native identity")
        return f"clean_terminal_teacher_{self.native[:8]}"

    @property
    def journal(self):
        if self.native is None:
            raise ValueError("unqualified clean generation has no journal identity")
        return f"clean_label_journal_{self.native[:8]}.sqlite3"

    def require_native(self, native):
        if not self.qualified or self.native is None or native != self.native:
            raise ValueError("clean generation retired or unqualified; no new training/evaluation/labels")

    def reserved_seeds(self):
        return {s for base, count in self.harvest_cohorts for s in range(base, base + count)} | {
            s for base in (self.baseline_seed, *(b for b, _ in self.pair_panels)) for s in range(base, base + 60)
        }


# Old corrected-voucher V8 remains readable for provenance audit only.
# V18 retired pending independent Stone public-state correction; preserve exact identities.
HISTORICAL_CLEAN = CleanGeneration(
    "599cae91cb04e95876f68bea9d53f8adbfefa134ace349669389d797d18ddf8b",
    False,
    ((79_800_000_000, 3600), (79_900_000_000, 1800)),
    79_760_000_000,
    ((80_200_000_000, "actor-only"), (80_210_000_000, "matched-deployment")),
    (8480, 8481),
    (8490, 8491),
)
NEXT_CLEAN = CleanGeneration(
    "975f01dfd8c013e2a0408d759c12938674844b4e1dfff1fe8dbe545d05b0fb01",
    False,
    ((80_240_000_000, 1800),),
    80_230_000_000,
    ((80_250_000_000, "actor-only"), (80_260_000_000, "matched-deployment")),
    (8500, 8501),
    (8510, 8511),
)
# Retired: otherwise indistinguishable copied cards expose hidden per-copy
# times_played to the actor even after public reseeding. Read-only evidence only.
V19_CANDIDATE = CleanGeneration(
    "dd2757a1bf6eb6809ce559ea66392c68ee98f71289b110dd4a303d1c155a1844",
    False,
    ((80_320_000_000, 1800),),
    80_310_000_000,
    ((80_330_000_000, "actor-only"), (80_340_000_000, "matched-deployment")),
    (8530, 8531),
    (8540, 8541),
)
CLEAN_GENERATIONS = (HISTORICAL_CLEAN, NEXT_CLEAN, V19_CANDIDATE)

SELECTED_CLEAN = V19_CANDIDATE
CLEAN_SOURCE_PATCH_SHA = "affd4735a10be3cb4adbc22a727e063b7a06fe9e5ccfca76328b730a7495dea8"
V19_SOURCE_PATCH_SHA = "58a91a99223259c305e3612924b0361a014a651257282599ed14fdfbab809893"
# The preliminary V19 lacked the verified final public Oracle normalization.
RETIRED_V19_NATIVE = "36e67d5876488134c7c1df4f12916eb6c23935e30ee8f6fc30daf9ceb51a1db4"
# V20 was never activated and shares the hidden per-copy history defect.
RETIRED_V20_NATIVE = "986471b321cb6d4c3e41f22a824664b82b2bcfd54adbafd9d29f5d0e3d2fd33b"
CLEAN_NATIVE = SELECTED_CLEAN.native
CLEAN_STEM = SELECTED_CLEAN.stem
CLEAN_OPENING_STEM = CLEAN_STEM + "-opening"
CLEAN_STEMS = (CLEAN_STEM, CLEAN_OPENING_STEM)


def known_clean_native(native):
    return native in (RETIRED_V19_NATIVE, RETIRED_V20_NATIVE) or any(native == generation.native for generation in CLEAN_GENERATIONS)


def require_clean_native(native):
    SELECTED_CLEAN.require_native(native)
    patches = {"antezero-public-hand-joker-visibility.patch": CLEAN_SOURCE_PATCH_SHA}
    if native == V19_CANDIDATE.native:
        patches["antezero-public-stone-target-v19-research.patch"] = V19_SOURCE_PATCH_SHA
    if any(sha(Path("patches") / name) != expected for name, expected in patches.items()):
        raise ValueError("qualified clean native source patch changed")


def is_clean_stage(name):
    return name in CLEAN_STEMS or any(
        name == f"{stem}-{phase}" for stem in CLEAN_STEMS for phase in ("discovery", "confirm")
    )


def journal_path(name):
    return ROOT / SELECTED_CLEAN.journal if is_clean_stage(name) else JOURNAL


def pause_path(name):
    return ROOT / "pause_clean_labeling" if is_clean_stage(name) else PAUSE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def task_hash(tasks, roots):
    """Ordered tasks and full root replay identities."""
    h = hashlib.sha256()
    for t in tasks:
        h.update(encode(t).encode())
        h.update(b"\n")
    for r in roots:
        h.update(encode([r.get("deck"), r.get("seed"), r.get("fingerprint"), r["script"]]).encode())
        h.update(b"\n")
    return h.hexdigest()


def signature(tasks, roots, model_path, ranker_path, method, version):
    """Root replay identity and simulator/checkpoint hashes, not just row count."""
    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    meta = dict(
        tasks=task_hash(tasks, roots),
        model=sha(model_path),
        ranker=sha(ranker_path) if ranker_path else None,
        native=sha(wheel),
        method=method,
        version=version,
    )
    return encode(meta)


class Journal:
    def __init__(self, path, name, metadata):
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS runs(name TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS results(name TEXT, task TEXT, value TEXT, PRIMARY KEY(name, task))")
        self.name = name + ":" + hashlib.sha256(metadata.encode()).hexdigest()[:20]
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO runs VALUES (?,?)", (self.name, metadata))
            saved = self.db.execute("SELECT metadata FROM runs WHERE name=?", (self.name,)).fetchone()[0]
            if saved != metadata:
                raise ValueError("checkpoint belongs to incompatible tasks")

    def load(self, tasks):
        saved = dict(self.db.execute("SELECT task,value FROM results WHERE name=?", (self.name,)))
        return {t: json.loads(saved[encode(t)]) for t in tasks if encode(t) in saved}

    def write(self, batch, results, *, decisions=None):
        if any(t not in results for t in batch) or (decisions is not None and set(decisions)!=set(batch)):
            raise RuntimeError("native batch did not account for every task/decision")
        with self.db:
            if decisions is not None:
                if any(type(decisions[t].get("approximate_rng_order")) is not bool for t in batch):
                    raise ValueError("missing exact approximation provenance")
                self.db.execute("CREATE TABLE IF NOT EXISTS decision_receipts(name TEXT, task TEXT, value TEXT, approximate INTEGER NOT NULL CHECK(approximate IN (0,1)), PRIMARY KEY(name, task))")
                self.db.executemany("INSERT OR REPLACE INTO decision_receipts VALUES (?,?,?,?)",
                                    [(self.name,encode(t),encode(decisions[t]),int(decisions[t]["approximate_rng_order"])) for t in batch])
            self.db.executemany(
                "INSERT OR REPLACE INTO results VALUES (?,?,?)",
                [(self.name, encode(t), encode(results[t])) for t in batch],
            )

    def close(self):
        self.db.close()


# Remains dormant until independent actual V19 FP32 matched-rollout parity.
REFILL_NATIVE_SHA: str | None = None


def refill_version(version):
    return isinstance(version, str) and version.startswith("prepared-3:")


def journal_batch_size(version, slots):
    return 4 * slots if refill_version(version) else slots


def journal_version(version, dev):
    """Preserve old identities; prepared versions already bind precision."""
    device = torch.device(dev).type
    if isinstance(version, str) and version.startswith(("prepared-2:", "prepared-3:")):
        parts = version.split(":")
        precision = {"cuda": "cuda-fp32", "cpu": "cpu-fp32"}.get(device)
        native_threads = "6" if device == "cuda" else "2"
        if len(parts) != 9 or precision is None or parts[1] != precision or parts[7:] != ["2", native_threads]:
            raise ValueError("clean prepared version/device precision/thread mismatch")
        return version
    if isinstance(version, str) and version.startswith("prepared-1:"):
        parts = version.split(":")
        precision = {"cuda": "cuda-bf16", "cpu": "cpu-fp32"}.get(device)
        if len(parts) != 7 or precision is None or parts[1] != precision:
            raise ValueError("prepared version/device precision mismatch")
        return version
    return version if device == "cuda" else f"{version}:cpu-fp32"


def run_batched(name, native, model, dev, tasks, method, model_path, ranker_path=None, *, extra=(), version=1):
    """Release GPU memory/lock and fsync results after each complete batch.

    Touch artifacts/imitate/pause_labeling to hold these long jobs at their next
    completed batch. Remove it to resume; Ctrl-C or a process restart also
    preserves the completed chunks. No unfinished game receives a fake loss.
    """
    cuda = torch.device(dev).type == "cuda"
    bound_version = journal_version(version, dev)
    clean = is_clean_stage(name)
    if clean != (isinstance(version, str) and version.startswith(("prepared-2:", "prepared-3:"))):
        raise ValueError("clean prepared identity requires its own strict journal")
    prepared_fp32 = clean or (isinstance(version, str) and version.startswith("prepared-1:") and not cuda)
    if prepared_fp32 and (
        not getattr(model, "eval_fp32", False)
        or torch.get_float32_matmul_precision() != "highest"
        or any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("prepared FP32 requires explicit FP32 actor and highest matmul precision")
    native_sha = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    if clean or known_clean_native(native_sha):
        require_clean_native(native_sha)
    refill = refill_version(version)
    if refill and (
        REFILL_NATIVE_SHA != CLEAN_NATIVE or method != "grade" or extra or int(version.split(":")[2]) != native.n
    ):
        raise ValueError("continuous terminal refill is not qualified for this exact generation/window")
    if clean and (
        sha(next(Path(antezero_sim.__file__).parent.glob("*.so"))) != CLEAN_NATIVE
        or torch.get_num_threads() != 2
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("clean prepared wheel, threads or FP32 precision changed")
    if not tasks:
        return {}
    # Never resume a GPU policy journal with potentially different CPU arithmetic.
    meta = signature(tasks, native.rows, model_path, ranker_path, method, bound_version)
    if (json.loads(meta)["native"] == CLEAN_NATIVE) != clean:
        raise ValueError("corrected native and historical terminal journals may not mix")
    j = Journal(journal_path(name), name, meta)
    try:
        result = j.load(tasks)
        pending = [t for t in tasks if t not in result]
        print(encode(dict(journal=name, resumed=len(result), total=len(tasks))), flush=True)
        window = journal_batch_size(version, native.n)
        if refill and (len(result) != len(tasks) and len(result) % window or set(result) != set(tasks[: len(result)])):
            raise ValueError("incomplete or non-prefix refill checkpoint")
        for start in range(0, len(pending), window):
            while pause_path(name).exists():
                time.sleep(2)
            batch = pending[start : start + window]
            with gpu() if cuda else contextlib.nullcontext():
                model.to(dev).eval()
                try:
                    with (
                        torch.autocast(torch.device(dev).type, enabled=False)
                        if prepared_fp32
                        else contextlib.nullcontext()
                    ):
                        values = (
                            native.grade_refill(model, dev, batch)
                            if refill
                            else getattr(native, method)(model, dev, batch, *extra)
                        )
                finally:
                    model.to("cpu")
                    if cuda:
                        torch.cuda.empty_cache()
            j.write(batch, values)
            result.update(values)
            print(encode(dict(journal=name, completed=len(result), total=len(tasks))), flush=True)
            # Other waiting GPU jobs have an opportunity between saved chunks.
            time.sleep(0.25)
        return result
    finally:
        j.close()


def _selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "j.sqlite"
        tasks = [(1, (2, (3, 4)), 10), (1, (2, (3, 4)), 11)]
        j = Journal(path, "stage", "metadata")
        j.write(tasks[:1], {tasks[0]: [True, 8]})
        j.close()
        j = Journal(path, "stage", "metadata")
        assert j.load(tasks) == {tasks[0]: [True, 8]}
        j.write(tasks[1:], {tasks[1]: None})
        j.close()
        j = Journal(path, "stage", "metadata")
        assert j.load(tasks) == {tasks[0]: [True, 8], tasks[1]: None}
        j.close()
        j = Journal(path, "stage", "different metadata")
        assert not j.load(tasks)
        j.close()
    # Exercise the batch entry point without touching the actual GPU lock.
    import contextlib
    from unittest.mock import patch

    class Model:
        def to(self, dev):
            return self

        def eval(self):
            return self

    class Native:
        n = 2
        rows = [dict(deck="red", seed=1, script="start")]
        called = []

        def grade(self, model, dev, batch):
            self.called.extend(batch)
            return {t: [True, 8] for t in batch}

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "j.sqlite"
        model_path = Path(d) / "model"
        model_path.write_bytes(b"fixture")
        tasks = [(0, 1, i) for i in range(5)]
        native = Native()
        with patch(__name__ + ".JOURNAL", path), patch(__name__ + ".gpu", contextlib.nullcontext):
            a = run_batched("fixture", native, Model(), "cpu", tasks, "grade", model_path)
            b = run_batched("fixture", native, Model(), "cpu", tasks, "grade", model_path)
        assert a == b and native.called == tasks
    print("checkpoint/resume and task-identity tests passed")


if __name__ == "__main__":
    _selftest()
