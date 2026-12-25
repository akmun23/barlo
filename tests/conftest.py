"""The puzzle tests need the research simulator (artifacts/lab/site on PYTHONPATH)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
try:
    from antezero_sim import BalatroCoreVecEnv
    RESEARCH = hasattr(BalatroCoreVecEnv, "step_active_flags")
except ImportError:
    RESEARCH = False
if not RESEARCH:
    collect_ignore = ["test_active_slots.py", "test_candidate_compute.py", "test_multihorizon.py", "test_rollout_compute.py",
                      "test_gpu_backend.py", "test_training_batch_backend.py", "test_training_compute.py", "test_puzzle_lab.py",
                      "test_puzzle_snapshots.py", "test_puzzle_teacher_cache.py", "test_ordered_play_native.py"]


def pytest_report_header():
    return None if RESEARCH else "puzzle tests left out: the research simulator is not on PYTHONPATH"
