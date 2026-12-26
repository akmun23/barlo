"""Which tests run depends on the simulator that is installed.

The puzzle tools train on General's published layout (152 actions) and need the
research build of that simulator; the engine in engine/ has its own layout and
its own tests (artifacts/imitate). What does not fit is left out, with a line
in the report header, rather than failing for want of a simulator.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
try:
    import antezero_sim
    PUBLISHED = not hasattr(antezero_sim, "balatro_selection_limits")
    RESEARCH = PUBLISHED and hasattr(antezero_sim.Game, "exact_ordered_play_outcomes")
except ImportError:
    PUBLISHED, RESEARCH = True, False  # tests that need a simulator skip themselves
collect_ignore = [] if RESEARCH else [
    "test_active_slots.py", "test_candidate_compute.py", "test_multihorizon.py", "test_rollout_compute.py",
    "test_gpu_backend.py", "test_training_batch_backend.py", "test_training_compute.py", "test_puzzle_lab.py",
    "test_puzzle_snapshots.py", "test_puzzle_teacher_cache.py", "test_ordered_play_native.py"]
if not PUBLISHED:
    collect_ignore += ["test_cpu_eval.py", "test_greedy_cpu.py"]


def pytest_report_header():
    if not RESEARCH:
        return "puzzle tests left out: the research build of the published simulator is not on PYTHONPATH"
    return None
