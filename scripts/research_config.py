"""Canonical environment settings for local research."""
import json
from pathlib import Path

from antezero_agent.env import env_kwargs
from barlo.eval import DEFAULTS

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/model-cache/models/barlo-general.pt"


def options():
    cfg = json.loads((ROOT / "models/barlo_general/config.json").read_text())
    return env_kwargs({**DEFAULTS, **cfg, "endless_ante": 8, "obs_hide_face_down": True})
