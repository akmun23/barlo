"""Play a single seeded game with a Barlo policy in the fast simulator."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..eval import DEFAULTS as EVAL_DEFAULTS
from ..models.contracts import (
    BASELINE_CONTRACT,
    ContractError,
    ensure_supported_contract,
    validate_manifest,
)
from ..models.registry import download_model, get_entry, read_card_path, resolve_name
from .decoder import decode_action, decode_state, split_obs

DECKS = {
    "red": "b_red",
    "blue": "b_blue",
    "yellow": "b_yellow",
    "green": "b_green",
    "black": "b_black",
    "magic": "b_magic",
    "nebula": "b_nebula",
    "ghost": "b_ghost",
    "abandoned": "b_abandoned",
    "checkered": "b_checkered",
    "zodiac": "b_zodiac",
    "painted": "b_painted",
    "anaglyph": "b_anaglyph",
    "plasma": "b_plasma",
    "erratic": "b_erratic",
}
DECK_KEYS = set(DECKS.values())
STAKES = {
    "white": 1,
    "red": 2,
    "green": 3,
    "black": 4,
    "blue": 5,
    "purple": 6,
    "orange": 7,
    "gold": 8,
}


def normalize_deck(deck: str) -> str:
    key = deck.strip().lower()
    if key in DECK_KEYS:
        return key
    if key in DECKS:
        return DECKS[key]
    if key.startswith("b_") and key in DECK_KEYS:
        return key
    raise SystemExit(f"unknown deck {deck!r}; use one of: {', '.join(sorted(DECKS))}")


def normalize_stake(stake: int | str) -> int:
    if isinstance(stake, int):
        if 1 <= stake <= 8:
            return stake
    else:
        s = str(stake).strip().lower()
        if s.isdigit() and 1 <= int(s) <= 8:
            return int(s)
        if s in STAKES:
            return STAKES[s]
    raise SystemExit(f"unknown stake {stake!r}; use 1-8 or {', '.join(STAKES)}")


def _require_sim() -> None:
    try:
        import antezero_agent  # noqa: F401
        import antezero_sim  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "The Barlo simulator backend is not installed in this Python environment.\n"
            "Run `bash scripts/setup_antezero_master.sh` from the repo root, then use\n"
            "`.venv-azm/bin/barlo ...` (or `.venv-azm/bin/python -m barlo.cli ...`)."
        ) from exc


def resolve_model_path(model_ref: str) -> tuple[Path, str, Path | None, dict[str, Any]]:
    """Return (local weight path, display id, optional config path, contract)."""
    p = Path(model_ref).expanduser()
    if p.exists():
        manifest_path = (p if p.is_dir() else p.parent) / "model.json"
        if manifest_path.is_file():
            try:
                contract = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, ContractError) as exc:
                raise ContractError(f"{manifest_path}: {exc}") from exc
        else:
            contract = copy.deepcopy(BASELINE_CONTRACT)
        ensure_supported_contract(contract)
        cfg = p.parent / "config.json" if p.is_file() else None
        return p, p.name, cfg if cfg and cfg.is_file() else None, contract
    name = resolve_name(model_ref)
    entry = get_entry(name)
    ensure_supported_contract(entry.contract)
    path = download_model(name)
    cfg = read_card_path(name, "config")
    return path, entry.id, cfg, entry.contract


def env_options(config_path: Path | None) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}
    opts_src = {**EVAL_DEFAULTS, **cfg}
    opts_src["endless_ante"] = 8
    from antezero_agent.env import env_kwargs

    return env_kwargs(opts_src)


def load_policy_for_env(model_path: Path, env, device: str = "auto"):
    import torch
    from antezero_agent.models import load as load_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model, mc = load_model(model_path, env.groups, str(dev))
    model.eval()
    return model, mc, dev


def _greedy_cpu_step(model, x, mask, spec, hctx_t, hctx_np):
    """Single-game greedy inference without unused picker work.

    The pinned policy's picker emits only -1 picks for non-selection
    actions (negative verb or upper bound). Sampled and GPU inference
    continue to use the backend's complete act() path.
    """
    from antezero_agent.models.hand_select import HandMasker

    out = model(x, extra=True)
    a = model.action_dist(out[0], out[3], mask)[0].argmax(1)
    vi = model.sel_vmap[a]
    lo, hi, elig = spec.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    picks = []
    if int(vi[0]) >= 0 and int(hi[0]) >= 0:
        masker = HandMasker(hctx_t, model.sel_ht[vi], boss=True, ctx_host=hctx_np)
        pk, _, _ = model.pick_cards(
            out[2].float(), out[3].float(), vi, lo, hi, elig, hand_info=out[4],
            masker=masker, record=False, joker_h=out[5].float(), greedy=True,
        )
        picks = [int(c) for c in pk[0].tolist() if c >= 0]
    return int(a[0]), picks, float(model.value(out[1])[0])



def _policy_step(model, env, obs, info, dev, greedy: bool = True):
    """One greedy (or sampled) policy decision; mirrors eval_master_canonical.py."""
    import numpy as np
    import torch

    x_np = np.concatenate([env.obs_buffer, obs["selection"]]).astype(np.float32, copy=False)
    x = torch.from_numpy(x_np).unsqueeze(0).to(dev)
    mask = torch.from_numpy(np.asarray(info["action_mask"])).unsqueeze(0).to(dev)
    spec = torch.from_numpy(env.sel_specs()).unsqueeze(0).to(dev).long()
    hctx = env.hand_ctx()
    hctx_t = torch.from_numpy(hctx).unsqueeze(0).to(dev).long()
    hctx_np = np.asarray(hctx, dtype=np.int32)[None, :]
    with torch.no_grad():
        if greedy and dev.type == "cpu":
            return _greedy_cpu_step(model, x, mask, spec, hctx_t, hctx_np)
        a, lp, val, pk, sp, pm = model.act(
            x, mask, spec, hctx_t, hctx_np, amp=False, pick_fn=model.pick_cards, greedy=greedy
        )
    action_idx = int(a[0].item())
    picks = [int(c) for c in pk[0].cpu().numpy().tolist() if int(c) >= 0]
    return action_idx, picks, float(val[0].item())


def run_game(
    model_ref: str,
    deck: str = "b_green",
    stake: int | str = 8,
    seed: str | int = "32000000",
    *,
    seed_mode: str = "literal",
    max_decisions: int | None = None,
    device: str = "auto",
    greedy: bool = True,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one seeded game and return a replay dict of every decision."""
    _require_sim()
    from antezero_agent.env import ACTIONS, BalatroEnv

    deck_key = normalize_deck(deck)
    stake_num = normalize_stake(stake)
    model_path, model_id, cfg_path, model_contract = resolve_model_path(str(model_ref))
    opts = env_options(cfg_path)
    env = BalatroEnv(**opts)
    env.set_deck(deck_key, stake_num)
    model, model_cfg, dev = load_policy_for_env(model_path, env, device)
    if seed_mode == "canonical":
        obs, info = env.reset(seed=int(seed))
    else:
        obs, info = env.reset(options={"seed_str": str(seed)})

    steps: list[dict[str, Any]] = []
    t0 = time.time()
    done = False
    won = False
    truncated = False
    decision = 0
    while not done and (max_decisions is None or decision < max_decisions):
        state = decode_state(split_obs(env.obs_buffer.copy(), env.groups), env.groups, info)
        action_idx, picks, value = _policy_step(model, env, obs, info, dev, greedy=greedy)
        action_name = ACTIONS[action_idx]
        action = decode_action(action_name, picks, state)
        step = {
            "i": decision,
            "state": state,
            "action": action,
            "action_index": action_idx,
            "value": value,
        }
        steps.append(step)
        if on_step is not None:
            on_step(step)
        obs, reward, term, trunc, info = env.step((action_idx, picks))
        decision += 1
        done = bool(term or trunc)
        won = bool(info.get("won", False))
        truncated = bool(trunc)

    final_state = decode_state(split_obs(env.obs_buffer.copy(), env.groups), env.groups, info)
    stopped_early = (not done) and (max_decisions is not None and decision >= max_decisions)
    replay = {
        "format": "barlo-replay-v1",
        "model": model_id,
        "model_config": model_cfg,
        "model_contract": model_contract,
        "deck": deck_key,
        "stake": stake_num,
        "seed": str(seed),
        "seed_mode": seed_mode,
        "greedy": greedy,
        "device": str(dev),
        "steps": steps,
        "result": {
            "won": won,
            "terminated": bool(done and not truncated),
            "truncated": truncated,
            "stopped_early": stopped_early,
            "ante": final_state["ante"],
            "round": final_state["round"],
            "decisions": len(steps),
            "seconds": round(time.time() - t0, 2),
        },
        "final_state": final_state,
    }
    env.close()
    return replay
