"""Carry our own best model onto the engine: same decisions, plus the actions it lacks.

The engine keeps every input and the first 152 actions of the layout the model
was trained on, and adds REORDER_HAND. Trained tensors are copied unchanged. The
new action starts practically never chosen, and the layers only the engine's
actor has start at zero, so the result plays exactly like the source model until
it is trained further. RESEARCH ONLY.
"""
import argparse
from pathlib import Path

import antezero_sim
import torch
from antezero_agent.env import BalatroVecEnv
from antezero_agent.models import _make
from experiment_multihorizon import options
from label_journal import sha
from successor_actor import (
    HAND_ACTION,
    HAND_SELECTOR,
    N_ACTIONS,
    initialize_model,
    native_receipt_fields,
    validate_native,
)

NEW_ACTION_BIAS = -30.0
# Our own best policy (44-49% on 900-game Gold panels) and nothing else.
SOURCE_SHA = "482f665a651c91035a7f5204b6fa0afaf30eac1b734d37a44699f0a78c37728c"
GROWN = {"glob_head.weight", "glob_head.bias", "sel_verb.weight"}


def convert(state, config, groups):
    model = initialize_model(_make(config, groups))
    for parameter in model.computed.ordered_prefix.parameters():
        torch.nn.init.zeros_(parameter)
    # Both additions are the last of their table, so the old rows keep their place.
    if HAND_ACTION != N_ACTIONS - 1 or HAND_SELECTOR != len(model.sel_verbs) - 1:
        raise ValueError("engine no longer appends the added action")
    target = model.state_dict()
    if not set(state) <= set(target):
        raise ValueError("source model has tensors the engine actor lacks")
    for name, value in state.items():
        own = target[name]
        if name in GROWN:
            if own.shape != (len(value) + 1, *value.shape[1:]):
                raise ValueError(f"unexpected growth of {name}")
            own[:-1] = value
            own[-1] = NEW_ACTION_BIAS if name == "glob_head.bias" else 0
        elif own.shape != value.shape:
            raise ValueError(f"{name} differs in shape")
        else:
            own.copy_(value)
    model.load_state_dict(target)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/imitate/b_25_last.pt"))
    p.add_argument("--out", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    args = p.parse_args()
    if sha(args.source) != SOURCE_SHA:
        raise ValueError("source is not our qualified own model")
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    native = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    env = BalatroVecEnv(1, threads=1, **options())
    receipt = native_receipt_fields(native)
    validate_native(antezero_sim, env.actions, env.sel_verbs, receipt, native)
    model = convert(source["model"], source["config"], env.groups)
    env.close()
    torch.save(dict(model=model.state_dict(), config=source["config"], successor_contract=receipt, source_sha=SOURCE_SHA), args.out)
    print(args.out, sha(args.out))


if __name__ == "__main__":
    main()
