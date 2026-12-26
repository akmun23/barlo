"""Full-game consumable teacher adapter for own recorded roots.

Runs no labeling on the GPU unless explicitly called with --run. The cheap
capacity samples nominate use/target candidates; the *only* outcome used for
the resulting coverage-compatible teacher is terminal win on paired,
independent native worlds with the actual own policy continuation.
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np
import torch
from antezero_agent.env import ACTIONS
from blind_ranker import BlindRanker
from computed import greedy, load_policy
from imitate import cool
from label_journal import run_batched
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from train_blind_preferences import canonical, macro

RANKER = BASE / "own_blind_ranker_extended_last.pt"
STEM = "consumable_terminal_teacher"
SOURCE = ("consumable_actual.jsonl", "consumable_targeted.jsonl", "consumable_death.jsonl")


def action_arm(code):
    """Native direct command to the released actor's action and selected slots."""
    words = code.split()
    cmd = words[0]
    if cmd == "use":
        name = f"USE_CONS_{words[1]}"
        mask = int(words[2])
    elif cmd == "sell_consumable":
        name = f"SELL_CONS_{words[1]}"
        mask = 0
    elif cmd in ("play", "discard"):
        name = cmd.upper()
        mask = int(words[1])
    elif cmd in ("end_shop", "select", "cash_out"):
        name = {"end_shop": "END_SHOP", "select": "SELECT_BLIND", "cash_out": "CASH_OUT"}[cmd]
        mask = 0
    else:
        raise ValueError(f"unmapped action code {code!r}")
    return macro(ACTIONS.index(name), tuple(i for i in range(24) if mask & (1 << i)))


def load_rows(base=BASE):
    data = {}
    for filename in SOURCE:
        for line in (base / filename).read_text().splitlines():
            r = json.loads(line)
            # Same snapshot cannot enter train and test twice with different
            # labels. Merge the alternate action arms into one root.
            key = tuple(r["fingerprint"])
            old = data.get(key)
            if old is None:
                data[key] = dict(r, source_panels=[filename])
                old = data[key]
                old["nominated_arms"] = []
            else:
                old["source_panels"].append(filename)
            labels = list(r.get("confirmation", r["action_codes"]))
            for label in labels:
                code = r["action_codes"][label]
                if label in r.get("ordered_picks", {}):
                    old["nominated_arms"].append(
                        macro(ACTIONS.index(f"USE_CONS_{r['slot']}"), r["ordered_picks"][label])
                    )
                elif code is not None:
                    old["nominated_arms"].append(action_arm(code))
    return list(data.values())


def preflight(native, model):
    """Replay/fingerprint and legality checks, a small CPU-only decline inference."""
    ans = {}
    vmap = model.sel_vmap.cpu().numpy()
    for start in range(0, len(native.rows), native.n):
        inds = list(range(start, min(start + native.n, len(native.rows))))
        active = native.reset([(i, 0) for i in inds], False)
        on, b, c = native.input_rows(active)
        valid = native.verify(on, inds)
        _, _, mask, spec, _ = b
        # Decline the consumable now by allowing only normal phase-advancing
        # actions in the actual own CPU model. Use its native picker so a
        # high-card PLAY id is never paired with a flush or other hand type.
        advancing = np.array(
            [
                a.startswith("PLAY") or a in ("DISCARD", "SELECT_BLIND", "SKIP_BLIND", "END_SHOP", "CASH_OUT")
                for a in ACTIONS
            ]
        )
        decline = mask * advancing
        usable = np.flatnonzero(decline.any(1))
        decline_arms = {}
        if len(usable):
            args = [z[usable] for z in b]
            args[2] = decline[usable]
            acts, picks = greedy([model], torch.device("cpu"), *args, [z[usable] for z in c])
            decline_arms = {
                int(j): macro(act, [x for x in pick if x >= 0])
                for j, act, pick in zip(usable, acts, picks, strict=True)
            }
        for j, i in enumerate(inds):
            if not valid[j]:
                continue
            r = native.rows[i]
            base = macro(r["action"], r["picks"])
            if not allowed(*base, mask[j], spec[j], vmap):
                continue
            arms = [base]
            seen = {canonical(base)}

            def add(a):
                key = canonical(a)
                if key not in seen and allowed(*a, mask[j], spec[j], vmap):
                    arms.append(a)
                    seen.add(key)

            for arm in r["nominated_arms"]:
                add(macro(*arm))
            if j in decline_arms:
                add(decline_arms[j])
            if len(arms) < 2:
                continue
            ans[i] = arms
            native.public_computed[i] = tuple(z[j].copy() for z in c)
    return ans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--discovery", type=int, default=8)
    p.add_argument("--confirm", type=int, default=24)
    p.add_argument("--run", action="store_true", help="run actual GPU labeling after CPU preflight")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.run:
        cool()  # wait on CUDA rather than spinning the shared laptop cooler
    rows = load_rows()
    native = Native(rows, a.slots)
    try:
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        arms = preflight(native, model)
        report = {
            "selected": len(rows),
            "eligible": len(arms),
            "arms": sum(map(len, arms.values())),
            "counts": dict(collections.Counter(rows[i]["card"] for i in arms)),
            "roots": [{"root": rows[i], "actions": cs, "root_index": i} for i, cs in arms.items()],
        }
        plan = BASE / (STEM + ".plan.json")
        tmp = plan.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(plan)
        print(json.dumps({k: v for k, v in report.items() if k != "roots"}), flush=True)
        if not a.run:
            return
        native.ranker = BlindRanker(str(RANKER))
        dev = torch.device("cuda")
        s0, s1 = 8260, 8261
        todo = [(i, x, w) for i, cs in arms.items() for w in worlds(i, s0, a.discovery) for x in cs]
        d = run_batched(STEM + "-discovery", native, model, dev, todo, "grade", MODEL, RANKER)
        finals = {}
        records = []
        for i, cs in arms.items():
            w = worlds(i, s0, a.discovery)
            vals = [score(d, i, x, w) for x in cs]
            if any(v is None for v in vals[0]):
                continue
            valid = [j for j in range(1, len(cs)) if all(v is not None for v in vals[j])]
            if not valid:
                continue
            # Confirm ALL nominated direct/target/decline arms when feasible:
            # selection by short-horizon heuristic never becomes a terminal win label.
            finals[i] = [cs[j] for j in [0, *valid]]
            records.append(dict(root_index=i, root=rows[i], actions=cs, discovery=vals, seeds=w))
        todo = [(i, x, w) for i, cs in finals.items() for w in worlds(i, s1, a.confirm) for x in cs]
        c = run_batched(STEM + "-confirm", native, model, dev, todo, "grade", MODEL, RANKER)
        gains = harms = 0
        for r in records:
            i = r["root_index"]
            w = worlds(i, s1, a.confirm)
            vals = [score(c, i, x, w) for x in finals[i]]
            r.update(confirmation_actions=finals[i], confirmation=vals, confirmation_seeds=w)
            for y in vals[1:]:
                good = [(x, z) for x, z in zip(vals[0], y, strict=True) if x is not None and z is not None]
                gains += sum(z[0] and not x[0] for x, z in good)
                harms += sum(x[0] and not z[0] for x, z in good)
        dest = BASE / (STEM + ".json")
        out = dict(roots=records, eligible=len(arms), gains=gains, harms=harms)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(dest)
        print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)
    finally:
        native.close()


if __name__ == "__main__":
    main()
