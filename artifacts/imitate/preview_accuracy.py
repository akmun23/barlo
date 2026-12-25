"""Measure build-preview cost and actual paired outcome agreement on the same roots."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from antezero_agent.env import ACTIONS
from own_terminal_teacher import BASE, Native


def item_index(a):
    name = ACTIONS[a]
    for prefix, start, n in (
        ("SELL_JOKER_", 24, 20),
        ("USE_CONS_", 44, 10),
        ("BUY_", 54, 8),
        ("REDEEM_", 62, 4),
        ("OPEN_", 66, 4),
        ("PICK_", 70, 8),
    ):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            q = int(name[len(prefix) :])
            return start + q if q < n else None
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    records = json.loads((BASE / "strategic_value_teacher.discovery.json").read_text())
    roots = [r["root"] for r in records]
    native = Native(roots, 384)
    outputs = []
    elapsed = 0
    for start in range(0, len(roots), native.n):
        inds = [i for i in range(start, min(start + native.n, len(roots))) if native.ids[i] >= 0]
        active = native.reset([(i, 73_999_000_000) for i in inds], False)
        on = np.flatnonzero(active)
        t0 = time.perf_counter()
        c = native.computed.rows(active, on)
        elapsed += time.perf_counter() - t0
        for j, i in enumerate(inds):
            if not native.verify(np.array([j]), [i])[0]:
                continue
            rec = records[i]
            arms = rec["actions"]
            data = rec["discovery"]
            base = arms[0]
            base_id = item_index(base)
            basef = c[1][j, base_id] if base_id is not None else np.zeros(4)
            if base_id is not None and not basef[3]:
                continue
            for k, a in enumerate(arms[1:], 1):
                ix = item_index(a)
                if ix is None and base_id is None:
                    continue
                cand = c[1][j, ix] if ix is not None else np.zeros(4)
                if ix is not None and not cand[3]:
                    continue
                # Skip/reroll can alter the decision path without the item preview
                # accounting for it. Only explicit purchase/sale vs leaving/direct item.
                if (ix is None and ACTIONS[a] != "END_SHOP") or (base_id is None and ACTIONS[base] != "END_SHOP"):
                    continue
                x, y = data[0], data[k]
                pairs = [(u, v) for u, v in zip(x, y, strict=True) if u is not None and v is not None]
                if not pairs:
                    continue
                gain = sum(v[0] and not u[0] for u, v in pairs)
                harm = sum(u[0] and not v[0] for u, v in pairs)
                outputs.append(
                    dict(
                        root=i,
                        base=ACTIONS[base],
                        alternative=ACTIONS[a],
                        gain=gain,
                        harm=harm,
                        predicted_delta=float(cand[0] - basef[0]),
                        base_features=basef.tolist(),
                        alternative_features=cand.tolist(),
                    )
                )
    native.close()
    decisive = [r for r in outputs if r["gain"] != r["harm"] and abs(r["predicted_delta"]) > 1e-6]
    agree = sum((r["gain"] > r["harm"]) == (r["predicted_delta"] > 0) for r in decisive)
    result = dict(
        roots=len(roots),
        computed_seconds=elapsed,
        comparisons=len(outputs),
        decisive=len(decisive),
        agreement=agree,
        rows=outputs,
    )
    Path(args.out).write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
