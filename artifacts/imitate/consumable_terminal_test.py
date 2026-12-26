"""CPU sanity check of the actual actor teacher arms; NEVER trains a model."""

from __future__ import annotations

import json

import numpy as np
from antezero_agent.env import ACTIONS
from consumable_terminal_teacher import STEM, action_arm
from own_terminal_teacher import BASE, Native, action_cards, action_index
from train_blind_preferences import macro


def test_action_adapter():
    assert action_arm("use 2 0") == (ACTIONS.index("USE_CONS_2"), ())
    assert action_arm("use 3 33") == (ACTIONS.index("USE_CONS_3"), (0, 5))
    assert action_arm("sell_consumable 1") == (ACTIONS.index("SELL_CONS_1"), ())
    assert action_arm("end_shop") == (ACTIONS.index("END_SHOP"), ())
    assert action_arm("play 17") == (ACTIONS.index("PLAY"), (0, 4))


def test_plan():
    data = json.loads((BASE / (STEM + ".plan.json")).read_text())
    records = data["roots"]
    rows = [r["root"] for r in records]
    native = Native(rows, 32)
    try:
        # Store the exact actor observations before sampling fresh worlds;
        # this is the same gate Native.grade applies to every terminal label.
        for start in range(0, len(rows), native.n):
            ii = list(range(start, min(start + native.n, len(rows))))
            active = native.reset([(i, 0) for i in ii], False)
            on, b, c = native.input_rows(active)
            assert all(native.verify(on, ii))
            for j, i in enumerate(ii):
                native.public_computed[i] = tuple(z[j].copy() for z in c)
        work = [(i, macro(*x)) for i, r in enumerate(records) for x in r["actions"]]
        rejected = []
        illegal = []
        directed = []
        for start in range(0, len(work), native.n):
            batch = work[start : start + native.n]
            active = native.reset([(i, 82_600_000_000 + i) for i, x in batch], True)
            on, b, c = native.input_rows(active)
            valid = native.verify(on, [i for i, x in batch])
            act = np.full(native.n, -1, np.int32)
            picks = np.full((native.n, 5), -1, np.int32)
            for j, (i, x) in enumerate(batch):
                if not valid[j] or not all(
                    np.array_equal(z[j], ref) for z, ref in zip(c, native.public_computed[i], strict=True)
                ):
                    active[j] = 0
                    rejected.append((i, x))
                    continue
                act[j] = action_index(x)
                pick = action_cards(x)
                picks[j, : len(pick)] = pick
                if rows[i]["card"] == "c_death" and ACTIONS[act[j]].startswith("USE_CONS"):
                    directed.append((i, pick))
            info = native.core.step_active(act, picks, active, *native.buf)
            for j in np.flatnonzero(active & info["illegal"].astype(np.uint8)):
                illegal.append(batch[j])
        assert not illegal, illegal
        assert not rejected, rejected
        reverse = sum((i, (p[1], p[0])) in directed for i, p in directed if len(p) == 2)
        assert reverse >= 8
        print(
            "actual actor macro tests",
            len(work),
            "legal, zero illegal, zero reseed fingerprint/computed mismatches; directed Death arms",
            len(directed),
            "reverse-paired",
            reverse,
        )
    finally:
        native.close()


if __name__ == "__main__":
    test_action_adapter()
    test_plan()
