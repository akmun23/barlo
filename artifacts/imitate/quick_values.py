"""Does a model's own judgement of a position show which of two moves is better, long before the game ends? RESEARCH ONLY.

Takes decisions whose two best moves were already compared over many finished games, plays only a few steps after each
move in worlds of its own, and asks the model how likely the game is to be won from there. Reports, for every number of
steps, how well those quick differences agree with the finished games.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
import torch
from label_batch import WORLD_BASE, Labeller, numpy_moves, saved

AFTER = (1, 2, 4, 8, 16, 32)


@torch.no_grad()
def quick(native, model, encoder, tasks):
    """{task: chance of winning AFTER so many further decisions}; a game that ends keeps its result."""
    n, queue, out = native.n, iter(tasks), {}
    live, job, step = np.zeros(n, np.uint8), [None] * n, np.zeros(n, int)
    while True:
        fresh = {int(lane): task for lane, task in zip(np.flatnonzero(live == 0), queue, strict=False)}
        if fresh:
            for lane in native.redraw([(i, w) for i, _, w in fresh.values()], list(fresh)):
                fresh.pop(lane)
            for lane, task in fresh.items():
                job[lane], step[lane], live[lane], out[task] = task, 0, 1, np.full(len(AFTER), np.nan)
        if not live.any():
            if fresh:
                continue
            return out
        act, cards = np.full(n, -1, np.int32), np.full((n, exact.WIDTH), -1, np.int32)
        going = live.copy()
        going[list(fresh)] = 0
        if going.any():
            try:
                on, inputs, packet = native.input_rows(going, snapshot=False)
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                for lane in {row[0] for row in e.details}:
                    out.pop(job[lane], None)
                    live[lane] = 0
                for lane in fresh:  # their first move is still to be made
                    out.pop(job[lane], None)
                    live[lane] = 0
                continue
            result = exact._actor_from_valid_packet(model, "cpu", *inputs, packet, encoder_type=encoder)
            act[on], cards[on] = numpy_moves(result)
            for lane, v in zip(on, model.value(result[4]).clamp(0, 1).tolist(), strict=True):
                step[lane] += 1
                if step[lane] in AFTER:
                    out[job[lane]][AFTER.index(step[lane])] = v
                if step[lane] == AFTER[-1]:
                    live[lane] = 0
        for lane, (_, (a, p), _) in fresh.items():
            act[lane], cards[lane] = a, exact.pad_macro(a, p)
        if not live.any():
            continue
        act[live == 0] = -1
        info = native.core.step_active(act, cards, live, *native.buf)
        for lane, (won, _) in exact.successor_terminal_status(info, live):
            v = out[job[lane]]
            v[np.array(AFTER) > step[lane]] = float(won)
            live[lane] = 0
        for key in ("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end"):
            for lane in np.flatnonzero(np.asarray(info[key], bool) & (live == 1)):
                out.pop(job[lane], None)
                live[lane] = 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path, nargs="+")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--part", type=int, nargs=2, default=(0, 1))
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    from cpu_encoder import encoder

    receipt = exact.native_receipt_fields(exact.native_binary_sha(antezero_sim))
    model = exact.load_successor(args.model, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, "cpu")[0].eval()
    enc = encoder(model, "bf16")
    rows = [r for path in args.labels for r in saved(path) if "result" in r][args.part[0]::args.part[1]]
    with args.out.open("w") as f:
        for at in range(0, len(rows), 16):
            some = rows[at:at + 16]
            arms = [[(m[0], tuple(m[1])) for m in (r["better"], r["worse"])][::1 if r["model_was_right"] else -1] for r in some]  # the model's own first
            with closing(Labeller([r["root"] for r in some], args.slots, receipt=receipt, model_path=args.model, threads=1)) as native:
                tasks = [(i, arm, WORLD_BASE - 10**9 + r["root"]["seed"] % 10**8 + w) for i, r in enumerate(some) for arm in arms[i] for w in range(args.worlds)]
                done = quick(native, model, enc, tasks)
            for i, r in enumerate(some):
                pairs = [(done[i, arms[i][0], t[2]], done[i, arms[i][1], t[2]]) for t in tasks if t[0] == i and t[1] == arms[i][0]
                         and (i, arms[i][0], t[2]) in done and (i, arms[i][1], t[2]) in done]
                if len(pairs) < 2:
                    continue
                d = np.array([b - a for a, b in pairs])
                own, rival = ([x and x[0] for x in r["outcomes"][k]] for k in ("own", "rival"))
                full = [b - a for a, b in zip(own, rival, strict=True) if a is not None and b is not None]
                f.write(json.dumps(dict(kind=r["root"]["kind"], ante=r["root"]["ante"], quick=d.mean(0).round(5).tolist(), spread=(d.std(0) / len(d) ** .5).round(5).tolist(),
                                        full=float(np.mean(full)), full_error=float(np.std(full) / len(full) ** .5), worlds=len(full))) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
