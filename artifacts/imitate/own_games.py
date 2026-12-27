"""Our own model plays whole Gold games; every game is kept as its seed, moves and outcome. RESEARCH ONLY.

The moves replay to the exact inputs of every decision, so a file of thousands of games is small. With --explore, that
share of the moves is drawn from a flattened policy: only then does a game show what other moves lead to.
Games whose hidden cards the engine cannot describe exactly are withheld, never counted.
"""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS
from computed import sha
from label_batch import numpy_moves
from own_terminal_teacher import SuccessorNative



@torch.no_grad()
def play(native, model, first, games, explore, heat, encoder, rng):
    """Yields (index, won, ante, moves (n, 25), which of them were drawn); one at a time, in the order they end."""
    n, todo = native.n, iter(range(games))
    live, index, record = np.zeros(n, np.uint8), np.zeros(n, int), [None] * n
    while True:
        fresh, seeds = np.zeros(n, np.uint8), np.zeros(n, np.uint64)
        for lane, g in zip(np.flatnonzero(live == 0), todo, strict=False):
            native.env.set_deck(int(lane), DECKS[(first + g) % len(DECKS)], 8)
            fresh[lane], seeds[lane], index[lane], record[lane] = 1, first + g, g, ([], [])
        if fresh.any():
            native.core.reset_active(seeds, fresh, *native.buf)
            live |= fresh
        if not live.any():
            return
        try:
            on, inputs, packet = native.input_rows(live, snapshot=False)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
            live[[row[0] for row in e.details]] = 0
            continue
        action, picks = numpy_moves(exact._actor_from_valid_packet(model, "cpu", *inputs, packet, encoder_type=encoder))
        drawn = rng.random(len(on)) < explore
        if drawn.any():
            k = np.flatnonzero(drawn)
            some = exact.Packet(*(a[k] for a in packet.arrays()))
            action[k], picks[k] = numpy_moves(exact._actor_from_valid_packet(
                model, "cpu", *(a[k] for a in inputs), some, encoder_type=encoder, sample=float(rng.choice(heat))))
        act, cards = np.full(n, -1, np.int32), np.full((n, exact.WIDTH), -1, np.int32)
        act[on], cards[on] = action, picks
        for j, lane in enumerate(on):
            record[lane][0].append((action[j], *picks[j]))
            record[lane][1].append(drawn[j])
        info = native.core.step_active(act, cards, live, *native.buf)
        if info["illegal"][on].any():
            raise RuntimeError("illegal move")
        for key in ("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end"):
            live[np.asarray(info[key], bool)] = 0
        for lane, (won, ante) in exact.successor_terminal_status(info, live):
            yield index[lane], won, ante, np.array(record[lane][0], np.int16), np.array(record[lane][1])
            live[lane] = 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--first", type=int, required=True, help="seed of the first game")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--explore", type=float, default=0.0)
    p.add_argument("--heat", type=float, nargs="+", default=(2.0, 5.0, 10.0), help="how flat the policy is made for a move drawn at random; 1 is the policy itself")
    p.add_argument("--slots", type=int, default=48)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    from cpu_encoder import encoder

    receipt = exact.native_receipt_fields(exact.native_binary_sha(antezero_sim))
    model = exact.load_successor(args.model, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, "cpu")[0].eval()
    torch.manual_seed(args.first)
    t0, rows = time.monotonic(), []
    with closing(SuccessorNative([], args.slots, receipt=receipt, model_path=args.model, threads=1)) as native:
        for row in play(native, model, args.first, args.games, args.explore, args.heat, encoder(model, "bf16"), np.random.default_rng(args.first)):
            rows.append(row)
    rows.sort(key=lambda r: r[0])
    head = dict(model=sha(args.model), native=receipt["native"], stake=8, explore=args.explore, heat=args.heat, first=args.first, games=args.games)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, head=json.dumps(head), index=np.array([r[0] for r in rows]), won=np.array([r[1] for r in rows]),
                        ante=np.array([r[2] for r in rows]), n=np.array([len(r[3]) for r in rows]),
                        moves=np.concatenate([r[3] for r in rows]), drawn=np.concatenate([r[4] for r in rows]))
    tmp.replace(args.out)
    n = sum(len(r[3]) for r in rows)
    print(f"{args.out} {len(rows)} of {args.games} games, won {100 * np.mean([r[1] for r in rows]):.1f}%, {n / (time.monotonic() - t0):.0f} decisions/s", flush=True)


if __name__ == "__main__":
    main()
