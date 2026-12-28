"""Where the judge is in doubt: hands of our own recorded games (all decks, won or lost) in which it expects about as much or more of another hand than of
the model's own move. The own move and the six hands it likes best are played on in the same 32 redrawn worlds to the next shop (win chance as corrected by
real results) or the lost game (0). usage: review_hands.py OUT cpu|cuda JUDGE FILES... (of own_all; goes on where it stopped)"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import judge
import review as R

L, lb, exact, S, N = R.L, R.lb, R.exact, R.S, R.N
WORLDS, HANDS, LOOK, DOUBT, MOST = 32, 6, 0.5, 0.006, 400


@torch.no_grad()
def positions(model, dev, enc, J, f):
    z = np.load(f)
    z = {k: z[k] for k in z.files}
    head = json.loads(str(z["head"]))
    rng = np.random.default_rng([int(pathlib.Path(f).stem), 13])
    roots = []
    looked = 0

    def visit(on, g, t, core, buf, see):
        nonlocal looked
        k = on[(buf[0][on, 1] > 0) & (rng.random(len(on)) < LOOK)]
        if not len(k):
            return
        some = np.zeros(R.SLOTS, np.uint8)
        some[k] = 1
        lanes = np.flatnonzero(some)
        looked += len(lanes)
        try:
            packet = see.rows(some, lanes)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
            return
        b = [x[lanes] for x in buf]
        c = packet.device(dev, b[4])
        legal, spec = torch.from_numpy(b[2]).to(dev).bool(), torch.from_numpy(b[3]).to(dev).long()
        o = exact.successor_forward(
            model, torch.from_numpy(np.concatenate(b[:2], 1)).to(dev), b[0], c, encoder_type=enc, amp=dev == "cuda"
        )
        a, p, *_ = exact.macros(model, o, c, legal, spec, b[4])
        a, p = a.numpy(force=True).copy(), p.numpy(force=True).astype(np.int32)
        J.every = {}
        J.weigh(model, b, packet, c, o, legal, spec, a, p)
        J.every = {j: v for j, v in J.every.items() if max(v)[0] > DOUBT and a[j] not in L.ORDER}
        if not J.every:
            return
        where = {int(i): q for q, i in enumerate(on)}
        prints, scripts = core.policy_fingerprints(lanes, *buf), core.recorded_scripts([int(i) for i in lanes])
        for j, v in J.every.items():
            q = where[int(lanes[j])]
            seed = head["first"] + int(z["index"][g[q]])
            o = b[0][j]
            roots.append(
                dict(
                    deck=L.DECKS[seed % 15],
                    seed=seed,
                    source=pathlib.Path(f).stem,
                    why="hands",
                    at=L._count(scripts[j]),
                    ante=int(o[10]),
                    state=1,
                    kind="play",
                    cash=float(o[12]),
                    hands=int(o[13]),
                    discards=int(o[14]),
                    blind=int(o[17]),
                    action=int(a[j]),
                    picks=[int(x) for x in p[j] if x >= 0],
                    script=scripts[j],
                    fingerprint=[int(v) for v in prints[j]],
                    game_won=bool(z["won"][g[q]]),
                    hands_liked=[
                        [round(x, 4), [i for i in range(24) if m >> i & 1]] for x, m in sorted(v, reverse=True)[:HANDS]
                    ],
                )
            )

    R.replay(z, head, range(len(z["n"])), visit)
    print(f, "looked at", looked, "in doubt", len(roots), flush=True)
    return [roots[k] for k in rng.permutation(len(roots))[:MOST]]


def main():
    out, dev, name, files = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = S.Scout(320, rec, 5) if dev == "cuda" else S.Scout(96, rec)
    J = judge.Judge(name, 0, dev)
    if dev == "cuda":
        a.encoder = lb.HalfPrecision
    else:
        from cpu_encoder import encoder

        a.encoder = encoder(model, "bf16", 1)
    a.corrected(model)
    have = set()
    if out.exists():
        for x in out.read_text().splitlines():
            r = json.loads(x)
            have.add(("file", r["file"]) if "file" in r else (r["root"]["seed"], r["root"]["at"]))
    begin, total, size = time.monotonic(), 0, 24 if dev == "cuda" else 6
    for f in files:
        if ("file", f) in have:
            continue
        roots = [r for r in positions(model, dev, a.encoder, J, f) if (r["seed"], r["at"]) not in have]
        print(len(roots), round(time.monotonic() - begin), "s", flush=True)
        for s in range(0, len(roots), size):
            part = roots[s : s + size]
            a.take(part)
            for i in range(len(part)):
                if a.ids[i] < 0:
                    raise ValueError("cannot be replayed")
                on, b, packet = a.input_rows(a.reset([(i, 0)], False))
                assert all(a.verify(on, [i]))
                a.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
                part[i]["hctx"], part[i]["zone_counts"] = b[4][0].tolist(), packet.zone_counts[0].tolist()
            moves = {
                i: list(
                    dict.fromkeys(
                        [(r["action"], tuple(r["picks"])), *((judge.ANY, tuple(q)) for _, q in r["hands_liked"])]
                    )
                )
                for i, r in enumerate(part)
            }
            got = a.outcomes(model, dev, [(i, m, w) for i, v in moves.items() for m in v for w in range(WORLDS)])
            with out.open("a") as h:
                h.writelines(
                    json.dumps(dict(root=r, screened=[[m, [got[i, m, w] for w in range(WORLDS)]] for m in moves[i]]))
                    + "\n"
                    for i, r in enumerate(part)
                )
            total += len(part)
            if s // size % 10 == 0:
                print(total, round(time.monotonic() - begin), "s", flush=True)
        with out.open("a") as h:
            h.write(json.dumps(dict(file=f)) + "\n")


if __name__ == "__main__":
    main()
