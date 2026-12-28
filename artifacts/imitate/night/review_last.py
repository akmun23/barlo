"""The last hands of a blind, in games as the best player of now plays them (arena.py training tapes): the model's own move against every hand in the table that comes near, every sale,
every other joker order the engine proposes, and every consumable. 12 redrawn worlds each, 36 more for the four best and the own move. Positions: one hand left, or two and no discards; not where
the own move surely beats the blind. usage: review_last.py OUT cpu|cuda FILES... (goes on where it stopped)"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import review as R

L, lb, exact, S, N = R.L, R.lb, R.exact, R.S, R.N
FIRST, MORE = 12, 36
ANY, DISCARD = N.index("PLAY"), N.index("DISCARD")
SALES = [k for k, x in enumerate(N) if x.startswith(("SELL_JOKER", "SELL_CONS"))]
USES = [k for k, x in enumerate(N) if x.startswith("USE_CONS")]


@torch.no_grad()
def positions(model, dev, enc, f):
    z = np.load(f)
    z = {k: z[k] for k in z.files}
    head = json.loads(str(z["head"]))
    off = np.r_[0, np.cumsum(z["n"])]
    source_sha = L.sha(f)
    rng = np.random.default_rng([int(pathlib.Path(f).stem), 15])
    torch.manual_seed(1)
    roots = []

    def visit(on, g, t, core, buf, see):
        o = buf[0][on]
        k = on[(o[:, 1] > 0) & ((o[:, 13] <= 1) | (o[:, 13] == 2) & (o[:, 14] == 0) & (rng.random(len(on)) < 0.5))]
        if not len(k):
            return
        some = np.zeros(R.SLOTS, np.uint8)
        some[k] = 1
        lanes = np.flatnonzero(some)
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
        a, p = a.tolist(), p.tolist()
        other = {}
        for x, heats in [(u, (0.01, 1.0)) for u in USES] + [(DISCARD, (0.01, 0.7, 1.0))]:
            r = torch.nonzero(legal[:, x])[:, 0]
            if not len(r):
                continue
            only = torch.zeros_like(legal[r])
            only[:, x] = True
            q = lambda v: tuple(q(y) for y in v) if isinstance(v, tuple) else v[r]  # noqa: E731
            for h in heats:
                for j, w in zip(
                    r.tolist(),
                    exact.macros(
                        model,
                        q(tuple(o)),
                        {n: q(v) for n, v in c.items()},
                        only,
                        spec[r],
                        b[4][r.cpu().numpy()],
                        sample=h,
                    )[1].tolist(),
                ):
                    w = tuple(y for y in w if y >= 0)
                    other.setdefault(j, []).append((x, tuple(sorted(w)) if x == DISCARD else w))
        where = {int(i): q for q, i in enumerate(on)}
        prints, scripts = core.policy_fingerprints(lanes, *buf), core.recorded_scripts([int(i) for i in lanes])
        for j, i in enumerate(lanes):
            q = where[int(i)]
            source = z["moves"][off[g[q]] + t[q]]
            network = (a[j], tuple(x for x in p[j] if x >= 0))
            own = (
                (int(source[0]), tuple(int(x) for x in source[1:] if x >= 0)) if head.get("training_tapes") else network
            )
            m, v = packet.plays[j], packet.values[j]
            table = {int(x): y for x, y in zip(m, v) if x > 0}
            mine = sum(1 << x for x in own[1]) if N[own[0]].startswith("PLAY") else 0
            failed_terminal = not z["won"][g[q]] and t[q] + 1 == z["n"][g[q]]
            if mine in table and table[mine][1] > 0.98 and not failed_terminal:
                continue
            if own[0] in L.ORDER and list(own[1]) == sorted(own[1]):
                continue
            best = sorted(table, key=lambda x: (-table[x][1], -table[x][0]))[:8]
            moves = (
                [network, *((ANY, tuple(y for y in range(exact.WIDTH) if x >> y & 1)) for x in best)]
                + [(x, ()) for x in SALES if b[2][j, x]]
                + other.get(j, [])
            )
            if b[2][j, exact.JOKER_ACTION]:
                moves += [
                    (exact.JOKER_ACTION, tuple(int(x) for x in q if x >= 0))
                    for q, ok, s in zip(packet.order_picks[j], packet.order_valid[j], packet.order_selector[j])
                    if ok and s == exact.JOKER_SELECTOR and (np.diff(q[q >= 0]) < 0).any()
                ]
            moves = [
                w
                for w in dict.fromkeys(moves)
                if w != own and not (w[0] == own[0] == DISCARD and sorted(w[1]) == sorted(own[1]))
            ]
            if not moves:
                continue
            seed = head["first"] + int(z["index"][g[q]])
            ob = b[0][j]
            roots.append(
                dict(
                    deck=L.DECKS[seed % 15],
                    seed=seed,
                    source=pathlib.Path(f).stem,
                    source_sha=source_sha,
                    source_step=int(t[q]),
                    source_actor_sha=head["model"],
                    source_native=head["native"],
                    why="last",
                    at=L._count(scripts[j]),
                    ante=int(ob[10]),
                    state=1,
                    kind="play",
                    cash=float(ob[12]),
                    hands=int(ob[13]),
                    discards=int(ob[14]),
                    blind=int(ob[17]),
                    action=own[0],
                    picks=list(own[1]),
                    script=scripts[j],
                    fingerprint=[int(x) for x in prints[j]],
                    game_won=bool(z["won"][g[q]]),
                    incumbent="recorded_combined" if head.get("training_tapes") else "raw_network",
                    moves=moves,
                )
            )

    R.replay(z, head, range(len(z["n"])), visit)
    return [roots[k] for k in rng.permutation(len(roots))[:600]]


def main():
    out, dev, files = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = S.Scout(320, rec, 5) if dev == "cuda" else S.Scout(96, rec)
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
        while not pathlib.Path(f).exists():
            time.sleep(20)
        if ("file", f) in have:
            continue
        roots = [r for r in positions(model, dev, a.encoder, f) if (r["seed"], r["at"]) not in have]
        print(f, len(roots), round(time.monotonic() - begin), "s", flush=True)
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
                i: [(r["action"], tuple(r["picks"])), *((m[0], tuple(m[1])) for m in r["moves"])]
                for i, r in enumerate(part)
            }
            got = a.outcomes(model, dev, [(i, m, w) for i, v in moves.items() for m in v for w in range(FIRST)])

            def mean(i, m):
                return L.gain([got[i, moves[i][0], w] for w in range(FIRST)], [got[i, m, w] for w in range(FIRST)])[0]  # noqa: E731

            two = {i: [v[0], *sorted(v[1:], key=lambda m: -mean(i, m))[:4]] for i, v in moves.items()}
            got.update(
                a.outcomes(model, dev, [(i, m, FIRST + w) for i, v in two.items() for m in v for w in range(MORE)])
            )
            with out.open("a") as h:
                h.writelines(
                    json.dumps(
                        dict(
                            root=r,
                            evidence_scope="raw_network_continuation_proxy_screen_only",
                            screened=[
                                [m, [got[i, m, w] for w in range(FIRST + MORE) if (i, m, w) in got]] for m in moves[i]
                            ],
                        )
                    )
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
