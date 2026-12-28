"""Every lost blind of our own recorded games played again: which decision in it would have beaten the blind more often?

Two kinds of positions: `lost` decisions in the blind that ended the game (redrawn worlds, so bad luck does not count as a mistake), and
`missed`: a hand was played that could not beat the blind while another surely did. The model's own likeliest move there is raced against the
strongest plays, discards, consumables, sales and joker orders, and against moves the model itself also considers. A world ends when the blind is
beaten and its shop reached (win chance as corrected by real results, value_fit.py) or the game is lost (0). Screened in 4+12 worlds,
confirmed in 64, and once more in 64 others. usage: review.py OUT cpu|cuda FILES... (of own_all; goes on where it stopped)"""

import collections
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import scout as S

L, lb, exact = S.L, S.lb, S.exact
SCHEMA, WEAK, SLOTS = (
    "review-v1",
    {"b_black": 5, "b_nebula": 4, "b_plasma": 4, "b_painted": 3, "b_anaglyph": 3, "b_erratic": 3, "b_zodiac": 3},
    64,
)
N = exact.CANONICAL_ACTIONS
EXTRA = 64
MISSED = 90


class Review(S.Scout):
    def choices(self, model, dev):
        out = super().choices(model, dev)
        add = [i for i, v in out.items() if not isinstance(v, str)]
        for i in add:  # what the model itself also thinks of
            out[i][0]
            for m in self.rows[i]["thought"]:
                m = m[0], tuple(m[1])

                def same(x):
                    return (
                        x[1] == m[1]
                        and (x[0] == m[0] or N[x[0]].startswith("PLAY") and N[m[0]].startswith("PLAY"))
                        or x[0] == m[0]
                        and N[m[0]] == "DISCARD"
                        and sorted(x[1]) == sorted(m[1])
                    )  # noqa: E731

                if not any(same(x) for x in out[i]):
                    out[i].append(m)
        return out


def replay(z, head, games, visit):
    """Play recorded games again; visit(lanes, games, t, core, buf, see) before every move, returns nothing."""
    off = np.r_[0, np.cumsum(z["n"])]
    M = z["moves"]
    strict = head.get("training_tapes", False)
    if strict and (head["native"] != exact.native_binary_sha(L.sim) or len(M) != off[-1]):
        raise ValueError("training tape native or move count differs")
    env = L.BalatroVecEnv(SLOTS, threads=1, **exact.exact_options({**L.research_options(), "record": True}))
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    see = exact.Buffers(core, SLOTS)
    live, g, t = np.zeros(SLOTS, np.uint8), np.zeros(SLOTS, int), np.zeros(SLOTS, int)
    todo = iter(games)
    try:
        while True:
            fresh, seeds = np.zeros(SLOTS, np.uint8), np.zeros(SLOTS, np.uint64)
            for i, x in zip(np.flatnonzero(live == 0), todo):
                g[i], t[i], fresh[i], seeds[i] = x, 0, 1, head["first"] + int(z["index"][x])
                env.set_deck(int(i), L.DECKS[int(seeds[i]) % 15], 8)
            if fresh.any():
                core.reset_active(seeds, fresh, *buf)
                live |= fresh
            on = np.flatnonzero(live)
            if not len(on):
                return
            visit(on, g[on], t[on], core, buf, see)
            m = M[off[g[on]] + t[on]]
            a, p = np.full(SLOTS, -1, np.int32), np.full((SLOTS, exact.WIDTH), -1, np.int32)
            a[on], p[on] = m[:, 0], m[:, 1:]
            info = core.step_active(a, p, live, *buf)
            t[on] += 1
            finished = t[on] == z["n"][g[on]]
            if strict:
                if any(info[k][on].any() for k in (*L.BAD, "illegal")):
                    raise ValueError("training tape has an unsupported transition")
                terminal = {i: w for i, (w, _) in exact.successor_terminal_status(info, live)}
                if any(
                    (i in terminal) != bool(end) or (end and terminal[i] != z["won"][g[i]])
                    for i, end in zip(on, finished, strict=True)
                ):
                    raise ValueError("training tape terminal receipt differs")
            live[on[finished | info["illegal"][on]]] = 0
    finally:
        env.close()


@torch.no_grad()
def positions(model, dev, f):
    z = np.load(f)
    z = {k: z[k] for k in z.files}
    head = json.loads(str(z["head"]))
    off = np.r_[0, np.cumsum(z["n"])]
    M = z["moves"]
    rng = np.random.default_rng([int(pathlib.Path(f).stem), 11])
    hand, want, roots = collections.defaultdict(list), {}, []

    def first(on, g, t, core, buf, see):
        play = [k for k, i in enumerate(on) if buf[0][i, 1] > 0]
        for k in play:
            hand[g[k]].append((int(buf[0][on[k], 11]), int(t[k])))
        if os.environ.get("ANY"):
            return
        k = [k for k in play if N[M[off[g[k]] + t[k]][0]].startswith("PLAY")]
        if not k:
            return
        lanes = on[k]
        some = np.zeros(SLOTS, np.uint8)
        some[lanes] = 1
        try:
            packet = see.rows(some, lanes)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
            return
        for j, q in enumerate(k):
            sets = {int(m): float(v[1]) for m, v in zip(packet.plays[j], packet.values[j]) if m > 0}
            mine = sum(1 << int(x) for x in M[off[g[q]] + t[q]][1:] if x >= 0)
            if mine in sets and sets[mine] < 0.25 and max(sets.values()) > 0.98:
                want[g[q], int(t[q])] = "missed"

    replay(z, head, range(len(z["n"])), first)
    if len(want) > MISSED:
        want = {k: "missed" for k in [list(want)[x] for x in rng.permutation(len(want))[:MISSED]]}
    for g in np.flatnonzero(~z["won"].astype(bool)):
        if not hand[g]:
            continue
        last = [t for r, t in hand[g] if r == hand[g][-1][0]]
        deck = L.DECKS[(head["first"] + int(z["index"][g])) % 15]
        for t in rng.permutation(last)[: WEAK.get(deck, 2)]:
            want.setdefault((g, int(t)), "lost")

    if os.environ.get("ANY"):  # any hand of any game, won or lost: how it usually is, not only before a loss
        want = {
            (g, int(t)): "any"
            for g in range(len(z["n"]))
            if hand[g]
            for t in rng.permutation([t for _, t in hand[g]])[:2]
        }

    def second(on, g, t, core, buf, see):
        k = [k for k in range(len(on)) if (g[k], int(t[k])) in want]
        if not k:
            return
        some = np.zeros(SLOTS, np.uint8)
        some[on[k]] = 1
        try:
            lanes, b, packet, result = see.decide(model, dev, buf, some)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
            return
        where = {int(i): q for q, i in enumerate(on)}
        a, p = (x.copy() for x in lb.numpy_moves(result))
        prints, scripts = core.policy_fingerprints(lanes, *buf), core.recorded_scripts([int(i) for i in lanes])
        for j, i in enumerate(lanes):
            q = where[int(i)]
            picks = [int(x) for x in p[j] if x >= 0]
            name = N[a[j]]
            if a[j] in L.ORDER and picks == list(range(len(picks))) or a[j] == exact.HAND_ACTION:
                continue
            kind = want[g[q], int(t[q])]
            sets = {int(m): float(v[1]) for m, v in zip(packet.plays[j], packet.values[j]) if m > 0}
            if kind == "missed" and (not name.startswith("PLAY") or sets.get(sum(1 << x for x in picks), 0) > 0.25):
                continue  # only the drawn move was wrong, not the likeliest
            old = M[off[g[q]] + t[q]]
            roots.append(
                dict(
                    deck=L.DECKS[(head["first"] + int(z["index"][g[q]])) % 15],
                    seed=head["first"] + int(z["index"][g[q]]),
                    source=pathlib.Path(f).stem,
                    why=kind,
                    at=L._count(scripts[j]),
                    ante=int(b[0][j, 10]),
                    state=1,
                    kind="play",
                    cash=float(b[0][j, 12]),
                    hands=int(b[0][j, 13]),
                    discards=int(b[0][j, 14]),
                    blind=int(b[0][j, 17]),
                    action=int(a[j]),
                    picks=picks,
                    script=scripts[j],
                    fingerprint=[int(v) for v in prints[j]],
                    thought=[[int(old[0]), [int(x) for x in old[1:] if x >= 0]]] if old[0] not in L.ORDER else [],
                    game_won=bool(z["won"][g[q]]),
                    facts=S.facts(b[0][j], int(a[j]), picks, L.DECKS[(head["first"] + int(z["index"][g[q]])) % 15]),
                )
            )

    replay(z, head, sorted({g for g, _ in want}), second)
    return roots


def race(a, model, dev, roots):
    a.take(roots)
    a.deep = 1
    arms = a.choices(model, dev)
    left = {i: v for i, v in arms.items() if not isinstance(v, str)}
    seen = {(i, m): [] for i, v in left.items() for m in v}
    at = 0
    out = [dict(root=r, skipped=arms[i]) if isinstance(arms[i], str) else dict(root=r) for i, r in enumerate(roots)]
    for n in (4, 12):
        done = a.outcomes(model, dev, [(i, m, at + w) for i, v in left.items() for m in v for w in range(n)])
        for i, v in left.items():
            for m in v:
                seen[i, m] += [done[i, m, at + w] for w in range(n)]
        at += n
        for i, v in left.items():
            score = {m: L.gain(seen[i, v[0]], seen[i, m]) for m in v[1:]}
            best = sorted(score, key=lambda m: -score[m][0])[: 5 if n == 4 else 1]
            if n == 4 and not any(map(direct, best)):
                best += sorted(filter(direct, score), key=lambda m: -score[m][0])[:1]
            left[i] = [
                v[0],
                *(
                    best
                    if n == 4
                    else [
                        m
                        for m in best
                        if score[m][0] > max(0.01, score[m][1])
                        or score[m][0] < -0.03
                        and score[m][0] < -2 * score[m][1]
                    ]
                ),
            ]
            # a sale, card or joker order in between can merely get the model off a bad hand: the best plain hand or discard is raced along
            if n == 12 and len(left[i]) > 1 and not direct(left[i][1]):
                left[i] += sorted(filter(direct, score), key=lambda m: -score[m][0])[:1]
    for i in seen_rows(arms):
        out[i]["screened"] = [[m, seen[i, m]] for m in arms[i]]
    left = {i: v for i, v in left.items() if len(v) > 1}
    done = a.outcomes(model, dev, [(i, m, 100 + w) for i, v in left.items() for m in v for w in range(EXTRA)])
    for i, v in left.items():
        if len(v) > 2:
            x, y, d = ([done[i, m, 100 + w] for w in range(EXTRA)] for m in v)
            g, e, _ = L.gain(d, y)
            out[i]["beside"] = [v[2], d]
            left[i] = [v[0], v[1] if g > 0.02 and g > 2.5 * e or L.gain(x, y)[0] < 0 else v[2]]
    for bank, name in ((100, "confirm"), (200, "third")):
        if bank == 200:
            done = a.outcomes(model, dev, [(i, m, bank + w) for i, v in left.items() for m in v for w in range(EXTRA)])
        for i, (own, rival) in list(left.items()):
            x, y = ([done[i, m, bank + w] for w in range(EXTRA)] for m in (own, rival))
            g, e, n = L.gain(x, y)
            good = n >= EXTRA - 2 and abs(g) >= 0.02 and abs(g) > 2.5 * e
            out[i].update(
                {"rival": rival, "raced": True, name: [x, y], name + "_gain": round(g, 4), name + "_error": round(e, 4)}
            )
            if name == "confirm":
                if good:
                    out[i]["better" if g > 0 else "keep"] = True
                else:
                    del left[i]
            else:
                out[i]["proven"] = bool(good and (g > 0) == bool(out[i].get("better")))
    return out


direct = lambda m: N[m[0]].startswith("PLAY") or N[m[0]] == "DISCARD"  # noqa: E731
seen_rows = lambda arms: [i for i, v in arms.items() if not isinstance(v, str)]  # noqa: E731


def main():
    out, dev, files = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = Review(320, rec, 5) if dev == "cuda" else Review(96, rec)
    if dev == "cuda":
        a.encoder = lb.HalfPrecision
    else:
        from cpu_encoder import encoder

        a.encoder = encoder(model, "bf16", 1)
    a.corrected(model)
    head = dict(schema=SCHEMA, native=rec["native"], model=L.MODEL_SHA)
    have = set()
    if out.exists():
        lines = out.read_text().splitlines()
        assert json.loads(lines[0]) == head
        for x in lines[1:]:
            r = json.loads(x)
            have.add(("file", r["file"]) if "file" in r else (r["root"]["seed"], r["root"]["at"]))
    else:
        out.write_text(json.dumps(head) + "\n")
    begin, total, size = time.monotonic(), 0, 32 if dev == "cuda" else 8
    for f in files:
        if ("file", f) in have:
            continue
        roots = [r for r in positions(model, dev, f) if (r["seed"], r["at"]) not in have]
        print(f, collections.Counter(r["why"] for r in roots), round(time.monotonic() - begin), "s", flush=True)
        order = np.random.default_rng(3).permutation(len(roots))
        for s in range(0, len(roots), size):
            rows = race(a, model, dev, [roots[k] for k in order[s : s + size]])
            total += len(rows)
            with out.open("a") as h:
                h.writelines(json.dumps(r) + "\n" for r in rows)
            if s // size % 5 == 0:
                print(
                    total,
                    sum(bool(r.get("proven") and r.get("better")) for r in rows),
                    round(time.monotonic() - begin),
                    "s",
                    flush=True,
                )
        with out.open("a") as h:
            h.write(json.dumps(dict(file=f)) + "\n")


if __name__ == "__main__":
    main()
