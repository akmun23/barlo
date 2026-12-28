"""Does the win chance at the next shop tell the truth about shop and pack plans? Plans that looked better in 16 worlds, and the model's own, are played on in fresh worlds to the REAL end of the game;
the judged chance at the next shop and who really won come from the same play. usage: plans_real.py OUT cpu|cuda PART PARTS WORLDS FILES..."""

import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import review_plans as Q

L, lb, exact, N = Q.L, Q.lb, Q.exact, Q.N


class Real(Q.Plans):
    """outcomes: (judged at the next shop, 1/0 won in the end)"""

    @torch.no_grad()
    def outcomes(self, model, dev, tasks):
        res, queue, job, step = {}, iter(tasks), [None] * self.n, np.zeros(self.n, int)
        live, blinds = np.zeros(self.n, np.uint8), np.zeros(self.n, int)
        seen = [None] * self.n
        while True:
            fresh = {int(k): t for k, t in zip(np.flatnonzero(live == 0), queue)}
            for k, t in fresh.items():
                job[k] = t
                seen[k] = None
            if fresh:
                for k in self.redraw([(i, L.world(self.rows[i], w)) for i, _, w in fresh.values()], list(fresh)):
                    res[fresh.pop(k)] = None
                if not fresh and not live.any():
                    continue
                k = np.array(sorted(fresh), int)
                live[k], blinds[k], step[k] = 1, 0, 0
            if not live.any():
                return res
            act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
            planned = [k for k in np.flatnonzero(live) if step[k] < len(job[k][1])]
            going = live.copy()
            going[planned] = 0
            while going.any():
                try:
                    on, a, p = self.decide(model, dev, going)
                    act[on], picks[on] = a, p
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for k in {int(x[0]) for x in e.details}:
                        res[job[k]] = None
                        live[k] = going[k] = 0
            for k in planned:
                a, p = job[k][1][step[k]]
                act[k], picks[k] = a, exact.pad_macro(a, p)
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            step[on] += 1
            assert not info["illegal"][on].any()
            blinds[on] += info["blinds"][on]
            for k in on:
                if any(info[q][k] for q in L.BAD):
                    res[job[k]] = None
                    live[k] = 0
            for k, (won, _) in exact.successor_terminal_status(info, live):
                res[job[k]] = (float(won) if seen[k] is None else seen[k], float(won))
                live[k] = 0
            due = np.array(
                [
                    live[k] and seen[k] is None and blinds[k] >= 1 and self.buf[0][k, :10].argmax() == 3
                    for k in range(self.n)
                ],
                np.uint8,
            )
            while due.any():
                try:
                    for k, v in zip(*self.worth(model, dev, due), strict=True):
                        seen[k] = round(float(v), 4)
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for k in {int(x[0]) for x in e.details}:
                        res[job[k]] = None
                        live[k] = due[k] = 0


def main():
    out, dev, part, parts, W = (
        pathlib.Path(sys.argv[1]),
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = Real(320, rec, 5) if dev == "cuda" else Real(96, rec)
    if dev == "cuda":
        a.encoder = lb.HalfPrecision
    else:
        from cpu_encoder import encoder

        a.encoder = encoder(model, "bf16", 1)
    a.corrected(model)
    T = []
    for f in sys.argv[6:]:
        for x in open(f):
            if not x.endswith("\n"):
                continue
            r = json.loads(x)
            P = r["screened"]
            g = [L.gain(P[0][1], p[1]) for p in P[1:]]
            b = int(np.argmax([q[0] for q in g]))
            if (
                g[b][0] > float(__import__("os").environ.get("LEAST", ".01"))
                and g[b][0] > 1.5 * g[b][1]
                and not any(N[m[0]].startswith(("SELECT_", "PLAY")) for p in (P[0], P[b + 1]) for m in p[0])
            ):
                T.append((r["root"], [tuple((m[0], tuple(m[1])) for m in p[0]) for p in (P[0], P[b + 1])], g[b][0]))
    T = [T[k] for k in np.random.default_rng(3).permutation(len(T))][part::parts][
        :: -1 if __import__("os").environ.get("BACK") else 1
    ]
    print(len(T), "positions", flush=True)
    begin = time.time()
    size = 6 if dev == "cpu" else 24
    for s in range(0, len(T), size):
        P = T[s : s + size]
        a.take([p[0] for p in P])
        got = a.outcomes(model, dev, [(i, m, 300 + w) for i, p in enumerate(P) for m in p[1] for w in range(W)])
        with out.open("a") as h:
            h.writelines(
                json.dumps(
                    dict(
                        root={k: v for k, v in r.items() if k not in ("script", "fingerprint")},
                        plans=v,
                        names=[[N[m[0]] for m in p] for p in v],
                        screened=g,
                        ends=[[got[i, p, 300 + w] for w in range(W)] for p in v],
                    )
                )
                + "\n"
                for i, (r, v, g) in enumerate(P)
            )
        print(s + len(P), round(time.time() - begin), "s", flush=True)


if __name__ == "__main__":
    main()
