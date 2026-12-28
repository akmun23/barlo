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

    terminal_pairs = True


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
    existing = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    if any(r.get("plan_schema") != Q.PLAN_SCHEMA or r.get("world_count") != W for r in existing):
        raise ValueError("use a new output file for this public-prefix evidence run")
    done = {
        (r["root"]["seed"], r["root"]["deck"], r["root"]["at"], tuple(Q.key(p) for p in r["plans"])) for r in existing
    }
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
    unique = {}
    for r, plans, gain in T:
        k = (r["seed"], r["deck"], r["at"], tuple(Q.key(p) for p in plans))
        if k not in done:
            unique.setdefault(k, (r, plans, gain))
    T = list(unique.values())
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
                        plan_schema=Q.PLAN_SCHEMA,
                        evidence_scope="raw_network_continuation_proxy_screen_only",
                        world_count=W,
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
