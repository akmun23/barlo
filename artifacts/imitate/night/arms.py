"""Everything the searches measured, as training rows: per position every move tried with its measured gain over the model's own move.
`gain` from 4 or 16 worlds (the screening), or for the one proven or refuted at the end from the last 64 worlds, which took no part in choosing it.
usage: arms.py OUT FILES... (of scout.py, review.py, review_shops.py)"""

import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import scout as S
from whatif import best_after

L, exact = S.L, S.exact
out = pathlib.Path(sys.argv[1])
N = exact.CANONICAL_ACTIONS
play = lambda a: N[a].startswith("PLAY")  # noqa: E731
rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
a = S.Scout(64, rec)
rows, inputs, stats, seen = [], [], collections.Counter(), set()
BLIND = ("SELL_JOKER", "SELL_CONS", "USE_CONS", "REORDER_JOKERS", "REORDER_HAND")


R = []
for f in sys.argv[2:]:
    for x in open(f):
        if x.endswith("\n") and '"screened"' in x:
            r = json.loads(x)
            if r.get("evidence_scope") == "raw_network_continuation_proxy_screen_only":
                stats["withheld_unconfirmed_screen"] += 1
                continue
            q = r["root"]
            k = (q["seed"], q["deck"], q["at"])
            if k not in seen:
                seen.add(k)
                R.append(r)
for s in range(0, len(R), 64):
    part = R[s : s + 64]
    a.take([r["root"] for r in part])
    on, b, packet = a.input_rows(a.reset([(i, 0) for i in range(len(part))], False))
    assert all(a.verify(on, list(range(len(part)))))
    arrays = [np.array(x) for x in b] + [np.array(x) for x in packet.arrays()]

    def legal(i, m):
        try:
            exact.decision_disposition(
                b[2][i : i + 1],
                b[3][i : i + 1],
                b[4][i : i + 1],
                packet.zone_counts[i : i + 1],
                np.array([m[0]], np.int32),
                exact.pad_macro(m[0], m[1])[None, :].astype(np.int32),
            )
            return True
        except ValueError:
            return False

    todo = []
    for i, r in enumerate(part):
        q = r["root"]

        def same(m):
            return (m[0], *sorted(m[1])) if N[m[0]] == "DISCARD" else (m[0], *m[1])

        own = r["screened"][0][1]
        arms = {}  # noqa: E731
        for m, v in r["screened"]:
            g, e, n = L.gain(own[: len(v)], v)
            if n < min(4, len(v)):
                continue
            if same(m) not in arms or arms[same(m)][3] < n:
                arms[same(m)] = [
                    m,
                    0.0 if m == r["screened"][0][0] else g,
                    0.0 if m == r["screened"][0][0] else max(e, 0.3 / n**0.5 * 0.25),
                    n,
                ]
        mine = same(r["screened"][0][0])
        for name in ("confirm", "third"):  # later looks replace the look that chose this move
            if name in r and r.get("rival") and same(r["rival"]) in arms and same(r["rival"]) != mine:
                g, e, n = L.gain(*r[name])
                if n >= 16:
                    arms[same(r["rival"])] = [r["rival"], g, e, n]
        if len(arms) < 2:
            stats["alone"] += 1
            continue
        full = []
        for k, (m, g, e, n) in arms.items():
            ways = [m] if legal(i, m) else []
            if ways:
                full.append(dict(ways=ways, gain=round(g, 4), error=round(e, 4), n=n, own=k == mine))
        if not any(x["own"] for x in full):
            stats["own move not allowed"] += 1
            continue
        t = "better" if r.get("proven") and r.get("better") else "keep" if r.get("proven") else "fine"
        kind = f"{t}_{q['kind']}"
        stats[kind] += 1
        inputs.append([x[i] for x in arrays])
        todo += (
            [(i, x["ways"][0], x) for x in full if N[x["ways"][0][0]].rstrip("0123456789").rstrip("_") in BLIND]
            if q["kind"] == "play"
            else []
        )
        rows.append(
            dict(
                kind=kind,
                group=q["kind"],
                lineage=q["script"].split()[1],
                deck=q["deck"],
                ante=q["ante"],
                state=q["state"],
                blind=q["blind"],
                arms=full,
            )
        )
    for (_, _, x), v in zip(todo, best_after(a, [r["root"] for r in part], [t[:2] for t in todo])):
        x["after"] = v
with out.with_suffix(".part").open("wb") as f:
    np.savez(
        f,
        rows=json.dumps(rows),
        native=rec["native"],
        **{f"x{k}": np.stack(c) for k, c in enumerate(zip(*inputs, strict=True))},
    )
out.with_suffix(".part").replace(out)
print(dict(stats), "arms a position", round(np.mean([len(r["arms"]) for r in rows]), 1))
