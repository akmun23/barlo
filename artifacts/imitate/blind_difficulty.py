"""Reconstruct every actually selected blind from own native run recordings."""

from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

import antezero_sim as sim

BASE = Path("artifacts/imitate")


def main():
    source = BASE / "own_risk_harvest_extended.jsonl.gz"
    stats = collections.defaultdict(lambda: [0, 0])
    by_ante = collections.defaultdict(lambda: [0, 0])
    by_deck = collections.defaultdict(lambda: [0, 0])
    balanced = collections.defaultdict(lambda: [0, 0])
    losses = []
    rejected = []
    records = 0
    for line in gzip.open(source, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or not ep["roots"]:
            continue
        r = max(ep["roots"], key=lambda r: len(r["script"]))
        script = r["script"]
        ops = [s.split("#")[0].strip() for s in script.splitlines() if s.split("#")[0].strip()]
        points = [i for i, s in enumerate(ops) if s == "select"]
        if not points:
            continue
        p = sim.StartPool()
        try:
            ids = p.add(script, points)
            route = [json.loads(p.state_json(i)) for i in ids]
        except (RuntimeError, ValueError) as e:
            rejected.append([ep["deck"], ep["seed"], str(e)])
            continue
        if not route or int(route[-1]["ante"]) != int(r["ante"]):
            rejected.append([ep["deck"], ep["seed"], "final blind ante mismatch"])
            continue
        for j, g in enumerate(route):
            b = g["blind"]["name"]
            a = int(g["ante"])
            d = ep["deck"]
            clear = j < len(route) - 1 or ep["outcome"]["won"]
            # A change in the outcome ante can mean a later non-blind termination.
            if not clear and int(ep["outcome"]["ante"]) != a:
                rejected.append([d, ep["seed"], "terminal ante differs from recorded final blind"])
                continue
            for key, table in ((b, stats), ((a, b), by_ante), ((d, b), by_deck)):
                table[key][0] += 1
                table[key][1] += int(not clear)
            if int(ep["seed"]) < 73_100_100_000:
                balanced[b][0] += 1
                balanced[b][1] += int(not clear)
            if not clear:
                losses.append(
                    dict(
                        deck=d,
                        ante=a,
                        blind=b,
                        target=g["blind"]["chips"],
                        cash=g["dollars"],
                        joker_count=len(g["jokers"]),
                    )
                )
        records += 1

    def rows(table):
        return [
            dict(key=k, encounters=x[0], losses=x[1], clear_rate=(x[0] - x[1]) / x[0])
            for k, x in sorted(table.items(), key=lambda z: -z[1][1])
        ]

    out = dict(
        games=records,
        rejected=rejected,
        all=rows(stats),
        balanced=rows(balanced),
        by_ante=rows(by_ante),
        by_deck=rows(by_deck),
        losses=losses,
    )
    (BASE / "blind_difficulty.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_ante", "by_deck", "losses")}), flush=True)


if __name__ == "__main__":
    main()
