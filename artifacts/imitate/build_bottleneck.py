"""Public build-state diagnostics before the Ante 5–6 failure bottleneck."""

from __future__ import annotations

import gzip
import json

import numpy as np
from antezero_agent.env import DECKS
from own_terminal_teacher import BASE, Native


def main():
    rows = []
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            if r["family"] == "shop" and int(r["ante"]) <= 4:
                rows.append(r)
    native = Native(rows, 384)
    records = []
    for start in range(0, len(rows), native.n):
        inds = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
        active = native.reset([(i, 73_998_000_000) for i in inds], False)
        on, b, c = native.input_rows(active)
        valid = native.verify(on, inds)
        for j, i in enumerate(inds):
            if not valid[j]:
                continue
            r = rows[i]
            obs = b[0][j]
            glob = c[0][j]
            if obs[3] != 1 or not glob[7]:
                continue
            # At shop all owned Jokers are visible. Card rows start at 108,
            # 24 hand slots then 20 Joker slots, 39 floats per row.
            jok = obs[108 + 24 * 39 : 108 + 44 * 39].reshape(20, 39)
            records.append(
                dict(
                    deck=r["deck"],
                    seed=r["seed"],
                    ante=r["ante"],
                    won=r["outcome"]["won"],
                    final_ante=r["outcome"]["ante"],
                    cash=float(obs[12]),
                    jokers=int((jok[:, 0] > 0).sum()),
                    next_log_ratio=float(glob[11]),
                    next_clear_est=float(glob[13]),
                    boss_log_ratio=float(glob[8]),
                    boss_clear_est=float(glob[10]),
                )
            )
    native.close()
    fields = ("cash", "jokers", "next_log_ratio", "next_clear_est", "boss_log_ratio", "boss_clear_est")
    report = []
    for ante in range(1, 5):
        relevant = [r for r in records if r["ante"] == ante and (r["won"] or r["final_ante"] in (5, 6))]
        a = [r for r in relevant if r["won"]]
        b = [r for r in relevant if not r["won"]]
        v = {}
        for f in fields:
            diffs = []
            for d in DECKS:
                x = [r[f] for r in a if r["deck"] == d]
                y = [r[f] for r in b if r["deck"] == d]
                if x and y:
                    diffs.append(float(np.mean(x) - np.mean(y)))
            v[f] = dict(
                winner_median=float(np.median([r[f] for r in a])),
                lost_median=float(np.median([r[f] for r in b])),
                mean_deck_matched_difference=float(np.mean(diffs)),
            )
        report.append(dict(ante=ante, winners=len(a), lost_at_5_6=len(b), fields=v))
    out = dict(roots=len(records), rejected=len(rows) - len(records), summary=report, records=records)
    (BASE / "build_bottleneck.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    main()
