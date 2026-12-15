# Seed hygiene

Barlo reports win rates on **unseen seeds** with Wilson 95% confidence
intervals. The seed spaces are subtle; this page records what is known about
training contamination and the panels used in published results.

## Two seed modes

`barlo eval --seed-mode` has two modes, and they are different seed spaces:

- `numeric` (literal seed strings): `--seed-base 32000000` evaluates the seed
  strings `"32000000"`, `"32000001"`, ... This is the **primary canonical panel**
  for Green (500 games, `32_000_000..32_000_499`). It is a distinct string
  space from integer seed indices.
- `canonical` (integer seed indices): `--seed-base N` evaluates integer seed
  index `N`.. in the simulator's seed derivation. The upstream Run95 training
  consumed sequential integer indices `0..779,881,983`. The Green fine-tune
  consumed integer indices `~0..33M`. **Canonical bases below ~780M are
  in-sample for Barlo General; Green additionally saw up to ~33M.**

Fresh unseen evidence uses canonical bases `>= 2B` (e.g. 2B–13B) and/or the
literal numeric panel. Never mix modes in one reported number.

## Rules for reporting

1. Use a seed base that no training run consumed; for canonical mode use
   `>= 2_000_000_000`.
2. Don't select a checkpoint on a panel and then report that same panel as
   held-out. Keep a selection panel separate (e.g. 7B/500 was used to choose
   the Green soup; results are also reported excluding it).
3. Report `wins/games`, win rate, 95% Wilson interval, mean ante, seed mode and
   base, model SHA-256, and the exact command/config. Raw JSON artifacts should
   be saved under `models/<model>/results/`.
4. A 100-seed panel cannot resolve a difference smaller than ~10 points; use
   500+ games for real decisions.
5. Save and publish the raw per-game JSON, not only the summary.

## Known panels (published Barlo results)

| model | panel | mode | games | result |
|---|---|---|---:|---:|
| Barlo General | 32M/500 Green | numeric | 500 | 33.4% |
| Barlo General | 2B/500 Blue | canonical | 500 | 49.2% |
| Barlo General | 3B/1000 Blue | canonical | 1000 | 51.9% |
| Barlo General | 2B/500 + 3B/1000 Blue | canonical | 1500 | 51.0% |
| Barlo General | 50M/30 × (15 decks × 8 stakes) | numeric | 3600 | matrix in README; raw JSON in `models/barlo_general/results/sweep_50m_30/` |
| Barlo Green | 32M/500 Green | numeric | 500 | 36.2% |
| Barlo Green | 6B/1000, 8B/1000, 9B/1000, 10B–13B/1000, 7B/500 Green | canonical | 8000 pooled | 37.1% (36.0–38.1%) |
| Barlo Green | above excluding 7B selection panel | canonical | 7500 | 37.1% |

Upstream Run95 reports its own 8,010-game panel using its own seed mapping;
treat those as third-party context, not as seeds you can assume are disjoint
from other training runs.

## Determinism and hidden information

- Greedy evaluation uses `Policy.act(..., greedy=True)` for both the action and
  the card-picker token steps.
- `obs_hide_face_down=true`: face-down jokers/cards show only a hidden marker,
  matching what a human can see.
- `disable_softlocks=true` and `endless_ante=8` (evaluation stops at the ante
  8 win, matching the published numbers; training used `endless_ante=16`).
