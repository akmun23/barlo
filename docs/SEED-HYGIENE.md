# Seed hygiene

Barlo reports win rates on unseen seeds with Wilson 95% confidence intervals.
The seed spaces are subtle; this page records what is known about training
contamination and the panels used in published results.

## Two seed modes

`barlo eval --seed-mode` has two modes, and they are different seed spaces:

- `numeric` (literal seed strings): `--seed-base 32000000` evaluates the seed
  strings `"32000000"`, `"32000001"`, ... This is the primary canonical panel
  for Green (500 games, `32_000_000..32_000_499`). It is a distinct string
  space from integer seed indices.
- `canonical` (integer seed indices): `--seed-base N` evaluates integer seed
  index `N` onward in the simulator's seed derivation. The upstream Run95
  training consumed sequential integer indices `0..779,881,983`. The Green
  fine-tune consumed integer indices up to about 33M. Canonical bases below
  about 780M are in-sample for Barlo.

Fresh unseen evidence uses canonical bases `>= 2B` (for example 2B–18B) and/or
the literal numeric panel. Never mix modes in one reported number.

## Reporting rules

1. Use a seed base no training run consumed; for canonical mode use `>= 2B`.
2. Do not select a checkpoint on a panel and then report that same panel as
   held-out. Keep selection panels separate.
3. Report `wins/games`, win rate, 95% Wilson interval, mean ante, seed mode and
   base, model SHA-256, and the exact command/config. Raw JSON artifacts belong
   under `models/<model>/results/`.
4. A 100-seed panel cannot resolve a difference smaller than about 10 points;
   use 500+ games for real decisions.
5. Save and publish the raw per-game JSON, not only the summary.

## Determinism and hidden information

- Greedy evaluation uses `Policy.act(..., greedy=True)` for both the action and
  card-picker token steps.
- `obs_hide_face_down=true`: face-down jokers and cards show only a hidden
  marker, matching what a human can see.
- `disable_softlocks=true` and `endless_ante=8` (evaluation stops at the ante
  8 win; training used `endless_ante=16`).
