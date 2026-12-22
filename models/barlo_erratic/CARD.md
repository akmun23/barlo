# Barlo Erratic

Erratic Deck, Gold Stake specialist. Equal-weight soup (`u450`, `u500`, `u550`,
`u600`) of a 600-update single-deck Gold fine-tune of the upstream Run95
generalist (512 envs x 64 steps, fixed lr 1e-5, Muon+Adam, reward
`blinds + win_log`). Released 2026-12-22.

Greedy play, no search, hidden cards masked, stops at the ante-8 win; canonical
integer seed panels, stake 8 (Gold), paired against the Run95 generalist on the
same seeds.

Contract: obs `barlo-obs-v1`, actions `barlo-actions-v1`, env `barlo-env-v1`,
sim `4475dadc…`, arch `policy/1`, runtime `candle-policy-v1`, format
`barlo-safetensors-v1`, min client `0.1.0`.

| panel | base run95 | barlo-erratic | delta | McNemar p |
|---|---:|---:|---:|---:|
| 14B/300 (selection) | 64/300 (21.3%) | 88/300 (29.3%) | +24 (+8.0 pts) | 0.000717 |
| 3B/500 (confirmation) | 144/500 (28.8%) | 156/500 (31.2%) | +12 (+2.4 pts) | 0.276 |
| 15B/500 (fresh confirmation) | 133/500 (26.6%) | 136/500 (27.2%) | +3 (+0.6 pts) | 0.813 |
| **fresh 3B+15B (1000 games, excl. selection)** | **277/1000 (27.7%)** | **292/1000 (29.2%)** | **+15 (+1.5 pts)** | **0.287** |
| **combined all 3 panels (1300 games)** | **341/1300 (26.2%)** | **380/1300 (29.2%)** | **+39 (+3.0 pts)** | **0.0104** |

Combined paired mean-ante delta: all 3 panels +0.179 (SE 0.056).
Honest read: the direction is positive on all three panels, and the large gain
is on the 14B/300 selection panel (+8.0 pts, p=0.0007). The two fresh panels
are smaller positives (+2.4 pts p=0.28 at 3B/500, +0.6 pts p=0.81 at
15B/500; fresh-only 1000 games +1.5 pts p=0.29). The stronger
combined-all-3 significance (p=0.010) is partly driven by the selection panel.
This model is a **routed specialist**: it is trained for Erratic only — do not
use it on other decks.

## Usage

```bash
barlo download barlo-erratic
barlo play --model barlo-erratic --deck erratic --stake gold --seed 3000000000 --seed-mode canonical
```

Config and recipe: `config.json`, `train_config.yaml`. Raw results: `results/`
(per-seed JSONs for 14B/300, 3B/500, 15B/500 base + soup).
