# Barlo Plasma

Plasma Deck, Gold Stake specialist. Equal-weight soup (`u550`, `u600`, `u650`,
`u700`) of a 700-update single-deck Gold fine-tune of the upstream Run95
generalist (512 envs x 64 steps, fixed lr 1e-5, Muon+Adam, reward
`blinds + win_log`). Released 2026-12-22.

Greedy play, no search, hidden cards masked, stops at the ante-8 win; canonical
integer seed panels, stake 8 (Gold), paired against the Run95 generalist on the
same seeds.

Contract: obs `barlo-obs-v1`, actions `barlo-actions-v1`, env `barlo-env-v1`,
sim `4475dadc…`, arch `policy/1`, runtime `candle-policy-v1`, format
`barlo-safetensors-v1`, min client `0.1.0`.

| panel | base run95 | barlo-plasma | delta | McNemar p |
|---|---:|---:|---:|---:|
| 14B/300 (selection) | 53/300 (17.7%) | 58/300 (19.3%) | +5 (+1.7 pts) | 0.551 |
| 3B/500 (confirmation) | 100/500 (20.0%) | 127/500 (25.4%) | +27 (+5.4 pts) | 0.00501 |
| 15B/500 (fresh confirmation) | 84/500 (16.8%) | 116/500 (23.2%) | +32 (+6.4 pts) | 0.000378 |
| **combined fresh 3B+15B (1000 games)** | **184/1000 (18.4%)** | **243/1000 (24.3%)** | **+59 (+5.9 pts)** | **5.08e-06** |

Paired mean-ante delta on the combined fresh panel: +0.263 (SE 0.057).
Replicated, significant Gold win-rate gain on the weakest deck (Plasma base is
the second-hardest deck of the 15). This model is a **routed specialist**: it is
trained for Plasma only — do not use it on other decks.

## Usage

```bash
barlo download barlo-plasma
barlo play --model barlo-plasma --deck plasma --stake gold --seed 3000000000 --seed-mode canonical
```

Config and recipe: `config.json`, `train_config.yaml`. Raw results: `results/`
(per-seed JSONs for 14B/300, 3B/500, 15B/500 base + soup).
