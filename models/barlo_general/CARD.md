# Barlo General (v2)

All 15 decks, Gold Stake generalist. All-decks Gold fine-tune of the upstream
AnteZero Run95 generalist: 600 updates at fixed lr 1e-5 (512 envs x 64 steps,
Muon+Adam, reward `blinds + win_log`), then an equal-weight soup of the last
four checkpoints (`ckpt_u00450`, `u00500`, `u00550`, `u00600`).
Released 2026-12-22; supersedes the previous Run95-base checkpoint (still
retrievable at HF revision `6c541cc125dd7cef0d50140bcc2fc24a03d7ee7a`).

Greedy play, no search, hidden cards masked, stops at the ante-8 win; canonical
integer seed panels, stake 8 (Gold), fp32 eval.

Contract: obs `barlo-obs-v1`, actions `barlo-actions-v1`, env `barlo-env-v1`,
sim `4475dadc…`, arch `policy/1`, runtime `candle-policy-v1`, format
`barlo-safetensors-v1`, min client `0.1.0`.

## Confirmation panel — 3B/500 per deck (7,500 games), paired

Base = previous Run95 generalist (`barlo-general` v1). Same 500 seeds per deck.

| deck | base run95 | v2 | delta |
|---|---:|---:|---:|
| Red | 177/500 (35.4%) | 187/500 (37.4%) | +10 (+2.0 pts) |
| Blue | 259/500 (51.8%) | 264/500 (52.8%) | +5 (+1.0 pts) |
| Yellow | 263/500 (52.6%) | 263/500 (52.6%) | +0 (+0.0 pts) |
| Green | 171/500 (34.2%) | 198/500 (39.6%) | +27 (+5.4 pts) |
| Black | 64/500 (12.8%) | 63/500 (12.6%) | -1 (-0.2 pts) |
| Magic | 191/500 (38.2%) | 214/500 (42.8%) | +23 (+4.6 pts) |
| Nebula | 130/500 (26.0%) | 142/500 (28.4%) | +12 (+2.4 pts) |
| Ghost | 223/500 (44.6%) | 231/500 (46.2%) | +8 (+1.6 pts) |
| Abandoned | 196/500 (39.2%) | 191/500 (38.2%) | -5 (-1.0 pts) |
| Checkered | 182/500 (36.4%) | 192/500 (38.4%) | +10 (+2.0 pts) |
| Zodiac | 218/500 (43.6%) | 211/500 (42.2%) | -7 (-1.4 pts) |
| Painted | 176/500 (35.2%) | 185/500 (37.0%) | +9 (+1.8 pts) |
| Anaglyph | 152/500 (30.4%) | 188/500 (37.6%) | +36 (+7.2 pts) |
| Plasma | 111/500 (22.2%) | 114/500 (22.8%) | +3 (+0.6 pts) |
| Erratic | 153/500 (30.6%) | 165/500 (33.0%) | +12 (+2.4 pts) |
| **pooled** | **2666/7500 (35.5%)** | **2808/7500 (37.4%)** | **+142 (+1.89 pts)** |

Pooled: **+142 wins (+1.89 pts)**, McNemar p = 0.00012,
paired mean-ante +0.120 (SE 0.023).
12/15 decks flat-or-better; significant per-deck gains on anaglyph (+7.2 pts),
green (+5.4), magic (+4.6), erratic (+2.4), nebula (+2.4).

## Test panel — 18B/1000 per deck (15,000 games), fresh unseen seeds

| deck | v2 wins/n | win rate | 95% CI | mean ante |
|---|---:|---:|---|---:|
| Red | 350/1000 | 35.0% | [32.1%, 38.0%] | 6.39 |
| Blue | 544/1000 | 54.4% | [51.3%, 57.5%] | 7.29 |
| Yellow | 513/1000 | 51.3% | [48.2%, 54.4%] | 7.25 |
| Green | 361/1000 | 36.1% | [33.2%, 39.1%] | 6.73 |
| Black | 145/1000 | 14.5% | [12.5%, 16.8%] | 4.42 |
| Magic | 408/1000 | 40.8% | [37.8%, 43.9%] | 6.72 |
| Nebula | 286/1000 | 28.6% | [25.9%, 31.5%] | 5.96 |
| Ghost | 420/1000 | 42.0% | [39.0%, 45.1%] | 6.73 |
| Abandoned | 346/1000 | 34.6% | [31.7%, 37.6%] | 6.31 |
| Checkered | 375/1000 | 37.5% | [34.6%, 40.5%] | 6.87 |
| Zodiac | 453/1000 | 45.3% | [42.2%, 48.4%] | 6.54 |
| Painted | 298/1000 | 29.8% | [27.0%, 32.7%] | 6.37 |
| Anaglyph | 367/1000 | 36.7% | [33.8%, 39.7%] | 6.33 |
| Plasma | 204/1000 | 20.4% | [18.0%, 23.0%] | 6.28 |
| Erratic | 304/1000 | 30.4% | [27.6%, 33.3%] | 6.07 |
| **pooled** | **5374/15000** | **35.8%** | **[35.1%, 36.6%]** | **6.42** |

## Usage

```bash
barlo download barlo-general
barlo play --model barlo-general --deck green --stake gold --seed 32000000
barlo eval --model barlo-general --deck b_blue --stake 8 \
  --seed-mode canonical --seed-base 18000000000 --episodes 1000 --batch 250
```

Config and recipe: `config.json`, `train_config.yaml`. Raw results: `results/`
(per-deck JSONs + summaries for the 3B/500 base/v2 confirmation and the
18B/1000 test).
