# Barlo General

All 15 decks, Gold Stake generalist model. Base checkpoint for the per-deck
fine-tunes (Barlo Blue, Barlo Green).

## Results

Greedy play, no search, hidden cards masked, stops at the ante-8 win.

| panel | wins / games | win rate | 95% CI | mean ante |
|---|---:|---:|---|---:|
| Blue, unseen 2B/500 (canonical) | 246 / 500 | 49.2% | 44.8–53.6% | 7.07 |
| Blue, unseen 3B/1000 (canonical) | 519 / 1000 | 51.9% | 48.8–55.0% | 7.15 |
| Green, canonical 32M/500 (literal) | 167 / 500 | 33.4% | 29.4–37.6% | 6.65 |
| Green, unseen 2B/500 (canonical) | 162 / 500 | 32.4% | 28.4–36.6% | 6.45 |
| Green, unseen 3B/500 (canonical) | 171 / 500 | 34.2% | 30.2–38.4% | 6.59 |
| Green, unseen 4B/500 (canonical) | 147 / 500 | 29.4% | 25.6–33.5% | 6.30 |

All decks × stakes sweep (30 seeds per cell, seed base 50000000):
`results/sweep_50m_30/summary.md`.

Upstream 8,010-game Gold panel for this checkpoint: ~32% average. Per deck:
Blue 54%, Yellow 48%, Zodiac 40%, Ghost 38%, Checkered 35%, Magic 32%,
Painted 32%, Red 31%, Green 31%, Abandoned 31%, Anaglyph 30%, Nebula 26%,
Erratic 26%, Plasma 16%, Black 10%.

## Usage

```bash
barlo download barlo-general
barlo play --model barlo-general --deck green --stake gold --seed 32000000
barlo eval --model barlo-general --deck b_blue --stake 8 \
  --seed-mode canonical --seed-base 3000000000 --episodes 1000 --batch 250
```

Config and recipe: `config.json`, `train_config.yaml`. Raw results:
`results/`.
