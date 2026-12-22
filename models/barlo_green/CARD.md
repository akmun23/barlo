# Barlo Green

Green Deck, Gold Stake model. Fine-tuned from Barlo General on Green/Gold only;
the weights are an equal-weight average (soup) of the last five fine-tune
checkpoints (`u600`–`u1000`).

Contract: obs `barlo-obs-v1`, actions `barlo-actions-v1`, env `barlo-env-v1`,
sim `4475dadc…`, arch `policy/1`, runtime `candle-policy-v1`, format
`barlo-safetensors-v1`, min client `0.1.0`.

## Results

Greedy play, no search, hidden cards masked, stops at the ante-8 win.

| panel | wins / games | win rate | 95% CI | mean ante |
|---|---:|---:|---|---:|
| canonical 32M/500 (literal seeds) | 181 / 500 | 36.2% | 32.1–40.5% | 6.75 |
| unseen 6B/1000 (canonical) | 373 / 1000 | 37.3% | 34.4–40.3% | 6.80 |
| unseen 7B/500 (canonical, soup selection) | 183 / 500 | 36.6% | 32.5–40.9% | 6.64 |
| unseen 8B/1000 (canonical) | 366 / 1000 | 36.6% | 33.7–39.6% | 6.64 |
| unseen 9B/1000 (canonical) | 345 / 1000 | 34.5% | 31.6–37.5% | 6.67 |
| unseen 10B/1000 (canonical) | 373 / 1000 | 37.3% | 34.4–40.3% | 6.77 |
| unseen 11B/1000 (canonical) | 376 / 1000 | 37.6% | 34.7–40.6% | 6.74 |
| unseen 12B/1000 (canonical) | 378 / 1000 | 37.8% | 34.8–40.8% | 6.77 |
| unseen 13B/1000 (canonical) | 390 / 1000 | 39.0% | 36.0–42.1% | 6.84 |

Pooled across all 8,000 games: **37.1%** (2965/8000, 95% CI 36.0–38.1%).
Excluding the 7B selection panel: 37.1% (2782/7500). Barlo General on Green:
33.4% on 32M/500.

## Usage

```bash
barlo download barlo-green
barlo play --model barlo-green --deck green --stake gold --seed 32000000
barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250
```

## Training

- Initialized from Barlo General.
- 33M environment steps, 512 envs × 64 steps, fixed LR 1e-5, Green/Gold only.
- Model config must keep `value_bins: 0` and `all_stakes: true` (for the
  deck/stake embeddings). Config and recipe: `config.json`,
  `train_config.yaml`. Raw results: `results/`.
