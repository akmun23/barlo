# Barlo Blue

Blue Deck, Gold Stake model. Same weights as Barlo General; no Blue-specific
fine-tune yet (the generalist is already strong on Blue).

## Results

Greedy play, no search, hidden cards masked, stops at the ante-8 win.

| panel | wins / games | win rate | 95% CI | mean ante |
|---|---:|---:|---|---:|
| unseen 2B/500 (canonical) | 246 / 500 | 49.2% | 44.8–53.6% | 7.07 |
| unseen 3B/1000 (canonical) | 519 / 1000 | 51.9% | 48.8–55.0% | 7.15 |
| combined | **765 / 1500** | **51.0%** | **48.5–53.5%** | — |

## Usage

```bash
barlo download barlo-blue
barlo play --model barlo-blue --deck blue --stake gold --seed 32000000
barlo eval --model barlo-blue --deck b_blue --stake 8 \
  --seed-mode canonical --seed-base 3000000000 --episodes 1000 --batch 250
```
