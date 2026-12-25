# Barlo Blue

Blue Deck, Gold Stake. **Same weights as Barlo General (v2)** — the all-decks
Gold fine-tune soup (u450-u600) of the upstream Run95 generalist. No separate
Blue specialist is published. Released 2026-12-22 (supersedes the previous
Run95-base checkpoint, still retrievable at HF revision
`6c541cc125dd7cef0d50140bcc2fc24a03d7ee7a`).

Contract: obs `barlo-obs-v1`, actions `barlo-actions-v1`, env `barlo-env-v1`,
sim `4475dadc…`, arch `policy/1`, runtime `candle-policy-v1`, format
`barlo-safetensors-v1`, min client `0.1.0`.

## Blue results (greedy, no search, hidden cards masked)

| panel | base run95 | barlo-blue (v2 == general v2) |
|---|---:|---:|
| 3B/500 canonical (paired) | 259/500 (51.8%) | 264/500 (52.8%) |
| 18B/1000 canonical (test) | — | 544/1000 (54.4%, 95% CI 51.3–57.5%) |

Full 15-deck tables and the shared raw v2 evaluation evidence are in
[Barlo General](../barlo_general/CARD.md) and its [results directory](../barlo_general/results/).
The remaining Blue result files are distinct historical evidence. Earlier Blue verification of the Run95 base (2B/500 + 3B/1000
= 51.0%) remains in git history of this card.

## Usage

```bash
barlo download barlo-blue
barlo play --model barlo-blue --deck blue --stake gold --seed 3000000000 --seed-mode canonical
```
