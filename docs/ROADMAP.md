# Roadmap

The source of truth for published models is
[`models/registry.json`](../models/registry.json) and the model cards under
[`models/`](../models/).

## Where things stand

Barlo v2 is the current all-decks Gold generalist (37.4% fresh 3B/500,
35.8% fresh 18B/1000). Barlo Blue shares its weights; Barlo Green, Plasma, and
Erratic are routed single-deck specialists for their own decks. Community
AnteZero conversions are available through the same signed registry and in
[Barlo Client](https://github.com/nickzltk/barlo-client).

All-deck general fine-tuning has been the strongest direction so far. A zoo of
single-deck specialists does not beat the generalist on the all-deck average, so
specialists are published only when they show replicated fresh paired gains on
their own deck. Greedy play remains the comparison baseline.

## What's next

- Improve the weaker Gold-stake decks (Black and Plasma are the lowest) with
  targeted fine-tuning and oversampling experiments.
- Test observation extensions such as deck statistics as a versioned contract
  change (8,282 → 8,488 floats), not a drop-in model update.
- Try reward shaping for deck thinning and safer search/expert-iteration
  approaches without regressing greedy play.
- Continue live-play improvements in Barlo Client.

## Evaluation rules

Published numbers must use fresh unseen seeds and trace to JSON evidence under
`models/<model>/results/`. See [`SEED-HYGIENE.md`](SEED-HYGIENE.md) for seed
panels and reporting rules, and [`../CONTRACTS.md`](../CONTRACTS.md) for the
compatibility gate before any model or schema change is published.
