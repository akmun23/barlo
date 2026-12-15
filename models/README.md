# Barlo model registry

Published weights live on Hugging Face Hub at
[`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo), pinned by commit
revision in `models/registry.json`. No binary weights are committed to git.

| id | model | decks | stake | headline | card |
|---|---|---|---|---|---|
| `barlo-green` | Barlo Green | Green | Gold | 36.2% (181/500) canonical 32M/500; 37.1% (2965/8000) pooled unseen | [CARD](barlo_green/CARD.md) |
| `barlo-blue` | Barlo Blue | Blue | Gold | 51.0% (765/1500, 95% CI 48.5–53.5%) fresh unseen | [CARD](barlo_blue/CARD.md) |
| `barlo-general` | Barlo General | all 15 | Gold | ~32% average Gold (upstream panel); base for fine-tunes | [CARD](barlo_general/CARD.md) |

This directory keeps the small provenance files for each model (`CARD.md`,
`config.json`, `metrics.json`, `train_config.yaml`, raw `results/*.json`).
`model.pt` files are downloaded on demand into the `barlo` cache
(`~/.cache/barlo`, or `$BARLO_CACHE`).

## Replacing a model with a better one

1. Evaluate the new checkpoint on fresh unseen seeds with
   `barlo eval` / `scripts/eval_master_canonical.py` and write its
   `metrics.json` and `CARD.md` under `models/<name>/`.
2. Upload the `model.pt` to the HF repo (`hf upload nickzltk/barlo <file> <path>`)
   and note the new commit revision.
3. Update its entry in `models/registry.json` (`file`, `revision`, `sha256`,
   `bytes`, `headline`) and open a PR. No code changes are required.
4. Optionally update the results tables in `README.md`.

The loader verifies `sha256` and `bytes` after download, so a stale cache or a
mismatched revision fails loudly instead of silently loading the wrong model.
