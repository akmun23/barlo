# AnteZero v0.2.0 (community model)

Official AnteZero v0.2.0 model by
[namecallfilter](https://github.com/namecallfilter/antezero), published at
[`namecallfilter/antezero` release v0.2.0](https://github.com/namecallfilter/antezero/releases/tag/v0.2.0).
Barlo Client redistributes a format conversion of the original release
checkpoint; the weights were not modified or retrained. This is a separate
third-party model, not trained or maintained by Barlo.

- **Author:** namecallfilter
- **Author / project:** https://github.com/namecallfilter/antezero
- **Release:** https://github.com/namecallfilter/antezero/releases/tag/v0.2.0
- **Upstream commit:** `426c6ba49ebedb106caec86c920c8f729513422c`
- **Original asset:** `antezero-v0.2.0.pt`
- **Original SHA-256:** `ea28506dc6a7016b73e0f921c5fe2f1b25caab34b9e13e49d9aced9d89ffaef8`
- **Original size:** 37,473,639 bytes
- **License:** MIT (upstream AnteZero repository)
- **Community mirror:** https://huggingface.co/nickzltk/barlo-client-community

## Model

- 6,319,210 parameters, 135 tensors.
- Entity-token transformer policy: `d_model=256`, 6 layers, 8 heads,
  `ff_mult=4`, token/global embeddings, per-center effect table (`fx`, 105
  features), factored op head, card and destination pointers, scalar value
  head.
- Observation: entity tokens (up to 200 tokens × 9 integers + 30 floats),
  10 global integers + 216 floats, and up to 96 factored ops × (8 integers +
  7 floats).
- Actions: factored op action interface (op kind/target, optional hand-card
  selection and destination slot), including scored play candidates, hand
  sorting and hand/joker moves.
- Contract: format `barlo-safetensors-v4`, obs `barlo-obs-entity-v1`, action
  `barlo-actions-factored-v1`, env `barlo-env-entity-v1`, arch
  `entity-policy/1`, runtime `candle-entity-v1`, state `stateless`, min client
  `1.4.0`.
- Training/environment options recorded by the checkpoint: all 15 decks and
  all 8 stakes, `play_candidates=8`, `allow_skip=false`, `deck_tokens=false`,
  `build_previews=true`, `order_gain=true`.

The upstream release reports about 94% White Stake and 12% Gold Stake win
rates across all 15 decks without search (about 1,024 games per cell; 122,880
games total). These results are author-reported on a fixed panel and have not
been independently reproduced by Barlo.

## Provenance and license

AnteZero is MIT licensed, copyright (c) 2026 namecallfilter
(https://github.com/namecallfilter/antezero). The upstream license notice is
preserved in `THIRD_PARTY_NOTICES.md` and in the community Hugging Face mirror.

The safetensors file is a float32 export of the original `model.pt` `model`
state dict with identical tensor names and values; the training critic and
optimizer state are not included. The original `model.pt`, upstream README /
model card, and source config are preserved in the community Hugging Face
repository under `antezero_v020/`.
