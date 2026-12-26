# AnteZero-16M (community model)

Independent community reproduction of AnteZero Large published by
[happyPydog](https://huggingface.co/happyPydog) as
[`happyPydog/AnteZero-16M`](https://huggingface.co/happyPydog/AnteZero-16M).
Barlo Client redistributes a format conversion of the original checkpoint; the
weights were not modified or retrained.

- **Author:** happyPydog
- **Original model:** https://huggingface.co/happyPydog/AnteZero-16M
- **Original revision:** `30900a45ddc06c585fd7f5d89e99231ff2ca7219`
- **Original `model.pt`:** SHA-256 `66a92e1268f805340c83a4cceb03f7cc7ff6c058d9e4afc74c6ea2d447a5d7e8`, 65,796,787 bytes
- **Upstream framework:** [namecallfilter/antezero](https://github.com/namecallfilter/antezero) at commit `4475dadcdebca50653143f1a6d8185f82c69ddc3` (MIT)
- **Community mirror:** https://huggingface.co/nickzltk/barlo-client-community

## Model

- 16,439,137 parameters, 144 tensors.
- AnteZero policy transformer: `d_model=384`, 8 layers, 12 heads, deck/stake
  embeddings, scalar action heads and learned card picker, plus a **64-bin
  HL-Gauss value head** over `value_range=[-2.0, 78.0]`.
- Observation/action/environment semantics are the pinned AnteZero v1 layout
  (8,282 observation floats + 44 selection floats, 152 actions + 32 selection
  verbs; simulator commit `4475dadc…`).
- Contract: format `barlo-safetensors-v2`, arch `policy/2`, runtime
  `candle-policy-v2`, state `stateless`, min client `1.2.0`.

The original author reports 3,604 wins in 8,010 Gold Stake games (44.99%)
across all 15 decks with greedy play and no search, evaluated on a fixed panel
reused during development (one training seed). These results are author-reported
and have not been independently reproduced by Barlo.

## Provenance and license

The original Hugging Face model page did not specify a license for the weights
at the time of conversion. Upstream AnteZero software and training algorithm
are MIT licensed (copyright namecallfilter); see `THIRD_PARTY_NOTICES.md`.
Contact the original author for reuse beyond this attributed mirror.

The safetensors file is a float32 export of the original `model.pt` state dict
with identical tensor names and values. Original model card and `eval.csv` are
preserved in the community Hugging Face repository.
