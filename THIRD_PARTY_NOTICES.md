# Third-party notices

Barlo's own source code is licensed under **GPL-3.0-or-later** (`LICENSE`).
It builds on and redistributes parts of the following third-party work:

## AnteZero

- Repository: <https://github.com/namecallfilter/antezero>
- Pinned commit: `4475dadcdebca50653143f1a6d8185f82c69ddc3`
- License: **MIT**

Used by Barlo:

- The Rust Balatro simulator (`antezero_sim`) and the agent package
  (`antezero_agent`: observation/action layout, `Policy` architecture,
  evaluator helpers, trainer) are installed from the upstream repository by
  `scripts/setup_antezero_master.sh`; they are not vendored here.
- `scripts/patches/antezero-training-compute.patch` contains MIT-licensed
  upstream code context and compute-only modifications for a separate training
  checkout of the same pinned revision.
- `patches/antezero-env-v2.patch` contains MIT-licensed upstream code context
  and an unreleased hand-reordering extension to the same pinned revision.
- `src/barlo/play/ids.json` is copied from upstream
  `agent/src/antezero_agent/ids.json` (center/blind ids used to decode
  observations).
- Barlo's observation decoder, playback runner, and documentation describe
  upstream's observation/action layout and architecture.
- Barlo General and Barlo Blue weights are an export of the upstream
  AnteZero Run95 checkpoint (`checkpoints/az_run95_d384_l8_u11900`, upstream
  commit `31184da`), with optimizer state stripped and `glob_ctx` zero-padded
  to 79 columns. Barlo Green is a Barlo fine-tune of that checkpoint.
- The live-game notes in `docs/LIVE-GAME.md` reference upstream's mod and
  bridge design (Steamodded/Lovely Lua mod + local JSON-RPC bridge).

Upstream MIT license text:

```
MIT License

Copyright (c) 2026 namecallfilter (https://github.com/namecallfilter/antezero)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## AnteZero-16M (community model)

- Original model: <https://huggingface.co/happyPydog/AnteZero-16M>
- Author: **happyPydog**
- Original revision: `30900a45ddc06c585fd7f5d89e99231ff2ca7219`
- Original `model.pt` SHA-256: `66a92e1268f805340c83a4cceb03f7cc7ff6c058d9e4afc74c6ea2d447a5d7e8`
- License: not specified by the original author on Hugging Face at conversion time;
  upstream AnteZero software is MIT (notice above). Contact the original author
  for reuse beyond this attributed mirror.

Barlo redistributes a float32 safetensors format conversion of the original
AnteZero-16M checkpoint (unchanged weights, no retraining) via
`nickzltk/barlo-client-community`, with attribution and the original model card
and evaluation CSV preserved. The model is an independently trained
reproduction of AnteZero Large using the upstream AnteZero simulator,
observation/action layout and policy architecture at commit `4475dadc…`.

## Balatro

Balatro is a game by LocalThunk, published by Playstack. Barlo is not
affiliated with or endorsed by them. No Balatro game code, assets or saves are
redistributed in this repository; you need your own copy of the game for live
play.
