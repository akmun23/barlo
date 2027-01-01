# Barlo

is an AI that plays Balatro. It buys stuff in the shop, opens and chooses cards from packs, and plays and discards hands. It was trained using reinforcement learning to win the game of Balatro. It's small enough (16.4M-parameters) that you can run him locally on your computer.

The video below is Barlo playing and winning gold-stake Black deck (pair spamming, naturally) using [Barlo Client](https://github.com/nickzltk/barlo-client). 

https://github.com/user-attachments/assets/f0567fb0-c882-43cc-91cb-566cacb7d1c7

As far as we're aware, this is the first [Non-LLM](https://github.com/Attol8/balatro-ai) AI to beat black deck gold stake, and Barlo does it about 14% of the time on black deck gold-stake. About 38% winrate averaged across all decks gold-stake, with the highest winrate being ~50% on blue deck gold-stake. Barlo has close to 100% winrate on white stake.


## Results

Win rate (%), greedy, no search, hidden cards masked, stops at the ante-8 win.
Barlo (v2, released 2026-12-22): **37.4% (2808/7500)** on a fresh 3B/500
paired panel vs 35.5% for the previous Run95 base (+1.89 pts, McNemar p=1.2e-4),
and **35.8% (5374/15000)** on a fresh 18B/1000 test panel.

Per-model cards, evaluation tables and raw result JSONs are in
[`models/`](models/) (see [`models/README.md`](models/README.md) for the
registry overview). The signed model list, pinned revisions and hashes are in
[`models/registry.json`](models/registry.json).

## Quickstart

Works on Linux, macOS and Windows. Requires `git`; `uv` is installed
automatically if missing (`curl` on Linux/macOS, PowerShell on Windows). Rust
and a C compiler are only needed if no prebuilt simulator wheel is available
for your platform (the setup script installs the matching wheel from the
`sim-wheels` GitHub release first).

**Linux / macOS / WSL:**

```bash
git clone https://github.com/nickzltk/barlo.git
cd barlo
./setup.sh
./barlo play     # stream a simulated game in the terminal
./barlo watch    # play in a browser replay viewer (barlo_replay.html)
./barlo doctor   # check the environment
```

**Windows (native):** PowerShell or cmd from the repo root:

```powershell
.\setup.ps1      # or: setup.cmd
.\barlo.cmd play
.\barlo.cmd watch
.\barlo.cmd doctor
```

`setup` builds/installs the simulator backend into `.venv-azm`, installs
`barlo`, and downloads the default model (`barlo-green`). For development and
qualification, run `./setup.sh --dev --no-model` to install the test dependencies
(including the pinned SciPy statistical library). `play` and `watch`
default to Green deck / Gold stake / seed 32000000; pass `--model`, `--deck`,
`--stake`, `--seed` to change it (`--seed-mode canonical` treats the seed as an
integer seed index). For example:

```bash
./barlo watch --model barlo-blue --deck blue --stake gold --seed 3000000000 --seed-mode canonical
./barlo watch --model barlo-general --deck red --stake white --seed 32000000

# evaluate on a seed panel
./barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250
```

(On Windows use `.\barlo.cmd` in place of `./barlo`.)

Weights are downloaded from Hugging Face on demand (pinned + SHA-256 verified;
cached in `~/.cache/barlo` on Linux, `~/Library/Caches/barlo` on macOS,
`%LOCALAPPDATA%\barlo` on Windows). `barlo download <name>` shows the file size
and asks before downloading (`--yes` skips); `barlo models` lists models and
cache status. Platform details and troubleshooting:
[`docs/PLATFORMS.md`](docs/PLATFORMS.md); advanced/manual setup:
[`docs/REPRODUCING.md`](docs/REPRODUCING.md).

Inference is one forward pass: ~27 ms/decision on CPU (single game, greedy).
Batched evaluation runs ~100 games in ~20 s on a laptop GPU.

## How it works

- Observation: 8,282 floats describing hand, jokers, consumables, shop,
  vouchers, boosters, pack, deck, blinds and round context.
- Actions: 152 discrete actions plus a learned card picker (up to 5 cards).
- Policy: entity transformer, d_model 384, 8 layers, 12 heads, deck + stake
  embeddings, scalar value head.
- Training: PPO on the [AnteZero](https://github.com/namecallfilter/antezero)
  simulator; greedy play at evaluation (no search, no hidden information).
- Published models: `barlo-general` (all decks, Gold; all-decks fine-tune
  released 2026-12-22, 600 updates, soup of last 4 checkpoints),
  `barlo-blue` (Blue, Gold; same weights as general `v2`), `barlo-green`
  (Green, Gold fine-tune: 33M steps, soup of last 5 checkpoints),
  `barlo-plasma` and `barlo-erratic` (routed Gold specialists: single-deck
  fine-tunes, use only on their own deck).

## Models

Weights live on Hugging Face at [`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo);
attributed community conversions live at
[`nickzltk/barlo-client-community`](https://huggingface.co/nickzltk/barlo-client-community).
`models/registry.json` pins each model's file, revision and SHA-256; no
binaries are committed to git. Model cards and raw results are in
[`models/`](models/). To publish a better model, see
[`models/README.md`](models/README.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
Community models (e.g. `antezero-16m` by happyPydog and `antezero-v020` by
namecallfilter) include author/source attribution and use the contract version
that matches their architecture/observation/action family
(`barlo-safetensors-v2` for config-driven policy v2, `barlo-safetensors-v4` for
the entity-token/factored-op family).

## Model/client compatibility (must-read for model or contract changes)

A released client must **never** run a model whose contract it does not fully
understand, and an old client cannot be expected to understand a newer
observation schema, action id, architecture, or changed legality rules.

- **Old client + new model:** must reject the model before download/load and
  prompt to update. Because shipped clients only know existing gates, any
  incompatible model must bump `format` and/or raise `min_client_version`
  (never depend only on new manifest fields old clients ignore).
- **New client + old model:** supported only through explicit versioned
  obs/action/env decoders (parity-tested) or explicitly refused — never
  silently reinterpreted under new semantics.
- **Observation/action/env/architecture changes** (`last_tarot_planet`, new
  action ids, cash-out tarot legality, stateful models, smaller/new
  architectures) require a `CONTRACTS.md` version bump, matching model
  manifest/registry metadata, client support released **first**, then the
  model publish. Full rules and compatibility matrix:
  [`CONTRACTS.md`](CONTRACTS.md) §Model/client compatibility protocol.
- Do not publish a model requiring an unreleased client. Publish tooling and
  review must enforce this gate alongside hashes/signatures/eval evidence;
  the contract identifiers, released-client table and validation live in
  `src/barlo/models/contracts.py` and are enforced by the exporter, publish
  pipeline, registry/CLI/eval tooling and CI tests.

## Repo layout

```
src/barlo/cli.py      barlo commands: models, download, play, watch, eval, doctor
src/barlo/models/     registry, HF downloader, SHA-256 verification
src/barlo/play/       simulator runner, state decoder, terminal output
src/barlo/eval.py     seed-panel evaluator
src/barlo/viz/        standalone HTML replay viewer
models/               registry.json, model cards, configs, metrics, results
scripts/              setup, eval, all-decks sweep, checkpoint soup, benchmark
docs/                 architecture, reproducing, seed hygiene, roadmap, live game
```

## Docs

- [`CONTRACTS.md`](CONTRACTS.md) — cross-repo contracts + **model/client compatibility protocol (must-read before schema/model changes)**
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — observation, action and model layout
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md) — setup, evaluation, fine-tuning, publishing
- [`docs/SEED-HYGIENE.md`](docs/SEED-HYGIENE.md) — evaluation protocol
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — next steps
- [`docs/PLATFORMS.md`](docs/PLATFORMS.md) — macOS / Windows / Linux notes
- [`docs/LIVE-GAME.md`](docs/LIVE-GAME.md) — live Balatro integration status
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — credits and licenses

## License

GPL-3.0-or-later. Simulator, observation layout and network architecture from
AnteZero (MIT). Not affiliated with LocalThunk or Playstack; no game assets
included.
