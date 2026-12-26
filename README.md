# Barlo

Barlo is a reinforcement-learning policy that plays Balatro. It buys from the
shop, opens boosters and picks cards, and plays and discards hands. It is a
16.4M-parameter transformer small enough to run locally on your computer.

The video below shows Barlo winning a Black deck Gold stake run with
[Barlo Client](https://github.com/nickzltk/barlo-client). The desktop client is
the easiest way to play against Barlo or the supported community models.

https://github.com/user-attachments/assets/f0567fb0-c882-43cc-91cb-566cacb7d1c7

As far as we know, this is the first non-LLM AI to beat Black deck on Gold
stake. Barlo wins about 14% of Black deck Gold games, about 38% averaged across
all 15 decks on Gold stake (around 50% on Blue deck), and close to 100% on
White stake.

## Results

Win rates use greedy play with no search, hidden cards masked, and stop at the
ante-8 win. Barlo v2 (released 2026-12-22) scored **37.4% (2808/7500)** on a
fresh 3B/500 paired panel against 35.5% for the previous Run95 base (+1.89 pts,
McNemar p=1.2e-4), and **35.8% (5374/15000)** on a fresh 18B/1000 test panel.

Model cards, evaluation tables, and raw result JSONs are under
[`models/`](models/). The signed model list with pinned revisions and hashes is
[`models/registry.json`](models/registry.json).

## Quickstart

Works on Linux, macOS, and Windows. The setup script needs `git` + `curl` on
Linux/macOS (or PowerShell on Windows) and installs `uv` if missing. Rust and a
C compiler are only needed if no prebuilt simulator wheel matches your
platform.

**Linux / macOS / WSL:**

```bash
git clone https://github.com/nickzltk/barlo.git
cd barlo
./setup.sh
./barlo play     # stream a simulated game in the terminal
./barlo watch    # play in a browser replay viewer (barlo_replay.html)
./barlo doctor   # check the environment
```

**Windows (PowerShell or cmd, from the repo root):**

```powershell
.\setup.ps1      # or: setup.cmd
.\barlo.cmd play
.\barlo.cmd watch
.\barlo.cmd doctor
```

Setup builds an environment in `.venv-azm`, installs `barlo`, and downloads
the default model (`barlo-green`). `play` and `watch` default to Green deck /
Gold stake / seed 32000000; change them with `--model`, `--deck`, `--stake`,
and `--seed` (`--seed-mode canonical` treats the seed as an integer seed
index). For example:

```bash
./barlo watch --model barlo-blue --deck blue --stake gold --seed 3000000000 --seed-mode canonical
./barlo watch --model barlo-general --deck red --stake white --seed 32000000

# evaluate on a seed panel
./barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250
```

On Windows use `.\barlo.cmd` instead of `./barlo`.

Weights are downloaded from Hugging Face on demand, pinned by revision and
verified by SHA-256. They are cached in `~/.cache/barlo` on Linux,
`~/Library/Caches/barlo` on macOS, and `%LOCALAPPDATA%\barlo` on Windows.
`barlo download <name>` asks before downloading (`--yes` skips);
`barlo models` lists models and cache status. See
[`docs/PLATFORMS.md`](docs/PLATFORMS.md) for platform notes and
[`docs/REPRODUCING.md`](docs/REPRODUCING.md) for setup, evaluation, and
training.

Inference is a single forward pass: about 27 ms per decision on CPU for one
game.

## How it works

- Observation: 8,282 floats covering the hand, jokers, consumables, shop,
  vouchers, boosters, pack, deck, blinds, and round context.
- Actions: 152 discrete actions plus a learned card picker (up to 5 cards).
- Policy: entity transformer, `d_model` 384, 8 layers, 12 heads, deck and
  stake embeddings, and a scalar value head.
- Training: PPO on the [AnteZero](https://github.com/namecallfilter/antezero)
  simulator. Evaluation is greedy with no search and no hidden information.

## Models

Weights live on Hugging Face at
[`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo); attributed format
conversions of community models live at
[`nickzltk/barlo-client-community`](https://huggingface.co/nickzltk/barlo-client-community).
`models/registry.json` pins each file, revision, and SHA-256; binaries are not
committed to git. Model cards and raw results are in [`models/`](models/).

Published models:

- `barlo-general` — all 15 decks, Gold stake (v2 all-decks fine-tune)
- `barlo-blue` — Blue deck, Gold stake (same weights as general v2)
- `barlo-green` — Green deck, Gold stake fine-tune
- `barlo-plasma` — Plasma deck, Gold stake specialist
- `barlo-erratic` — Erratic deck, Gold stake specialist
- `antezero-16m` — community model by happyPydog
- `antezero-v020` — community model by namecallfilter

To publish a new model, see [`models/README.md`](models/README.md) and
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Model compatibility

A client must never run a model whose contract it does not fully understand.
Incompatible models must use a new `format` and/or raise `min_client_version`
so older clients reject them before download. Changes to the observation,
actions, environment, architecture, runtime, or required features also need a
contract bump and a supporting client release before the model is published.
Full rules, manifest fields, and the released-client table are in
[`CONTRACTS.md`](CONTRACTS.md).

## Repository layout

```
src/barlo/cli.py      barlo commands: models, download, play, watch, eval, doctor
src/barlo/models/     registry, HF downloader, SHA-256 verification, contracts
src/barlo/play/       simulator runner, state decoder, terminal output
src/barlo/eval.py     seed-panel evaluator
src/barlo/viz/        standalone HTML replay viewer
models/               registry.json, model cards, configs, metrics, results
scripts/              setup, eval, sweeps, checkpoint soup, export, publish
docs/                 architecture, reproducing, seed hygiene, platforms, live game
```

## Docs

- [`CONTRACTS.md`](CONTRACTS.md) — versioned model/client contracts and compatibility rules
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — observation, actions, model layout, publishing
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md) — setup, evaluation, fine-tuning, publishing
- [`docs/SEED-HYGIENE.md`](docs/SEED-HYGIENE.md) — evaluation protocol and seed panels
- [`docs/PLATFORMS.md`](docs/PLATFORMS.md) — macOS, Windows, and Linux notes
- [`docs/LIVE-GAME.md`](docs/LIVE-GAME.md) — live play with Barlo Client
- [`models/README.md`](models/README.md) — model registry and publishing runbook
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — credits and licenses

## License

GPL-3.0-or-later. The simulator, observation layout, and network architecture
come from [AnteZero](https://github.com/namecallfilter/antezero) (MIT). Barlo
is not affiliated with LocalThunk or Playstack; no game assets are included.
