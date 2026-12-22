# Barlo

Balatro AI. A 16.4M-parameter transformer policy that reads the game state and
chooses what to play, discard, buy or pick.

## Results

Win rate (%), greedy, no search, hidden cards masked, stops at the ante-8 win.
Barlo General (v2, released 2026-12-22): **37.4% (2808/7500)** on a fresh 3B/500
paired panel vs 35.5% for the previous Run95 base (+1.89 pts, McNemar p=1.2e-4),
and **35.8% (5374/15000)** on a fresh 18B/1000 test panel (see
`models/barlo_general/CARD.md`). Barlo Blue publishes the same weights.
Barlo Green: 36.2% on canonical 32M/500 and 37.1% on 8,000 unseen. Routed
specialists: Barlo Plasma 24.3% (243/1000) fresh vs 18.4% base (+5.9 pts,
p=1e-5); Barlo Erratic 29.2% (380/1300) vs 26.2% base (+3.0 pts, p=.010; fresh
3B+15B +1.5 pts). N/A = no fine-tuned model for that deck/stake yet.

### Barlo General — previous Run95-base revision (v1)

30 literal seeds per deck/stake (seed base 50000000):

| Deck | White | Red | Green | Black | Blue | Purple | Orange | Gold |
|---|---|---|---|---|---|---|---|---|
| Red | 97% | 90% | 77% | 63% | 67% | 30% | 37% | 20% |
| Blue | 90% | 93% | 83% | 83% | 70% | 50% | 50% | 43% |
| Yellow | 97% | 93% | 87% | 80% | 83% | 50% | 60% | 47% |
| Green | 97% | 90% | 80% | 73% | 67% | 20% | 20% | 27% |
| Black | 80% | 73% | 40% | 33% | 17% | 13% | 0% | 13% |
| Magic | 93% | 83% | 70% | 73% | 63% | 43% | 37% | 37% |
| Nebula | 83% | 80% | 53% | 50% | 43% | 23% | 27% | 23% |
| Ghost | 93% | 90% | 83% | 80% | 77% | 43% | 47% | 37% |
| Abandoned | 100% | 93% | 60% | 67% | 50% | 43% | 27% | 23% |
| Checkered | 97% | 97% | 87% | 73% | 67% | 50% | 47% | 27% |
| Zodiac | 100% | 100% | 83% | 73% | 53% | 50% | 40% | 33% |
| Painted | 97% | 87% | 77% | 70% | 60% | 43% | 23% | 20% |
| Anaglyph | 97% | 83% | 67% | 63% | 43% | 40% | 37% | 33% |
| Plasma | 97% | 97% | 67% | 60% | 60% | 27% | 20% | 10% |
| Erratic | 93% | 90% | 67% | 70% | 40% | 27% | 27% | 17% |
| **All decks** | 94% | 89% | 72% | 68% | 57% | 37% | 33% | 27% |

### Fine-tuned models

| Deck | White | Red | Green | Black | Blue | Purple | Orange | Gold |
|---|---|---|---|---|---|---|---|---|
| Red | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Blue | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 51% |
| Yellow | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Green | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 36% |
| Black | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Magic | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Nebula | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Ghost | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Abandoned | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Checkered | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Zodiac | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Painted | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Anaglyph | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Plasma | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Erratic | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| **All decks** | — | — | — | — | — | — | — | — |

Barlo Blue is currently the same weights as Barlo General; Barlo Green is the
Green/Gold fine-tune.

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
`barlo`, and downloads the default model (`barlo-green`). `play` and `watch`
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

Weights live on Hugging Face at [`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo).
`models/registry.json` pins each model's file, revision and SHA-256; no
binaries are committed to git. Model cards and raw results are in
[`models/`](models/). To publish a better model, see
[`models/README.md`](models/README.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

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
