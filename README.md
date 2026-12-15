# Barlo

Balatro AI. A 16.4M-parameter transformer policy that reads the game state and
chooses what to play, discard, buy or pick.

## Results

Win rate (%) — greedy, no search, hidden cards masked, stops at the ante-8 win.
**Barlo General** cells: 30 literal seeds per deck/stake (seed base 50000000).
**Specialized** cells: verified fresh-seed panels — Barlo Blue 51.0% (765/1500)
and Barlo Green 36.2% (181/500 on canonical 32M/500), 37.1% (2965/8000 unseen).
N/A = no specialized model for that deck/stake yet.

| Deck | White specialized model | White Barlo General | Red specialized model | Red Barlo General | Green specialized model | Green Barlo General | Black specialized model | Black Barlo General | Blue specialized model | Blue Barlo General | Purple specialized model | Purple Barlo General | Orange specialized model | Orange Barlo General | Gold specialized model | Gold Barlo General |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Red | N/A | 97% | N/A | 90% | N/A | 77% | N/A | 63% | N/A | 67% | N/A | 30% | N/A | 37% | N/A | 20% |
| Blue | N/A | 90% | N/A | 93% | N/A | 83% | N/A | 83% | N/A | 70% | N/A | 50% | N/A | 50% | 51% | 43% |
| Yellow | N/A | 97% | N/A | 93% | N/A | 87% | N/A | 80% | N/A | 83% | N/A | 50% | N/A | 60% | N/A | 47% |
| Green | N/A | 97% | N/A | 90% | N/A | 80% | N/A | 73% | N/A | 67% | N/A | 20% | N/A | 20% | 36% | 27% |
| Black | N/A | 80% | N/A | 73% | N/A | 40% | N/A | 33% | N/A | 17% | N/A | 13% | N/A | 0% | N/A | 13% |
| Magic | N/A | 93% | N/A | 83% | N/A | 70% | N/A | 73% | N/A | 63% | N/A | 43% | N/A | 37% | N/A | 37% |
| Nebula | N/A | 83% | N/A | 80% | N/A | 53% | N/A | 50% | N/A | 43% | N/A | 23% | N/A | 27% | N/A | 23% |
| Ghost | N/A | 93% | N/A | 90% | N/A | 83% | N/A | 80% | N/A | 77% | N/A | 43% | N/A | 47% | N/A | 37% |
| Abandoned | N/A | 100% | N/A | 93% | N/A | 60% | N/A | 67% | N/A | 50% | N/A | 43% | N/A | 27% | N/A | 23% |
| Checkered | N/A | 97% | N/A | 97% | N/A | 87% | N/A | 73% | N/A | 67% | N/A | 50% | N/A | 47% | N/A | 27% |
| Zodiac | N/A | 100% | N/A | 100% | N/A | 83% | N/A | 73% | N/A | 53% | N/A | 50% | N/A | 40% | N/A | 33% |
| Painted | N/A | 97% | N/A | 87% | N/A | 77% | N/A | 70% | N/A | 60% | N/A | 43% | N/A | 23% | N/A | 20% |
| Anaglyph | N/A | 97% | N/A | 83% | N/A | 67% | N/A | 63% | N/A | 43% | N/A | 40% | N/A | 37% | N/A | 33% |
| Plasma | N/A | 97% | N/A | 97% | N/A | 67% | N/A | 60% | N/A | 60% | N/A | 27% | N/A | 20% | N/A | 10% |
| Erratic | N/A | 93% | N/A | 90% | N/A | 67% | N/A | 70% | N/A | 40% | N/A | 27% | N/A | 27% | N/A | 17% |
| All decks | — | 94% | — | 89% | — | 72% | — | 68% | — | 57% | — | 37% | — | 33% | — | 27% |

## Install

Linux/WSL, Python 3.12, [`uv`](https://docs.astral.sh/uv/), recent stable Rust
(`cargo`/`rustc`) and a C compiler.

```bash
git clone https://github.com/nickzltk/barlo.git
cd barlo
bash scripts/setup_antezero_master.sh
.venv-azm/bin/barlo doctor
```

## Use

```bash
# download weights from Hugging Face (pinned + SHA-256 verified, cached in ~/.cache/barlo)
.venv-azm/bin/barlo download barlo-green
.venv-azm/bin/barlo models

# play a simulated game in the terminal
.venv-azm/bin/barlo play --model barlo-green --deck green --stake gold --seed 32000000

# play in a self-contained HTML replay viewer
.venv-azm/bin/barlo watch --model barlo-green --deck green --stake gold --seed 32000000

# evaluate on a seed panel
.venv-azm/bin/barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250
```

`barlo play` and `barlo watch` take `--model`, `--deck`, `--stake`, `--seed`
(`--seed-mode canonical` treats the seed as an integer seed index). `barlo
watch` writes a single `barlo_replay.html` with no dependencies; try
`--model barlo-blue --deck blue --stake gold --seed 3000000000 --seed-mode
canonical`.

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
- Published models: `barlo-general` (all decks, Gold; base checkpoint),
  `barlo-blue` (Blue, Gold; same weights as general), `barlo-green` (Green,
  Gold fine-tune: 33M steps, soup of last 5 checkpoints).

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
- [`docs/LIVE-GAME.md`](docs/LIVE-GAME.md) — live Balatro integration status
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — credits and licenses

## License

GPL-3.0-or-later. Simulator, observation layout and network architecture from
AnteZero (MIT). Not affiliated with LocalThunk or Playstack; no game assets
included.
