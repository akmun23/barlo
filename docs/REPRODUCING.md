# Reproducing and improving Barlo

All commands assume the repo root. On Windows use `.\barlo.cmd` in place of
`./barlo`.

## Environment

```bash
./setup.sh        # Linux / macOS / WSL
.\setup.ps1       # Windows PowerShell (or setup.cmd)
```

Both call `scripts/bootstrap.py` (cross-platform; can also be run directly with
Python 3.12+). It installs `uv` if missing, clones upstream AnteZero at the
pinned commit into `.third_party/antezero`, creates `.venv-azm`, installs
`torch`/`numpy`/`pyyaml`, installs the matching `antezero_sim` wheel (or builds
it from source with Rust + `maturin`), installs `antezero-agent` and `barlo`,
and downloads `barlo-green`.

Prebuilt wheels are produced by `.github/workflows/wheels.yml` for Linux
x86_64, macOS arm64/x86_64, and Windows x86_64 and attached to the `sim-wheels`
release with `SHA256SUMS.txt`. Check the environment with `./barlo doctor`.

See [`PLATFORMS.md`](PLATFORMS.md) for requirements and platform notes.

## Weights

Weights are hosted on Hugging Face Hub at `nickzltk/barlo` (and attributed
community conversions at `nickzltk/barlo-client-community`) and pinned by
revision + SHA-256 in `models/registry.json`.

```bash
./barlo models          # list ids and cache status
./barlo download barlo-green
```

Cache location: `$BARLO_CACHE`, else `~/.cache/barlo` (Linux),
`~/Library/Caches/barlo` (macOS), or `%LOCALAPPDATA%/barlo` (Windows).
`barlo download` prints the file size and asks before downloading (`--yes`
skips).

## Canonical evaluation

Always report the model id + SHA-256, deck, stake, seed mode, seed base,
episode count, code commit, and a 95% Wilson interval.

```bash
# Primary Green panel: literal numeric seeds "32000000".. (500 games)
.venv-azm/bin/barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250 \
  --out /tmp/green_32m_500.json

# Fresh unseen canonical panel (integer seed indices), e.g. Blue 3B/1000
.venv-azm/bin/barlo eval --model barlo-blue --deck b_blue --stake 8 \
  --seed-mode canonical --seed-base 3000000000 --episodes 1000 --batch 250 \
  --out /tmp/blue_3b_1000.json
```

`scripts/eval_master_canonical.py` wraps the same evaluator. Evaluation uses
greedy play, no search, no hidden information, `endless_ante=8`,
`max_steps=3000`, `obs_hide_face_down=true`, and `disable_softlocks=true`.

For the full 15-deck × 8-stake matrix:

```bash
.venv-azm/bin/python scripts/sweep_all_decks_stakes.py \
  --model barlo-general --episodes 100 --seed-base 50000000 \
  --out-dir /tmp/barlo_sweep --workers 4
```

For all 15 decks on one stake panel:

```bash
.venv-azm/bin/python scripts/all_decks_eval.py \
  --model barlo-general --config models/barlo_general/config.json \
  --episodes 500 --seed-base 2000000000 --seed-mode canonical --batch 250 \
  --out-dir /tmp/barlo_all_decks
```

Measure single-decision latency:

```bash
.venv-azm/bin/python scripts/bench_inference.py --model barlo-green --device cpu
```

## Fine-tuning

`models/barlo_green/train_config.yaml` is the Green/Gold recipe:

- starts from `barlo_general` (or `barlo_green` itself to continue),
- Green/Gold games only,
- `all_stakes: true` only to keep `deck_emb` in the architecture,
- fixed LR `1e-5`, Muon+Adam, bf16, 512 envs × 64 steps, `value_bins: 0`,
- saves/evaluates every 100 updates.

Run from the upstream agent checkout:

```bash
cd .third_party/antezero/agent
# download/copy the starting model.pt and set init_from / out_dir in the YAML
.venv-azm/bin/az-train /path/to/train_config.yaml
```

Average chosen checkpoints into a model-only file:

```bash
.venv-azm/bin/python scripts/make_soup.py --out /tmp/soup.pt \
  /path/to/ckpt_u00600.pt /path/to/ckpt_u00700.pt ...
```

Evaluate soups/checkpoints on fresh unseen seeds; only publish a model that
improves on fresh panels (see [`SEED-HYGIENE.md`](SEED-HYGIENE.md)).

## Publishing

See [`models/README.md`](../models/README.md) for the runbook. In short:
evaluate on fresh unseen seeds, write `CARD.md` + `metrics.json` including the
contract block, upload `model.pt` to Hugging Face, update
`models/registry.json`, and publish through the workflow (or
`scripts/publish_model.py`) so the manifest contract, tensor list, and
released-client compatibility are validated. Any contract change needs a
`CONTRACTS.md` bump and a supporting client release first
([`../CONTRACTS.md`](../CONTRACTS.md)).

## Live game

See [`LIVE-GAME.md`](LIVE-GAME.md). Live play is handled by
[Barlo Client](https://github.com/nickzltk/barlo-client).
