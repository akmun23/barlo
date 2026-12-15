# Reproducing and improving Barlo

All commands assume the repo root and Linux/WSL.

## 1. Environment

```bash
./setup.sh
```

or manually `bash scripts/setup_antezero_master.sh`, then download a model
with `.venv-azm/bin/barlo download barlo-green`. `./barlo` is a wrapper around
`.venv-azm/bin/barlo` so you don't need the path prefix.

The setup script:

1. Clones upstream [AnteZero](https://github.com/namecallfilter/antezero) at
   the pinned commit `4475dadcdebca50653143f1a6d8185f82c69ddc3` into
   `.third_party/antezero` (or `$BARLO_UPSTREAM_DIR`).
2. Builds the Rust simulator extension (`antezero_sim`) with `maturin` and
   installs it into `.venv-azm` (a Python 3.12+ venv, 3.12 by default; shares packages with
   `.venv` if it exists).
3. Installs the upstream `antezero-agent` package (observation/action layout,
   `Policy` implementation, trainer `az-train`).
4. Installs `barlo` editable into `.venv-azm`, providing `.venv-azm/bin/barlo`.

Requirements: `uv`, a recent stable Rust toolchain (`rustc`/`cargo`; tested
with 1.100), a C compiler, and a C compiler toolchain for maturin. An NVIDIA
GPU is optional but useful (CUDA build of torch; the CLI falls back to CPU).

Check: `.venv-azm/bin/barlo doctor`.

## 2. Weights

Weights are hosted on Hugging Face Hub at `nickzltk/barlo` and pinned by
revision + SHA-256 in `models/registry.json`.

```bash
.venv-azm/bin/barlo models          # list ids and cache status
.venv-azm/bin/barlo download barlo-green
```

Cache location: `$BARLO_CACHE`, else `~/.cache/barlo` (or `%LOCALAPPDATA%/barlo`
on Windows). Verify manually with `sha256sum` against `models/registry.json`.

## 3. Canonical evaluation

Always report: model id + sha256, deck, stake, seed mode, seed base, episode
count, code commit, and a 95% Wilson interval.

```bash
# Primary Green panel: literal numeric seeds "32000000".. (500 games)
.venv-azm/bin/barlo eval --model barlo-green --deck b_green --stake 8 \
  --seed-mode numeric --seed-base 32000000 --episodes 500 --batch 250 \
  --out /tmp/green_32m_500.json

# Fresh unseen canonical panel (integer seed indices; >= 2B is unseen for all
# published models), e.g. Blue 3B/1000
.venv-azm/bin/barlo eval --model barlo-blue --deck b_blue --stake 8 \
  --seed-mode canonical --seed-base 3000000000 --episodes 1000 --batch 250 \
  --out /tmp/blue_3b_1000.json
```

`scripts/eval_master_canonical.py` is a backwards-compatible wrapper around the
same evaluator (`barlo eval`). All evaluation runs use greedy play, no search,
no hidden information, `endless_ante=8`, `max_steps=3000`,
`obs_hide_face_down=true`, `disable_softlocks=true`.

The deployable evaluator for a single deck is
`scripts/eval_master_canonical.py`; for the full 15-deck × 8-stake matrix use:

```bash
.venv-azm/bin/python scripts/sweep_all_decks_stakes.py \
  --model barlo-general --episodes 100 --seed-base 50000000 \
  --out-dir /tmp/barlo_sweep --workers 4
```

This writes per-cell JSONs plus `summary.json` / `summary.md`.

## 4. Fine-tuning recipe (Barlo Green)

`models/barlo_green/train_config.yaml` is the exact Green/Gold recipe:

- starts from `barlo_general` (or `barlo_green` itself to continue),
- Green/Gold games only (`combo_weights: {b_green: [0,0,0,0,0,0,0,1]}`),
- `all_stakes: true` only to keep `deck_emb` in the architecture,
- fixed LR `1e-5`, Muon+Adam, bf16, 512 envs × 64 steps, `value_bins: 0`,
- save/eval every 100 updates.

Run from the upstream agent checkout:

```bash
cd .third_party/antezero/agent
# download/copy barlo-green model.pt somewhere and set init_from in the YAML
# to its absolute path, and out_dir to a runs directory.
.venv-azm/bin/az-train /path/to/train_config.yaml
```

or use `.venv-azm/bin/python -m antezero_agent.train <config.yaml>`.

Average chosen checkpoints into a model-only file with
`scripts/make_soup.py`:

```bash
.venv-azm/bin/python scripts/make_soup.py --out /tmp/soup.pt \
  /path/to/ckpt_u00600.pt /path/to/ckpt_u00700.pt ...
```

Evaluate the soup/checkpoint on fresh unseen seeds; only publish a model that
improves on fresh panels (see `docs/SEED-HYGIENE.md`). Do not evaluate on the
same panels you used for selection and report it as held-out.

## 5. Publishing a better model

See `models/README.md` for the 4-step runbook. In short: evaluate on fresh
unseen seeds, write `CARD.md` + `metrics.json`, upload `model.pt` to the HF
repo, update `models/registry.json` (`revision`, `sha256`, `bytes`), update
the result table in `README.md`, and open a PR. No code changes are required
for a weight swap.

## 6. Live game

See `docs/LIVE-GAME.md`. The simulator path above is complete; attaching the
master-format policy to a running Balatro instance is the next integration
project.
