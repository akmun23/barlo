# Reproducing and improving Barlo

All commands assume the repo root; on Windows use `.\barlo.cmd` in place of
`./barlo` (or `.venv-azm\Scripts\barlo.exe`).

## 1. Environment

```bash
./setup.sh        # Linux / macOS / WSL
.\setup.ps1       # Windows PowerShell (or setup.cmd)
```

Both call `scripts/bootstrap.py`, which is fully cross-platform. You can also
run it directly with Python 3.12+: `python scripts/bootstrap.py`.

The bootstrap script:

1. Installs `uv` if missing and clones upstream
   [AnteZero](https://github.com/namecallfilter/antezero) at the pinned commit
   `4475dadcdebca50653143f1a6d8185f82c69ddc3` into `.third_party/antezero`
   (or `$BARLO_UPSTREAM_DIR`).
2. Creates `.venv-azm` (Python 3.12 by default) and installs `torch`, `numpy`
   and `pyyaml` if missing.
3. Installs the simulator extension (`antezero_sim`): it first tries the
   matching prebuilt wheel from this repo's `sim-wheels` GitHub release, and
   otherwise builds from source with Rust + `maturin` (set
   `BARLO_SOURCE_BUILD=1` to force a source build).
4. Installs the upstream `antezero-agent` package (observation/action layout,
   `Policy` implementation, trainer `az-train`).
5. Installs `barlo` editable into `.venv-azm`, providing `barlo` in the venv.
6. Downloads `barlo-green` (`barlo download barlo-green --yes`).

Requirements: `git` and network access; `curl` on Linux/macOS if `uv` is
missing (Windows uses PowerShell); Rust + a C compiler only if no
prebuilt simulator wheel matches your platform (see `docs/PLATFORMS.md`). A CUDA
GPU is optional (CPU works); `torch` from PyPI is used.

Prebuilt wheels are produced by `.github/workflows/wheels.yml` (Linux x86_64,
macOS arm64 + x86_64, Windows x86_64) and uploaded to the `sim-wheels` GitHub
release together with `SHA256SUMS.txt`. Run that workflow manually (or push a
`sim-wheels-*` tag) after changing the pinned upstream simulator commit.

Check: `./barlo doctor`.

## 2. Weights

Weights are hosted on Hugging Face Hub at `nickzltk/barlo` and pinned by
revision + SHA-256 in `models/registry.json`.

```bash
./barlo models          # list ids and cache status
./barlo download barlo-green
```

Cache location: `$BARLO_CACHE`, else `~/.cache/barlo` (Linux),
`~/Library/Caches/barlo` (macOS) or `%LOCALAPPDATA%/barlo` (Windows). Verify
manually with `sha256sum` against `models/registry.json`. `barlo download`
prints the file size and asks before downloading (`--yes` skips).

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

To evaluate all 15 decks on one seed panel (single stake, e.g. Gold) and
aggregate into `summary.json` / `summary.md`:

```bash
.venv-azm/bin/python scripts/all_decks_eval.py \
  --model barlo-general --config models/barlo_general/config.json \
  --episodes 500 --seed-base 2000000000 --seed-mode canonical --batch 250 \
  --out-dir /tmp/barlo_all_decks
```

Measure single-decision policy latency (forward pass + card picker):

```bash
.venv-azm/bin/python scripts/bench_inference.py --model barlo-green --device cpu
```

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
unseen seeds (eval JSONs now record `model_sha256` and the `contract`), write
`CARD.md` + `metrics.json` including the contract block, upload `model.pt` to
the HF repo, update `models/registry.json` (`revision`, `sha256`, `bytes`),
update the model row in `models/README.md`, and open a PR. Publish through the
workflow (or `scripts/publish_model.py` with `--min-client-version`) so the
manifest contract, tensor list and released-client compatibility gate are
validated; a changed obs/action/env schema, architecture or required feature
needs a `CONTRACTS.md` bump and client support first
(`CONTRACTS.md` §Model/client compatibility protocol). No code changes are
required for a same-contract weight swap.

## 6. Live game

See `docs/LIVE-GAME.md`. The simulator path above is complete; attaching the
master-format policy to a running Balatro instance is the next integration
project.
