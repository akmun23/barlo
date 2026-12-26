# Contributing

## Development setup

```bash
./setup.sh        # Linux/macOS/WSL; on Windows use .\setup.ps1 or setup.cmd
# lighter dev-only environment for tests/lint (no simulator needed):
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
```

Run tests and lint:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
```

The simulator tests and CLI commands need `.venv-azm` (see
[`docs/REPRODUCING.md`](docs/REPRODUCING.md)). Pure-package tests (registry,
decoder, replay HTML) run in either environment.

## Ground rules

- **Never commit weights.** `*.pt` is gitignored. Publish weights to Hugging
  Face, pin them in `models/registry.json`, and keep only small provenance
  files (`CARD.md`, `metrics.json`, `config.json`, `train_config.yaml`,
  `results/`) in git.
- **Seed hygiene is mandatory.** Any win rate in a PR or README must name the
  model SHA-256, seed mode/base, episode count, and a 95% Wilson interval, and
  must be on fresh unseen seeds. See [`docs/SEED-HYGIENE.md`](docs/SEED-HYGIENE.md).
- **Keep the evaluation protocol.** Published numbers use greedy play, no
  search, no hidden information, `endless_ante=8`, and
  `obs_hide_face_down=true`. Label any variant clearly and do not mix its
  results with canonical numbers.
- **Branding:** published models are called **Barlo**. Upstream AnteZero is
  credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Keep modules small and focused, prefer the standard library where
  reasonable, and use type hints on new code.

## Publishing a model

1. Train, fine-tune, or soup a checkpoint (see
   [`docs/REPRODUCING.md`](docs/REPRODUCING.md)).
2. Evaluate on fresh unseen seeds with `barlo eval` / `scripts/eval_master_canonical.py`
   and save raw JSON under `models/<name>/results/`.
3. Add `models/<name>/` with `CARD.md`, `config.json`, `metrics.json`,
   `train_config.yaml`, and `results/*.json`.
4. Upload the weight file to Hugging Face and note the new commit revision.
5. Update `models/registry.json` (`file`, `revision`, `sha256`, `bytes`,
   `decks`, `stakes`, `headline`, `card`, `config`, `metrics`) and publish
   through `.github/workflows/publish-model.yml` (or `scripts/publish_model.py`)
   so the client artifacts, contract fields, hashes, and signature are
   generated and validated.
6. Verify `barlo models`, `barlo download <name>`, and `barlo doctor`, then add
   the model row to [`models/README.md`](models/README.md) and update README
   highlights if needed.

Any change to observation/action/environment schema, architecture, runtime, or
required features needs a contract bump in [`CONTRACTS.md`](CONTRACTS.md) and
supporting client release before publishing. See
[`models/README.md`](models/README.md) for details.

## Bugs and security

Open a GitHub issue for bugs. For security-relevant reports, follow
[`SECURITY.md`](SECURITY.md).
