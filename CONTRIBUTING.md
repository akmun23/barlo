# Contributing

## Development setup

```bash
./setup.sh        # Linux/macOS/WSL; on Windows use .\setup.ps1 or setup.cmd
# lighter dev-only environment for tests/lint (no simulator needed):
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
```

Run tests and lint (use `uv run pytest -q` / `uv run ruff check src tests scripts`
for a cross-platform command, or the `.venv` path on Linux/macOS):

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
```

The simulator tests/CLI commands need `.venv-azm` (see `docs/REPRODUCING.md`).
Pure-package tests (registry, decoder, replay HTML) run in either environment.

## Ground rules

- **Never commit weights.** `*.pt` is gitignored. Publish weights to
  Hugging Face, pin them in `models/registry.json`, and keep the small
  provenance files (`CARD.md`, `metrics.json`, `config.json`, `results/`) in
  git only.
- **Seed hygiene is mandatory.** Any win rate in a PR or README must name the
  model SHA-256, seed mode/base, episode count, and a 95% Wilson interval, and
  must be on fresh unseen seeds. See `docs/SEED-HYGIENE.md`.
- **Don't break the evaluation protocol.** Greedy play, no search, no hidden
  information, `endless_ante=8`, `obs_hide_face_down=true` for published
  numbers; if a variant changes any of these, label it clearly and don't mix
  its results with canonical numbers.
- **Branding:** the published models are called **Barlo** (`barlo-general`,
  `barlo-blue`, `barlo-green`, `barlo-plasma`, `barlo-erratic`). Upstream
  AnteZero is credited in `THIRD_PARTY_NOTICES.md` and as the
  simulator/architecture dependency.
- Keep changes consistent with the existing style: small focused modules,
  stdlib-first where reasonable (the downloader uses `urllib` + `hashlib`),
  type hints on new code.

## Publishing a better model (runbook)

1. Train / fine-tune / soup a new checkpoint (see `docs/REPRODUCING.md`).
2. Evaluate it on fresh unseen seeds with `barlo eval`:
   - for a Green model: include the primary literal 32M/500 panel and
     pooled fresh canonical panels (e.g. 6B/1000, 8B/1000, 9B/1000);
   - for a per-deck model: at least 1000 fresh unseen games on its deck;
   - for a generalist: run `scripts/sweep_all_decks_stakes.py` across all 15
     decks (Gold or all stakes) with >= 50–100 games per cell.
3. Create `models/<name>/` with `CARD.md` (what it is, provenance, contract,
   table of panels, how to continue training), `config.json`, `metrics.json`
   (hashes, contract block, seed hygiene, raw artifacts), `train_config.yaml`,
   and `results/*.json`.
4. Upload the weight file:
   `hf upload nickzltk/barlo <path/to/model.pt> <name>/model.pt`
   and note the new commit revision (`curl -sL https://huggingface.co/api/models/nickzltk/barlo | jq .sha`).
5. Update (or add) the entry in `models/registry.json`: `file`, `revision`,
   `sha256`, `bytes`, `decks`, `stakes`, `headline`, `card`, `config`,
   `metrics`; publish through `publish-model.yml` (or
   `scripts/publish_model.py`) so `safetensors_*`, `model_json_*`, `format`,
   `min_client_version` and `contract` are generated and validated from the
   exported manifest. A changed contract (obs/action/env schema, arch, runtime,
   required feature) requires a `CONTRACTS.md` bump and client support first.
6. Verify: `barlo models`, `barlo download <name>`, `barlo doctor`, and
   `.venv-azm/bin/python scripts/eval_master_canonical.py --model <name> ...`
   on a small panel; confirm the SHA check passes.
7. Add the model row to `models/README.md` and update `README.md` results
   highlights if the headline changed, then open a PR using the checklist
   above.

## Bugs / security

Open a GitHub issue. For security-relevant reports (e.g. unsafe model download
paths) follow `SECURITY.md`.
