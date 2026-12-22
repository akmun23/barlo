# barlo (public) — PLAN (canonical, 2026-12-22)

**This file is THE entry point for the public `barlo` repo.** It supersedes
`docs/ROADMAP.md` where they disagree (ROADMAP is a public-facing summary of
this plan and the internal research ledger, kept in sync via T4). The
internal twin of this file is `PLAN.md` in `barlo-internal` — the two are a
pair: internal *produces* candidates, this repo *distributes* verified models.

---

## 1. Purpose (what this repo is)

`barlo` is the **public, reproducible open-source project**. It exists so that
anyone can:

1. install it (`./setup.sh` / `setup.ps1` / `python scripts/bootstrap.py`),
2. **download** published models (`barlo download <name>`) with SHA-256 +
   pinned-revision verification from `huggingface.co/nickzltk/barlo`,
3. **evaluate** them (`barlo eval ...`, `scripts/eval_master_canonical.py`),
4. **watch** it play (`barlo play`, HTML replay viewer),
5. **reproduce** training (pinned AnteZero simulator + documented recipe),
6. **publish** new model revisions through a signed, verified pipeline.

It is NOT a research repo: no experiments, no training runs, no datasets, no
weights in git. Weights live on Hugging Face only; git holds the registry,
model cards, eval evidence, code and docs.

## 2. Repo responsibilities (fixed)

| Repo | Owns |
|---|---|
| `barlo-internal` (private) | training, experiments, artifacts, candidate models |
| `barlo` (this, public) | installable package, CLI, simulator bootstrap, registry, eval tooling, publish pipeline, model cards |
| `barlo-client` (public) | the desktop app; consumes this repo's signed `models/registry.json` |

Cross-repo contracts that must never be broken silently (bump versions in
`CONTRACTS.md`, task T5):
- **Observation schema** (currently 8,282 floats, 18 groups — `antezero` master
  at the pinned commit; `deck_stats` experiments add 206 → 8,488 floats and
  must not ship without a contract bump),
- **Action space** (152 ids + autoregressive card picks),
- **Checkpoint/architecture** (`d384`, 8 layers, 12 heads, `value_bins: 0`,
  `all_stakes: true` — the shape run95 and all fine-tunes load with),
- **Registry schema version** (`version: 1` now; clients reject newer),
- **Simulator version** (upstream commit pinned in `scripts/bootstrap.py`),
- **Model artifact format** (`model.pt` for torch users; `model.safetensors` +
  `model.json` for the client, task T1).

**Model/client compatibility protocol (non-negotiable, full text in
`CONTRACTS.md` §Model/client compatibility protocol):** an old client must
never load or run a model whose obs/action/env schema, architecture, required
features, or runtime it does not understand; new clients either support old
schemas through versioned encoders/decoders/sim or refuse them explicitly.
Breaking changes (new observation fields like `last_tarot_planet`, new actions,
changed legality such as cash-out tarot plays, architecture/stateful models)
require a contract bump, manifest/registry compatibility fields, fail-closed
client validation, and release order **client support first → model publish
second**. Old clients only enforce gates they already ship (`format` and
`min_client_version` today), so incompatible models must bump `format` and/or
raise `min_client_version`; never rely only on new fields old clients ignore.
No agent may publish a model requiring an unreleased client or bypass
`CONTRACTS.md`.

## 3. Current state (verified 2026-12-22)

- **Registry** (`models/registry.json`, schema v1, signed with minisign —
  `registry.json.minisig` + `registry.json.pub` in the repo): **5 models**,
  all with client-ready `safetensors_*` / `model_json_*` fields and signed
  registry entries:
  - `barlo-general`: **v2** all-decks Gold fine-tune soup u450–600 (published
    2026-12-22, HF rev `f4d79ca2…`; confirmation 37.4% fresh 3B/500 paired vs
    35.5% base, test 35.8% fresh 18B/1000).
  - `barlo-blue`: same v2 weights as `barlo-general` (54.4% fresh 18B/1000).
  - `barlo-green`: Green/Gold specialist (rev `6c541cc1…`; 36.2% canonical
    32M/500, 37.1% pooled unseen).
  - `barlo-plasma`: routed Plasma/Gold specialist (published 2026-12-22, HF
    rev `268f06e5…`; 24.3% fresh vs 18.4% base, +5.9 pts, p=1e-5).
  - `barlo-erratic`: routed Erratic/Gold specialist (same HF rev
    `268f06e5…`; 29.2% combined vs 26.2% base, +3.0 pts, p=.010; fresh-only
    +1.5 pts, p=.29).
  Previous Run95-base general weights remain retrievable at the older HF
  revision pinned in history.
- **Publish pipeline** exists and is sound: `scripts/export_inference.py`
  (torch → safetensors + `model.json`), `scripts/publish_model.py` (upload to
  HF + verify hash/size), `scripts/sign_registry.py` / `gen_registry_key.py`
  (minisign), `.github/workflows/publish-model.yml` (download → export →
  upload → verify → registry bump → sign → PR). The signing private key lives
  in GitHub secrets (`BARLO_REGISTRY_SIGNING_KEY`) with an owner-held offline
  backup; `HF_TOKEN` holds the HF write token.
- **Client downloads:** T1 is complete (2026-12-22). `models/registry.json`
  carries the v1.1 safetensors/model.json fields for all 5 models and
  `barlo-client` was verified to download and load them without the
  local-import workaround.
- **Compatibility protocol enforced (2026-12-22):** v1 contract identifiers,
  the manifest/registry `contract` block and the released-client table live in
  `CONTRACTS.md` + `src/barlo/models/contracts.py`. The exporter emits and
  validates the manifest/tensor list; the publish gate validates the manifest
  and refuses models requiring an unreleased/unsupported client; registry,
  CLI/play/eval validate the contract and eval/play outputs record it; all 5
  model entries/cards/metrics carry the v1 baseline contract and the registry
  is re-signed. Still required for a future v2 contract: client support first,
  then format/`min_client_version` bump and publish (see `CONTRACTS.md`).
- **Known gaps (this repo's work list):** none open. `docs/ROADMAP.md` (T4),
  `CONTRACTS.md` (T5) and the quickstart/housekeeping check (T6) are done.
  Cleanup: `uv.lock` removed (unused by bootstrap/CI), README result tables
  replaced with links to model cards/registry, and CI now verifies the
  committed registry signature against `models/registry.json.pub`.
  `barlo_replay.html` is generated locally by `barlo watch` and is gitignored
  (not tracked).
- **Next model to publish:** none promoted. `barlo-general` v2,
  `barlo-plasma` and `barlo-erratic` were all published 2026-12-22. Further
  candidates come from the internal research queue (`barlo-internal/PLAN.md`
  §10) and must pass the internal confirmation/test gate plus owner approval
  before this repo touches them.

## 4. How models get published (the only route to Hugging Face)

1. A candidate is produced and gated in `barlo-internal` (their PLAN §8).
2. The owner opens a PR in **this** repo containing: the new
   `models/<name>/{CARD.md,config.json,metrics.json,train_config.yaml}` +
   `results/*.json`, and the `registry.json` entry update (with `revision`,
   `sha256`, `bytes`, `headline`, `file`), *without* running the workflow.
3. The PR is reviewed against the internal eval JSONs (fresh-seed panels,
   paired stats, Wilson CIs). Numbers without JSON evidence = reject.
4. The owner (or a maintainer) runs `.github/workflows/publish-model.yml`
   with the model id. The workflow re-downloads the checkpoint from HF,
   exports safetensors, uploads, verifies hashes, bumps and **signs** the
   registry, and opens a registry PR.
5. Post-publish checks (never skip): fresh-cache anonymous download
   (`BARLO_CACHE=/tmp/barlo-cache-test ./barlo download <name> --yes`), sha256
   match, `./barlo play --model <name> --max-decisions 5`, `pytest -q` +
   `ruff check`, and a 5-episode eval sanity check.

No other path to HF is acceptable. No agent may run the publish workflow on
its own initiative.

## 5. Task list (for cheap agents; execute in order)

### T1 — Client-ready model exports (unblocks barlo-client) — ✅ done 2026-12-22 (highest priority)

Result: exported and uploaded `model.safetensors` + `model.json` for
green/blue/general at HF rev `6c541cc125dd7cef0d50140bcc2fc24a03d7ee7a`;
registry entries updated, signed (`054f7b7`). Later publishes (v2 general,
blue mirror, plasma, erratic) added the same fields to the new entries;
barlo-client verified to download and load all models.

Original task text:

For each of the three published models (`barlo-green`, `barlo-blue`,
`barlo-general`):
1. Run `scripts/export_inference.py <model_id>` (see its `--help`; it loads
   the registry entry, downloads `model.pt`, writes `model.safetensors` +
   `model.json` into `models/<name>/`).
2. Upload `model.safetensors` + `model.json` to HF at
   `nickzltk/barlo` under `barlo_<name>/model.safetensors` and
   `barlo_<name>/model.json` (`hf upload nickzltk/barlo <file> <path>`),
   same revision as the existing files.
3. Compute `sha256` + byte size of `model.safetensors` and add to each
   registry entry: `safetensors_file`, `safetensors_sha256`,
   `safetensors_bytes`, `min_client_version: "0.1.0"`. Keep registry
   `"version": 1` (additive fields are backwards compatible; the client's
   parser accepts them as optional).
4. Re-sign the registry: `scripts/sign_registry.py` (the key is in CI secrets;
   if you do not have it, commit the registry change and let the owner run the
   signing step — **never** commit a changed registry without re-signing, the
   client will reject it).
5. Verify: the client (`barlo-client` repo, task T2 there) can download and
   load all three models with no local-import workaround.
Acceptance: registry contains the four new fields per model; signed;
   `model.safetensors` + `model.json` resolvable at
   `https://huggingface.co/nickzltk/barlo/resolve/<revision>/barlo_green/model.safetensors`;
   `./barlo download` still works.

### T2 — Publish `barlo_general_v2` — ✅ done 2026-12-22

Result: internal T9 passed (confirmation + test, owner approved), and
`barlo-general` was republished as v2 at HF rev `f4d79ca2…` (`barlo-blue`
mirrored to the same weights; commit `4451c53`). The two confirmed routed
specialists `barlo-plasma` and `barlo-erratic` were also published 2026-12-22
at HF rev `268f06e5…` (commit `722c997`). README and model cards updated.

### T3 — Commit the desktop's uncommitted workflow patches — ✅ done

Commit `d9fa3ef` ("Check publish-workflow secrets and document HF_TOKEN
requirement") is on `origin/main`.

### T4 — Rewrite `docs/ROADMAP.md` — ✅ done 2026-12-22

Acceptance: ROADMAP contains no instruction that contradicts
`barlo-internal/PLAN.md` or its `EXPERIMENTS.md` ledger, and links the
registries instead of duplicating raw result tables.

Result: rewritten 2026-12-22 to cover the 5 published models, settled results
(general FT frontier, routed specialists only with replicated fresh gains,
negative families not to repeat), the ordered internal research queue
(Black/Plasma oversampling, `deck_stats` obs with contract bump, deck-thin
reward, last-hand rescue wrapper after all-15 valid rerun, longer-term
search/expert iteration/distillation), and the seed-hygiene/Wilson-CI/evidence
gate.

### T5 — Add `CONTRACTS.md` — ✅ done 2026-12-22

Acceptance: `CONTRACTS.md` lists the six cross-repo contracts (C1–C6) with
current versions, defining paths, the change/coordination rule, the pinned
simulator commit `4475dadc…`, the full 18-group observation table, and a
change log. `docs/ARCHITECTURE.md` observation table updated to match the
simulator layout (all 18 groups).

### T6 — Minor housekeeping — ✅ done 2026-12-22

- `barlo_replay.html` is generated locally by `barlo watch` and gitignored (it
  is not tracked in git).
- Verified `README.md` quickstart against `scripts/bootstrap.py`, the setup/
  wrapper scripts, CLI defaults (`barlo-green` download; Green/Gold/seed
  32000000) and the wheels matrix; documented the `curl` (Linux/macOS) and
  PowerShell (Windows) requirement when `uv` is missing in README.md and
  docs/REPRODUCING.md.
- Cleanup pass: removed unused `uv.lock`; replaced the duplicated/outdated
  README result tables with links to `models/`; documented
  `scripts/all_decks_eval.py` and `scripts/bench_inference.py` in
  `docs/REPRODUCING.md`; fixed stale doc references; added a test that verifies
  `models/registry.json.minisig` against `models/registry.json.pub`.

### T7 — Model/client compatibility protocol enforcement — ✅ done 2026-12-22

Implemented the public-repo side of `CONTRACTS.md` §Model/client compatibility
protocol (no model contract change; all published models remain v1 baseline):
- `CONTRACTS.md`: concrete v1 contract identifiers, manifest/registry
  `contract` block, legacy v1 normalization, format bump rule and released
  client compatibility table (`0.1.0`).
- `src/barlo/models/contracts.py`: single source of truth for identifiers,
  released-client support table, manifest/registry validation, release gate,
  policy-v1 config check and stdlib safetensors header/manifest validation.
- Exporter/publisher: `scripts/export_inference.py` emits and validates the
  full manifest (`contract`, `min_client_version`, tensor list);
  `publishing.py`/`publish_model.py`/workflow validate manifest + tensors +
  released-client compatibility before upload and mirror `contract` into the
  registry; workflow passes `min_client_version` to export.
- Registry/CLI/eval/play: `registry.py` exposes contract/format/safetensors
  fields and validates entries; `download/play/eval` fail closed on unsupported
  contracts; `barlo eval` outputs record `model_sha256` + `contract`; eval
  summary scripts carry contract/sha; model cards/metrics/registry entries
  backfilled with the v1 baseline contract and registry re-signed.
- Tests: `tests/test_contracts.py` + publish refusal/mismatch tests + registry
  signature/contract assertions. Docs (`ARCHITECTURE`, `REPRODUCING`,
  `CONTRIBUTING`, `models/README`, `PLAN`) updated.

## 6. Definition of done (for this repo)

- `models/registry.json` v1 carries client-ready fields and the compatibility
  `contract` block for every model and is always minisign-signed before merge.
- Every registry change is traceable to JSON eval evidence produced in
  `barlo-internal` (paths recorded in the model's `metrics.json`).
- `PLAN.md` (this file) + `CONTRACTS.md` + `ROADMAP.md` are the only planning
  docs an agent needs; all three agree with each other and with the internal
  repo's PLAN.
