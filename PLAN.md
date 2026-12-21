# barlo (public) — PLAN (canonical, 2026-12-21)

**This file is THE entry point for the public `barlo` repo.** It supersedes
`docs/ROADMAP.md` where they disagree (ROADMAP is reworked in task T4). The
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
  at the pinned commit; `deck_stats` experiments add 206 → must not ship
  without a contract bump),
- **Action space** (152 ids + autoregressive card picks),
- **Checkpoint/architecture** (`d384`, 8 layers, 12 heads, `value_bins: 0`,
  `all_stakes: true` — the shape run95 and all fine-tunes load with),
- **Registry schema version** (`version: 1` now; clients reject newer),
- **Simulator version** (upstream commit pinned in `scripts/bootstrap.py`),
- **Model artifact format** (`model.pt` for torch users; `model.safetensors` +
  `model.json` for the client, task T1).

## 3. Current state (verified 2026-12-21)

- **Registry** (`models/registry.json`, schema v1, signed with minisign —
  `registry.json.minisig` + `registry.json.pub` in the repo): 3 models —
  `barlo-general` (run95 base), `barlo-blue` (currently the same weights as
  general), `barlo-green` (Green/Gold specialist, 37.4%).
- **Publish pipeline** exists and is sound: `scripts/export_inference.py`
  (torch → safetensors + `model.json`), `scripts/publish_model.py` (upload to
  HF + verify hash/size), `scripts/sign_registry.py` / `gen_registry_key.py`
  (minisign), `.github/workflows/publish-model.yml` (download → export →
  upload → verify → registry bump → sign → PR). The signing private key lives
  only in GitHub secrets (`BARLO_REGISTRY_SIGNING_KEY`); `HF_TOKEN` holds the
  HF write token.
- **Known gaps (this repo's work list):**
  1. The live registry has **no `safetensors_*` fields** and no
     `model.safetensors` on HF → **the barlo-client model downloader is
     blocked** and currently falls back to a local-import workaround. This is
     task T1 and it is the top priority.
  2. `docs/ROADMAP.md` is stale: it says per-deck specialists are the plan.
     Internal research has **concluded the opposite** (the all-deck general
     fine-tune beats the specialist zoo; specialists are abandoned). ROADMAP
     must be rewritten (T4).
  3. The desktop machine has two small uncommitted improvements to
     `publish-model.yml` (missing-secret checks with actionable errors) and
     `models/README.md` (HF_TOKEN documentation). Commit them (T3).
  4. `barlo_blue` is documented as "same weights as general" — accurate but
     worth a card note so users understand (leave as-is; update only if a real
     Blue specialist is ever promoted, which is NOT the current plan).
- **Next model to publish:** `barlo_general_v2` (candidate in
  `barlo-internal`), a general Gold fine-tune soup +2.9 pts over base on the
  14B/300 selection panel. It is NOT yet promoted: it must pass the internal
  confirmation/test gate first (`barlo-internal/PLAN.md` §8–§9 T9). This repo
  does nothing about it until the internal gate passes and the owner approves.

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

### T1 — Client-ready model exports (unblocks barlo-client) — highest priority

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

### T2 — Publish `barlo_general_v2` (ONLY after the internal gate passes)

Prerequisite: `barlo-internal` T9 is complete with `status: tested` and the
owner says go. Then follow §4 steps 2–5 for a new registry entry
`barlo-general` (bump the existing entry to the v2 revision — the registry
pins by revision, so old checkpoints stay retrievable) or a new
`barlo-general-v2` id, whichever the owner chooses. Update `README.md` result
tables and the HF model card. Do NOT start this task early.

### T3 — Commit the desktop's uncommitted workflow patches

In the desktop checkout of this repo (`C:\Users\nicho\DTU\barlo`): commit the
modified `.github/workflows/publish-model.yml` (secret presence checks) and
`models/README.md` (HF_TOKEN docs) with a clear message, push. (Also listed as
T0 in `barlo-internal/PLAN.md` — do it once, in the desktop copy.)

### T4 — Rewrite `docs/ROADMAP.md`

New content must reflect reality:
1. **Published:** general (~30–32% all-deck Gold), Green specialist (37.4%),
   Blue = general.
2. **Frontier:** general all-deck Gold fine-tune (`barlo_general_v2`
   candidate, +2.9 pts on selection panel, pending confirmation) — the main
   lever. **Per-deck specialists are no longer the plan** (measured: zoo
   31.4–31.6% vs general FT 32.6% on the same panel).
3. **Next levers in order:** Black/Plasma oversampling FT; deck_stats
   observation; last-hand exact-play rescue wrapper (if it passes its valid
   rerun); search/expert iteration (longer term); distillation of a single
   model (only if it doesn't cost wins).
4. Keep the seed-hygiene and Wilson-CI requirements; link the internal
   registry and this file instead of duplicating numbers.
Acceptance: ROADMAP contains no instruction that contradicts
   `barlo-internal/PLAN.md` or its `EXPERIMENTS.md` ledger.

### T5 — Add `CONTRACTS.md`

One page listing the six cross-repo contracts of §2 with their current
versions, where each is defined (file paths in this repo / upstream commit),
and the rule: **any change to a contract requires bumping its version here and
coordinating both other repos before merging.** Include the current pinned
simulator commit and the observation group table from `docs/ARCHITECTURE.md`
(keep ARCHITECTURE.md as the deep reference; CONTRACTS.md is the change
log).

### T6 — Minor housekeeping

- `barlo_replay.html` (1.5 MB generated artifact committed at root): keep for
  now (it's referenced by the README quickstart), but move it to a GitHub
  release asset or `docs/` in a follow-up if it churns. Do not regenerate it
  in commits.
- Ensure `README.md` quickstart steps stay in sync with `scripts/bootstrap.py`
  (they currently are; verify after any change).

## 6. Definition of done (for this repo)

- `models/registry.json` v1 carries client-ready fields for every model and is
  always minisign-signed before merge.
- Every registry change is traceable to JSON eval evidence produced in
  `barlo-internal` (paths recorded in the model's `metrics.json`).
- `PLAN.md` (this file) + `CONTRACTS.md` + `ROADMAP.md` are the only planning
  docs an agent needs; all three agree with each other and with the internal
  repo's PLAN.
