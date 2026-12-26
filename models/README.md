# Barlo model registry

Published Barlo weights live on Hugging Face Hub at
[`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo); attributed
third-party/community conversions live at
[`nickzltk/barlo-client-community`](https://huggingface.co/nickzltk/barlo-client-community).
All are pinned by commit revision in `models/registry.json`; no binary weights
are committed to git. Third-party entries include `author`/`author_url`/
`source_url`/`attribution` provenance fields and are never presented as
Barlo-trained models.

| id | model | decks | stake | headline | card |
|---|---|---|---|---|---|
| `barlo-green` | Barlo Green | Green | Gold | 36.2% (181/500) canonical 32M/500; 37.1% (2965/8000) pooled unseen | [CARD](barlo_green/CARD.md) |
| `barlo-blue` | Barlo Blue | Blue | Gold | 54.4% (544/1000) fresh 18B/1000; same weights as barlo-general v2 | [CARD](barlo_blue/CARD.md) |
| `barlo-general` | Barlo | all 15 | Gold | 37.4% (2808/7500) fresh 3B/500 vs 35.5% base (+1.89 pts, p=1.2e-4); 35.8% (5374/15000) fresh 18B/1000 | [CARD](barlo_general/CARD.md) |
| `barlo-plasma` | Barlo Plasma | Plasma | Gold | 24.3% (243/1000) fresh 3B+15B vs 18.4% base (+5.9 pts, p=1e-5) | [CARD](barlo_plasma/CARD.md) |
| `barlo-erratic` | Barlo Erratic | Erratic | Gold | 29.2% (380/1300) combined vs 26.2% base (+3.0 pts, p=.010); fresh-only +1.5 pts | [CARD](barlo_erratic/CARD.md) |
| `antezero-16m` | AnteZero-16M (community, by happyPydog) | all 15 | Gold | 44.99% (3604/8010) author-reported fixed panel | [CARD](antezero_16m/CARD.md) |
| `antezero-v020` | AnteZero v0.2.0 (community, by namecallfilter) | all 15 | all 8 | 94% White / 12% Gold author-reported fixed panel | [CARD](antezero_v020/CARD.md) |

This directory keeps the small provenance files for each model (`CARD.md`,
`config.json`, `metrics.json`, `train_config.yaml`, raw `results/*.json`).
`model.pt` files are downloaded on demand into the `barlo` cache
(`~/.cache/barlo`, or `$BARLO_CACHE`).

## Registry signing

`models/registry.json` is signed with a dedicated Ed25519/Minisign key
(separate from the app-updater key). The signature is
`models/registry.json.minisig`; the public half is `models/registry.json.pub`
and its base64 key line is embedded in `barlo-client` as the trust root.

- Generate a keypair (once): `uv run python scripts/gen_registry_key.py`.
  Keep the private key in the CI secret `BARLO_REGISTRY_SIGNING_KEY` (or a
  local file outside the repo); never commit it. Commit the public key file.
- Sign manually: `uv run python scripts/sign_registry.py models/registry.json
  --key-file ~/.config/barlo/registry-signing-key`.
- The publish workflow signs the registry automatically after uploading and
  verifying artifacts.

The publish workflow also needs a Hugging Face token with **write** access to
the `nickzltk/barlo` model repo, stored as the GitHub Actions repository secret
`HF_TOKEN` (create one at <https://huggingface.co/settings/tokens>). Both
secrets are checked at the start of the workflow; an empty/missing value fails
with an actionable error instead of an authentication stack trace.

`barlo-client` fetches `registry.json` + `registry.json.minisig`, verifies the
signature before parsing (including cached offline/304 copies), and rejects
missing or invalid signatures. Every edit to `models/registry.json` must be
accompanied by an updated `models/registry.json.minisig` or clients will refuse
it.

## Replacing a model with a better one

1. Evaluate the new checkpoint on fresh unseen seeds with
   `barlo eval` / `scripts/eval_master_canonical.py` and write its
   `metrics.json` and `CARD.md` under `models/<name>/`.
2. Update the `.pt` fields in `models/registry.json` (`file`, `revision`,
   `sha256`, `bytes`, `headline`) and open a PR. No code changes are required.
3. Publish the client-ready artifacts with the publish workflow
   (`publish-model.yml`, triggered by `workflow_dispatch` or a
   `model-<id>-v*` tag) or locally:
   ```bash
   uv pip install -e ".[publish]"
   python scripts/export_inference.py checkpoint.pt --out build/model --model-id barlo-green
   python scripts/publish_model.py --model-id barlo-green --export-dir build/model \
     --min-client-version 0.1.0
   ```
   The publish step validates the exported `model.json` contract and full
   tensor manifest, checks `format`/`min_client_version` against the
   released-client compatibility table (refusing a model requiring an
   unreleased client), uploads `model.safetensors` + `model.json` to HF in one
   commit, verifies the HF tree (`lfs.oid`/size for LFS files, git blob oid for
   regular files) against locally computed hashes, then regenerates the entry's
   v1.1 fields and signs `models/registry.json`. Any contract or HF mismatch
   aborts before upload/registry change.
4. Update the model row in this file and optionally the results highlights in `README.md`.

The loader verifies `sha256` and `bytes` after download, so a stale cache or a
mismatched revision fails loudly instead of silently loading the wrong model.

## Compatibility gate (non-negotiable)

Before publishing any model, apply the model/client compatibility protocol in
[`../CONTRACTS.md`](../CONTRACTS.md) §Model/client compatibility protocol:

- A model whose observation schema, action space, env/legality semantics,
  architecture/runtime, required features, or state contract differs from what
  released clients support MUST use a new `format` and/or a higher
  `min_client_version` (shipped clients only enforce those gates) and MUST NOT
  be published until a supporting client release is available.
- New `model.json`/registry `contract` metadata (`arch` id/version,
  `obs_schema`, `action_schema`, `env_schema`, `sim_commit`, runtime,
  required/optional features, state) must be populated and validated by the
  export/publish pipeline; never silently change observation layout or action
  semantics. A model that requires data an old client cannot
  encode (e.g. `last_tarot_planet`) or emits an action it cannot decode must be
  rejected by old clients, not run with padded/truncated input.
- Newer clients must either support old models via versioned encoders/decoders
  or explicitly refuse them; keep cached compatible model revisions usable.
- Eval/play scripts and model cards must record the obs/action/env schema and
  simulator commit; never compare win rates across schema versions.
- Existing baseline: C1 obs v1 (8,282), C2 action v1 (152 + picker), C3
  architecture v1 (`policy`, d384/l8/h12), C5 sim `4475dadc…`, C6 format
  `barlo-safetensors-v1`. The pending `deck_stats` observation (8,488) is a
  v2 contract change, not a drop-in model update.

## Registry v1.1 fields

Entries that clients can download include, in addition to the `.pt` metadata:

- `safetensors_file`, `safetensors_sha256`, `safetensors_bytes`
- `model_json_file`, `model_json_sha256`, `model_json_bytes`
- `format` (`barlo-safetensors-v1`, `barlo-safetensors-v2` for
  config-driven policy v2 / HL-Gauss value heads, or unreleased
  `barlo-safetensors-v3` for hand reorder)
- optional generic `benchmarks` metadata for the client's model info panel:
  `gold_win_rate`/`white_win_rate` overall and/or `gold_by_deck`/`white_by_deck`
  per-deck maps (missing values are shown as "no data")
- `min_client_version`
- optional provenance fields for community models: `author`, `author_url`,
  `source_url`, `license`, `attribution`
- `contract`: the model/client compatibility block (`obs_schema`,
  `action_schema`, `env_schema`, `sim_commit`, `arch`, `runtime`, `state`,
  `required_features`, `optional_features`) mirrored from `model.json` and
  validated by the publish pipeline (`CONTRACTS.md` §Model/client
  compatibility protocol). Legacy v1 entries without `contract` normalize to
  the v1 baseline.

Older v1 entries without these fields remain valid for the Python loader but
are shown as unavailable in `barlo-client` until published again.
