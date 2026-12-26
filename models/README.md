# Barlo model registry

Published Barlo weights live on Hugging Face Hub at
[`nickzltk/barlo`](https://huggingface.co/nickzltk/barlo); attributed
third-party/community conversions live at
[`nickzltk/barlo-client-community`](https://huggingface.co/nickzltk/barlo-client-community).
All models are pinned by revision in `models/registry.json`; no binary weights
are committed to git. Community entries include `author`, `author_url`,
`source_url`, `license`, and `attribution` fields and are not presented as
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

Each model directory keeps small provenance files: `CARD.md`, `config.json`,
`metrics.json`, `train_config.yaml`, and raw `results/*.json`. `model.pt` files
are downloaded on demand into the `barlo` cache (`~/.cache/barlo`, or
`$BARLO_CACHE`).

## Registry signing

`models/registry.json` is signed with a dedicated Ed25519/Minisign key
(separate from the app-updater key). The signature is
`models/registry.json.minisig`; the public half is
`models/registry.json.pub` and its base64 key line is embedded in
`barlo-client` as the trust root.

- Generate a keypair (once): `uv run python scripts/gen_registry_key.py`. Keep
  the private key outside the repo or in the CI secret
  `BARLO_REGISTRY_SIGNING_KEY`; never commit it. Commit the public key file.
- Sign manually:
  `uv run python scripts/sign_registry.py models/registry.json --key-file ~/.config/barlo/registry-signing-key`.
- The publish workflow signs the registry automatically after uploading and
  verifying artifacts.

The publish workflow also needs a Hugging Face token with write access to the
`nickzltk/barlo` model repo, stored as the GitHub Actions secret `HF_TOKEN`.
Both secrets are checked at the start of the workflow.

`barlo-client` verifies the registry signature before parsing (including
cached offline/304 copies) and rejects missing or invalid signatures. Every
edit to `models/registry.json` must be paired with an updated
`models/registry.json.minisig`.

## Publishing a model or update

1. Evaluate the new checkpoint on fresh unseen seeds with `barlo eval` /
   `scripts/eval_master_canonical.py` and write `metrics.json`, `CARD.md`, and
   raw `results/*.json` under `models/<name>/`.
2. Update the `.pt` fields in `models/registry.json` (`file`, `revision`,
   `sha256`, `bytes`, `headline`) and open a PR.
3. Publish client-ready artifacts with the publish workflow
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
   released-client compatibility table, uploads `model.safetensors` and
   `model.json` to Hugging Face in one commit, verifies the HF tree hashes and
   sizes, then regenerates the entry's client fields and signs
   `models/registry.json`. Any mismatch aborts before upload or registry change.
4. Add the model row to this file and optionally update README highlights.

The loader verifies `sha256` and `bytes` after download, so a stale cache or
mismatched revision fails loudly instead of silently loading the wrong model.

## Compatibility gate

Before publishing any model, apply the protocol in
[`../CONTRACTS.md`](../CONTRACTS.md) §Model/client compatibility protocol:

- A model whose observation schema, action space, environment/legality
  semantics, architecture/runtime, required features, or state contract differs
  from what released clients support must use a new `format` and/or a higher
  `min_client_version`, and must not be published until a supporting client
  release exists.
- New `model.json`/registry `contract` metadata must be populated and validated
  by the export/publish pipeline. Never silently change observation layout or
  action semantics, and never pad, truncate, or guess model input.
- Newer clients must either support old models through versioned
  encoders/decoders or explicitly refuse them; keep cached compatible
  revisions usable.
- Eval/play scripts and model cards must record obs/action/env schema and
  simulator commit; never compare win rates across schema versions.
- Current baseline: obs v1 (8,282), actions v1 (152 + picker), architecture v1
  (`policy`, d384/l8/h12), sim `4475dadc…`, format `barlo-safetensors-v1`.

## Registry v1.1 fields

Entries that clients can download include, in addition to the `.pt` metadata:

- `safetensors_file`, `safetensors_sha256`, `safetensors_bytes`
- `model_json_file`, `model_json_sha256`, `model_json_bytes`
- `format`: `barlo-safetensors-v1`, `v2` (config-driven policy / HL-Gauss value
  head), `v3` (hand reorder, no model published), or `v4` (entity-policy)
- optional `benchmarks` metadata for the client's model info panel:
  `gold_win_rate`/`white_win_rate` overall and/or `gold_by_deck`/`white_by_deck`
  per-deck maps
- `min_client_version`
- optional provenance fields for community models: `author`, `author_url`,
  `source_url`, `license`, `attribution`
- `contract`: `obs_schema`, `action_schema`, `env_schema`, `sim_commit`,
  `arch`, `runtime`, `state`, `required_features`, `optional_features`,
  mirrored from `model.json` and validated by the publish pipeline. Legacy v1
  entries without `contract` normalize to the v1 baseline.

Older v1 entries without these fields remain valid for the Python loader but
are shown as unavailable in `barlo-client` until published again.
