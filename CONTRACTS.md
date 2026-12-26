# Cross-repo contracts

This page defines the versioned contracts shared by published models, the
`barlo` CLI/eval tooling, and [Barlo Client](https://github.com/nickzltk/barlo-client).
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) is the technical reference.

| Component | Role |
|---|---|
| model producers | train and export checkpoints using these contracts |
| `barlo` (this repo) | CLI, simulator bootstrap, eval tooling, signed registry, publish pipeline, model cards |
| `barlo-client` | desktop app; consumes the signed registry and runs models with Rust/candle |

## Rule

**Any contract change requires bumping its version here and in the code, and
updating producers and consumers before an artifact relying on the new version
is published.**

- Land support in producers and consumers first, then publish or switch the
  contract.
- Update the version stamp in code/config as well as the table below (for
  example `OBS_SCHEMA_VERSION`, `SUPPORTED_REGISTRY_VERSION`,
  `SUPPORTED_MODEL_FORMAT`, or the pinned simulator commit).
- Add a row to the change log at the bottom with the date, contract, old → new
  version, and reason.
- Never change the registry trust root without shipping a client that trusts
  the new key; older clients reject the new signature.
- Backward-compatible additions still get a minor version bump; breaking or
  semantic changes get a major bump.

## Model/client compatibility protocol

A client must never run a model whose contract it does not fully understand,
and a model must never silently receive a different observation, action space,
or environment than it was trained on. A clear "update required" message is
better than a mismatched recommendation.

### Compatibility matrix

| Client vs model | Rule |
|---|---|
| **Old client + new model** | Cannot be made reliably forward-compatible for new required inputs, new actions, or changed semantics. The old client must reject the model before download/load and show an update prompt. |
| **New client + old model** | Must either run it through the old declared schema/encoder/simulator/decoder (versioned backward support, parity-tested) or explicitly refuse it. Never reinterpret an old model under new semantics. |
| **Same schema, new config** | Allowed only when the client is config-driven for that `arch` (for example smaller `d_model`/`layers`/`heads`), validates all tensor shapes/config, and parity tests cover the variant. |
| **New obs/action/env schema or architecture** | Contract bump + new/updated model manifest + client support released first; old clients gate via already-shipped checks; only then publish the model. |

### How old clients are protected

Shipped clients already enforce two registry gates:
`format == "barlo-safetensors-v1"` and `min_client_version <= CLIENT_VERSION`
(plus `model.json` manifest/hash checks and fixed observation/action sizes).
New manifest fields are ignored by old clients. Therefore:

- **Any incompatible model must fail an already-shipped gate**: use a new
  `format` value and/or set `min_client_version` above every previously
  released client. Never rely only on a new manifest field.
- The registry/UI must not auto-select or auto-activate an incompatible model.
  Keep the last cached compatible revision usable and tell the user to update.
- New clients validate the full manifest before inference: supported
  format/arch/runtime/schemas/features, tensor names/shapes/dtypes,
  observation length/layout, action count/names/mask length, and decoder
  agreement. Unknown action ID or mismatched length is a hard error, never a
  fallback mapping or padding/truncation.
- Raw game dumps may gain fields freely: the client's model-specific encoder
  builds exactly the model's declared observation schema. Extra raw data is
  fine; extra or truncated model input tensors are not.

### What must be versioned when

- **Observation layout / features / encoding**: bump `obs_schema`, update the
  simulator/observation encoder and client decoder, and retrain/export models
  against the new schema. A model needs the exact schema it was trained with.
- **Action IDs / names / card-picker protocol**: bump `action_schema`. Action
  IDs are append-only and never renumbered; old clients reject schemas whose
  action set they do not know.
- **Legality/phase/environment semantics**: bump the simulator/env contract as
  applicable, not just the model. An existing action ID becoming legal in a new
  phase is still an env-schema change. Retrain/export models for the new env;
  old clients cannot play the new rules and must reject.
- **Checkpoint architecture/runtime**: bump `arch`/`arch_version`/`runtime` as
  needed. The manifest declares the input/output/state tensor contract; the
  client validates and dispatches by arch. Stateful models must declare state
  I/O and reset semantics.
- **Optional features**: allowed only when the current schema already has an
  explicit missing/zero representation the old client writes, and the model was
  trained to handle absence. Otherwise the feature is required and gates the
  model.

### Manifest and registry fields

`model.json` (mirrored and validated by the registry entry and publish
pipeline) carries a declarative `contract` block in addition to `format`,
`min_client_version`, `config`, and the full `tensors` manifest:

- `format` — packaging/tensor naming and the shipped-client gate,
- `min_client_version` — minimum released `barlo-client` version,
- `contract`:
  - `obs_schema`, `action_schema`, `env_schema` — schema version strings,
  - `sim_commit` — pinned simulator commit the model was trained/evaluated on,
  - `arch: {"id", "version"}` — architecture family and version,
  - `runtime` — inference runtime contract,
  - `state` — state contract (`{"kind": "stateless"}` or explicit state I/O),
  - `required_features` / `optional_features` — feature-name lists,
- `config` + full `tensors` manifest (name, shape, dtype).

**v1 baseline values** (authoritative constants in
`src/barlo/models/contracts.py`):

| field | v1 value |
|---|---|
| `format` | `barlo-safetensors-v1` |
| `obs_schema` | `barlo-obs-v1` |
| `action_schema` | `barlo-actions-v1` |
| `env_schema` | `barlo-env-v1` |
| `sim_commit` | `4475dadcdebca50653143f1a6d8185f82c69ddc3` |
| `arch` | `{"id": "policy", "version": 1}` |
| `runtime` | `candle-policy-v1` |
| `state` | `{"kind": "stateless"}` |
| `required_features` / `optional_features` | `[]` |

Legacy v1 manifests/entries published before the `contract` block existed
normalize to this baseline. Any other format must carry a complete explicit
contract. The publish pipeline writes these fields from the exported manifest;
the legacy top-level `arch` string is retained for v1 compatibility.

### Format matrix

| `format` | obs | action | env | arch | runtime |
|---|---|---|---|---|---|
| `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` |
| `barlo-safetensors-v2` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/2` | `candle-policy-v2` |
| `barlo-safetensors-v3` | `barlo-obs-v1` | `barlo-actions-v2` | `barlo-env-v2` | `policy/1` | `candle-policy-v1` |
| `barlo-safetensors-v4` | `barlo-obs-entity-v1` | `barlo-actions-factored-v1` | `barlo-env-entity-v1` | `entity-policy/1` | `candle-entity-v1` |

- **v2 / policy v2:** config-driven same-family policy. `d_model`, `layers`,
  `heads`, `deck_emb=true`, `value_bins` (0 = scalar, >0 = HL-Gauss
  categorical), and `value_range` are validated from the manifest, and the
  full tensor list must match. Policy v1 remains frozen to the baseline
  config. First published model: community `antezero-16m` by happyPydog.
- **v3 / hand reorder:** policy v1 plus action schema v2 (append-only
  `REORDER_HAND`, 153 actions / 33 selection verbs) and environment schema v2
  (pinned AnteZero commit + `patches/antezero-env-v2.patch`). Requires source
  provenance (`env_schema`, `env_patch_sha256`) and matching selection-verb
  and glob-head shapes. No model is published with this format yet.
- **v4 / entity-policy:** entity-token observation and factored
  op/card/destination actions used by AnteZero v0.2.0. Config/options and full
  tensor shapes are validated by the client and publisher. First published
  model: community `antezero-v020` by namecallfilter.

### Released-client compatibility table

Mirrored in `src/barlo/models/contracts.py`; update with every client release.

| client | formats | obs | action | env | arch | runtime | state | features |
|---|---|---|---|---|---|---|---|---|
| `0.1.0` | `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` | `stateless` | `[]` |
| `1.1.0` | `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` | `stateless` | `[]` |
| `1.2.0` | v1, `barlo-safetensors-v2` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1`, `policy/2` | `candle-policy-v1`, `candle-policy-v2` | `stateless` | `[]` |
| `1.3.0` | v1, v2, `barlo-safetensors-v3` | `barlo-obs-v1` | `barlo-actions-v1`, `barlo-actions-v2` | `barlo-env-v1`, `barlo-env-v2` | `policy/1`, `policy/2` | `candle-policy-v1`, `candle-policy-v2` | `stateless` | `[]` |
| `1.4.0` | v1, v2, v3, `barlo-safetensors-v4` | `barlo-obs-v1`, `barlo-obs-entity-v1` | `barlo-actions-v1`, `barlo-actions-v2`, `barlo-actions-factored-v1` | `barlo-env-v1`, `barlo-env-v2`, `barlo-env-entity-v1` | `policy/1`, `policy/2`, `entity-policy/1` | `candle-policy-v1`, `candle-policy-v2`, `candle-entity-v1` | `stateless` | `[]` |

The publish pipeline refuses a model unless `min_client_version` is a released
client in this table and that client supports the model's format, schemas,
sim commit, arch, runtime, state, and features. For any non-baseline contract,
the model must fail an already-shipped gate: use a format old clients do not
support or set `min_client_version` above every released client that supports
the baseline.

The client advertises its supported formats/architectures/schemas/features,
filters incompatible models before download, and dispatches by these fields.
`model.json` is a declarative contract/routing manifest, not executable code.

### Release order

1. Bump the contract here and in the code/config version stamps.
2. Implement simulator/observation/action/reward changes in a fresh worktree or
   wheel, then train and export with the complete manifest. Record schema and
   simulator commit with every eval result. Never compare win rates across
   schema versions.
3. Land client support first, with fail-closed validation, clear
   unsupported/update messages, versioned old-schema support or explicit
   refusal, and tests in both directions. Golden parity fixtures are required
   per architecture and schema.
4. Publish only after validation of manifest schema/arch/tensor shapes,
   supported client matrix, and `min_client_version`/format gate. Publish the
   client release before the model/registry change and keep old Hugging Face
   revisions immutable.
5. Verify old-client rejection (or compatibility), new-client old-model
   behavior, fresh download, parity, and eval gates.

## Summary

| # | Contract | Current version |
|---|---|---|
| C1 | Observation schema | **v1** — 8,282 floats in 18 groups (+ 44-float selection vector) |
| C2 | Action space | **v1** — 152 discrete ids + autoregressive card picker; **v2** — v1 + `REORDER_HAND` |
| C3 | Checkpoint / architecture | **v1** — `d384`, 8 layers, 12 heads, scalar value head; **v2** — config-driven policy incl. HL-Gauss value head |
| C4 | Registry schema + trust root | **JSON `version: 1`** (contract rev **v1.1** with client fields + `contract` block); Minisign prehashed signature |
| C5 | Simulator version | **v1** — pinned commit `4475dadcdebca50653143f1a6d8185f82c69ddc3`; **v2** — commit + `patches/antezero-env-v2.patch` |
| C6 | Model artifact format | **v1** policy v1; **v2** policy v2/HL-Gauss; **v3** hand reorder; **v4** entity-policy |

## C1 — Observation schema (v1)

- **Size:** 8,282 floats in 18 groups from
  `antezero_sim.balatro_obs_layout()`, plus a separate 44-float selection
  vector (`SEL_F = 8 + 12 + 24`) appended for the policy input. Face-down cards
  are masked (`obs_hide_face_down: true`).
- **Defined in:** upstream `sim/src/balatro/obs.rs` (`OBS_GROUPS`,
  `OBS_SIZE = 8282`), Python accessor `antezero_sim.balatro_obs_layout()`,
  upstream wrapper `antezero_agent.env.BalatroEnv`, and
  [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §Observation.
- **Consumers:** training/eval tooling, `barlo` CLI/decoder/eval, and
  `barlo-client` inference.
- The `deck_stats` experiment (+206 floats, 8,488 total) would require a
  contract v2 bump, a simulator update, client support, and retrained models.

## C2 — Action space (v1)

- **Defined in:** upstream `agent/src/antezero_agent/env.py` (`ACTIONS`,
  `SEL_VERBS`, `PLAY_HAND_ACTIONS`, `HAND_INDEX`), `models/policy.py`, and
  `docs/ARCHITECTURE.md` §Actions.
- **Shape:** 152 discrete action ids plus an autoregressive card picker for the
  32 selection verbs.
  - `0–7`: `PLAY`, `DISCARD`, `SELECT_BLIND`, `SKIP_BLIND`, `REROLL_BOSS`,
    `CASH_OUT`, `END_SHOP`, `REROLL`.
  - `8–40`: `BUY_0..7`, `BUY_USE_0..7`, `REDEEM_0..3`, `OPEN_0..3`,
    `PICK_0..7`, `SKIP_PACK`.
  - `41–80`: `SELL_JOKER_0..19`, `SELL_CONS_0..9`, `USE_CONS_0..9`.
  - `81–139`: legacy ids, never legal in this layout.
  - `140`: `REORDER_JOKERS`; `141–151`: `PLAY_<POKER HAND>`.
- **v2:** append-only `REORDER_HAND` as action `152` with a 33rd selection
  verb. Used by format v3.

## C3 — Checkpoint / architecture (v1)

- **Defined in:** upstream `agent/src/antezero_agent/models/policy.py`
  (`Policy`), the `config` object embedded in every checkpoint, and per-model
  `models/<name>/config.json`.
- **Required architecture fields:** `arch: "policy"`, `d_model: 384`,
  `layers: 8`, `heads: 12`, `deck_emb: true` (kept via `all_stakes: true`),
  scalar value head (`value_bins: 0`, `value_range: [-2.0, 78.0]`), and
  16.41M parameters.
- **Checkpoint contract:** `torch.load(path, weights_only=True)` returns
  `{"model": state_dict, "config": model_config}`. Exported `model.json`
  records the tensor manifest. Published Barlo weights pad the `glob_ctx`
  weight from 78 to 79 columns; the extra feature is 0 outside
  `reward_mode=best_score`.
- **Change impact:** changing any field or tensor shape requires a new
  architecture contract version, retraining/exporting affected models, a new
  registry entry, and a client release that can load it.

## C4 — Registry schema and trust root

- **Schema:** `models/registry.json`, contract v1.1, JSON `version: 1`.
- **Defined in:** `models/registry.json`, `models/registry.json.pub` (trust
  root public key, key id `DA4725335E13EDCE`, Minisign base64
  `RWTaRyUzXhPtzo10xwI4rVLjFG6iaodlQCLgchyuT4fXRDUa7OVNB6X7`),
  `models/registry.json.minisig`, `src/barlo/models/{registry,contracts,publishing,signing}.py`,
  and `scripts/{publish_model,sign_registry,gen_registry_key}.py`.
- **Top-level schema:** `{"version": 1, "hf_repo": "nickzltk/barlo", "models": {"<id>": {...}}}`.
  Clients reject `version == 0` or `version > 1`; a newer schema requires a
  client release.
- **Entry fields (v1 core):** `display_name`, `description`, `file`, `revision`
  (HF commit SHA), `sha256`, `bytes`, `decks`, `stakes`, `role`, `card`,
  `config`, `metrics`, `headline`, optional `hf_repo`.
- **Entry fields (v1.1 additive):** `safetensors_file`,
  `safetensors_sha256`, `safetensors_bytes`, `model_json_file`,
  `model_json_sha256`, `model_json_bytes`, `format`, `min_client_version`,
  `contract`, optional `benchmarks`, and optional community provenance fields
  (`author`, `author_url`, `source_url`, `license`, `attribution`). Older v1
  entries without these remain parseable by the Python loader but are
  unavailable in `barlo-client`.
- **Signature/trust:** `registry.json.minisig` is a Minisign prehashed Ed25519
  signature over the exact bytes of `models/registry.json`. Clients verify the
  signature against the embedded public key before parsing, including cached
  offline/304 copies, then validate the schema (64-hex hashes, safe revisions
  and paths, required fields).
- Every registry edit must be paired with a re-signed `registry.json.minisig`.
  The signing key lives in the GitHub secret `BARLO_REGISTRY_SIGNING_KEY`.
  Rotating the trust root requires updating `models/registry.json.pub` and
  shipping a new client with the new key.
- **Downloads:** commit-pinned URLs
  `https://huggingface.co/<hf_repo>/resolve/<revision>/<path>`, fetched with
  exact bytes + SHA-256 verification before the atomic ready marker is
  accepted.

## C5 — Simulator version (pinned upstream commit)

- **Pinned commit:** `4475dadcdebca50653143f1a6d8185f82c69ddc3` from
  <https://github.com/namecallfilter/antezero> (MIT), matching Balatro
  v1.0.1o.
- **Defined in:** `scripts/bootstrap.py` (`UPSTREAM_URL`, `UPSTREAM_COMMIT`),
  `docs/ARCHITECTURE.md` §Simulator, and `docs/REPRODUCING.md`. Prebuilt
  simulator wheels are built by `.github/workflows/wheels.yml` from this
  commit and published to the `sim-wheels` GitHub release with
  `SHA256SUMS.txt`.
- **Consumers:** `barlo` CLI/eval/play and the `barlo-client` vendored
  simulator.
- **Change impact:** bumping the pin requires updating bootstrap/docs,
  building and publishing matching wheels, syncing the client vendored copy,
  re-running eval evidence, and recording the change here. Never modify an
  installed simulator wheel in place; use a fresh worktree and archived wheel.
- **v2:** commit plus `patches/antezero-env-v2.patch` for hand reordering, tied
  to a matching env schema and model format. The pinned `4475dad` simulator
  remains authoritative for published v1/v2 models.

## C6 — Model artifact format

- **Defined in:** `scripts/export_inference.py`,
  `src/barlo/models/publishing.py`, `models/README.md`, and
  `barlo-client/crates/barlo-core/src/models/registry.rs`.
- **Artifacts per model revision** (HF `nickzltk/barlo` under `barlo_<name>/`,
  or the community repo for attributed conversions):
  - `model.pt` — torch checkpoint for Python users
    (`{"model": state_dict, "config": model_config}`, loaded with
    `weights_only=True`).
  - `model.safetensors` — float32 tensors with exact torch state-dict names.
  - `model.json` — manifest with `format`, `model_id`, `arch`, `config`,
    `contract`, `source` (`.pt` file, sha256, bytes), `safetensors` (file,
    sha256, bytes), and `tensors` (name → `{shape, dtype}`). The client caps
    `model.json` at 2 MiB and checks format, config, contract, and artifact
    hash/bytes.
- **Registry linkage:** `safetensors_*`, `model_json_*`, `format`,
  `min_client_version`, and `contract`; hashes are computed from exported
  bytes, the manifest/tensor list and released-client compatibility are
  validated, and files are verified against the HF tree API before the
  registry is updated and signed.
- **Change impact:** any change to file names, manifest fields, tensor
  naming/dtypes, or the format string requires a new format version, exporter
  and publish-pipeline updates, a supporting client release, and a
  `min_client_version` bump for models using it.

## Change log

| Date | Contract | Version | Change |
|---|---|---|---|
| 2026-12-22 | C1–C6 | baseline | Initial `CONTRACTS.md` capturing the six contracts with the pinned simulator `4475dadc…`. |
| 2026-12-22 | C1–C6 | protocol | Added the model/client compatibility protocol (schema/arch gating, fail-closed validation, release ordering, manifest fields). |
| 2026-12-22 | C1–C6 | protocol v1 | Froze v1 identifiers, manifest/registry `contract` block, legacy normalization, and released-client table; enforced in exporter, publish gate, registry/CLI/eval, and tests. |
| 2026-12-26 | C3, C6 | policy/2, `barlo-safetensors-v2`, `candle-policy-v2` | Added config-driven policy v2 with HL-Gauss value head and client 1.2.0 support; first model `antezero-16m`. |
| 2026-12-26 | C2, C5, C6 | actions v2, env v2, `barlo-safetensors-v3` | Added hand-reorder contract (append-only `REORDER_HAND`, pinned env patch); assigned format v3. No v3 model published. |
| 2026-12-26 | C1, C2, C3, C5, C6 | `barlo-safetensors-v4`, `entity-policy/1`, `candle-entity-v1` | Added entity-token/factored-op model family support for AnteZero v0.2.0, with client 1.4.0 support and attribution. |
