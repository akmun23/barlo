# Cross-repo contracts

_Last updated: 2026-12-26._

This file is the change log and single-page reference for the six contracts
shared by the three Barlo repos:

| Repo | Role |
|---|---|
| `barlo-internal` (private) | produces training runs, candidates and eval evidence |
| `barlo` (this repo, public) | distributes verified models, CLI, eval tooling, publish pipeline |
| `barlo-client` (public) | desktop app; consumes the signed registry and runs models with Rust/candle |

`docs/ARCHITECTURE.md` remains the deep technical reference. This file records
the contract boundaries and their current versions.

## Rule

**Any change to one of these contracts requires bumping its version in this
file and coordinating `barlo-internal` and `barlo-client` before merging.**

- Producers and consumers must understand the new version before an artifact
  relying on it is published. In practice: land support in the producer and
  the consumer first, then publish/switch the contract.
- Update the version stamp in code/config as well as the table below (for
  example `OBS_SCHEMA_VERSION`, `SUPPORTED_REGISTRY_VERSION`,
  `SUPPORTED_MODEL_FORMAT`, or the pinned simulator commit).
- Add a row to the change log at the bottom with the date, contract, old → new
  version, reason, and the coordinating commits/PRs.
- Never change the registry trust root without shipping a client that trusts
  the new key; older clients reject the new signature.
- Backward-compatible additions still get a version entry (a minor bump, e.g.
  v1 → v1.1); breaking or semantic changes are a major bump.

## Model/client compatibility protocol (non-negotiable)

The red line: **a client must never run a model whose contract it does not
fully understand, and a model must never silently receive a different
observation/action/environment than it was trained on.** A faulty or
misleading recommendation is worse than a clear "update required" message.

### Compatibility matrix

| Client vs model | Rule |
|---|---|
| **Old client + new model** | Cannot be made reliably forward-compatible for new required inputs, new actions, or changed legality/semantics. The old client must **reject the model before download/load** and show an update prompt. |
| **New client + old model** | Must either run it through the old declared schema/encoder/simulator/decoder (versioned backward support, parity-tested) or explicitly refuse it. Never reinterpret an old model under new semantics. |
| **Same schema, new config** | Allowed only when the client is config-driven for that `arch` (e.g. smaller `d_model`/`layers`/`heads`), validates all tensor shapes/config, and parity tests cover the variant. |
| **New obs/action/env schema or architecture** | Contract bump + new/updated model manifest + client support released **first**; old clients gate via already-shipped checks; only then publish the model. |

### How old clients are protected

Clients shipped today already enforce two gates from the registry entry:
`format == "barlo-safetensors-v1"` and `min_client_version <= CLIENT_VERSION`
(plus `model.json` manifest/hash checks and fixed observation/action sizes).
New manifest fields are ignored by old clients. Therefore:

- **Any incompatible model must fail an already-shipped gate**: use a new
  `format` value and/or set `min_client_version` above every previously
  released client. Never rely only on a new manifest field that old clients
  ignore.
- The registry/UI must not auto-select or auto-activate an incompatible model;
  keep the last cached compatible revision usable and tell the user to update.
- New clients must validate the full manifest before inference: supported
  format/arch/runtime/schemas/features, tensor names/shapes/dtypes,
  observation length/layout, action count/names/mask length, and decoder
  agreement. Unknown action ID or mismatched length = hard error, never a
  fallback mapping or padding/truncation.
- Raw game dumps may gain fields freely: the client's model-specific encoder
  builds exactly the model's declared observation schema. Extra raw data is
  fine; extra/truncated model input tensors are not.

### What must be versioned when

- **Observation layout / features / encoding** (e.g. add
  `last_tarot_planet` for The Fool, `deck_stats` 8,282 → 8,488, stone-card
  masking, client-side observation parsing): bump C1 `obs_schema`, update the
  simulator/observation encoder + client decoder, retrain/export models
  against it. A model needs the exact schema it was trained with.
- **Action IDs / names / card-picker protocol** (e.g. if `SKIP_PACK` were not
  already present): bump C2 `action_schema`. Action IDs are append-only and
  never renumbered; old clients reject schemas whose action set they don't
  know.
- **Legality/phase/environment semantics** (e.g. using tarot/planet cards at
  cash-out before the shop, changed pack behavior, skip mechanics): bump the
  simulator/env contract C5/C1/C2 as applicable, not just the model. An
  existing action ID becoming legal in a new phase is still an env-schema
  change. Retrain/export models for the new env version; old clients cannot
  play the new rules and must reject.
- **Checkpoint architecture/runtime** (e.g. smaller transformer, new encoder,
  stateful/memory model): bump C3/`arch`/`arch_version`/`runtime` as needed;
  manifest declares input/output/state tensor contract; client validates and
  dispatches by arch. A stateful model (e.g. Amber Acorn memory) must declare
  its state I/O and reset semantics; the client must pass/reset it explicitly.
- **Optional features** (model works without them): only allowed when the
  current schema already has an explicit missing/zero representation the old
  client writes, and the model was trained to handle absence. Otherwise the
  feature is required and gates the model. Never make a model treat garbage or
  silently dropped data as valid input.

### Formal manifest/registry fields

`model.json` (and mirrored/validated by the registry entry and publish
pipeline) carries a declarative `contract` block in addition to `format`,
`min_client_version`, `config` and the full `tensors` manifest:

- `format` — packaging/tensor naming and the shipped-client gate; bump on any
  breaking model-contract change (e.g. `barlo-safetensors-v2`),
- `min_client_version` — minimum released `barlo-client` version; must be in
  the released-client compatibility table below,
- `contract`:
  - `obs_schema`, `action_schema`, `env_schema` — schema version strings,
  - `sim_commit` — pinned simulator commit the model was trained/evaluated on,
  - `arch: {"id", "version"}` — architecture family and version,
  - `runtime` — inference runtime contract (e.g. `candle-policy-v1`),
  - `state` — state contract (`{"kind": "stateless"}` or explicit state I/O/reset),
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

Example `model.json` (new exports):

```json
{
  "format": "barlo-safetensors-v1",
  "min_client_version": "0.1.0",
  "contract": {
    "obs_schema": "barlo-obs-v1",
    "action_schema": "barlo-actions-v1",
    "env_schema": "barlo-env-v1",
    "sim_commit": "4475dadcdebca50653143f1a6d8185f82c69ddc3",
    "arch": {"id": "policy", "version": 1},
    "runtime": "candle-policy-v1",
    "state": {"kind": "stateless"},
    "required_features": [],
    "optional_features": []
  },
  "arch": "policy",
  "config": {"arch": "policy", "d_model": 384, "layers": 8, "heads": 12, "deck_emb": true, "value_bins": 0, "value_range": [-2.0, 78.0]},
  "source": {"file": "barlo_green/model.pt", "sha256": "…", "bytes": 65704913},
  "safetensors": {"file": "model.safetensors", "sha256": "…", "bytes": 65672880},
  "tensors": {"readout": {"shape": [384], "dtype": "float32"}},
  "model_id": "barlo-green"
}
```

Registry entries mirror the same `contract` object plus `format` and
`min_client_version`; the publish pipeline validates the exported manifest and
writes these fields from the manifest (never hand-typed). The legacy top-level
`arch` string in `model.json` is retained for v1 compatibility; `contract.arch`
is authoritative.

**Legacy v1 manifests/entries** published before this block existed
(`format: "barlo-safetensors-v1"` with no `contract`) normalize to the v1
baseline contract above. Any format other than `barlo-safetensors-v1` MUST
carry an explicit, valid `contract` block. `barlo-safetensors-v1` only accepts
the baseline contract; a changed schema/arch/feature MUST bump `format` (and
normally `min_client_version`).

**Format v2 / policy v2 (2026-12-26):** `format: "barlo-safetensors-v2"`,
`arch: {"id": "policy", "version": 2}`, runtime `candle-policy-v2`. Policy v2
is the config-driven same-family policy: `d_model`, `layers`, `heads`,
`deck_emb=true`, `value_bins` (0 = scalar, >0 = HL-Gauss categorical) and
`value_range` are validated from the manifest and the full tensor list must
match (`v.2.weight` shape `[max(1, value_bins), d_model]`, padding only for
legacy checkpoints is handled by the exporter). Policy v1 remains frozen to
the baseline config above. Shipped v1 clients reject format v2 before
download via the format/min-client-version gates.

**Format v3 / hand reorder (2026-12-26, unreleased):** `format: "barlo-safetensors-v3"`
has the v1 baseline values except `action_schema: barlo-actions-v2` (C2, 153
actions / 33 selection verbs, append-only `REORDER_HAND`) and
`env_schema: barlo-env-v2` (C5, pinned AnteZero commit + hand-reorder patch).
It requires source provenance (`env_schema`, `env_patch_sha256`) and rejects
non-matching selection-verb/glob-head shapes. No v3 model is published until a
compatible client release exists. (The original PR used format v2; v2 is
reserved here for policy v2/AnteZero-16M, so hand reorder uses v3.)

| `format` | obs | action | env | arch | runtime |
|---|---|---|---|---|---|
| `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` |
| `barlo-safetensors-v2` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/2` | `candle-policy-v2` |
| `barlo-safetensors-v3` | `barlo-obs-v1` | `barlo-actions-v2` | `barlo-env-v2` | `policy/1` | `candle-policy-v1` |
| `barlo-safetensors-v4` | `barlo-obs-entity-v1` | `barlo-actions-factored-v1` | `barlo-env-entity-v1` | `entity-policy/1` | `candle-entity-v1` |

**Format v4 / entity-policy (2026-12-26):** `format: "barlo-safetensors-v4"`,
`arch: {"id": "entity-policy", "version": 1}`, runtime `candle-entity-v1`,
`obs_schema: barlo-obs-entity-v1`, `action_schema: barlo-actions-factored-v1`,
`env_schema: barlo-env-entity-v1`. Supports the entity-token observation and
factored op/card/destination action family used by third-party AnteZero v0.2.0
models. Config/options and full tensor shapes are validated by the client and
publisher. First published model: community `antezero-v020` by namecallfilter
(format conversion of the upstream MIT release; separate from Barlo-trained
models).

**Format v5 / successor (unreleased, local qualification only).**
`barlo-safetensors-v5` requires `successor/1`, `candle-successor-v1`,
`barlo-obs-successor-v1`, `barlo-actions-successor-v1` and
`barlo-env-successor-v1` at sim commit `14558ea4d05e44e9d2446eaf372495b184651cd1`.
No released client supports it. Exports must explicitly specify this
environment. A release will require a future minimum above 1.4.1. For local qualification only,
the unreleased working tree accepts the exact build marker
`--min-client-version 1.4.1+successor.1` with v5. This is a separate format
gate checked literally, never inferred from SemVer ordering. Released 1.4.1
does not support it. Publication and registry installation remain blocked.

- The checkpoint config describes the flat policy backbone (deck embedding,
  64 bins over [-2,42]). The manifest arch is successor. All tensors are
  float32. Required features in order are `computed-v1`, `public-context-673-v1`,
  `order-proposals-v1`, `ordered-prefix-v1`, `pointer-facts-v1`. None are optional.
- Carry the checkpoint's `successor_contract` receipt verbatim. Pin
  `research-ordered-public-resource-v7` by SHA-256 of sorted compact JSON
  excluding only native, action_table_sha and actor_code_sha (build provenance).
  See SUCCESSOR_SCHEMA_SHA256 in contracts.py. This binds action and selector
  names in order, zones, Fool mapping, modified-copy deck encoding and context.
- Use this simulator's flat 8282 + 44, 153 actions, 33 selection specs,
  32 hand words, face-down masking on and reorder pruning off. Add 34 global
  columns, 78 × 4 items, 64 play masks with two values each, 12 order proposals
  (24 picks, six features, validity, selector and mask). Pointer steps have
  24 slots plus STOP, ten computed and seven order features per option.
- State `public-run-v1` starts with a witnessed new run, advances once per
  observed transition and resets at run end. Restore only with exact continuity.
  Context order is tags 96, history 48, seen discard 53, availability 3,
  copy history 50, Joker memory 151, hidden marks 257 and resources 15.
  Preserve native unknown flags and canonicalize positive relations to first
  shown slot for encoding. Refuse missing tags/history/discard, unavailable
  Joker memory, unsupported hidden marks and zone overflow before previews.

### Public voucher paging (research only, `public-voucher-pages-v1`)

This opt-in native adapter changes decision coverage. Record the adapter version
(`antezero_sim.VOUCHER_PAGING_VERSION`) and native build hash separately from
the frozen checkpoint schema. Do not mix results with single-view runs. No
released client supports this adapter. Publication requires a new gated
contract, client support and parity qualification first.

- Construct `BalatroCoreVecEnv(..., voucher_paging=True, record=True)`.
  Live counts report all visible offers. For counts above four, call
  `pages = env.voucher_pages(lane)` and
  `views = env.voucher_views(lane, obs, sel, masks, specs, hctx)` using the
  standard arrays with leading dimension `len(pages)`. A closed or empty
  shop gives `[[]]`. Each original index occurs once in shop order.
- Run the existing `public_contexts_into` and `computed` on the read-only
  views with page numbers as lanes. Counts, voucher rows, masks and item
  previews correspond to that page. Other game state is complete. Evaluate
  every page together as one decision. Live output alone shows page zero.
- On the live vector pass `voucher_indices=` to `step_active`,
  `step_active_flags` or `step_all` as contiguous int32 per lane. Use -1 for
  ordinary actions. For `REDEEM_s` supply `pages[page][s]` with no picks.
  Multi-page redemption requires this mapping even on page zero. Invalid
  choices follow normal illegal-step semantics. Refresh maps after each step.
  Native action and tape indices are u8, so more than 256 offers remain
  unsupported. The default single-view mode still rejects more than four.
- Other limits stay strict for hand (24), jokers (20), consumables (10),
  shop cards (8), boosters (4), pack cards (8), unseen pool (120) and held
  tags (12). Double tags can accumulate beyond twelve. Aggregate tag counts
  cannot recover their ordered rows. Future independent zones could use
  ordered index pages with shared full-state context and explicit coverage
  checks across simultaneous overflows. Hands and joker permutations need a
  joint selection contract because a legal choice can span pages.

**Released-client compatibility table** (mirrored in
`src/barlo/models/contracts.py`; update with every client release):

| client | formats | obs | action | env | arch | runtime | state | features |
|---|---|---|---|---|---|---|---|---|
| `0.1.0` | `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` | `stateless` | `[]` |
| `1.1.0` | `barlo-safetensors-v1` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1` | `candle-policy-v1` | `stateless` | `[]` |
| `1.2.0` | `barlo-safetensors-v1`, `barlo-safetensors-v2` | `barlo-obs-v1` | `barlo-actions-v1` | `barlo-env-v1` | `policy/1`, `policy/2` | `candle-policy-v1`, `candle-policy-v2` | `stateless` | `[]` |
| `1.3.0` | `barlo-safetensors-v1`, `barlo-safetensors-v2`, `barlo-safetensors-v3` | `barlo-obs-v1` | `barlo-actions-v1`, `barlo-actions-v2` | `barlo-env-v1`, `barlo-env-v2` | `policy/1`, `policy/2` | `candle-policy-v1`, `candle-policy-v2` | `stateless` | `[]` |
| `1.4.0` | v1, v2, v3, `barlo-safetensors-v4` | `barlo-obs-v1`, `barlo-obs-entity-v1` | `barlo-actions-v1`, `barlo-actions-v2`, `barlo-actions-factored-v1` | `barlo-env-v1`, `barlo-env-v2`, `barlo-env-entity-v1` | `policy/1`, `policy/2`, `entity-policy/1` | `candle-policy-v1`, `candle-policy-v2`, `candle-entity-v1` | `stateless` | `[]` |

The publish pipeline refuses a model unless `min_client_version` is a released
client in this table and that client supports the model's format, schemas,
sim commit, arch, runtime, state and required/optional features. For any
non-baseline contract, the model must fail an already-shipped gate: either use
a format not supported by old clients (e.g. `barlo-safetensors-v2`) or set
`min_client_version` strictly above every released client that supports
`barlo-safetensors-v1`. Never rely only on new `contract` fields.

The client advertises its supported formats/architectures/schemas/features,
filters incompatible models before download, and dispatches by these fields.
`model.json` is a declarative contract/routing manifest, not executable code.

### Release order and verification (mandatory)

1. Bump the contract in this file and the code/config version stamps.
2. Producer (`barlo-internal`): implement sim/obs/action/reward changes in a
   named worktree/wheel (never edit installed wheels in place), train and
   export with the complete manifest; record schema + simulator commit with
   every eval result. Never compare win rates across schema versions.
3. Consumer (`barlo-client`): land support for the new contract first. Include
   fail-closed validation, clear unsupported/update messages, versioned
   old-schema support or explicit refusal, and tests for both directions
   (old client rejects new model; new client runs/refuses old model
   correctly). Golden parity fixtures are required per architecture **and**
   schema.
4. Publish pipeline (`barlo`): validate manifest schema/arch/tensor shapes,
   supported client matrix, `min_client_version`/format gate; refuse to
   publish a model requiring an unreleased client. Publish client release
   **before** the model/registry change; keep old HF revisions immutable.
5. Post-publish: verify old-client rejection (or compatibility) and new-client
   old-model behavior, plus normal fresh-download/parity/eval gates.
6. Eval/play/training tooling: use manifest-driven model adapters and the
   matching env/schema version; keep architecture-specific constants out of
   shared eval scripts. Internal and public eval results must carry obs/action/
   env schema + sim commit so incompatible panels are never mixed.

This follows standard model-serving practice: versioned input/output/schema
contracts, capability negotiation, fail-closed serving, N-1 backward support
where feasible, no attempted forward compatibility for semantic changes,
signed artifacts and release-order gating. Reference incident examples:
`last_tarot_planet` (obs v2), a hypothetical new `SKIP_PACK` action (action
v2), and cash-out tarot/planet plays (env/legality v2) — none may be shipped
as a mere "new model" drop.

## Summary

| # | Contract | Current version | Primary definition |
|---|---|---|---|
| C1 | Observation schema | **v1** — 8,282 floats in 18 groups (+ 44-float selection vector) | upstream commit `4475dadcdebca50653143f1a6d8185f82c69ddc3`, `sim/src/balatro/obs.rs`; `docs/ARCHITECTURE.md` §Observation |
| C2 | Action space | **v1** — 152 discrete ids + autoregressive card picker; **v2** (unreleased) — v1 + `REORDER_HAND` | upstream commit `4475dadc…`, `agent/src/antezero_agent/env.py` + `models/policy.py`; `docs/ARCHITECTURE.md` §Actions |
| C3 | Checkpoint / architecture | **v1** — `d384`, 8 layers, 12 heads, scalar value head; **v2** — config-driven policy incl. HL-Gauss value head | upstream `Policy` config; `models/<name>/config.json`; `docs/ARCHITECTURE.md` §Policy |
| C4 | Registry schema + trust root | **JSON `version: 1`** (contract rev **v1.1** with optional client fields + `contract` block); Minisign prehashed signature | `models/registry.json`, `models/registry.json.{minisig,pub}`, `src/barlo/models/{contracts,registry,publishing,signing}.py` |
| C5 | Simulator version | **v1** — pinned commit **`4475dadcdebca50653143f1a6d8185f82c69ddc3`**; **v2** (unreleased) — commit + `patches/antezero-env-v2.patch` | `scripts/bootstrap.py` (`UPSTREAM_COMMIT`), `docs/ARCHITECTURE.md` §Simulator, `docs/REPRODUCING.md` |
| C6 | Model artifact format | **v1** — `barlo-safetensors-v1`; **v2** — `barlo-safetensors-v2` policy v2/HL-Gauss; **v3** — `barlo-safetensors-v3` unreleased hand reorder; **v4** entity; **v5** unreleased successor | `scripts/export_inference.py`, `src/barlo/models/publishing.py`, `models/README.md` |

## C1 — Observation schema (v1)

- **Current size:** 8,282 floats in 18 groups from
  `antezero_sim.balatro_obs_layout()`, plus a separate 44-float selection
  vector (`SEL_F = 8 + 12 + 24`) appended for the policy input (8,326 floats
  total). Face-down cards are masked (`obs_hide_face_down: true`).
- **Defined in:** upstream AnteZero `sim/src/balatro/obs.rs` (`OBS_GROUPS`,
  `OBS_SIZE = 8282`); Python accessor `antezero_sim.balatro_obs_layout()`;
  upstream wrapper `antezero_agent.env.BalatroEnv`; deep docs in
  `docs/ARCHITECTURE.md` §Observation; readable decoder
  `src/barlo/play/decoder.py` and card/selection feature names in
  `src/barlo/play/ids.json` / `docs/ARCHITECTURE.md`.
- **Consumers:** `barlo-internal` training and eval; `barlo` CLI/decoder/eval;
  `barlo-client` inference (`crates/barlo-core/src/inference/observe.rs`,
  `vendor/antezero-sim/src/balatro/obs.rs`).
- **Pending change (not shipped):** the `deck_stats` experiment adds one group
  (+206 floats), taking the observation from 8,282 to **8,488** floats. It must
  not ship without bumping this contract to v2, updating the simulator pin and
  client vendored copy, and retraining/exporting models against the new schema.

| offset | group | rows × cols | floats | contents |
|---:|---|---:|---:|---|
| 0 | `scalars` | 1 × 48 | 48 | phase one-hot (10), ante, round, dollars, hands/discards left, round chips, blind chips, blind id, is_boss, disabled, hand/joker/consumable limits, reroll cost, interest cap, deck sizes, skips, hands played, etc. |
| 48 | `hand_levels` | 12 × 5 | 60 | level, chips, mult, times played, visible, for each of the 12 poker hands |
| 108 | `hand` | 24 × 39 | 936 | cards in hand |
| 1044 | `jokers` | 20 × 39 | 780 | owned jokers |
| 1824 | `consumables` | 10 × 39 | 390 | owned consumables |
| 2214 | `shop` | 8 × 39 | 312 | shop cards |
| 2526 | `vouchers` | 4 × 39 | 156 | shop vouchers |
| 2682 | `boosters` | 4 × 39 | 156 | shop booster packs |
| 2838 | `pack` | 8 × 39 | 312 | cards offered by an open pack |
| 3150 | `deck` | 120 × 39 | 4,680 | sorted remaining deck (histograms also in the `scalars` tail) |
| 7830 | `tags` | 12 × 2 | 24 | owned tags: tag id (+1) and orbital hand order (0 if none) |
| 7854 | `counts` | 1 × 10 | 10 | counts of hand/jokers/consumables/shop/vouchers/boosters/pack/deck/tags/discard |
| 7864 | `blind_tags` | 1 × 3 | 3 | Small/Big skip tag ids (+1) and boss blind id (+1) during blind select |
| 7867 | `stickers` | 1 × 150 | 150 | reserved (RLBalatro joker-sticker curriculum); always 0 in this env |
| 8017 | `hand_target` | 1 × 14 | 14 | reserved (RLBalatro poker-hand target curriculum); always 0 |
| 8031 | `bounty` | 1 × 19 | 19 | reserved (RLBalatro card-kind bounty curriculum); always 0 |
| 8050 | `target` | 1 × 153 | 153 | reserved (RLBalatro target-joker curriculum); always 0 |
| 8203 | `round_ctx` | 1 × 79 | 79 | last hand score (log) and breakdown, hands played/forbidden, blind chips/dollars, 32 voucher flags, `best_score` (only in `reward_mode=best_score`) |
| | **total** | | **8,282** | |

Each entity row has 39 features (see `docs/ARCHITECTURE.md` §Observation).
Columns 20 (`stickered`) and 21 (target joker) and scalar 25 (selected) are 0
because no card is ever selected outside the selection vector; scalar 32 (play
blocked) is only set between draw events; scalar 46 (inflation) only exists in
challenges, which are not simulated.

## C2 — Action space (v1)

- **Defined in:** upstream AnteZero
  `agent/src/antezero_agent/env.py` (`ACTIONS`, `SEL_VERBS`,
  `PLAY_HAND_ACTIONS`, `HAND_INDEX`) and `models/policy.py`; deep description
  in `docs/ARCHITECTURE.md` §Actions; client mirror in
  `barlo-client/crates/barlo-core/src/inference/actions.rs`
  (`N_ACTIONS = 152`) and `observe.rs`.
- **Shape:** 152 discrete action ids plus an autoregressive card picker (up to
  5 cards and a stop token) for the 32 selection verbs.
  - `0–7`: `PLAY`, `DISCARD`, `SELECT_BLIND`, `SKIP_BLIND`, `REROLL_BOSS`,
    `CASH_OUT`, `END_SHOP`, `REROLL`.
  - `8–40`: `BUY_0..7`, `BUY_USE_0..7`, `REDEEM_0..3`, `OPEN_0..3`,
    `PICK_0..7`, `SKIP_PACK`.
  - `41–80`: `SELL_JOKER_0..19`, `SELL_CONS_0..9`, `USE_CONS_0..9`.
  - `81–139`: legacy ids, never legal in this layout.
  - `140`: `REORDER_JOKERS`; `141–151`: `PLAY_<POKER HAND>` for the 11
    non-High-Card hands.
- **Selection verbs:** `PLAY`, `DISCARD`, `USE_CONS_i`, `PICK_i`,
  `REORDER_JOKERS`, `PLAY_<HAND>`. For each, the environment supplies
  `(min picks, max picks, eligible first-card mask)` plus a 32-value hand
  context (`HS_CTX`) and the 44-value selection context.

## C3 — Checkpoint / architecture (v1)

- **Defined in:** upstream AnteZero `agent/src/antezero_agent/models/policy.py`
  (`Policy`), the `config` object embedded in every checkpoint, per-model
  `models/<name>/config.json` (training recipe; the architecture fields are
  also in `config` inside `model.pt`/`model.json`), and `docs/ARCHITECTURE.md`
  §Policy.
- **Required architecture fields:**
  - `arch: "policy"`, `d_model: 384`, `layers: 8`, `heads: 12`,
    `deck_emb: true` (kept via `all_stakes: true`),
  - scalar value head: `value_bins: 0`, `value_range: [-2.0, 78.0]`,
  - 16.41M parameters; factored action heads over 152 actions and the card
    picker over hand tokens + selection context.
- **Checkpoint contract:** `torch.load(path, weights_only=True)` returns
  `{"model": state_dict, "config": model_config}`. Tensor names and shapes are
  the contract shared with the client; exported `model.json` records the
  tensor manifest. Published Barlo weights have the `glob_ctx` weight padded
  from 78 to 79 columns (required by the master `Policy`; the extra feature is
  0 outside `reward_mode=best_score`).
- **Change impact:** changing any field or tensor shape requires a new
  architecture contract version, retraining/exporting affected models, a new
  registry entry, and a client release that can load it (bump
  `min_client_version`).

## C4 — Registry schema and trust root (contract v1.1; JSON `version: 1`)

- **Defined in:** `models/registry.json` (schema), `models/registry.json.pub`
  (trust root public key, key id `DA4725335E13EDCE`, Minisign base64
  `RWTaRyUzXhPtzo10xwI4rVLjFG6iaodlQCLgchyuT4fXRDUa7OVNB6X7`),
  `models/registry.json.minisig` (signature), `src/barlo/models/registry.py`,
  `src/barlo/models/publishing.py`, `src/barlo/models/signing.py`,
  `scripts/publish_model.py`, `scripts/sign_registry.py`,
  `scripts/gen_registry_key.py`, and `docs/ARCHITECTURE.md` §Registry
  integrity. Client implementation:
  `barlo-client/crates/barlo-core/src/models/registry.rs`
  (`SUPPORTED_REGISTRY_VERSION = 1`).
- **Top-level schema:** `{ "version": 1, "hf_repo": "nickzltk/barlo",
  "models": { "<id>": {...} } }`. Clients reject `version == 0` or
  `version > 1`; a newer schema version requires a client release.
- **Entry fields (v1 core):** `display_name`, `description`, `file`
  (`barlo_<name>/model.pt`), `revision` (HF commit SHA), `sha256`, `bytes`,
  `decks`, `stakes`, `role`, `card`, `config`, `metrics`, `headline`, optional
  `hf_repo`.
- **Entry fields (v1.1, additive optional):** `safetensors_file`,
  `safetensors_sha256`, `safetensors_bytes`, `model_json_file`,
  `model_json_sha256`, `model_json_bytes`, `format`,
  `min_client_version`, `contract` (the compatibility block defined in
  §Model/client compatibility protocol). Old v1 entries without these remain
  parseable by the Python loader but are unavailable in `barlo-client`.
- **Signature/trust:**
  - `registry.json.minisig` is a Minisign prehashed Ed25519 signature over the
    exact bytes of `models/registry.json` (trusted comment format
    `timestamp:<unix>\tfile:registry.json\tprehashed`).
  - Clients verify the signature against the public key embedded in the
    binary **before parsing** (including cached offline/304 copies), then
    validate the schema (64-hex hashes, safe revisions/paths, required v1.1
    fields).
  - Every registry edit must be paired with a re-signed `registry.json.minisig`
    or clients refuse the update. The private key is held in the GitHub secret
    `BARLO_REGISTRY_SIGNING_KEY` with an owner-held offline backup; rotation
    requires updating `models/registry.json.pub` **and** shipping a new
    `barlo-client` with the new trust root.
- **Downloads:** commit-pinned URLs
  `https://huggingface.co/<hf_repo>/resolve/<revision>/<path>`, fetched with
  exact bytes + SHA-256 verification for both `model.safetensors` and
  `model.json` before an atomic ready marker is accepted.

## C5 — Simulator version (pinned upstream commit)

- **Pinned commit:** `4475dadcdebca50653143f1a6d8185f82c69ddc3` from
  <https://github.com/namecallfilter/antezero> (MIT), matching Balatro
  v1.0.1o.
- **Defined in:** `scripts/bootstrap.py` (`UPSTREAM_URL`, `UPSTREAM_COMMIT`;
  also installed wheel selection), `docs/ARCHITECTURE.md` §Simulator,
  `docs/REPRODUCING.md`. Prebuilt simulator wheels are built by
  `.github/workflows/wheels.yml` from this commit and published to the
  `sim-wheels` GitHub release with `SHA256SUMS.txt`.
- **Consumers:** `barlo-internal` training/eval, `barlo` CLI/eval/play,
  `barlo-client` vendored simulator (`barlo-client/vendor/antezero-sim`).
- **Change impact:** bumping the pin requires updating bootstrap/docs, building
  and publishing matching wheels, syncing the client vendored copy, re-running
  eval evidence, and recording the change here. Never modify the installed
  simulator in place (internal rule: changes use a named worktree + archived
  wheel).
- **Candidate corrected simulator (2026-12-26, UNRELEASED):** barlo-internal
  has vendored upstream `sim/` at `99512d0` and implemented twelve
  public-information fixes (debuffed Smeared/Pareidolia, hidden hand-rule
  jokers/Four Fingers/Shortcut, hidden Joker/Stone/Vampire previews, unseen
  vouchers, reset/redeal/reorder snapshot state, hidden Idol/Mail-In/Ancient/
  Castle target determinization, boss preview joker aging and Verdant Leaf
  sell previews). Observation length (8,282) and action IDs are unchanged, but
  observation values/masks, preview/determinization and replay semantics
  change, so this is **not** compatible with `barlo-obs-v1`/`barlo-env-v1`/`v2`.
  It requires its own `obs_schema`, `env_schema`, `sim_commit` (barlo-internal
  fix commit + wheel hash), a new model `format`/`min_client_version`, and
  released client support before any model trained on it can be published.
  The pinned `4475dad` simulator and old wheels stay frozen for reproducing
  and running existing published models. Internal experiments must record the
  schema tuple in every eval result/`run.json` and never compare win rates
  across old/fixed simulator schemas.
- **Round-local public-world estimator (2027-01-01, UNRELEASED):**
  estimates hidden card appearances from public inventory, current rank/suit
  evidence and observable changes. Equal primary-sort ties use a bounded
  exchangeable model; it does not reconstruct every possible original-suit or
  physical birth association. After a hidden change, unknown identity is not
  evidence. Known played marks and publicly witnessed Stone fronts are retained;
  unobservable fronts remain estimated. Exact terminal replay means the physical
  simulation under a sampled world, not an exact posterior on every unseen
  detail. The label pipeline records visible/estimated classes and order evidence
  separately. Qualify a distinct native hash and coordinate client/schema support
  before publication. Released pins and wheels are unchanged.

## C6 — Model artifact format (v1, `barlo-safetensors-v1`)

- **Defined in:** `scripts/export_inference.py` (`FORMAT =
  "barlo-safetensors-v1"`), `src/barlo/models/publishing.py`
  (`SAFETENSORS_FORMAT`, `validate_export`, `build_registry_entry`),
  `models/README.md` §Registry v1.1 fields, `docs/ARCHITECTURE.md` §Client
  export and model publishing. Client constant:
  `barlo-client/crates/barlo-core/src/models/registry.rs`
  (`SUPPORTED_MODEL_FORMAT = "barlo-safetensors-v1"`).
- **Artifacts per model revision** (HF `nickzltk/barlo`, under
  `barlo_<name>/`):
  - `model.pt` — torch checkpoint for Python users
    (`{"model": state_dict, "config": model_config}`, loaded with
    `weights_only=True`).
  - `model.safetensors` — float32 tensors with exact torch state-dict names.
  - `model.json` — manifest with `format: "barlo-safetensors-v1"`, `model_id`,
    `arch`, `config` (including `value_range`), `source` (`.pt` file name,
    sha256, bytes), `safetensors` (file, sha256, bytes), and `tensors`
    (name → `{shape, dtype}`). The client caps `model.json` at 2 MiB and checks
    its format, config object and `safetensors` hash/bytes against the
    downloaded weights.
- **Registry linkage:** `safetensors_file/sha256/bytes`,
  `model_json_file/sha256/bytes`, `format`, `min_client_version`, `contract`;
  hashes are computed from the exported bytes (never hand-typed), the
  manifest/tensor list and released-client compatibility are validated, and
  files are verified against the HF tree API before the registry is updated
  and signed.
- **Change impact:** any change to file names, manifest fields, tensor
  naming/dtypes, or the format string requires a new format version string,
  exporter + publish-pipeline updates, a client release supporting it, and a
  bump of `min_client_version` for models using it.

## Change log

| Date | Contract | Version | Change | Coordinating commits/notes |
|---|---|---|---|---|
| 2026-12-22 | C1–C6 | baseline | Initial canonical `CONTRACTS.md` capturing the current six contracts (T5). | `barlo` T5 commit; internal pinned sim `4475dadc…`. |
| 2026-12-22 | C1–C6 | protocol | Added the non-negotiable model/client compatibility protocol (strict schema/arch gating, fail-closed validation, release ordering, future manifest fields). | Docs-only; no schema/runtime change yet. |
| 2026-12-22 | C1–C6 | protocol v1 baseline | Froze v1 contract identifiers (`barlo-obs-v1`, `barlo-actions-v1`, `barlo-env-v1`, `policy/1`, `candle-policy-v1`), the manifest/registry `contract` block, legacy v1 normalization and the released-client compatibility table; enforced in exporter, publish gate, registry/CLI/eval and tests. | `barlo` compatibility-enforcement commit; no model contract or weight change. |
| 2026-12-26 | C3, C6 | policy/2, `barlo-safetensors-v2`, `candle-policy-v2` | Added config-driven policy v2 with HL-Gauss categorical value head (`value_bins`/`value_range`), explicit contract block parsing, and client v1.2.0 support; first published model is community `antezero-16m` from happyPydog (format conversion, attributed). | `barlo-client` v1.2.0; `barlo` exporter/contracts/publisher + signed registry; old v1 clients reject format v2 before download. |
| 2026-12-26 | C2, C5, C6 | actions v2, env v2, `barlo-safetensors-v3` | Added unreleased hand-reorder contract (append-only `REORDER_HAND`, pinned env patch); assigned format v3 to avoid colliding with published policy-v2 format v2. | `barlo` PR #4 adapted; `barlo-client` PR #1 adapted; no v3 model published. |
| 2026-12-26 | C1, C2, C3, C5, C6 | `barlo-safetensors-v4`, `entity-policy/1`, `candle-entity-v1` | Added entity-token/factored-op model family support for third-party AnteZero v0.2.0 (community model by namecallfilter), with `barlo-obs-entity-v1`, `barlo-actions-factored-v1`, `barlo-env-entity-v1`, client 1.4.0, and full attribution/format conversion. Existing flat-policy formats unchanged; old clients reject v4 before download. | `barlo-client` v1.4.0; `barlo` exporter/contracts/registry; community mirror `nickzltk/barlo-client-community@244b68a…`. |
| 2026-12-26 | C1, C5, C6 | candidate fixed simulator (unreleased) | Vendor + fix 12 public-information simulator issues in `barlo-internal/AnteZero-Simulator`; same obs/action lengths but changed obs values/masks, preview/determinization and replay semantics. Needs new obs/env schema ids, sim_commit/wheel hash, format/client support before publish; existing `4475dad` sim remains authoritative for published v1/v2/v3 models. | `barlo-internal` `AnteZero-Simulator/` + `docs/SIM-FIX-PLAN-2026-12-26.md`; no client/model release yet; run metadata fields added to `eval_master_canonical.py`. |
| 2026-12-26 | C1, C2, C3, C5, C6 | v4 → v5 (unreleased) | Ordered successor, public run evidence, computed previews and new simulator semantics. | Coordinated barlo-client working tree, no release or registry entry. |
| 2026-12-31 | C1, C5 | origin-sort-v3 (research only) | Joint public face/played-mark posterior, original-suit and birth-order evidence, visible scoring witnesses, and exact blind-clear-prefix receipts; observation and action dimensions unchanged, semantics differ. Unqualified evidence is withheld. | Internal candidate/native hash and versioned factual/archival receipts required before data generation; no client or registry release. |
| 2027-01-01 | C1, C5, C6 | exchangeable public-world candidate (research only) | Round-local public rank/suit evidence, exchangeable look-alike histories after reshuffle, known Stone/played-mark and visible target evidence retained; estimated card classes and qualified uniform-order evidence reported separately. Native research helper surface changed; no published compatibility or release claimed. | New native hash and full G1 qualification required; model/registry publication still requires coordinated client support and contract versioning. |
| 2027-01-01 | C1, C2, C5 | public-voucher-pages-v1 (research only) | Opt-in full public voucher coverage with four slots per view and original-index redemption. | Requires separate qualification and client gating. Published formats and pins unchanged. |
