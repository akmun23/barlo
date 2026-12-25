# Architecture

Barlo is a policy network over a structured game-state observation produced by
the pinned upstream AnteZero simulator. Nothing in the environment is hidden
from the player-facing rules: face-down cards are masked (`obs_hide_face_down:
true`) and the policy plays greedily with no search.

## Simulator

- Upstream: <https://github.com/namecallfilter/antezero> at commit
  `4475dadcdebca50653143f1a6d8185f82c69ddc3` (MIT). It is not vendored; see
  `docs/REPRODUCING.md` for the setup script.
- Simulator matching Balatro v1.0.1o: all 15 regular decks, stakes
  1–8, endless play past ante 8. Challenges are not supported.
- Python API: `antezero_sim.BalatroCoreEnv` (single game) and
  `BalatroCoreVecEnv` (batched). `antezero_agent.env.BalatroEnv` wraps the
  single env with the exact observation/action layout and selection specs.

## Observation (8,282 floats)

Split into 18 named groups (`antezero_sim.balatro_obs_layout()`):

| group | shape | contents |
|---|---|---|
| `scalars` | 48 | phase one-hot (10), ante, round, dollars, hands/discards left, round chips, blind chips, blind id, is_boss, disabled, hand/joker/consumable limits, reroll cost, interest cap, deck sizes, skips, hands played, etc. |
| `hand_levels` | 12 × 5 | level, chips, mult, times played, visible, for the 12 poker hands |
| `hand` | 24 × 39 | cards in hand |
| `jokers` | 20 × 39 | owned jokers |
| `consumables` | 10 × 39 | owned consumables |
| `shop` | 8 × 39 | shop cards |
| `vouchers` | 4 × 39 | shop vouchers |
| `boosters` | 4 × 39 | shop booster packs |
| `pack` | 8 × 39 | cards offered by an open pack |
| `deck` | 120 × 39 | sorted remaining deck (histograms also in `scalars` tail) |
| `tags` | 12 × 2 | owned tags: tag id (+1) and orbital hand order (0 if none) |
| `counts` | 10 | counts of hand/jokers/consumables/shop/vouchers/boosters/pack/deck/tags/discard |
| `blind_tags` | 3 | Small/Big skip tag ids (+1) and boss blind id (+1) during blind select |
| `stickers` | 150 | reserved (RLBalatro joker-sticker curriculum); always 0 |
| `hand_target` | 14 | reserved (RLBalatro poker-hand target curriculum); always 0 |
| `bounty` | 19 | reserved (RLBalatro card-kind bounty curriculum); always 0 |
| `target` | 153 | reserved (RLBalatro target-joker curriculum); always 0 |
| `round_ctx` | 79 | last hand score as log, hands played/forbidden, blind sizes, owned voucher bits, `best_score` |

Each entity row has 39 features: `present, center_id, rank, suit, edition,
seal, debuff, face_down, selected, cost, sell_cost, eternal, perishable,
rental, mult, x_mult, chips, ..., joker_value, joker_count, is_face, suit_*,
has_rank, ...`. `center_id` follows the game's center vocabulary and maps to a
card key via `src/barlo/play/ids.json` (copied from upstream). The selection
vector adds 44 features describing the currently chosen hand cards.

`src/barlo/play/decoder.py` contains a readable decoder for the entity rows
and all groups; the CLI and HTML viewer use it.

## Actions (152 discrete + card picks)

The 152 action ids are (`ACTIONS` in `antezero_agent.env`):

- `0` PLAY, `1` DISCARD, `2` SELECT_BLIND, `3` SKIP_BLIND, `4` REROLL_BOSS,
  `5` CASH_OUT, `6` END_SHOP, `7` REROLL
- `8–15` BUY_0..7, `16–23` BUY_USE_0..7, `24–27` REDEEM_0..3, `28–31`
  OPEN_0..3, `32–39` PICK_0..7, `40` SKIP_PACK
- `41–60` SELL_JOKER_0..19, `61–70` SELL_CONS_0..9, `71–80` USE_CONS_0..9
- `81–139`: legacy ids, never legal in this layout
- `140` REORDER_JOKERS, `141–151` PLAY_<POKER HAND> (Flush Five … Pair)

32 of these are *selection verbs* that take hand cards (`PLAY`, `DISCARD`,
`USE_CONS_i`, `PICK_i`, `REORDER_JOKERS`, `PLAY_<HAND>`). For each verb, the
environment supplies `(min picks, max picks, eligible first-card mask)` plus a
hand-context vector; the learned card picker chooses up to five cards
autoregressively and emits a stop token. `PLAY_<HAND>` lets the policy declare
the poker hand to play, which is how it plays declared-hand effects reliably.

## Policy

`antezero_agent.models.policy.Policy` — entity transformer:

- `d_model=384`, 8 layers, 12 heads, deck + stake embedding rows
  (`deck_emb=True`), scalar value head (`value_bins=0`,
  `value_range=[-2.0, 78.0]`), **16.41M parameters**.
- Factored action heads over the 152 actions and the card picker over hand
  tokens plus selection context.
- Checkpoint format: `torch.load(path, weights_only=True)` returns
  `{"model": state_dict, "config": model_config}` where `model_config` is
  `{"arch": "policy", "d_model": 384, "layers": 8, "heads": 12,
  "deck_emb": true, "value_bins": 0, "value_range": [-2.0, 78.0]}`.
- The upstream Run95 checkpoint has a 78-column `glob_ctx` weight; loading it
  with the master `Policy` zero-pads to 79 columns (the extra feature is 0
  outside `reward_mode=best_score`). Published Barlo weights are already
  padded.

## Client export and model publishing

The desktop client (`barlo-client`) runs the policy with Rust `candle` and
never needs Python or torch at runtime. Published models therefore ship two
artifacts per revision alongside the `.pt` checkpoint on the Hugging Face Hub
repo `nickzltk/barlo`:

- `model.safetensors` — float32 tensors with the exact torch state-dict names.
- `model.json` — manifest with `format: "barlo-safetensors-v1"`,
  `min_client_version`, `contract` (obs/action/env schema, simulator commit,
  arch id/version, runtime, state, required/optional features), legacy
  top-level `arch`, `config` (including `value_range`), `source` (`.pt` file
  name, sha256, bytes), `safetensors` (file, sha256, bytes) and `tensors`
  (name → shape/dtype). The client caps `model.json` at 2 MiB and checks its
  format, config object, contract and `safetensors` hash/bytes against the
  downloaded weights. Exact identifiers and compatibility rules:
  `CONTRACTS.md` §Model/client compatibility protocol and
  `src/barlo/models/contracts.py`.

`scripts/export_inference.py` performs the conversion (requires `torch`,
`numpy`, `safetensors`) and validates the generated manifest/tensor list.
`scripts/publish_model.py` validates the manifest contract, tensor list and
released-client compatibility before uploading both files in one Hugging Face
commit, queries
`https://huggingface.co/api/models/<repo>/tree/<rev>?recursive=true` and
asserts each file's size and content hash (`lfs.oid` for LFS files, git blob
oid for regular files) before generating the registry entry's v1.1 fields
(`safetensors_*`, `model_json_*`, `format`, `min_client_version`, `contract`)
and updating `models/registry.json`. Hashes are only ever computed from the
exported bytes, never typed by hand.

### Registry integrity

`models/registry.json` is signed with a dedicated Ed25519/Minisign prehashed
signature (`models/registry.json.minisig`); the private key is stored only in
the CI secret `BARLO_REGISTRY_SIGNING_KEY` (generated with
`scripts/gen_registry_key.py`, see `models/README.md`). The public key
(`models/registry.json.pub`) is embedded in the client binary as the trust
root. Clients fetch `registry.json` and `registry.json.minisig`, verify the
signature before parsing, schema-validate (version, 64-hex hashes, safe paths,
required v1.1 fields), and re-verify any cached offline/304 copy. Downloads are
restricted to commit-pinned URLs
`https://huggingface.co/<hf_repo>/resolve/<revision>/<path>`, streamed to
`.part` with Range resume, and checked for exact bytes + SHA-256 for both
artifacts before the atomic `.barlo-ready.json` marker is written. Models whose
files do not match the ready marker/registry are refused before selection or
loading.

The publish workflow (`.github/workflows/publish-model.yml`) automates
export → upload → HF tree verification → registry update + signature → registry
PR on `workflow_dispatch` or `model-<id>-v*` tags.

## Training summary

- PPO on `BalatroCoreVecEnv` with the upstream master trainer: 512 envs ×
  64–128 steps, Muon+Adam, reward = blind-clear rewards + `win_log`, gamma 1.0,
  GAE lambda 0.95.
- Barlo General = upstream Run95 checkpoint: 779,878,400 env steps over all
  15 decks at Gold stake.
- Barlo Green = Green/Gold fine-tune of Barlo General: 33M steps, fixed LR
  `1e-5`, Green-only games, then equal-weight soup of the last five checkpoints
  (`u600`–`u1000`).
- Architecture constraint for any continuation: keep `value_bins: 0` and
  `all_stakes: true` (which keeps `deck_emb=True`), otherwise the checkpoint
  config or tensor shapes will not match.

### Faster local PPO training

The published checkpoints' training recipes and the runtime simulator pin remain
unchanged. For new training runs, the compute-only patch at
`scripts/patches/antezero-training-compute.patch` reduces sequence padding,
CPU/GPU synchronization, and rollout-buffer copies. It is tied to the exact
pinned AnteZero revision and verified against per-file hashes.

After normal setup, prepare a separate patched training checkout:

```bash
python scripts/prepare_fast_training.py
```

Run the existing trainer from that checkout's `agent` directory, using the
regular Barlo virtual environment and placing the patched source first on
`PYTHONPATH`. For example (provide the checkpoint and any other overrides
appropriate to the new run):

```bash
BARLO_ROOT="$PWD"
cd .third_party/antezero-fast-training/agent
PYTHONPATH="$PWD/src" "$BARLO_ROOT/.venv-azm/bin/python" -m antezero_agent.train \
    "$BARLO_ROOT/models/barlo_general/train_config.yaml" \
    init_from=/path/to/model.pt num_envs=64 num_steps=64 minibatch_size=4096 \
    microbatch_size=256 buf_device=cpu pinned_gather=true
```

The measured benefit on a 4 GiB RTX 3050 Ti, PyTorch 2.16 / BF16, pinned simulator,
16.4M-parameter policy, and 4,096 decisions per update:

| Change | Baseline | Improved |
|---|---:|---:|
| Larger microbatch (32 → 256), four complete updates | 49.56 s | 29.54 s |
| Length-sorted microbatches, one 4,096-row learning snapshot at microbatch 256 | 3.020 s | 2.502 s |
| Additional rollout-buffer/synchronization changes, native A-B-B-A, median combined update with sorting already enabled | 5.951 s | 5.679 s |
| Additional rollout changes, median rollout component | 3.176 s | 2.908 s |

These are separate benchmarks; do not multiply them or assume 256 beats every
larger batch on other hardware. The 256-row configuration did not exhaust
memory on the tested GPU. Sorting rearranges floating-point accumulation: the
snapshot's gradient relative L2 difference was 0.003964 and post-update
parameter relative L2 difference was 1.224e-6. The native A-B-B-A test passed
both CUDA gather and asynchronous native-buffer lifetime checks, preserved
all sampled actions and episode counts, and produced final parameter relative
L2 disagreement 4.721e-7. The small differences are not evidence of bitwise
identical training or improved gameplay. No observation, action, environment,
model architecture, checkpoint format, or published registry is changed.

### Additional semantics-preserving CPU improvements

The verified training checkout batches the independent TD-error and discount
terms of GAE before its unchanged reverse recurrence. It also caches the
vector observation layout while returning fresh views of the current native
buffer, including after pinned-memory replacement. On one CPU thread,
512 environments × 128 rollout steps reduced GAE from 3.23 ms to 0.99 ms
(median of alternating benchmark repetitions), with bitwise identical
advantages and returns. Observation-view construction fell from roughly
10–12 μs to 2–3 μs per vector step; end-to-end larger-batch wrapper timing
was inconclusive. The additional changes preserve model and optimizer
tensors, training counters and curriculum state over four tiny native PPO
updates on the published simulator wheel. These component measurements are
not a claimed GPU or full-training throughput gain.

CPU FP32 batched `barlo eval` on the exact pinned policy backend now
compacts only unmasked-token linear and normalization work. The original
attention dimensions, masks, parameter names, model format and stock picker
remain unchanged. Single-game, other backends, GPU and gradient-enabled
calls retain the original path.

On CPU FP32 with the released General v2 weights, alternating batches of
348 observations at sizes 16 and 64 reduced measured inference time by
13.3% and 33.5%, respectively, with exact actions, ordered picks and
values. A six-game matched run using the published native wheel preserved
all 1,354 actual decisions and terminal outcomes and took 18.56 s versus
16.47 s. These are local CPU measurements, not guaranteed improvements
on every backend or batch size.

Greedy CPU evaluation also avoids constructing card-pick masks for a batch
when no action needs card selection, and otherwise retains the stock picker
without recording unused training masks. Isolated post-encoder timing for
homogeneous no-selection batches fell roughly 98%; mixed selection batches
were effectively unchanged. The optimization is automatic based on the
actual selected verbs, not a configurable threshold.

Final public `barlo eval` entry-point parity also passed with the published
wheel: three fixed literal games (24.60→20.10 s) and three fixed canonical
games (35.68→27.33 s) reproduced every deterministic report field. These
single paired wall times were measured under concurrent workload, not
isolated throughput benchmarks. All 45 public tests and 126 upstream
agent CPU tests passed with the combined edits.


### Optional native observation cache

The native-only patch reuses exact root card-selection masks during a single
unchanged hand state, and reuses the sorted deck observation rows when every
input to their encoding and order is identical. The cache key includes the
card's observable properties, the boss/joker-dependent feature context and
whether face-down cards are hidden. The original sorting, legality, scoring,
RNG, observation dimensions and action protocol are unchanged.

The published wheel and simulator pin remain unchanged. After normal setup,
prepare and build the optional cache variant in its own checkout (requires
Rust and `maturin`). Never
overwrite the installed wheel or use it as publication evidence.

```bash
BARLO_ROOT="$PWD"
.venv-azm/bin/python scripts/prepare_fast_training.py --native-cache
CACHE="$BARLO_ROOT/.third_party/antezero-native-cache"
maturin build --release --manifest-path "$CACHE/sim/py/Cargo.toml" --out "$CACHE/wheel"
.venv-azm/bin/python -m zipfile -e "$CACHE"/wheel/*.whl "$CACHE/site"
```

Prepend `$CACHE/site` to `PYTHONPATH` for local tests or runs; omit it to use
the released stock wheel. The preparation helper verifies the patch digest,
before/after source hashes and exact changed-file set. The native cache
regression tests check both cache hits and invalidation under card,
visibility and Joker context changes. For an independent measurement, use
`scripts/verify_native_cache.py`: run `record` with the same local checkpoint
on each wheel, comparing the digest and per-game outcomes. Then run `replay`
with the same saved trace on each wheel to time native steps without model
inference or hashing.

On a Ryzen 9 5900HS, using two CPU threads and the same compiler for both
locally built wheels, a fixed 18,000-step trace from 30 Gold Stake games
took a median of 0.14121 s without the caches and 0.13071 s with them (24
repetitions per wheel, alternating A-B-B-A, **7.4% less native step time**).
An earlier run under heavier concurrent workload measured a 12.2% reduction
(0.23535 s to 0.20662 s, six repetitions per wheel).
The published stock wheel and cached build also reproduced the complete
independent policy trajectories: 9 wins each, identical actions, ordered
picks, observations, selection/legality arrays, values and outcome records.
These timings were obtained under concurrent system workload and exclude
model inference; they are not a full-training or win-rate gain. The
evaluation used the locally cached General model verified against the signed
registry, 30 games across all 15 decks, seed base `84210000000`.
