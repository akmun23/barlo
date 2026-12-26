# Architecture

Barlo is a policy network over a structured game-state observation produced by
the pinned upstream AnteZero simulator. Face-down cards are masked and the
policy plays greedily with no search.

## Simulator

- Upstream: <https://github.com/namecallfilter/antezero> at commit
  `4475dadcdebca50653143f1a6d8185f82c69ddc3` (MIT). It is not vendored here;
  see [`REPRODUCING.md`](REPRODUCING.md) for setup.
- Matches Balatro v1.0.1o: all 15 regular decks, stakes 1–8, endless play past
  ante 8. Challenges are not supported.
- Python API: `antezero_sim.BalatroCoreEnv` (single game) and
  `BalatroCoreVecEnv` (batched). `antezero_agent.env.BalatroEnv` wraps the
  single env with the observation/action layout and selection specs.

## Observation (8,282 floats)

The observation is split into 18 named groups (`antezero_sim.balatro_obs_layout()`):

| group | shape | contents |
|---|---|---|
| `scalars` | 48 | phase one-hot (10), ante, round, dollars, hands/discards left, round chips, blind chips, blind id, is_boss, disabled, hand/joker/consumable limits, reroll cost, interest cap, deck sizes, skips, hands played, etc. |
| `hand_levels` | 12 × 5 | level, chips, mult, times played, visible, for each of the 12 poker hands |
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
| `stickers` | 150 | reserved; always 0 |
| `hand_target` | 14 | reserved; always 0 |
| `bounty` | 19 | reserved; always 0 |
| `target` | 153 | reserved; always 0 |
| `round_ctx` | 79 | last hand score as log, hands played/forbidden, blind sizes, owned voucher bits, `best_score` |

Each entity row has 39 features such as `present`, `center_id`, `rank`,
`suit`, edition, seal, debuff, face-down, selected, cost, sell cost, stickers,
and effect values. `center_id` follows the game's center vocabulary and maps
to a card key via `src/barlo/play/ids.json`. The selection vector adds 44
features describing the currently chosen hand cards.

[`src/barlo/play/decoder.py`](../src/barlo/play/decoder.py) contains a readable
decoder for all groups; the CLI and HTML viewer use it.

## Actions (152 discrete + card picks)

- `0` PLAY, `1` DISCARD, `2` SELECT_BLIND, `3` SKIP_BLIND, `4` REROLL_BOSS,
  `5` CASH_OUT, `6` END_SHOP, `7` REROLL
- `8–15` BUY_0..7, `16–23` BUY_USE_0..7, `24–27` REDEEM_0..3, `28–31`
  OPEN_0..3, `32–39` PICK_0..7, `40` SKIP_PACK
- `41–60` SELL_JOKER_0..19, `61–70` SELL_CONS_0..9, `71–80` USE_CONS_0..9
- `81–139` legacy ids, never legal in this layout
- `140` REORDER_JOKERS, `141–151` PLAY_<POKER HAND>
- The hand-reorder contract adds `152` REORDER_HAND.

32 of these are selection verbs that take hand cards. For each verb, the
environment supplies `(min picks, max picks, eligible first-card mask)` plus a
hand-context vector. The card picker chooses up to five cards autoregressively
and emits a stop token. `PLAY_<HAND>` lets the policy declare the poker hand
to play, which makes declared-hand effects reliable.

## Policy

`antezero_agent.models.policy.Policy` is an entity transformer:

- `d_model=384`, 8 layers, 12 heads, deck and stake embeddings
  (`deck_emb=True`), scalar value head (`value_bins=0`,
  `value_range=[-2.0, 78.0]`), 16.41M parameters.
- Factored action heads over the 152 actions and a card picker over hand
  tokens plus selection context.
- Checkpoints are loaded with
  `torch.load(path, weights_only=True)` and contain
  `{"model": state_dict, "config": model_config}`. Published Barlo weights
  have the `glob_ctx` weight padded from 78 to 79 columns as required by the
  current policy code; the extra feature is 0 outside `reward_mode=best_score`.

## Model formats

The versioned contracts live in [`../CONTRACTS.md`](../CONTRACTS.md).

- `barlo-safetensors-v1`: policy v1 (fixed architecture, scalar value head).
- `barlo-safetensors-v2`: config-driven policy v2, including HL-Gauss
  categorical value heads.
- `barlo-safetensors-v3`: policy v1 with action schema v2 (append-only
  `REORDER_HAND`) and environment schema v2. No model is published with it.
- `barlo-safetensors-v4`: entity-token policy family used by AnteZero v0.2.0
  (entity observation, factored op/card/destination actions).

## Client export and publishing

[Barlo Client](https://github.com/nickzltk/barlo-client) runs policies with
Rust `candle` and never needs Python or torch at runtime. Each published model
revision ships the `.pt` checkpoint plus two client artifacts on Hugging Face:

- `model.safetensors` — float32 tensors with the exact torch state-dict names.
- `model.json` — manifest with `format`, `min_client_version`, `contract`,
  `config`, `source`, `safetensors`, and the full `tensors` manifest.

`scripts/export_inference.py` converts a checkpoint and validates the manifest
and tensor list. `scripts/publish_model.py` validates the contract and
released-client compatibility, uploads both artifacts in one commit, checks
the Hugging Face tree hashes and sizes, then updates and signs
`models/registry.json`. Hashes are computed from exported bytes, never typed
by hand.

### Registry integrity

`models/registry.json` is signed with an Ed25519/Minisign prehashed signature
(`models/registry.json.minisig`). The public key
(`models/registry.json.pub`) is embedded in the client binary as the trust
root. Clients verify the signature before parsing, including for cached
offline copies, and validate the schema and required fields. Downloads use
commit-pinned Hugging Face URLs, are checked against exact bytes and SHA-256
for both artifacts, and only become selectable after the atomic ready marker
is written.

The publish workflow (`.github/workflows/publish-model.yml`) automates export,
upload, verification, registry update and signing, and opening a registry PR.

## Training

- PPO on `BalatroCoreVecEnv` with the upstream trainer: 512 envs × 64–128
  steps, Muon+Adam, reward = blind-clear rewards + `win_log`, gamma 1.0, GAE
  lambda 0.95.
- Barlo is derived from the upstream Run95 checkpoint: 779,878,400 env steps
  over all 15 decks at Gold stake.
- Barlo Green is a Green/Gold fine-tune: 33M steps, fixed LR `1e-5`, then an
  equal-weight soup of the last five checkpoints.
- Barlo v2 is a 600-update all-decks Gold fine-tune of Run95, then an
  equal-weight soup of the last four checkpoints.

Optional compute-only training patches live under `scripts/patches/`;
`scripts/prepare_fast_training.py` prepares a separate patched checkout without
changing the simulator pin, observation/action layout, or checkpoint format.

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
