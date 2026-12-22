# Agent notes — public `barlo` repo

Read `PLAN.md` and `CONTRACTS.md` before changing anything. This repo
distributes verified models and owns the signed registry, exporter, publish
pipeline, CLI, eval tooling and model cards. Training/experiments live in
`barlo-internal`; the desktop app lives in `barlo-client`.

## Model/client compatibility protocol — non-negotiable

The canonical text is `CONTRACTS.md` §Model/client compatibility protocol. Any
agent touching models, registry, exporter/publisher, eval/play tooling or
observation/action/simulator wrappers must preserve it:

- Never publish or allow a model that an older released client could load and
  run with a mismatched observation schema, action set, environment/legality
  semantics, architecture/runtime, required feature, or state contract.
- Old clients only enforce gates they already ship: `format` and
  `min_client_version`. Any incompatible model MUST bump `format` and/or raise
  `min_client_version` above every old client; do not rely only on new
  `model.json` fields old clients ignore.
- Order of work for any breaking model/schema change: bump the contract in
  `CONTRACTS.md` + code version stamps → land client support first (with
  fail-closed validation and parity tests) → then publish the model/registry.
  Never publish a model requiring an unreleased client.
- `model.json` is a declarative contract/routing manifest (format, arch id +
  version, runtime, obs/action/env schema, required/optional features, state,
  config, full tensor manifest), not executable code. Clients/eval must
  validate it and reject incompatibilities with a clear message.
- Raw game data may grow, but the model input is an exact schema: never pad,
  truncate, drop or guess missing features. New observation fields (e.g.
  `last_tarot_planet`), new actions, changed legality (e.g. cash-out tarot
  plays), stateful models or new architectures require versioned contracts,
  retrained/exported models, and client support before rollout.
- Eval results/model cards must record obs/action/env schema + simulator
  commit; never compare win rates across schema versions.
- Smaller same-family models are config variants only if the client is
  config-driven and validates all tensor shapes; otherwise treat them as a
  contract/architecture change.

Update `CONTRACTS.md` change log for every contract change. Keep registry
signing and publish evidence gates intact; agents do not publish on their own
initiative.
