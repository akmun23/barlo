# Agent notes — `barlo`

Read `README.md` and `CONTRACTS.md` first. This repo owns the CLI, simulator
bootstrap, eval tooling, signed model registry, exporter/publish pipeline, and
model cards. The desktop app lives in `barlo-client`.

## Model/client compatibility — non-negotiable

The canonical rules are in `CONTRACTS.md` §Model/client compatibility protocol.
Any change touching models, registry, exporter/publisher, eval/play tooling, or
observation/action/simulator wrappers must preserve them:

- Never publish a model that an older released client could load and run with
  a mismatched observation schema, action set, environment/legality semantics,
  architecture/runtime, required feature, or state contract.
- Old clients only enforce gates they already ship: `format` and
  `min_client_version`. Any incompatible model must bump `format` and/or raise
  `min_client_version` above every old client. Do not rely only on new
  `model.json` fields old clients ignore.
- Order of work for any breaking change: bump the contract in `CONTRACTS.md`
  and code version stamps → land client support first with fail-closed
  validation and parity tests → then publish the model/registry. Never publish
  a model requiring an unreleased client.
- `model.json` is a declarative contract/routing manifest, not executable code.
  Clients and eval tooling must validate it and reject incompatibilities with
  a clear message.
- Raw game data may grow, but model input is an exact schema: never pad,
  truncate, drop, or guess missing features. New observation fields, actions,
  changed legality, stateful models, or new architectures require versioned
  contracts, retrained/exported models, and client support before rollout.
- Eval results and model cards must record obs/action/env schema and simulator
  commit; never compare win rates across schema versions.
- Smaller same-family models are config variants only if the client is
  config-driven and validates all tensor shapes; otherwise treat them as a
  contract/architecture change.

Update the `CONTRACTS.md` change log for every contract change. Keep registry
signing and publish evidence gates intact; do not publish on your own
initiative.
