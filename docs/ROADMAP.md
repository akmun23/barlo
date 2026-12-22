# Roadmap

_Last updated: 2026-12-22._

This repo (`barlo`) distributes **verified, published** models. Research,
training and experiment artifacts live in the private `barlo-internal` repo;
that repo's `PLAN.md` and `docs/EXPERIMENTS.md` are authoritative for what has
been measured and what to try next. If this document disagrees with them (or
with `PLAN.md` in this repo), they win.

Published model metadata, pinned revisions and hashes live in
[`models/registry.json`](../models/registry.json) and the individual model
cards under [`models/`](../models/). Those files are the source of truth for
published model numbers; the internal training machine's model registry
(`artifacts/model_registry.json` in `barlo-internal`) is the internal
machine-readable table. This roadmap only summarizes direction.

## Published today

| Model | Scope | Status |
|---|---|---|
| `barlo-general` | all 15 decks, Gold | **v2** all-decks Gold fine-tune (soup u450–600), published 2026-12-22. Fresh confirmation 37.4% vs 35.5% base (+1.89 pts), fresh test 35.8% (18B/1000). |
| `barlo-blue` | Blue, Gold | Same weights as `barlo-general` v2; 54.4% fresh 18B/1000. No separate Blue specialist is published. |
| `barlo-green` | Green, Gold | Green fine-tune soup; 36.2% canonical 32M/500, 37.1% pooled unseen. |
| `barlo-plasma` | Plasma, Gold | Routed single-deck specialist; 24.3% fresh vs 18.4% base (+5.9 pts, p=1e-5). |
| `barlo-erratic` | Erratic, Gold | Routed single-deck specialist; 29.2% combined vs 26.2% base (+3.0 pts, p=.010; fresh-only +1.5 pts, p=.29). |

The previous Run95-base general weights remain retrievable at their earlier
Hugging Face revision; the registry pins every model by revision, hash and
size, and all published entries carry signed safetensors exports.

## What is settled (do not restart without a new mechanism)

- **All-deck general fine-tuning is the frontier.** `barlo-general` v2 adds
  about +2.9 pts over the Run95 base on the paired 14B/300 selection panel and
  beats the per-deck specialist zoo on the same panel (32.6% vs 31.4–31.6%).
  A zoo of per-deck specialists is **not** the plan for raising the all-deck
  average.
- **Routed specialists are only published when they show replicated fresh
  paired gains** on their own deck (Green, Plasma, Erratic). They are routed
  strictly to their own deck and are not a universal replacement for the
  generalist.
- **One fine-tune round captured the gain.** A second round from the v2 soup
  did not compound the gain and was stopped early; wall curricula,
  independent-seed fine-tuning, expert human start pools, HL-Gauss critic
  conversion, held-joker experts, target-joker curricula and specialist/v2
  soups have all been measured below v2 on fresh paired panels. See the
  internal `docs/EXPERIMENTS.md` ledger before proposing a rerun.
- **Greedy play is the comparison baseline.** Sampled best-of-N was worse than
  greedy; unconditional exact-score play overrides are negative because they
  destroy scaling/farming/preservation value. The only safe exact-play variant
  found so far is a narrow last-hand rescue wrapper (see below).
- The all-deck test average is near the mid-30s, but the deck spread is still
  wide (Black and Plasma remain the weakest); the goal is to lift every deck
  well above the 35% Gold-stake bar, not just the average.

## Next levers (in order)

Ordered by the internal research queue; each needs its own `run.json` and
ledger entry, and promotion still goes through the evaluation gate below.

1. **Black/Plasma oversampling fine-tune** — upweight the two worst decks
   during all-deck Gold fine-tuning as a cheap floor lift (`general_gold_combo`).
2. **`deck_stats` observation** — add the deck-statistics group (8,282 → 8,488
   floats, +206) as the first observation-extension A/B from a bit-identical
   v2 initialization. This changes the observation contract and must not ship
   without a contract bump in `CONTRACTS.md` and coordination across
   `barlo-internal` and `barlo-client`.
3. **Reward shaping on deck thinning** — test the `reward_deckthin` variant
   (`general_gold_deckthin`) as a structural reward experiment.
4. **Last-hand exact-play rescue wrapper** — a valid fp32 paired rerun on v2
   (Red 14B/300, fixed 34-char seed alphabet) was strictly dominant: +3 wins,
   0 regressions (+1.0 pt). Next: run the valid fp32 all-15-deck panel. If it
   is strictly safe there, make it a standard **final-evaluation wrapper**
   (not a training change; policy-only remains the model-comparison baseline).
5. **Longer-term search and expert iteration** — port the master-action-space
   search to the current policy, build an expert-iteration loop from
   core-board trajectories, retry a distributional critic only with a new
   mechanism (the scalar→HL-Gauss conversion was negative), and consider
   distilling to a single model only if it does not cost wins.

Live-format live-game integration is a separate track (see
[`docs/LIVE-GAME.md`](LIVE-GAME.md)); it is not part of the model frontier.

## Evaluation and publication rules

- **Seed hygiene** is mandatory ([`docs/SEED-HYGIENE.md`](SEED-HYGIENE.md)):
  report fresh unseen seeds only; never report an in-run training eval as a
  fresh result. Canonical panels: selection 14B/300 paired vs base;
  confirmation fresh 3B/500 paired fp32; one fresh test panel ≥4B (e.g.
  18B/1000). Report Wilson 95% CIs; use McNemar for paired win counts; use
  fp32 for paired A/B (bf16 batch composition can shift results ~1–2 pts).
- **No number without JSON evidence.** Every published claim must trace to
  eval JSONs recorded in the model's `metrics.json`/`results/`, produced in
  `barlo-internal`. Numbers with prose only are rejected.
- **Promotion gate:** candidate → independent confirmation → one-time test →
  owner approval → the public publish workflow (export → upload → verify →
  registry bump → minisign signature → reviewed PR). No agent publishes on its
  own initiative; see [`PLAN.md`](../PLAN.md) §4 and
  [`models/README.md`](../models/README.md).
- **Repo ownership:** weights and eval datasets never enter git. Weights live
  on Hugging Face; the public repo holds code, the signed registry, model
  cards, eval evidence and docs. `barlo-client` consumes the signed
  `models/registry.json`.
