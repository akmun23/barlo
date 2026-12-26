# Local fork research

This is an experimental, local-only workflow. It does not publish models, change
the released registry or imply client compatibility. Read [CONTRACTS.md](../CONTRACTS.md).
Generated data, checkpoints, logs, native build outputs and wheels remain ignored;
source recipes and patches are tracked. Do not remove active run dependencies.

## Native simulator

The released AnteZero pin is `4475dadcdebca50653143f1a6d8185f82c69ddc3`.
`patches/antezero-computed-v5-joker-research.patch` reconstructs the separate
native research source, including public-only face-down card/Joker beliefs and
computed candidate inputs. It is not the released environment contract.
Apply it only to an isolated copy. The patch has been checked against the clean
pin and reconstructs all 45 changed/new files byte-for-byte.

```bash
./artifacts/computed/build.sh v5-joker-rebuild
source artifacts/computed/env.sh
export PYTHONPATH="$PWD/artifacts/computed/hidden-wheel/v5-joker-rebuild/site:$PYTHONPATH"
```

The build does not overwrite existing wheels. Keep `v4` frozen while comparing
new versions. To reproduce an evaluation, use its exact native/checkpoint hashes,
seed panel, selection settings and recorded output.

## Current own-policy experiments

The user-authorized incumbent is `artifacts/imitate/b_25_last.pt` plus the
`own_blind_ranker_extended_last.pt` rescue selector. The starting checkpoint
was trained from the original Barlo plus imitation; ongoing experiments collect
only our own simulator trajectories. No external weights, new external
demonstrations, hidden-state policy inputs or LLM gameplay wrappers.

| Purpose | Existing entry point under `artifacts/imitate/` |
|---|---|
| Full-game paired evaluation | `fresh_eval.py`, `compare_rankers.py` |
| Own trajectory harvesting | `harvest_own.py`, `harvest_risk.py` |
| Blind and terminal labels | `own_blind_teacher.py`, `own_terminal_teacher.py` |
| Recover losing trajectories | `backtrack_teacher.py` |
| Strategic decisions | `strategic_pairs.py`, `strategic_racing.py`, `opus_strategic_ranker.py` |
| Discard curriculum | `discard_curriculum.py`, `discard_features.py`, `discard_ranker.py` |
| Rescue disagreement | `rescue_disagreement.py`, `rescue_gate.py` |

Keep the current paths until ongoing jobs finish. The simulator patch, model
recipes and evaluation scripts are local fork changes, not a public release.
Do not force-add checkpoints or data. Test new selectors against unchanged
incumbents on independent, deck-balanced Gold panels before retaining them.
The objective is a higher than 70% full-game win rate across all decks, not
improvement on a particular seed or on puzzle accuracy alone.

## Cooperative overnight labeling

`label_journal.py` checkpoints every native batch in the local SQLite journal.
Task identity includes the source replay, native wheel, policy and ranker hashes.
The GPU lock and model VRAM are released between saved batches. Restart the
same command to resume, or create `artifacts/imitate/pause_labeling` to hold
the longer jobs at their next checkpoint; remove it to continue.

`harvest_coverage.py` collects 3,600 fresh deck-balanced Gold games with
unique seeds, including less frequent available actions. Completed games are
transactional SQLite records; `--export-only` exports completed records without
new gameplay. `coverage_teacher.py` labels rare choices using independent
full-game continuations. Raw data and journals are ignored by Git.

## Capacity and consumable decisions

The old build preview multiplies a sampled best hand by the available hands.
The research budget estimator (`capacity_budget.py`) instead executes native
sequential hands, draws and discards. `ante_capacity.py` compares the build's
ability to clear the remaining ante without additional purchases.
`death_capacity.py` compares ordered source/target transformations, allowing
an explicit reorder before Death. The best sampled hand is an optimistic
feasible sample, not a proof of the global perfect-draw ceiling.

On 240 verified own-policy build states using the v5 wheel, independent
clear-probability MAE was 15.61% for the repeated-hand proxy and 2.81% for
the sequential reference estimate. These are calibration results, not
full-game model gains. On an earlier own-native 80-shop panel, ranking
against the whole remaining ante instead of the next blind changed 21
choices and produced 157 gained versus 27 lost independent ante clears.
All raw results remain local ignored artifacts.
