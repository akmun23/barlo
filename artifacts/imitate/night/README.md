# Local research arena

This opt-in research code is not a registry format or a supported client model. The combined player requires the exact public successor actor contract and native preview runtime associated with its checkpoint. The plain released model loader deliberately refuses this research format.

From the repository root, install the matched research runtime and point `PYTHONPATH` at its simulator, qualification, agent and Barlo source plus `artifacts/imitate`. Restore the authorized combined checkpoint and separate research head/ledger; never substitute a different native binary for a qualified result.

```sh
python artifacts/imitate/night/arena.py CHECKPOINT OUT FIRST_SEED SEED_COUNT THREADS
BARLO_ARENA_DEVICE=cpu BARLO_ARENA_SLOTS=64 BARLO_CPU_THREADS=4 python artifacts/imitate/night/arena.py CHECKPOINT OUT FIRST_SEED SEED_COUNT THREADS
```

The CPU variant records its different precision and batch shape; compare candidates on matched execution settings. `ORDERED_CLEAR_HEAD` and `ORDERED_CLEAR_BANK` enable the learned, public-redraw ordered-play check only for research. With neither set, the combined policy remains unchanged. The optional evaluator uses exact legal candidate orders, confirms the chosen alternative in separate public worlds and intervenes only on a verified last-hand loss-to-clear transition. No model or training data is committed here.

For CPU research, the optional OpenVINO dependency enables `BARLO_ARENA_CPU_ENCODER=ov-f32` or `ov-bf16`. These are separate execution modes, not identical-policy guarantees: FP32 matched all 150 terminal results and 149 full result rows in one paired panel. Keep encoder, native and slots identical when comparing candidates. To use a fresh evaluation panel, set `BARLO_ARENA_BASE` to the start of a reserved range in the private seed ledger; both arms must use that range. The default remains the existing PyTorch execution.

To generate new **training** trajectories rather than evaluate a held panel, reserve a disjoint seed range with owner `barlo-training-...`, then set `BARLO_ARENA_BASE` and `BARLO_ARENA_TAPES=/path/to/0.npz` with the combined player. The arena uses one deck per training seed (seed modulo 15), journals completed games for restart, and atomically writes an existing-format NPZ only after replay verifies the exact native terminal receipts. This replaces the old separate GPU-only game generator. `arena_read.py OLD NEW` requires matched complete evaluation panels and reports seed-clustered uncertainty and cumulative ante clears.

`BARLO_COPY_EFFECT_REVIEW=wide` with a dedicated reserved `BARLO_COPY_EFFECT_BANK` optionally compares native next-action effects. Training runs also journal candidate effects and the executed macro beside the tape; receipts must be matched to replay-verified source states before training. They are public-world estimates, not terminal labels.

`joker_order_effects.table` exposes computed candidate features separately from the actor: all physical permutations through six visible Jokers, bounded single moves and copy placements above that, raw/capped scores, money, remaining resources, and public post-action Joker/consumable/hand-level rows. Unknown candidates are withheld. `candidate_packet` creates model-ready inputs; a separately trained and qualified strategic ranker is required before using them to choose orders. Neither a highest-score rule nor a registry/model schema change is enabled.

Experimental fact ranking: `strategic_fact_ranker.py OUT LABELS...` fits paired terminal/next-ante differences from calculator-backed candidate labels and splits by source lineages. To independently evaluate the resulting isolated ranker, set `BARLO_COPY_EFFECT_REVIEW=ranked`, `BARLO_ORDER_FACT_RANKER=OUT`, and the dedicated `BARLO_COPY_EFFECT_BANK`. The ranker receipt must match the combined actor and native binary, and this mode does not produce factual training tapes or change the registry.
