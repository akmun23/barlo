# Roadmap

Barlo currently reaches roughly **32% average Gold-stake** win rate with the
generalist (51% Blue, 37% Green with the Green specialist). The goal is to
lift every deck well above the 35% Gold-stake bar and keep pushing toward a
strong all-deck policy.

## Known bottlenecks

- **Deck spread:** Black/Plasma are weak (~10–16% Gold); the same failure
  modes (late scaling, economy vs. survival trade-offs) repeat across decks.
- **Run horizon:** the policy is greedy (no lookahead); long-horizon
  preparation for antes 7–8 is learned only through PPO noise.
- **Acquisition:** the policy sometimes reaches survival local optima (good
  enough to clear the next blind, not enough to build a winning board).
- **Live game:** master-format live adapter not wired (see `docs/LIVE-GAME.md`).

## Phases

1. **All-decks baseline & diagnostics.** Measure every deck × stake on one
   fresh panel (`scripts/sweep_all_decks_stakes.py`), build a failure
   dashboard (where runs die, which boards they end with). No training
   decisions without this.
2. **Per-deck specialists.** Use the proven Green recipe
   (`models/barlo_green/train_config.yaml`): fine-tune the generalist on one
   deck at Gold, average recent checkpoints, validate on fresh unseen seeds.
   Work through the weak decks first; ship each improvement via the model
   registry.
3. **Search / expert iteration.** Port determinized lookahead (round search
   and endgame shop search) to the master action space, use the critic as the
   search value, collect search-chosen actions, and distill back into the
   policy/critic (AlphaZero-style loop).
4. **Better critic + auxiliary heads.** Distributional / HL-Gauss
   win-probability value, auxiliary planning heads (projected ante score,
   economy), and scale model/compute.
5. **Consolidate.** Choose between a distilled single model and a model zoo
   selected via `models/registry.json`; run the final 15-deck validation with
   Wilson intervals on fresh seeds.
6. **Live game.** Implement the master-format live adapter (autoplay and
   read-only advisor) described in `docs/LIVE-GAME.md`.
