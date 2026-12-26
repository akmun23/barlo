# Local research

Unreleased work. Nothing here publishes a model, changes the released registry
or implies client compatibility: read [CONTRACTS.md](../CONTRACTS.md) first.

## The engine

`engine/` is our Balatro simulator (`sim`), the comparison with the real game
(`sim/oracle`), the Python bindings (`sim/py`) and the agent package (`agent`).
It started as AnteZero and is edited directly, as ordinary source. Published
models keep running on the pinned upstream simulator that
`scripts/bootstrap.py` installs; the two have different observation layouts,
so never compare win rates across them.

```bash
scripts/build_engine.sh                                # -> engine/target/site
source artifacts/computed/env.sh                       # puts it on PYTHONPATH
python -m pytest artifacts/imitate                     # the labelling pipeline
(cd engine && cargo test --workspace --no-fail-fast)   # rules, hidden worlds
```

`cargo test` without `--no-fail-fast` stops at the first failing target and
hides the rest. After an intended change of the observation, re-record with
`GOLDEN_BLESS=obs cargo test -p oracle --test golden`; the simulator part must
still match.

### Against the real game

The oracle runs Balatro's own scripts in lockstep with the simulator. It needs
the scripts and fonts from your own copy of the game (never commit them) and
LuaJIT **2.0.5**, the version the game ships. 2.1 iterates tables in another
order, so Orbital Tag and To Do List then name other hands.

```bash
export BALATRO_SRC=.../balatro BALATRO_LUA51=.../libluajit-2.0.5.so
cargo test --release -p oracle -- --include-ignored
cargo run --release -p oracle --bin difftest -- 20 1 300 b_red 8 0.1
```

## Collecting and labelling decisions

Run the scripts from the repository root after sourcing `artifacts/computed/env.sh`.
They use local checkpoints and the engine build in `engine/target/site`.

1. `successor_from_own.py` converts the pinned local `b_25_last.pt` checkpoint
   to `own_successor.pt`. The engine policy in `successor_actor.py` and
   `successor_prefix.py` handles ordered card choices and full hand reorders.
2. `puzzle_bank.py` records replayable Gold games. Half the games pursue
   particular items so the bank includes less common situations. The bank
   orders decisions by how often each item, role and ante has appeared.
3. `label_batch.py` replays each decision and verifies the public inputs and
   the model's move. It tests each legal action type with bounded alternatives
   for card choices and ordering. The alternatives share resampled hidden
   worlds. The winner faces the model's move again in fresh worlds.
   Unsupported or truncated continuations are withheld from the comparison.

```bash
python artifacts/imitate/successor_from_own.py
python artifacts/imitate/puzzle_bank.py --out artifacts/imitate/bank.jsonl.gz
python artifacts/imitate/label_batch.py --bank artifacts/imitate/bank.jsonl.gz \
  --out artifacts/imitate/labels.jsonl
```

Bank collection replaces its output. Labelling resumes from the output file
when the engine, model and settings match. Without `--bank`, the labeller
samples decisions directly from new games.

### Checking an engine build

Run `successor_native_canary.py --native-sha <sha256>` with the digest of
the loaded native library. The default check exercises the actor interface.
Run separately with `--capture` for replay and legal alternatives, `--death`
for both directions of the Death card, and `--continuation` for paired
terminal rollouts. The Death check needs the original local SQLite fixture.
The checks never update the qualification pin. Labelling verifies both the
binary and the actor receipt, which includes hashes of the actor, prefix
and engine policy source files.

## Training and evaluation

All files below are in `artifacts/imitate/`.

| Task | Scripts |
|---|---|
| Learn from recorded games | `convert.py` checks and converts expert scripts. `imitate.py` trains on those games using the inputs in `computed.py`. |
| Reinforcement learning | `selfplay.py` mixes self-play with expert moves. `selfplay_own.py` trains on terminal wins using full games and verified replay starts from `own_curriculum.py`. |
| Measure win rates | `fresh_eval.py` runs fresh Gold games. `paired_fp32_eval.py` compares policies on identical deck and seed pairs and resumes completed batches. Both can use a saved blind ranker. |
| Play development games | `play.py` compares policies and ensembles against the local `artifacts/upstream/duel_16m.json` panel. |

The adaptive curriculum needs the local game bank, the per-deck baseline in
`fresh_68250.json` and the separate `independent_prep.ante_mastery_curriculum`
module. Keep training and evaluation seeds disjoint. Compare results only
within the same observation, action and environment schemas and simulator
revision.

Data, checkpoints, logs and builds stay out of git.
