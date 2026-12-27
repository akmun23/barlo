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
For CPU-only labelling install the research extra (`pip install -e ".[research]"`)
and use `--cpu f32 --threads 1` for one process per core. BF16 and INT8 are
optional reduced-precision modes, not guaranteed decision-identical.

1. Use the current `own_successor.pt` checkpoint. `successor_actor.py`
   implements the public observation schema and ordered card choices.
2. `puzzle_bank.py` records replayable Gold games. Half the games pursue
   particular items so the bank includes less common situations. The bank
   orders decisions by how often each item, role and ante has appeared.
3. `label_batch.py` verifies each source root against the current native
   actor and recomputes the incumbent using the selected own checkpoint.
   The source policy need not be the same model. Each alternative shares
   resampled worlds with the incumbent; screening does not supply labels.
   Independent fixed confirmation banks abstain on any withheld or approximate
   pair. `--short` measures the current blind through its settled post-cashout
   shop, or first selection in the next ante. Terminal wins, comparable
   build-capacity targets and actual paired cash deltas stay separate; cash
   is diagnostic only.

```bash
lab=artifacts/imitate
python "$lab/puzzle_bank.py" --seed-base 94400000000 --out "$lab/bank-a.jsonl.gz"
python "$lab/puzzle_bank.py" --seed-base 94500000000 --out "$lab/bank-b.jsonl.gz"
python "$lab/label_batch.py" --bank "$lab/bank-a.jsonl.gz" "$lab/bank-b.jsonl.gz" --world-base 94600000000 --out "$lab/labels.jsonl"
```

Keep `artifacts/imitate/seed_ledger.json` with the project. New banks reserve
their complete seed range before collection; source banks must match the
current native hash, retain their source model digest, and pass current root
replay. Label screening and confirmation reserve their own diagnostic bank,
which cannot become training/evaluation run seeds. Resume requires exact
source, candidate, continuation and diagnostic receipts. A rebuilt simulator
may retain a compatible checkpoint, but native-mismatched positions/labels
must be independently requalified before reuse.

Run the research tests after changes. The actor, recorded capture and
continuation regression tests in `test_label_batch.py` require no historical
experiment databases. Native action, observation and selection
schemas and checkpoint tensor shapes are checked directly.

## Training and evaluation

Use the current engine build and compatible `own_successor.pt` and banks.
From the repository root, with the same environment as above:

```bash
lab=artifacts/imitate
python "$lab/selfplay_own.py" train --bank "$lab/bank-a.jsonl.gz" "$lab/bank-b.jsonl.gz" \
  --seed-base 96000000000 --out "$lab/pilot.pt" --updates 2
python "$lab/selfplay_own.py" train --resume --out "$lab/pilot.pt" --updates 10
python "$lab/selfplay_own.py" eval "$lab/own_successor.pt" "$lab/pilot.pt" --seed-base 97000000000 --seeds 60
```

Each update normally plays 15 fresh Gold games across all decks and 15
redrawn bank starts, choosing the least practised item, role and ante first.
Only completed games contribute terminal win targets. The checkpoint is
replaced atomically after each update. Resume uses the original banks and
`--updates` is the total. The single seed ledger records held-out seeds, previous training and bank reservations. Use unused ranges for new runs and panels.
Evaluation plays both models on every deck for each seed. It reports
candidate minus base in percentage points with a 95% interval obtained by
resampling whole seeds, plus deck wins and counts clearing antes 1–8.
A pair is withheld if either game is unresolved. Compare only on the same
engine hash and successor contract.

Data, checkpoints, logs and builds stay out of git. Copy the seed ledger
with training data when moving to UCloud.
