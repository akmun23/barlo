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
lab=artifacts/imitate
python "$lab/puzzle_bank.py" --seed-base 94200000000 --out "$lab/bank-a.jsonl.gz"
python "$lab/puzzle_bank.py" --seed-base 94300000000 --out "$lab/bank-b.jsonl.gz"
python "$lab/label_batch.py" --bank "$lab/bank-a.jsonl.gz" "$lab/bank-b.jsonl.gz" --out "$lab/labels.jsonl"
```

Bank collection replaces its output. Labelling orders all supplied banks together and resumes from the output file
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

Use the qualified engine build and matching `own_successor.pt` and banks.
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
`--updates` is the total. Keep the `*.clean.json` seed reservations in
`artifacts/imitate/` and use unused ranges for new runs and panels.
Evaluation plays both models on every deck for each seed. It reports
candidate minus base in percentage points with a 95% interval obtained by
resampling whole seeds, plus deck wins and counts clearing antes 1–8.
A pair is withheld if either game is unresolved. Compare only on the same
engine hash and successor contract.

Other scripts in `artifacts/imitate/` include the following.

| Task | Scripts |
|---|---|
| Learn from recorded games | `convert.py` checks and converts expert scripts. `imitate.py` trains on those games using the inputs in `computed.py`. |
| Reinforcement learning | `selfplay.py` mixes self-play with expert moves. |
| Measure win rates | `fresh_eval.py` runs fresh Gold games. `paired_fp32_eval.py` compares policies on identical deck and seed pairs and resumes completed batches. Both can use a saved blind ranker. |
| Play development games | `play.py` compares policies and ensembles against the local `artifacts/upstream/duel_16m.json` panel. |

Data, checkpoints, logs and builds stay out of git.
