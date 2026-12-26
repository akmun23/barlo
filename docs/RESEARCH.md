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

## Labels

Labels come from playing each choice on in worlds the player cannot tell
apart (`Game::resample_hidden`). A state the engine cannot sample exactly is
refused, not guessed.

| Purpose | `artifacts/imitate/` |
|---|---|
| Source games and the teacher that plays them | `successor_bootstrap_v2.py`, `successor_pilot.py`, `harvest_coverage.py` |
| Which mechanics a choice exercises | `mechanic_requirements.py`, `mechanic_*_evidence.py` |
| Playing choices out, journal | `own_terminal_teacher.py`, `mechanic_terminal_teacher.py`, `successor_journal.py` |
| Learner | `successor_actor.py`, `successor_fresh_learner.py` |

Data, checkpoints, logs and builds stay out of git.
