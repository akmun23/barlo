# Live-game integration

## Status

**Today, Barlo's published master-format models run in the fast simulator
only** (`barlo play`, `barlo watch`, `barlo eval`). There is not yet a
tested live-game adapter for these exact weights in this repository.

What exists upstream and why the gap is nontrivial:

- Upstream AnteZero ships a Steamodded/Lovely Lua mod (`mod/`), a Python
  bridge (`bridge/`, Python 3.14) and a live bot for its **v0.2.0** model.
  The mod can dump the live game state (`az_state`), accept actions
  (`az_act`), start runs, and run a "Bot plays this run" toggle in the game's
  options menu, talking JSON-RPC over `127.0.0.1:12346`. The bridge rebuilds
  simulator state from the real game on every decision.
- Barlo's weights use the *master* observation/action layout
  (`BalatroCoreEnv`: 8,282-float observation, 152 factored actions). The mod
  dump can be loaded into the simulator as a game state (`az.Game.load_state`
  / `state_json()`), but converting such a rebuilt state into the
  `BalatroCoreEnv` observation and executing factored actions in the live game
  is not wired up in the upstream master branch. The upstream dev tools
  (`az-game`, `az-replay`, `antezero_bridge`) operate on the token-state
  format, and the trainer's bot only covers v0.2.0.

Requirements for live play anyway: a Steam copy of Balatro, Windows (the
upstream bot/mod path is Windows; Lovely + Steamodded), and a GPU is
recommended. The simulator is pinned to Balatro 1.0.1o; Balatro 1.1 support is
not guaranteed.

## Path forward (see `docs/ROADMAP.md`)

1. **Autoplay port (main work item):**
   - reuse upstream `mod/` (Lua) + `antezero_bridge` (state dump, RPC);
   - add a state-dump → master observation adapter. The cleanest route is a
     small Rust/PyO3 addition to the pinned simulator: a `BalatroCoreEnv`
     constructor/loader that takes an `az_state` dump (or expose the internal
     `BalEnv` builder that already computes the 8,282-float observation from a
     `Game`), so Python never reimplements observation encoding;
   - drive the loop: `az_state` dump → load → `BalatroEnv` obs → policy
     (`Policy.act(..., greedy=True)`) → factored action → map to `az_act`
     action code → wait settled → repeat; verify against the simulator in
     lockstep as upstream's bot does;
   - ship `barlo bot --install <model>` (copy mod to `%APPDATA%/Balatro/Mods`,
     write the launch command) and `barlo bot` (the server process). Fork the
     mod UI/metadata to Barlo branding while keeping upstream MIT attribution.
   - The upstream bot already handles run protection (bot runs don't corrupt
     profile saves by default), pause menus, speed config and win-screen
     behavior; port that flow rather than reinventing it.
2. **Advisor mode (read-only):** same adapter, no action execution: poll the
   live state, run the policy, and display the recommended action and critic
   value in an overlay (SMODS UI panel) or a companion window. Lower risk than
   autoplay and useful for players who want to keep playing themselves.
3. **Fallback (no Rust):** a minimal read-only Lua mod (inspired by the
   pattern of `contrafy/balatro`, MIT) exposing state over local HTTP, with
   the observation encoder implemented in Python. More Python work and more
   places to drift from the simulator, but simpler to deploy and easier to
   support on macOS/Linux.

Until the adapter lands, the simulator viewer (`barlo watch`) and terminal
play (`barlo play`) are the supported ways to watch Barlo play; upstream's
v0.2.0 mod is the only live-play path and uses upstream's v0.2.0 checkpoint,
not Barlo weights.
