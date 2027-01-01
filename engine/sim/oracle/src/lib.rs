//! Ground-truth oracle: the real Balatro Lua code, executed headlessly inside
//! the exact `LuaJIT` build that ships with the game (`lua51.dll`).
//!
//! The LÖVE engine is replaced by stubs (`lua/harness.lua`) and the game's
//! own scripts are loaded from `reference/balatro`. Commands and results are
//! exchanged as strings so that the oracle can drive full runs and dump
//! comparable state snapshots.
//!
//! The harness instruments the game without changing its logic: it traces
//! `pseudoseed` calls, card draws and removals, rebases `G.TIMERS.TOTAL` to 0
//! at the start of every action, replaces `draw_card` with a copy whose only
//! change is marking its event (for draw tracing), disables GC time-slicing,
//! and models `Card.unique_val` (which the game derives from a UI node
//! counter) exactly as the simulator does, so this oracle cannot check that
//! tie-break on its own.
//!
//! Set `BALATRO_SRC` to the extracted game scripts and `BALATRO_LUA51` to the
//! game DLL or a compatible native library. For the local Linux fixtures,
//! from the repository root:
//! ```sh
//! export BALATRO_SRC="$PWD/.third_party/balatro"
//! export BALATRO_LUA51="$PWD/.third_party/luajit/libluajit-2.0.5.so"
//! cargo test --manifest-path engine/Cargo.toml -p oracle --test scenarios -- --ignored orbital_hand_iteration
//! ```
//! The system `LuaJIT` 2.1 can iterate the hand table differently, changing
//! Orbital Tag choices even when RNG draws agree. The check above tests
//! that ordering only, not full equivalence to the Windows DLL.
//! `ANTEZERO_BRIDGE_SRC` optionally selects the historical bridge scripts;
//! these checks are not a test of the current Barlo client.

pub mod bell;
pub mod canon;
pub mod command;
pub mod difftest;
pub mod dumpcheck;
pub mod fingerprint;
mod lua;
mod oracle;
pub mod policy;

pub use lua::{LoadError, LuaError};
pub use oracle::{
	InitError, Oracle, ReplyError, available, default_dll, default_src, dll_available, lua_path,
	lua_str, reference_bridge_src,
};
