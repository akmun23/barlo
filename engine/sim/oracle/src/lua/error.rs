use std::error::Error;
use std::ffi::c_int;
use std::path::PathBuf;
use std::string::FromUtf8Error;
use std::{fmt, io};

/// Why the game's `lua51.dll` gave no Lua state.
#[derive(Debug)]
pub enum LoadError {
	/// The DLL's path could not be made absolute.
	Path { dll: PathBuf, source: io::Error },
	/// The system could not load the library, and why.
	Library { dll: PathBuf, error: String },
	/// The DLL lacks this Lua C API function.
	MissingSymbol(&'static str),
	/// `luaL_newstate` returned null.
	NewState,
	/// A system without shared libraries.
	Unsupported,
}

impl fmt::Display for LoadError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			LoadError::Path { dll, source } => write!(f, "{}: {source}", dll.display()),
			LoadError::Library { dll, error } => {
				write!(f, "could not load {}: {error}", dll.display())
			}
			LoadError::MissingSymbol(name) => write!(f, "missing symbol {name}"),
			LoadError::NewState => f.write_str("luaL_newstate failed"),
			LoadError::Unsupported => f.write_str("this system loads no shared libraries"),
		}
	}
}

impl Error for LoadError {}

/// A Lua chunk or call that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LuaError {
	/// Loading or running the code raised this message.
	Raised(String),
	/// The code raised an error value that is not a string (its Lua type code).
	RaisedValue { lua_type: c_int },
	/// The code returned a value of this Lua type, not a string, number or `nil`.
	NotAString { lua_type: c_int },
	/// The returned string is not UTF-8.
	NotUtf8(FromUtf8Error),
}

impl fmt::Display for LuaError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			LuaError::Raised(message) => f.write_str(message),
			LuaError::RaisedValue { lua_type } => write!(f, "error value of Lua type {lua_type}"),
			LuaError::NotAString { lua_type } => {
				write!(f, "expected a string result, got Lua type {lua_type}")
			}
			LuaError::NotUtf8(e) => write!(f, "the result is not UTF-8: {e}"),
		}
	}
}

impl Error for LuaError {}
