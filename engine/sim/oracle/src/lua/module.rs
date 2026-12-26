//! A shared library loaded at runtime.

pub(super) use imp::Module;

#[cfg(windows)]
mod imp {
	use std::ffi::{CStr, c_char, c_int, c_void};
	use std::os::windows::ffi::OsStrExt;
	use std::path::Path;
	use std::{io, iter, ptr};

	#[link(name = "kernel32")]
	unsafe extern "system" {
		fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
		fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
		fn FreeLibrary(module: *mut c_void) -> c_int;
	}
	/// Finds the DLL's own imports beside it. Undefined for a relative path.
	const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

	#[derive(Debug)]
	pub(in crate::lua) struct Module(*mut c_void);

	impl Module {
		pub(in crate::lua) fn open(absolute: &Path) -> Result<Module, String> {
			let wide: Vec<u16> = absolute.as_os_str().encode_wide().chain(iter::once(0)).collect();
			// SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the
			// call, and the reserved file handle is null as required.
			let handle = unsafe {
				LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
			};
			if handle.is_null() {
				return Err(io::Error::last_os_error().to_string());
			}
			Ok(Module(handle))
		}

		/// The address of `name`, or null.
		pub(in crate::lua) fn symbol(&self, name: &CStr) -> *mut c_void {
			// SAFETY: `self.0` is a loaded module and `name` is NUL-terminated.
			unsafe { GetProcAddress(self.0, name.as_ptr()) }
		}
	}

	impl Drop for Module {
		fn drop(&mut self) {
			// SAFETY: `self.0` is the handle `open` got, released only here.
			unsafe { FreeLibrary(self.0) };
		}
	}
}

#[cfg(unix)]
mod imp {
	use std::ffi::{CStr, CString, c_char, c_int, c_void};
	use std::os::unix::ffi::OsStrExt;
	use std::path::Path;

	unsafe extern "C" {
		fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
		fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
		fn dlclose(module: *mut c_void) -> c_int;
		fn dlerror() -> *const c_char;
	}
	const RTLD_NOW: c_int = 2;

	#[derive(Debug)]
	pub(in crate::lua) struct Module(*mut c_void);

	impl Module {
		pub(in crate::lua) fn open(absolute: &Path) -> Result<Module, String> {
			let name = CString::new(absolute.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
			// SAFETY: `name` is NUL-terminated and outlives the call.
			let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
			if handle.is_null() {
				// SAFETY: this thread's `dlopen` just failed, so the message is
				// a NUL-terminated string, valid until the next `dl*` call.
				let message = unsafe { CStr::from_ptr(dlerror()) };
				return Err(message.to_string_lossy().into_owned());
			}
			Ok(Module(handle))
		}

		/// The address of `name`, or null.
		pub(in crate::lua) fn symbol(&self, name: &CStr) -> *mut c_void {
			// SAFETY: `self.0` is a loaded module and `name` is NUL-terminated.
			unsafe { dlsym(self.0, name.as_ptr()) }
		}
	}

	impl Drop for Module {
		fn drop(&mut self) {
			// SAFETY: `self.0` is the handle `open` got, released only here.
			unsafe { dlclose(self.0) };
		}
	}
}
