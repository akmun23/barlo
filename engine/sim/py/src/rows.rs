//! Debug observation encoding and shared NumPy buffer access.

use numpy::ndarray::Dimension;
use numpy::{
	Element, PyArray, PyArrayMethods, PyReadwriteArray,
	PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::game::Game;
use sim::num;
use sim::obs::{self, BuildPreview, ObsBuf, ObsMut, Op, OpOptions};

// The shape of one state's part of each two-dimensional observation array.
// Each of the other arrays holds `obs::GLOB_INT` or `ObsOptions::glob_float`
// (`GLOB_FLOAT`, or `GLOB_FLOAT_V2` with `obs_v2`) values a state, or one
// value a state.
pub(crate) const TOK_I_SHAPE: [usize; 2] = [obs::MAX_TOKENS, obs::TOK_INT];
pub(crate) const TOK_F_SHAPE: [usize; 2] = [obs::MAX_TOKENS, obs::TOK_FLOAT];
pub(crate) const OPS_SHAPE: [usize; 2] = [obs::MAX_OPS, obs::OP_INT];
pub(crate) const OPS_F_SHAPE: [usize; 2] = [obs::MAX_OPS, obs::OP_FLOAT];

/// The number of values in a row of the shape `row`.
const fn row_len(row: [usize; 2]) -> usize {
	row[0] * row[1]
}

/// Mutable views of one state's observation and ops (row-major; see
/// `sim::obs`).
pub(crate) struct Rows<'a> {
	pub obs: ObsMut<'a>,
	pub ops: &'a mut [i32],
	pub ops_f: &'a mut [f32],
	pub n_ops: &'a mut i32,
	pub n_tokens: &'a mut i32,
	pub n_hand: &'a mut i32,
}

/// What an observation holds besides its fixed part.
#[derive(Clone, Copy)]
pub(crate) struct ObsOptions {
	pub ops: OpOptions,
	pub deck_tokens: bool,
	/// Build previews of shops, packs and blind select.
	pub previews: bool,
	/// The gain column of the joker-move ops (`obs::order_gain`).
	pub order_gain: bool,
}

impl Rows<'_> {
	/// Encodes `g` (after refreshing the joker values the game recomputes
	/// every frame) and its legal ops; `op_list` receives the ops, for
	/// decoding the policy's choice. With `options.previews`, `previews`
	/// caches the env's recent build previews between steps (see
	/// `obs::build_preview`).
	pub fn write(
		&mut self, g: &mut Game, options: ObsOptions, op_list: &mut Vec<Op>,
		previews: &mut Vec<BuildPreview>,
	) {
		g.update_derived();
		let preview = if options.previews {
			obs::build_preview(g, previews)
		} else {
			None
		};
		let lay = obs::encode_with(g, &mut self.obs, options.deck_tokens, preview);
		obs::ops(g, &lay, options.ops, op_list);
		if options.order_gain {
			obs::order_gain(g, op_list);
		}
		let (int_rows, _) = self.ops.as_chunks_mut::<{ obs::OP_INT }>();
		let (float_rows, _) = self.ops_f.as_chunks_mut::<{ obs::OP_FLOAT }>();
		for ((ints, feats), op) in int_rows.iter_mut().zip(float_rows).zip(op_list.iter()) {
			*ints = op.ints();
			*feats = op.feats;
		}
		self.ops[op_list.len() * obs::OP_INT..].fill(0);
		self.ops_f[op_list.len() * obs::OP_FLOAT..].fill(0.0);
		*self.n_ops = num::id(op_list.len());
		*self.n_tokens = num::id(lay.n_tokens);
		*self.n_hand = num::id(lay.hand);
	}
}

/// One state's observation and ops in owned buffers.
pub(crate) struct ObsRow {
	pub obs: ObsBuf,
	pub ops: Vec<i32>,
	pub ops_f: Vec<f32>,
	pub n_ops: i32,
	pub n_tokens: i32,
	pub n_hand: i32,
}

impl ObsRow {
	/// Zeroed buffers, with the `obs_v2` global floats if asked.
	pub fn new(obs_v2: bool) -> ObsRow {
		ObsRow {
			obs: if obs_v2 {
				ObsBuf::new_v2()
			} else {
				ObsBuf::new()
			},
			ops: vec![0; row_len(OPS_SHAPE)],
			ops_f: vec![0.0; row_len(OPS_F_SHAPE)],
			n_ops: 0,
			n_tokens: 0,
			n_hand: 0,
		}
	}

	pub fn rows(&mut self) -> Rows<'_> {
		Rows {
			obs: self.obs.as_mut(),
			ops: &mut self.ops,
			ops_f: &mut self.ops_f,
			n_ops: &mut self.n_ops,
			n_tokens: &mut self.n_tokens,
			n_hand: &mut self.n_hand,
		}
	}
}

/// Exclusive access to an array (they are exposed to Python, which could
/// also have reshaped them).
pub(crate) fn borrow<'py, T: Element, D: Dimension>(
	a: &Py<PyArray<T, D>>, py: Python<'py>, shape: &[usize],
) -> PyResult<PyReadwriteArray<'py, T, D>> {
	let a = a.bind(py);
	if a.shape() != shape {
		return Err(PyValueError::new_err(format!(
			"observation array has shape {:?}, expected {shape:?}",
			a.shape()
		)));
	}
	a.try_readwrite()
		.map_err(|e| PyValueError::new_err(format!("observation array is in use: {e}")))
}

pub(crate) fn slice<'a, T: Element, D: Dimension>(
	a: &'a mut PyReadwriteArray<'_, T, D>,
) -> PyResult<&'a mut [T]> {
	if !a.is_c_contiguous() {
		return Err(PyValueError::new_err(
			"observation array is not C-contiguous",
		));
	}
	Ok(a.as_slice_mut().expect("a C-contiguous array is one slice"))
}
