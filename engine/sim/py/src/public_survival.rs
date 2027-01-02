//! Public-census-only exact early-blind arithmetic. No simulator state is read.
use pyo3::{
	exceptions::{PyOverflowError, PyValueError},
	prelude::*,
};
use sim::public_survival::{self, Error};

fn map_error(err: Error) -> PyErr {
	match err {
		Error::InvalidInput(message) => PyValueError::new_err(message),
		Error::OutOfRange(message) => PyOverflowError::new_err(message),
	}
}

#[pyfunction]
#[expect(
	clippy::too_many_arguments,
	reason = "Python interface keeps each public input array explicit"
)]
pub(crate) fn public_survival_counts(
	py: Python<'_>, hand: Vec<u8>, deck: Vec<u8>, card_chips: Vec<i64>, card_mult: Vec<i64>,
	params: Vec<i64>, targets: Vec<i64>, plasma: bool,
) -> PyResult<Vec<(u8, u64, u64)>> {
	py.detach(move || {
		public_survival::counts(
			&hand,
			&deck,
			&card_chips,
			&card_mult,
			&params,
			&targets,
			plasma,
		)
	})
	.map_err(map_error)
}

#[pyfunction]
pub(crate) fn public_survival_scores(
	py: Python<'_>, hand: Vec<u8>, card_chips: Vec<i64>, card_mult: Vec<i64>, params: Vec<i64>,
	plasma: bool,
) -> PyResult<Vec<(u8, u64)>> {
	py.detach(move || public_survival::scores(&hand, &card_chips, &card_mult, &params, plasma))
		.map_err(map_error)
}
