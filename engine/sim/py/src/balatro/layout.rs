//! The functions that describe the layout of `BalatroCoreEnv`'s
//! observation and info.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use sim::balatro::{self, OBS_GROUPS};
use sim::data::HandType;

/// Which sets of ranks hold a straight, as an int32 array `(4, 8192)`. The
/// row is `2 * four_fingers + shortcut`, and the column is a set of ranks
/// with bit `r - 2` for rank id `r` (2 to 14, the Ace). An entry is 0 if the
/// set holds no straight; otherwise bit 15 is set and the low 13 bits are
/// the ranks of the straight.
#[pyfunction]
pub(crate) fn balatro_straight_lut(py: Python<'_>) -> PyResult<Bound<'_, PyArray2<i32>>> {
	let lut = balatro::straight_lut();
	let entries = lut.as_flattened().iter().map(|&entry| i32::from(entry));
	PyArray1::from_iter(py, entries).reshape([lut.len(), lut[0].len()])
}

/// The layout of the observation: `(groups, size)`, where `groups` lists
/// `(name, offset, rows, columns)` for each group in order (it holds
/// `rows * columns` floats from `offset` on) and `size` is the length of the
/// observation, 8282.
///
/// The groups `stickers`, `hand_target`, `bounty` and `target` belong to
/// training options of `RLBalatro` that are not implemented, and are always
/// 0.
#[pyfunction]
pub(crate) fn balatro_obs_layout() -> (Vec<(&'static str, usize, usize, usize)>, usize) {
	let mut groups = Vec::with_capacity(OBS_GROUPS.len());
	let mut off = 0usize;
	for group in OBS_GROUPS {
		groups.push((group.name, off, group.rows, group.columns));
		off += group.rows * group.columns;
	}
	(groups, off)
}

/// Exact ordered actor selection contract: hand/target limit, Joker reorder limit.
#[pyfunction]
pub(crate) fn balatro_selection_limits() -> (usize, usize, usize) {
	(balatro::MAX_HAND_PICKS, balatro::MAX_REORDER_PICKS, balatro::MAX_HAND_REORDER_PICKS)
}

/// Canonical ordered action names from the actual simulator action constants.
#[pyfunction]
pub(crate) fn balatro_action_names() -> Vec<String> {
    (0..balatro::N_ACTIONS)
        .map(|a| balatro::action_name(a).expect("actor action id has a name"))
        .collect()
}

/// Actual native action-to-selector map; -1 denotes no selector.
#[pyfunction]
pub(crate) fn balatro_action_selection_map() -> Vec<(usize, i32)> {
    (0..balatro::N_ACTIONS)
        .map(|a| (a, balatro::sel_verb_index(a).map_or(-1, |v| i32::try_from(v).expect("selector id"))))
        .collect()
}

/// Exact named fixed public actor occupancy limits; all must pass qualification.
#[pyfunction]
pub(crate) fn balatro_actor_zone_limits() -> Vec<(&'static str, usize)> {
	balatro::ACTOR_ZONE_LIMITS.to_vec()
}

/// Ordered native public-context segments. Source availability is an explicit Python segment.
#[pyfunction]
pub(crate) fn balatro_public_context_schema() -> Vec<(&'static str, &'static str, usize)> {
    vec![
        ("tags", "tag-context-v1", sim::obs::TAG_CONTEXT_COLUMNS),
        ("run_history", "public-history-v1", sim::obs::PUBLIC_HISTORY_CONTEXT_V1_COLUMNS),
        ("seen_discard", "public-discard-v1", sim::obs::PUBLIC_DISCARD_CONTEXT_V1_COLUMNS),
        ("copy_history", "public-copy-v1", sim::obs::PUBLIC_COPY_CONTEXT_V1_COLUMNS),
        ("joker_memory", "public-acorn-memory-v1", sim::joker_belief::PUBLIC_JOKER_MEMORY_COLUMNS),
        ("hidden_slot_marks", "public-hidden-slot-marks-v1", 1 + sim::obs::MAX_HAND * sim::belief::PUBLIC_SLOT_MARK_COLUMNS),
        ("resource_context", "public-resource-v1", sim::balatro::PUBLIC_RESOURCE_CONTEXT_V1_COLUMNS),
    ]
}

/// Exact existing computed Fool-ID encoding to public flat center IDs.
#[pyfunction]
pub(crate) fn balatro_fool_center_map() -> Vec<(u8,u16)> {
    sim::balatro::public_fool_center_map()
}

/// The keys of the 150 jokers in the order the observation numbers them
/// (alphabetical).
#[pyfunction]
pub(crate) fn balatro_joker_keys() -> Vec<&'static str> {
	balatro::jokers_by_key().iter().map(|j| j.key()).collect()
}

/// The keys of the 32 vouchers in the order of the owned-voucher flags of
/// the `round_ctx` group (alphabetical).
#[pyfunction]
pub(crate) fn balatro_voucher_keys() -> Vec<&'static str> {
	balatro::vouchers_by_key().iter().map(|v| v.key()).collect()
}

/// The names of the 12 poker hands, from "Flush Five" to "High Card": the
/// order of the `hand_levels` group and of the hands in a step's info.
#[pyfunction]
pub(crate) fn balatro_hands() -> Vec<&'static str> {
	HandType::ALL.iter().map(|h| h.name()).collect()
}
