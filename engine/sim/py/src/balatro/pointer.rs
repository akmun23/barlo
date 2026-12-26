//! What a policy needs of the rules between two picks of a macro action.

use numpy::{PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::balatro::{
	ACT_DISCARD, ACT_PLAY, ACT_PLAY_HAND, ACT_REORDER_HAND, ACT_REORDER_JOKERS, HS_CTX, HandWords, MAX_HAND, MAX_PICKS,
	N_SEL_VERBS, sel_verb_index,
};
use sim::data::HandType;
use sim::obs::{ORDER_PROPOSAL_FEATURES, ORDER_PROPOSALS};

use super::vec_env::input;
use crate::rows::{borrow, slice};

/// The next pick: one of the hand cards, or to stop.
const NEXT: usize = MAX_HAND + 1;
const STOP: usize = MAX_HAND;
/// The scored plays of a row.
const PLAYS: usize = 64;
/// What each next pick leads to: for a play its share of the chips needed and
/// its chance to clear if it stops there, the best of both it can still reach
/// and how these compare with stopping now or with the best next pick; for a
/// discard the best play of the cards that stay.
const STEP: usize = 10;
const PROPOSALS: usize = 2 * ORDER_PROPOSALS;
/// An order proposal's features, and whether there is one.
const ORDER: usize = ORDER_PROPOSAL_FEATURES + 1;

/// The bits of `next`, none for stopping.
fn card(next: usize) -> u32 {
	if next == STOP { 0 } else { 1 << next }
}

fn play_features(have: u32, forced: u32, plays: &[i32], values: &[f32], out: &mut [f32]) {
	let mut best = [[0.0f32; 4]; NEXT];
	for (&mask, value) in plays.iter().zip(values.chunks_exact(2)) {
		let Ok(mask) = u32::try_from(mask) else { continue };
		for (next, best) in best.iter_mut().enumerate() {
			let then = have | card(next) | forced;
			if mask & then == then {
				best[2] = best[2].max(value[0]);
				best[3] = best[3].max(value[1]);
				if mask == then {
					best[0] = best[0].max(value[0]);
					best[1] = best[1].max(value[1]);
				}
			}
		}
	}
	// After stopping nothing more can be reached.
	let stop = best[STOP];
	best[STOP] = [stop[0], stop[1], stop[0], stop[1]];
	let top = best.iter().fold([f32::NEG_INFINITY; 2], |t, b| [t[0].max(b[2]), t[1].max(b[3])]);
	for (out, b) in out.chunks_exact_mut(STEP).zip(&best) {
		out[..8].copy_from_slice(&[
			b[0], b[1], b[2], b[3], b[0] - stop[0], b[1] - stop[1], b[2] - top[0], b[3] - top[1],
		]);
	}
}

fn discard_features(have: u32, plays: &[i32], values: &[f32], out: &mut [f32]) {
	for (&mask, value) in plays.iter().zip(values.chunks_exact(2)) {
		let Ok(mask) = u32::try_from(mask) else { continue };
		for (next, out) in out.chunks_exact_mut(STEP).enumerate() {
			if mask & (have | card(next)) == 0 {
				out[8] = out[8].max(value[0]);
				out[9] = out[9].max(value[1]);
			}
		}
	}
}

/// The facts of one pick step of every row, as the pointer network reads
/// them. All rows have made `step` picks (`picks`, padded with -1), or
/// stopped before (`done`).
///
/// Per row: `selector` is the selection verb, `spec` its fewest and most
/// picks and the cards on offer, `hctx` the hand's words, `plays` and
/// `values` the scored plays, and the `order_` arrays the complete orders
/// proposed. Writes, for each hand card and for stopping, whether it is legal
/// (`allow`), what it leads to (`leads`) and the best proposed order that goes
/// on with it (`orders`), and the hand formed so far (`hand`: a position in
/// `HandType::ALL`, 12 for none, -1 if the verb is neither a play nor a
/// discard).
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "the arrays of one batch")]
#[expect(clippy::needless_pass_by_value, reason = "pyo3 extracts arrays as owned read guards")]
pub(crate) fn balatro_pointer_facts(
	py: Python<'_>, step: usize, selector: PyReadonlyArrayDyn<'_, i32>, spec: PyReadonlyArrayDyn<'_, i32>,
	hctx: PyReadonlyArrayDyn<'_, i32>, plays: PyReadonlyArrayDyn<'_, i32>, values: PyReadonlyArrayDyn<'_, f32>,
	order_picks: PyReadonlyArrayDyn<'_, i32>, order_features: PyReadonlyArrayDyn<'_, f32>,
	order_valid: PyReadonlyArrayDyn<'_, bool>, order_selector: PyReadonlyArrayDyn<'_, i32>,
	picks: PyReadonlyArrayDyn<'_, i32>, done: PyReadonlyArrayDyn<'_, bool>, allow: &Bound<'_, PyArrayDyn<bool>>,
	leads: &Bound<'_, PyArrayDyn<f32>>, orders: &Bound<'_, PyArrayDyn<f32>>, hand: &Bound<'_, PyArrayDyn<i64>>,
) -> PyResult<()> {
	const F: usize = ORDER_PROPOSAL_FEATURES;
	let verb = |action| sel_verb_index(action).expect("a selection verb");
	let (any, discard, named) = (verb(ACT_PLAY), verb(ACT_DISCARD), verb(ACT_PLAY_HAND));
	let (order_jokers, order_hand) = (verb(ACT_REORDER_JOKERS), verb(ACT_REORDER_HAND));
	let n = selector.as_array().len();
	if step > MAX_PICKS {
		return Err(PyValueError::new_err("more picks than any action has"));
	}
	let selector = input(&selector, "selector", &[n])?;
	let spec = input(&spec, "spec", &[n, 3])?;
	let hctx = input(&hctx, "hctx", &[n, HS_CTX])?;
	let plays = input(&plays, "plays", &[n, PLAYS])?;
	let values = input(&values, "values", &[n, PLAYS, 2])?;
	let order_picks = input(&order_picks, "order_picks", &[n, PROPOSALS, MAX_PICKS])?;
	let order_features = input(&order_features, "order_features", &[n, PROPOSALS, F])?;
	let order_valid = input(&order_valid, "order_valid", &[n, PROPOSALS])?;
	let order_selector = input(&order_selector, "order_selector", &[n, PROPOSALS])?;
	let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
	let done = input(&done, "done", &[n])?;
	let mut allow = borrow(allow.as_unbound(), py, &[n, NEXT])?;
	let mut leads = borrow(leads.as_unbound(), py, &[n, NEXT, STEP])?;
	let mut orders = borrow(orders.as_unbound(), py, &[n, NEXT, ORDER])?;
	let mut hand = borrow(hand.as_unbound(), py, &[n])?;
	let (allow, leads, orders, hand) = (slice(&mut allow)?, slice(&mut leads)?, slice(&mut orders)?, slice(&mut hand)?);
	allow.fill(false);
	leads.fill(0.0);
	orders.fill(0.0);
	for i in 0..n {
		let verb = usize::try_from(selector[i]).ok().filter(|&v| v < N_SEL_VERBS)
			.ok_or_else(|| PyValueError::new_err("unknown selection verb"))?;
		let words = HandWords::new(hctx[i * HS_CTX..].first_chunk().expect("a whole row"));
		let made = &picks[i * MAX_PICKS..][..step];
		let mut chosen = 0u32;
		for &p in made.iter().filter(|&&p| p >= 0) {
			if p >= MAX_HAND as i32 {
				return Err(PyValueError::new_err("a pick past the last card"));
			}
			chosen |= 1 << p;
		}
		let reorder = verb == order_jokers || verb == order_hand;
		let declared = (verb == any).then_some(HandWords::NOTHING)
			.or_else(|| (named..named + HandType::ALL.len() - 1).contains(&verb).then(|| verb - named));
		let (lo, hi, elig) = (spec[3 * i], spec[3 * i + 1], spec[3 * i + 2].cast_unsigned() & ((1 << MAX_HAND) - 1));
		let allow = &mut allow[i * NEXT..][..NEXT];
		if done[i] {
			allow[STOP] = true;
		} else {
			let count = chosen.count_ones().cast_signed();
			let missing = if reorder { 0 } else { words.forced() & elig & !chosen };
			let (left, owed) = (hi - count, missing.count_ones().cast_signed());
			// The forced cards are picked like any other, and room is kept for them.
			let (cards, stop) = if let Some(declared) = declared {
				let rule = words.picks(declared, chosen);
				((rule.cards | missing) & !chosen, rule.can_stop)
			} else {
				let open = if owed > left { 0 } else if owed == left { missing } else { elig & !chosen };
				(open, count >= lo)
			};
			let cards = if left > 0 { cards } else { 0 };
			for (next, allow) in allow[..STOP].iter_mut().enumerate() {
				*allow = cards & card(next) != 0;
			}
			allow[STOP] = stop && missing == 0;
		}
		hand[i] = if declared.is_some() || verb == discard { words.hand_type(chosen) as i64 } else { -1 };
		let (plays, values) = (&plays[i * PLAYS..][..PLAYS], &values[2 * i * PLAYS..][..2 * PLAYS]);
		let leads = &mut leads[i * NEXT * STEP..][..NEXT * STEP];
		if declared.is_some() {
			play_features(chosen, words.forced(), plays, values, leads);
		} else if verb == discard {
			discard_features(chosen, plays, values, leads);
		} else if reorder && step < MAX_PICKS && made.iter().all(|&p| p >= 0) {
			let orders = &mut orders[i * NEXT * ORDER..][..NEXT * ORDER];
			for j in (i * PROPOSALS..(i + 1) * PROPOSALS).filter(|&j| order_valid[j] && order_selector[j] == selector[i]) {
				let order = &order_picks[j * MAX_PICKS..][..MAX_PICKS];
				if order[..step] != *made {
					continue;
				}
				let next = usize::try_from(order[step]).map_or(STOP, |p| p.min(STOP));
				let (best, features) = (&mut orders[next * ORDER..][..ORDER], &order_features[j * F..][..F]);
				if best[F] == 0.0 || features[0] > best[0] {
					best[..F].copy_from_slice(features);
					best[F] = 1.0;
				}
			}
		}
	}
	Ok(())
}
