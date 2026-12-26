//! `BalatroCoreVecEnv`: many `BalatroCoreEnv` games stepped together on a
//! thread pool.

use numpy::ndarray::Dimension;
use numpy::{
	Element, PyArrayDyn, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use siphasher::sip128::{Hasher128, SipHasher13};
use std::hash::Hasher;
use std::mem::size_of_val;
use std::slice;
use sim::card::{AnyCard, Card, CardMask, Kind, PlayingCard, SuitTest};
use sim::data::{BlindKind, Enhancement, Suit, Tarot};
use sim::game::{Game, Phase};
use sim::obs::{BuildPreview, ItemZone, build_preview, top_plays_limited, top_plays_typed_limited, unseen_pool};
use sim::balatro::{BalEnv, BalStepInfo, MAX_HAND, MAX_PICKS, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH};

use super::env::{config, config_error};
use super::outputs::Outputs;
use super::start_pool::{PyStartPool, start_point};
use super::step_info::infos_vec_to_dict;
use crate::args::{at, at_mut, parse_deck};
use crate::rows::{borrow, slice};

/// The values of the input array `a`, named `name` in errors.
///
/// # Errors
///
/// Returns a `ValueError` if `a` does not have the shape `shape` or is not
/// C-contiguous.
fn input<'a, T: Element, D: Dimension>(
	a: &'a PyReadonlyArray<'_, T, D>, name: &str, shape: &[usize],
) -> PyResult<&'a [T]> {
	if a.shape() != shape {
		return Err(PyValueError::new_err(format!(
			"{name} has shape {:?}, expected {shape:?}",
			a.shape()
		)));
	}
	if !a.is_c_contiguous() {
		return Err(PyValueError::new_err(format!("{name} is not C-contiguous")));
	}
	Ok(a.as_slice().expect("a C-contiguous array is one slice"))
}

/// `num_envs` games stepped together on `threads` threads, each as a
/// `BalatroCoreEnv` with the same keyword options. An env whose game ends
/// starts its next one in the same step.
///
/// The arrays of `reset_all` and `step_all` are the five of
/// `BalatroCoreEnv` with a leading axis of `num_envs`: `obs` float32
/// `(num_envs, 8282)`, `sel` float32 `(num_envs, 44)`, `masks` uint8
/// `(num_envs, 152)`, `specs` int32 `(num_envs, 32, 3)` and `hctx` int32
/// `(num_envs, 32)`, all C-contiguous.
///
/// Raises `ValueError` for what `BalatroCoreEnv` refuses and for a
/// `num_envs` or `threads` of 0.
#[pyclass(name = "BalatroCoreVecEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroVecEnv {
	envs: Vec<BalEnv>,
	/// Each env's recent build previews (see `sim::obs::build_preview`).
	previews: Vec<Vec<BuildPreview>>,
	pool: rayon::ThreadPool,
}

/// Columns of [`PyBalatroVecEnv::computed`]: whole-game values, rows and columns of the per-card values
/// (the rows are the card groups of the observation, in its order), and the listed plays.
const COMP_GLOB: usize = 34;
const COMP_ROWS: usize = 78;
const COMP_COLS: usize = 4;
const COMP_PLAYS: usize = 64;
const DIRECT_GLOB: usize = 61;
const DIRECT_ITEM: usize = 4;
const DIRECT_SIZE: usize = DIRECT_GLOB + COMP_ROWS * DIRECT_ITEM;

// A planet's intrinsic level increment (not Joker-aware score prediction),
// keyed to the actual hand's yield and historical use. Fool copies a known
// previous planet; unobserved, debuffed and non-planet cards stay masked.
fn planet_features(g: &Game, out: &mut [f32]) {
    let total = g.hands.iter().map(|h| h.played).sum::<f64>();
    let mut write = |slot: usize, c: &Card| {
        if c.core.face_down || c.core.debuff { return; }
        let kind = if c.kind == Kind::Tarot(Tarot::Fool) { g.history.last_tarot_planet } else { Some(c.kind) };
        let Some(Kind::Planet(p)) = kind else { return; };
        let h = p.hand();
        let l = &g.hands[h];
        let mut upgraded = g.hands;
        upgraded.level_up(h, 1.0);
        let q = &upgraded[h];
        out[DIRECT_GLOB + slot * DIRECT_ITEM..DIRECT_GLOB + (slot + 1) * DIRECT_ITEM].copy_from_slice(&[
            1.0, l.level.max(0.0).ln_1p() as f32, (l.played / total.max(1.0)) as f32,
            ((q.chips*q.mult + 1.0) / (l.chips*l.mult + 1.0)).ln().clamp(-20.0, 20.0) as f32,
        ]);
    };
    for (i,c) in g.areas.consumables.iter().take(10).enumerate() { write(44+i,c); }
    for (i,c) in g.areas.shop_jokers.iter().take(8).enumerate() { if let AnyCard::Card(c)=c { write(54+i,c); } }
    for (i,c) in g.areas.pack_cards.iter().take(8).enumerate() { if let AnyCard::Card(c)=c { write(70+i,c); } }
}

/// Whether the ranks (bit r for rank 2..=14) hold a straight, with an ace also low.
fn straight(ranks: u32, need: u32, shortcut: bool) -> bool {
	let ranks = ranks | (ranks >> 14 & 1) << 1;
	let (mut run, mut gap) = (0, false);
	for r in 1..=14 {
		if ranks >> r & 1 != 0 {
			run += 1;
			gap = false;
			if run >= need {
				return true;
			}
		} else if shortcut && !gap && run > 0 {
			gap = true;
		} else {
			run = 0;
			gap = false;
		}
	}
	false
}

/// Public facts that the observation lacks: the whole deck's enhancements, seals, editions and size (its order
/// stays hidden), what The Fool would copy, and in a round the chances to draw to a flush or a straight.
fn facts(g: &Game, out: &mut [f32]) {
	let a = &g.areas;
	for c in a.deck.iter().chain(&a.hand.cards).chain(&a.play).chain(&a.discard) {
		if c.enhancement != Enhancement::Base {
			out[c.enhancement as usize - 1] += 0.125;
		}
		if let Some(seal) = c.seal {
			out[8 + seal as usize] += 0.125;
		}
		out[12] += if c.core.edition.is_some() { 0.125 } else { 0.0 };
		out[13] += 1.0 / 52.0;
	}
	out[18] = match g.history.last_tarot_planet {
		Some(Kind::Tarot(t)) => 1.0 + f32::from(t as u8),
		Some(Kind::Planet(p)) => 31.0 + f32::from(p as u8),
		_ => 0.0,
	};
	if g.flow.phase != Phase::Round {
		return;
	}
	let flags = a.eval_flags();
	let seen = || a.hand.cards.iter().filter(|c| !c.core.face_down);
	// With the cards discarded unseen: without them the counts would tell which those were.
	let unseen = || unseen_pool(a);
	let left = unseen().count().max(1) as f32;
	let of = |c: &PlayingCard, s: Suit| c.is_suit(s, SuitTest::Flush, flags.smeared);
	// Which unseen cards The Pillar weakens does not show, and a weakened Wild card has one suit only.
	let pillar = g.blind.active(BlindKind::Pillar);
	let later = |c: &PlayingCard, s: Suit| of(c, s) || pillar && c.enhancement == Enhancement::Wild;
	let (held, more) = Suit::ALL.iter().map(|&s| (seen().filter(|c| of(c, s)).count(), unseen().filter(|c| later(c, s)).count()))
		.max().unwrap_or((0, 0));
	let ranks = seen().filter(|c| c.enhancement != Enhancement::Stone).fold(0u32, |m, c| m | 1 << (c.rank as u32));
	out[14] = held as f32 / 5.0;
	out[15] = more as f32 / left;
	let Some(four_fingers) = sim::joker_belief::public_joker_active(g, sim::data::Joker::FourFingers) else { return; };
	let Some(shortcut) = sim::joker_belief::public_joker_active(g, sim::data::Joker::Shortcut) else { return; };
	let need = if four_fingers { 4 } else { 5 };
	let ready = straight(ranks, need, shortcut);
	out[16] = if ready { 0.0 } else {
		unseen().filter(|c| c.enhancement != Enhancement::Stone && straight(ranks | 1 << (c.rank as u32), need, shortcut)).count() as f32 / left
	};
	out[17] = f32::from(u8::from(ready));
}

/// What a player could work out from the visible game, written for the policy instead of learnt by it.
///
/// In a round: what the plays score (face-down cards are redealt, chance is sampled). Outside: how the build
/// measures up to the coming blinds, and what each item on offer or owned joker changes about that.
fn compute(
	g: &Game, cache: &mut Vec<BuildPreview>, glob: &mut [f32], items: &mut [f32], plays: &mut [i32],
	values: &mut [f32], direct: &mut [f32],
) {
	glob.fill(0.0);
	items.fill(0.0);
	plays.fill(-1);
	values.fill(0.0);
	facts(g, &mut glob[14..33]);
    if !direct.is_empty() {
        direct.fill(0.0);
        planet_features(g, direct);
    }
	let mut g = g.clone();
	g.update_derived();
	let feat = |x: f64| x as f32;
	if g.flow.phase == Phase::Round {
		let need = (g.blind.chips - g.round.chips).max(1.0);
		let hands = g.round.hands_left.max(1.0);
		let top = if !direct.is_empty() && !sim::obs::hidden_scoring_state(&g.areas) {
            let mut types = [[0.0f32; 5]; 12];
            let top = top_plays_typed_limited(&g, COMP_PLAYS, MAX_HAND, &mut types);
            direct[0] = 1.0;
            for (i,r) in types.iter().enumerate() { direct[1+i*5..1+(i+1)*5].copy_from_slice(r); }
            top
        } else { top_plays_limited(&g, COMP_PLAYS, MAX_HAND) };
		let share = |x: f64| feat((x / need).clamp(0.0, 1.0));
		let log = |x: f64| feat(((x + 1.0) / need).ln().clamp(-6.0, 3.0));
		for (k, c) in top.iter().enumerate() {
			plays[k] = i32::try_from(c.mask.bits()).expect("a hand mask fits");
			values[2 * k] = share(c.mean);
			values[2 * k + 1] = feat(c.p_clear);
		}
		if let Some(first) = top.first() {
			let best = top.iter().map(|c| c.mean).fold(0.0, f64::max);
			glob[0] = 1.0;
			glob[1] = share(best);
			glob[2] = log(best);
			glob[3] = feat(first.p_clear);
			glob[4] = log(best * hands);
			glob[5] = feat((best * hands / need).min(4.0));
			glob[6] = feat((first.min / need).clamp(0.0, 1.0));
			// Per hand card: the best play with it, the best one that leaves it, and whether the best play uses it.
			for card in 0..MAX_HAND {
				let has = |m: CardMask| (m.bits() >> card) & 1 != 0;
				if card >= g.areas.hand.cards.len() {
					break;
				}
				let of = |with: bool| top.iter().filter(|c| has(c.mask) == with).map(|c| c.mean).fold(0.0, f64::max);
				items[COMP_COLS * card..COMP_COLS * (card + 1)].copy_from_slice(&[
					share(of(true)), share(of(false)), f32::from(u8::from(has(first.mask))), 1.0,
				]);
			}
		}
		return;
	}
	let Some(preview) = build_preview(&g, cache) else {
		return;
	};
	glob[7] = 1.0;
	for (k, c) in [&preview.cap_boss, &preview.cap_next].into_iter().enumerate() {
		glob[8 + 3 * k..11 + 3 * k].copy_from_slice(&[c.log_ratio(), c.ratio_feat(), feat(c.p_clear)]);
	}
	let zones = [
		(24, 20, ItemZone::Joker, g.areas.jokers.len()),
		(44, 10, ItemZone::Consumable, g.areas.consumables.len()),
		(54, 8, ItemZone::ShopCard, g.areas.shop_jokers.len()),
		(62, 4, ItemZone::ShopVoucher, g.areas.shop_vouchers.len()),
		(70, 8, ItemZone::Pack, g.areas.pack_cards.len()),
	];
	for (at, room, zone, n) in zones {
		for i in 0..n.min(room) {
			if let Some(p) = preview.item_feats(&g, zone, i) {
				items[COMP_COLS * (at + i)..COMP_COLS * (at + i + 1)].copy_from_slice(&p.to_columns());
			}
		}
	}
}

#[pymethods]
impl PyBalatroVecEnv {
	/// Only a legal singleton is trivially order-equivalent. Score equality,
	/// especially under one secret RNG state, does not prove terminal-state
	/// equivalence of a multi-card play. Preserve its exact ordered macro.
	#[expect(clippy::needless_pass_by_value, reason = "pyo3 extracts inputs as owned read guards")]
	fn any_order(
		&self, py: Python<'_>, picks: PyReadonlyArray2<'_, i32>, active: PyReadonlyArray1<'_, u8>,
	) -> PyResult<Vec<bool>> {
		let n = self.envs.len();
		let (picks, active) = (input(&picks, "picks", &[n, MAX_PICKS])?, input(&active, "active", &[n])?);
		Ok(py.detach(|| self.pool.install(|| {
			self.envs.par_iter().zip(picks.par_chunks(MAX_PICKS)).zip(active).map(|((env, picks), &on)| {
				let g = env.game();
				on != 0 && picks[0] >= 0 && (picks[0] as usize) < MAX_HAND
					&& picks[1..].iter().all(|&p| p == -1)
					&& g.check(sim::Action::Play(CardMask::from_bits(1 << picks[0]))).is_ok()
			}).collect()
		})))
	}
	/// Compact rows in caller order. Unknown history must never enter the packet,
	/// even when the caller inspects an unsupported root for diagnostics.
	fn public_contexts_into(
		&self, py: Python<'_>, lanes: Vec<usize>, counts: &Bound<'_, PyArrayDyn<i32>>,
		context: &Bound<'_, PyArrayDyn<f32>>,
	) -> PyResult<()> {
		const ZONES: usize = sim::balatro::ACTOR_ZONE_LIMITS.len();
		const WIDTH: usize = sim::obs::TAG_CONTEXT_COLUMNS + sim::obs::PUBLIC_HISTORY_CONTEXT_V1_COLUMNS
			+ sim::obs::PUBLIC_DISCARD_CONTEXT_V1_COLUMNS + 3 + sim::obs::PUBLIC_COPY_CONTEXT_V1_COLUMNS
			+ sim::joker_belief::PUBLIC_JOKER_MEMORY_COLUMNS + 1
			+ sim::obs::MAX_HAND * sim::belief::PUBLIC_SLOT_MARK_COLUMNS
			+ sim::balatro::PUBLIC_RESOURCE_CONTEXT_V1_COLUMNS;
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public context lane"));
		}
		let mut counts = borrow(counts.as_unbound(), py, &[lanes.len(), ZONES])?;
		let mut context = borrow(context.as_unbound(), py, &[lanes.len(), WIDTH])?;
		let rows = (lanes, slice(&mut counts)?.par_chunks_mut(ZONES), slice(&mut context)?.par_chunks_mut(WIDTH));
		py.detach(|| self.pool.install(|| {
			rows.into_par_iter().for_each(|(i, counts, row)| {
				let g = self.envs[i].game();
				counts.copy_from_slice(&sim::balatro::actor_zone_counts(g).map(sim::num::id));
				let known = !g.history.raw_history_unknown;
				let mut offset = 0;
				let mut append = |segment: &[f32]| {
					row[offset..offset + segment.len()].copy_from_slice(segment);
					offset += segment.len();
				};
				append(&sim::obs::public_tag_context(g));
				if known {
					append(&sim::obs::public_history_context_v1(g));
				} else {
					append(&[0.0; sim::obs::PUBLIC_HISTORY_CONTEXT_V1_COLUMNS]);
				}
				append(&sim::obs::public_discard_context_v1(g));
				append(&[1.0, f32::from(known), 1.0]);
				append(&sim::obs::public_copy_context_v1(g));
				append(&sim::joker_belief::public_joker_memory(g));
				append(&[f32::from(sim::belief::public_hidden_marks_available(g))]);
				append(sim::belief::public_hidden_slot_marks(g).as_flattened());
				append(&sim::balatro::public_resource_context_v1(g));
			});
		}));
		Ok(())
	}

	/// Score the first two positive computed masks and write padded proposal tables.
	#[expect(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "typed numpy proposal buffers")]
	fn public_orders_into(
		&self, py: Python<'_>, lanes: Vec<usize>, plays: PyReadonlyArray2<'_, i32>,
		picks: &Bound<'_, PyArrayDyn<i32>>, features: &Bound<'_, PyArrayDyn<f32>>,
		valid: &Bound<'_, PyArrayDyn<bool>>, selectors: &Bound<'_, PyArrayDyn<i32>>,
		masks: &Bound<'_, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		const P: usize = 2 * sim::obs::ORDER_PROPOSALS;
		const F: usize = sim::obs::ORDER_PROPOSAL_FEATURES;
		let n = lanes.len();
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public order lane"));
		}
		let plays = input(&plays, "plays", &[n, COMP_PLAYS])?;
		let mut picks = borrow(picks.as_unbound(), py, &[n, P, MAX_PICKS])?;
		let mut features = borrow(features.as_unbound(), py, &[n, P, F])?;
		let mut valid = borrow(valid.as_unbound(), py, &[n, P])?;
		let mut selectors = borrow(selectors.as_unbound(), py, &[n, P])?;
		let mut masks = borrow(masks.as_unbound(), py, &[n, P])?;
		let rows = (lanes, plays.par_chunks(COMP_PLAYS), slice(&mut picks)?.par_chunks_mut(P * MAX_PICKS),
			slice(&mut features)?.par_chunks_mut(P * F), slice(&mut valid)?.par_chunks_mut(P),
			slice(&mut selectors)?.par_chunks_mut(P), slice(&mut masks)?.par_chunks_mut(P));
		py.detach(|| self.pool.install(|| {
			rows.into_par_iter().try_for_each(|(i, plays, picks, features, valid, selectors, masks)| {
				picks.fill(-1);
				features.fill(0.0);
				valid.fill(false);
				selectors.fill(-1);
				masks.fill(0);
				let mut roots = [CardMask::EMPTY; 2];
				let mut len = 0;
				for &m in plays.iter().filter(|&&m| m > 0).take(2) {
					if m >= 1 << MAX_HAND { return Err("invalid public order mask"); }
					roots[len] = CardMask::from_bits(m as u32);
					len += 1;
				}
				let env = &self.envs[i];
				let (joker, held) = env.order_available();
				let proposals = sim::obs::order_proposals(env.game(), &roots[..len], joker, held);
				if proposals.len() > P { return Err("order proposal overflow"); }
				for (j, p) in proposals.iter().enumerate() {
					if proposals[..j].iter().any(|q| (q.selector, q.mask, q.picks) == (p.selector, p.mask, p.picks)) {
						return Err("duplicate order proposal");
					}
					picks[j * MAX_PICKS..(j + 1) * MAX_PICKS].copy_from_slice(&p.picks);
					features[j * F..(j + 1) * F].copy_from_slice(&p.features);
					valid[j] = true;
					selectors[j] = p.selector;
					masks[j] = i32::try_from(p.mask).map_err(|_| "invalid proposal source mask")?;
				}
				Ok(())
			})
		})).map_err(PyValueError::new_err)
	}

	/// Bounded full legal-order proposals from the same public candidate masks.
	fn public_order_proposals(&self, py: Python<'_>, lanes:Vec<usize>, masks:Vec<Vec<u32>>) -> PyResult<Vec<Vec<(i32,Vec<i32>,u32,Vec<f32>)>>> {
		if lanes.len()!=masks.len() || lanes.iter().enumerate().any(|(k,&i)|i>=self.envs.len()||lanes[..k].contains(&i)) || masks.iter().any(|m|m.len()>2||m.iter().any(|&v|v==0||v>=1<<MAX_HAND)) {return Err(PyValueError::new_err("invalid public order proposal roots/masks"));}
		Ok(py.detach(||self.pool.install(||lanes.par_iter().zip(&masks).map(|(&i,m)|{
			let env=&self.envs[i];let (joker,held)=env.order_available();let m:Vec<_>=m.iter().copied().map(CardMask::from_bits).collect();
			sim::obs::order_proposals(env.game(),&m,joker,held).into_iter().map(|p|(p.selector,p.picks.to_vec(),p.mask,p.features.to_vec())).collect()
		}).collect())))
	}

    /// Public remembered concealed inventory belief (availability + Joker counts).
    fn public_joker_memories(&self, lanes:Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
        if lanes.iter().any(|&i|i>=self.envs.len()) {return Err(PyValueError::new_err("invalid public Joker memory lane"));}
        Ok(lanes.into_iter().map(|i|sim::joker_belief::public_joker_memory(self.envs[i].game()).to_vec()).collect())
    }

	/// Exact public hand/Joker occupancy, including unsupported overflow.
	fn actor_counts(&self, lanes: Vec<usize>) -> PyResult<Vec<(usize, usize)>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) { return Err(PyValueError::new_err("invalid actor-count lane")); }
		Ok(lanes.into_iter().map(|i| { let cards = &self.envs[i].game().areas; (cards.hand.cards.len(), cards.jokers.len()) }).collect())
	}

	/// The actual (hide_face_down, reorder_mask) flags shared by all lanes.
	fn actor_public_config(&self) -> PyResult<(bool, bool)> {
		let first = self.envs.first().ok_or_else(|| PyValueError::new_err("empty actor lanes"))?.actor_public_config();
		if self.envs.iter().any(|e| e.actor_public_config() != first) {
			return Err(PyValueError::new_err("mixed actor public configs"));
		}
		Ok(first)
	}

	/// Exact occupancy for every represented public zone, even on overflow.
	fn actor_zone_counts(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<usize>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid actor-zone-count lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::balatro::actor_zone_counts(self.envs[i].game()).to_vec()).collect())
	}

	/// The public Orbital targets and active/triggered held-tag counts for
	/// the requested lanes. This additive research API leaves obs unchanged.
	fn tag_contexts(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid tag context lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::obs::public_tag_context(self.envs[i].game()).to_vec()).collect())
	}
	/// Availability plus 32 rows of eight witnessed concealed-slot marks.
	/// Unavailable posterior is explicit and still retains publicly witnessed marks.
	fn public_hidden_slot_contexts_v1(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public hidden-slot lane"));
		}
		Ok(lanes.into_iter().map(|i| {
			let game = self.envs[i].game();
			let mut out = Vec::with_capacity(1 + sim::obs::MAX_HAND * sim::belief::PUBLIC_SLOT_MARK_COLUMNS);
			out.push(f32::from(sim::belief::public_hidden_marks_available(game)));
			out.extend(sim::belief::public_hidden_slot_marks(game).into_iter().flatten());
			out
		}).collect())
	}

	/// Sampled trajectories that encountered a public sorting law not yet supported.
	fn hypothetical_sort_errors(&self, lanes: Vec<usize>) -> PyResult<Vec<bool>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid hypothetical sort lane"));
		}
		Ok(lanes.into_iter().map(|i| self.envs[i].game().hypothetical_sort_error()).collect())
	}

    /// Whether a public-world canonical uniform RNG label was used.
    fn hypothetical_rng_order_approximations(&self, lanes: Vec<usize>) -> PyResult<Vec<bool>> {
        if lanes.iter().any(|&i| i >= self.envs.len()) { return Err(PyValueError::new_err("invalid approximate RNG order lane")); }
        Ok(lanes.into_iter().map(|i| self.envs[i].game().hypothetical_rng_order_approximate()).collect())
    }

	/// Whether the lane has native recorded public history rather than a raw dump.
	fn public_history_complete(&self, lanes: Vec<usize>) -> PyResult<Vec<bool>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public history lane"));
		}
		Ok(lanes.into_iter().map(|i| !self.envs[i].game().history.raw_history_unknown).collect())
	}
	/// Remembered public run history for the requested lanes, versioned separately
	/// from flat actor rows. Exact clean use requires replay from a fresh run;
	/// dump loading rejects missing required history fields.
	fn public_history_contexts_v1(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public history lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::obs::public_history_context_v1(self.envs[i].game()).to_vec()).collect())
	}
	/// Known public resource configuration, no future offers or hidden identity.
	fn public_resource_contexts_v1(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public resource lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::balatro::public_resource_context_v1(self.envs[i].game()).to_vec()).collect())
	}
	/// Public played-card belief, separate from legacy actor rows.
	fn public_copy_contexts_v1(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public copy history lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::obs::public_copy_context_v1(self.envs[i].game()).to_vec()).collect())
	}
	/// Exact visible discard composition; no discarded-unseen identities.
	fn public_discard_contexts_v1(&self, lanes: Vec<usize>) -> PyResult<Vec<Vec<f32>>> {
		if lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid public discard lane"));
		}
		Ok(lanes.into_iter().map(|i| sim::obs::public_discard_context_v1(self.envs[i].game()).to_vec()).collect())
	}
	/// Research-only public capacity of candidate action sequences, per active
	/// lane. No game state is exported. Each sequence uses the same independent
	/// hypothetical futures, and the actual simulator consumes hands/cards.
	fn budget_previews(
		&self, py: Python<'_>, lanes: Vec<usize>, plans: Vec<Vec<Vec<String>>>, worlds: usize,
	) -> PyResult<Vec<Vec<Vec<f32>>>> {
		if lanes.len() != plans.len() || worlds == 0 || lanes.iter().any(|&i| i >= self.envs.len()) {
			return Err(PyValueError::new_err("invalid budget preview lanes or worlds"));
		}
		let plans = plans.into_iter().map(|p| p.into_iter().map(|seq| {
			seq.into_iter().map(|s| s.parse::<sim::actions::Action>()
				.map_err(|e| PyValueError::new_err(e.to_string()))).collect::<PyResult<Vec<_>>>()
		}).collect::<PyResult<Vec<_>>>()).collect::<PyResult<Vec<_>>>()?;
		Ok(py.detach(|| self.pool.install(|| {
			lanes.par_iter().zip(&plans).map(|(&i, p)| {
				p.iter().map(|seq| sim::obs::budget_preview(self.envs[i].game(), seq, worlds).to_vec()).collect()
			}).collect()
		})))
	}
	/// Computed inputs of the envs with `active` != 0 (the other rows are left as they are): float32 `glob`
	/// (n, 34) and `items` (n, 78, 4), int32 `plays` (n, 64) card masks (-1: none), float32 `values` (n, 64, 2)
	/// with each play's share of the chips still needed and its chance to clear.
	#[expect(clippy::needless_pass_by_value, reason = "pyo3 extracts `active` as an owned read guard")]
	#[pyo3(signature = (active, glob, items, plays, values, direct=None))]
	fn computed<'py>(
		&mut self, py: Python<'py>, active: PyReadonlyArray1<'py, u8>, glob: &Bound<'py, PyArrayDyn<f32>>,
		items: &Bound<'py, PyArrayDyn<f32>>, plays: &Bound<'py, PyArrayDyn<i32>>,
		values: &Bound<'py, PyArrayDyn<f32>>, direct: Option<&Bound<'py, PyArrayDyn<f32>>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let active = input(&active, "active", &[n])?;
		let mut a = borrow(glob.as_unbound(), py, &[n, COMP_GLOB])?;
		let mut b = borrow(items.as_unbound(), py, &[n, COMP_ROWS, COMP_COLS])?;
		let mut c = borrow(plays.as_unbound(), py, &[n, COMP_PLAYS])?;
		let mut d = borrow(values.as_unbound(), py, &[n, COMP_PLAYS, 2])?;
		let (a, b, c, d) = (slice(&mut a)?, slice(&mut b)?, slice(&mut c)?, slice(&mut d)?);
		let (pool, envs, previews) = (&self.pool, &self.envs, &mut self.previews);
        if let Some(direct) = direct {
            let mut guard = borrow(direct.as_unbound(), py, &[n, DIRECT_SIZE])?;
            let e = slice(&mut guard)?;
            py.detach(|| pool.install(|| {
                envs.par_iter().zip(previews).zip(active)
                    .zip(a.par_chunks_mut(COMP_GLOB)).zip(b.par_chunks_mut(COMP_ROWS * COMP_COLS))
                    .zip(c.par_chunks_mut(COMP_PLAYS)).zip(d.par_chunks_mut(COMP_PLAYS * 2))
                    .zip(e.par_chunks_mut(DIRECT_SIZE)).with_max_len(8)
                    .for_each(|(((((((env, cache), &on), a), b), c), d), e)| {
                        if on != 0 { compute(env.game(), cache, a, b, c, d, e); }
                    });
            }));
            return Ok(());
        }
        py.detach(|| pool.install(|| {
			envs.par_iter().zip(previews).zip(active)
				.zip(a.par_chunks_mut(COMP_GLOB)).zip(b.par_chunks_mut(COMP_ROWS * COMP_COLS))
				.zip(c.par_chunks_mut(COMP_PLAYS)).zip(d.par_chunks_mut(COMP_PLAYS * 2))
				.with_max_len(8)
				.for_each(|((((((env, cache), &on), a), b), c), d)| {
					if on != 0 {
						compute(env.game(), cache, a, b, c, d, &mut []);
					}
				});
		}));
		Ok(())
	}

	#[new]
	#[pyo3(signature = (num_envs, threads = 16, **options))]
	fn new(
		num_envs: usize, threads: usize, options: Option<&Bound<'_, PyDict>>,
	) -> PyResult<PyBalatroVecEnv> {
		if num_envs == 0 {
			return Err(PyValueError::new_err("num_envs must be > 0"));
		}
		if threads == 0 {
			return Err(PyValueError::new_err("threads must be > 0"));
		}
		let cfg = config(options)?;
		let pool = rayon::ThreadPoolBuilder::new()
			.num_threads(threads)
			.build()
			.map_err(|e| PyValueError::new_err(format!("cannot build thread pool: {e}")))?;
		let envs: Result<Vec<BalEnv>, _> = pool.install(|| {
			(0..num_envs)
				.into_par_iter()
				.map(|_| BalEnv::try_new(cfg.clone()))
				.collect()
		});
		Ok(PyBalatroVecEnv {
			envs: envs.map_err(config_error)?,
			previews: vec![Vec::new(); num_envs],
			pool,
		})
	}

	/// Starts a game in every env and writes the five arrays. `seeds` is a
	/// uint64 array `(num_envs,)` of seed indices, one for each env's new
	/// run. Raises `ValueError`, and starts nothing, for an array of the
	/// wrong shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the seeds and the five output arrays, and pyo3 extracts `seeds` as an owned read guard"
	)]
	fn reset_all<'py>(
		&mut self, py: Python<'py>, seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let seeds = input(&seeds, "seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		self.previews.iter_mut().for_each(Vec::clear);
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(seeds)
					.zip(rows)
					.try_for_each(|((env, &seed), row)| {
						env.reset_index(seed)?;
						row.write(env);
						Ok::<(), sim::belief::HiddenWorldError>(())
					})
			})
		}).map_err(|e| PyValueError::new_err(e.to_string()))?;
		Ok(())
	}

	/// Takes one step in every env and writes the five arrays.
	///
	/// `actions` is an int32 array `(num_envs,)`. `picks` is an int32 array
	/// `(num_envs, 5)`: each env's cards as for `BalatroCoreEnv.step_into`,
	/// ended by a negative entry if there are fewer than 5. `reset_seeds` is
	/// a uint64 array `(num_envs,)`: the seed index of the game an env
	/// starts if this step ends its game; its arrays then show the new game.
	///
	/// Returns a dict with the keys of `BalatroCoreEnv.step_into`, each an
	/// array with a row per env: float32 `reward`, `earned` and `deck_drop`,
	/// float64 `score` and `hand_score`, bool `terminated`, `truncated`,
	/// `won`, `illegal`, `dead_end`, `reorder_unneeded` and `round_start`,
	/// float32 `deck_metrics`
	/// `(num_envs, 5)`, and int32 `(num_envs,)` for the others.
	///
	/// Raises `ValueError`, and steps no env, for an array of the wrong
	/// shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes actions, picks, reset seeds and the five output arrays, and pyo3 extracts the three inputs as owned read guards"
	)]
	fn step_all<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, reset_seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let reset_seeds = input(&reset_seeds, "reset_seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs, previews) = (&self.pool, &mut self.envs, &mut self.previews);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(previews)
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(reset_seeds)
					.zip(rows)
					.map(|(((((env, cache), &action), picks), &seed), row)| {
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let k = if picks[k..].iter().all(|&c| c == -1) { k } else { picks.len() };
						let info = env.step_select(action, &picks[..k]);
						if info.terminated || info.truncated {
							cache.clear();
							env.reset_index(seed)?;
						}
						row.write(env);
						Ok(info)
					})
					.collect::<Result<Vec<_>, sim::belief::HiddenWorldError>>()
			})
		}).map_err(|e| PyValueError::new_err(e.to_string()))?;
		infos_vec_to_dict(py, &infos)
	}

	/// Reset selected slots without changing the other games or output rows.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes seed/active inputs and five output arrays"
	)]
	fn reset_active<'py>(
		&mut self, py: Python<'py>, seeds: PyReadonlyArray1<'py, u64>,
		active: PyReadonlyArray1<'py, u8>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, masks: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let seeds = input(&seeds, "seeds", &[n])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		// Every new/reseeded episode is a cold preview, including parity worlds.
		for (cache, &on) in self.previews.iter_mut().zip(active) {
			if on != 0 {
				cache.clear();
			}
		}
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(seeds)
					.zip(active)
					.zip(rows)
					.try_for_each(|(((env, &seed), &on), row)| {
						if on != 0 {
							env.reset_index(seed)?;
							row.write(env);
						}
						Ok::<(), sim::belief::HiddenWorldError>(())
					})
			})
		}).map_err(|e| PyValueError::new_err(e.to_string()))?;
		Ok(())
	}

	/// Step selected slots, without resetting terminal games. Terminal and
	/// inactive output rows are unchanged. Inactive info columns are defaults.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes actions/picks/active inputs and five output arrays"
	)]
	fn step_active<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, active: PyReadonlyArray1<'py, u8>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(active)
					.zip(rows)
					.map(|((((env, &action), picks), &on), row)| {
						if on == 0 {
							return BalStepInfo::default();
						}
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let k = if picks[k..].iter().all(|&c| c == -1) { k } else { picks.len() };
						let info = env.step_select(action, &picks[..k]);
						if !info.terminated && !info.truncated {
							row.write(env);
						}
						info
					})
					.collect()
			})
		});
		infos_vec_to_dict(py, &infos)
	}

	/// Active rollout step, writing [illegal, terminated, truncated, won, capacity_overflow, unsupported_public_evidence] into a caller-owned uint8 array (n,6).
	#[expect(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "one call passes actions, picks, active and preallocated output buffers")]
	fn step_active_flags<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, active: PyReadonlyArray1<'py, u8>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>, flags: &Bound<'py, PyArrayDyn<u8>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let mut flag_guard = borrow(flags.as_unbound(), py, &[n, 6])?;
		let flags = slice(&mut flag_guard)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| pool.install(|| {
			envs.par_iter_mut().zip(actions).zip(picks.par_chunks(MAX_PICKS))
				.zip(active).zip(rows).zip(flags.par_chunks_mut(6))
				.for_each(|(((((env, &action), picks), &on), row), flags)| {
					if on == 0 { flags.fill(0); return; }
					let k = picks.iter().take_while(|&&c| c >= 0).count();
						let k = if picks[k..].iter().all(|&c| c == -1) { k } else { picks.len() };
					let info = env.step_select(action, &picks[..k]);
					if !info.terminated && !info.truncated { row.write(env); }
					flags.copy_from_slice(&[u8::from(info.illegal),u8::from(info.terminated),u8::from(info.truncated),u8::from(info.won),u8::from(info.capacity_overflow),u8::from(info.unsupported_public_evidence)]);
				});
		}));
		Ok(())
	}

	/// Fingerprint selected observation rows without allocating Python bytes or
	/// copying unneeded rows. Every bit of all five actor inputs is included.
	#[expect(clippy::too_many_arguments, clippy::needless_pass_by_value,
		reason = "one call passes five typed observation buffers and selected row indices")]
	fn policy_fingerprints<'py>(
		&self, py: Python<'py>, indices: PyReadonlyArray1<'py, i64>,
		obs: PyReadonlyArray<'py, f32, numpy::IxDyn>,
		sel: PyReadonlyArray<'py, f32, numpy::IxDyn>,
		masks: PyReadonlyArray<'py, u8, numpy::IxDyn>,
		specs: PyReadonlyArray<'py, i32, numpy::IxDyn>,
		hctx: PyReadonlyArray<'py, i32, numpy::IxDyn>,
	) -> PyResult<Vec<(u64, u64)>> {
		let n = self.envs.len();
		let ids = input(&indices, "indices", &[indices.shape()[0]])?;
		let obs = input(&obs, "obs", &[n, OBS_SIZE])?;
		let sel = input(&sel, "sel", &[n, SEL_F])?;
		let masks = input(&masks, "masks", &[n, N_ACTIONS])?;
		let specs = input(&specs, "specs", &[n, N_SEL_VERBS, SPEC_WIDTH])?;
		let hctx = input(&hctx, "hctx", &[n, HS_CTX])?;
		let ids: Vec<usize> = ids.iter().map(|&i| {
			usize::try_from(i).ok().filter(|&j| j < n)
				.ok_or_else(|| PyValueError::new_err("policy index out of bounds"))
		}).collect::<PyResult<_>>()?;
		// SAFETY: f32 and i32 are plain initialized scalars; a shared byte
		// view has the same lifetime and no stronger alignment requirement.
		let obs = unsafe { slice::from_raw_parts(obs.as_ptr().cast::<u8>(), size_of_val(obs)) };
		let sel = unsafe { slice::from_raw_parts(sel.as_ptr().cast::<u8>(), size_of_val(sel)) };
		let specs = unsafe { slice::from_raw_parts(specs.as_ptr().cast::<u8>(), size_of_val(specs)) };
		let hctx = unsafe { slice::from_raw_parts(hctx.as_ptr().cast::<u8>(), size_of_val(hctx)) };
		fn row(a: &[u8], i: usize, width: usize) -> &[u8] { &a[i * width..(i + 1) * width] }
		let out = py.detach(|| self.pool.install(|| ids.par_iter().map(|&i| {
			let mut h = SipHasher13::new_with_keys(0x87ed_816d_7f37_a52c,0x3824_e192_b589_f4a0);
			h.write(row(obs, i, OBS_SIZE*4));
			h.write(row(sel, i, SEL_F*4));
			h.write(row(masks, i, N_ACTIONS));
			h.write(row(specs, i, N_SEL_VERBS*SPEC_WIDTH*4));
			h.write(row(hctx, i, HS_CTX*4));
			let v = h.finish128();
			(v.h1, v.h2)
		}).collect()));
		Ok(out)
	}

	/// Research build: in each env with `active` != 0, looks at its face-down hand cards in both sort orders,
	/// with the game's own sorts and moves, and puts the hand back. Returns a bool per env: whether it sorted
	/// (not without a face-down hand card, or if both orders are known already).
	///
	/// This is no step, and the five arrays of the last step stay right. What is learnt shows wherever hidden
	/// cards are redealt: in `computed`, and in resets with `reseed` from a point that holds the evidence.
	#[expect(clippy::needless_pass_by_value, reason = "pyo3 extracts `active` as an owned read guard")]
	fn acquire_sort_evidence(
		&mut self, py: Python<'_>, active: PyReadonlyArray1<'_, u8>,
	) -> PyResult<Vec<bool>> {
		let active = input(&active, "active", &[self.envs.len()])?;
		let (pool, envs) = (&self.pool, &mut self.envs);
		Ok(py.detach(|| pool.install(|| {
			envs.par_iter_mut().zip(active)
				.map(|(env, &on)| on != 0 && env.acquire_sort_evidence())
				.collect()
		})))
	}

	/// Scripts of selected slots in requested order (recording must be enabled).
	#[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts Python sequences as owned vectors")]
	fn recorded_scripts(&self, slots: Vec<usize>) -> PyResult<Vec<String>> {
		slots.into_iter().map(|i| at(&self.envs, i).map(|env| env.script().to_owned())).collect()
	}

	/// Sets the deck and the stake of the new runs env `i` starts from its
	/// next reset on. Raises `ValueError`, and changes nothing, for an
	/// unknown deck or stake or an `i` that is not an env.
	fn set_deck(&mut self, i: usize, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		at_mut(&mut self.envs, i)?.set_deck(back, stake);
		Ok(())
	}

	/// `BalatroCoreEnv.set_start` for env `i`. Raises `ValueError` for an
	/// `i` that is not an env, too.
	fn set_start(
		&mut self, i: usize, pool: Option<&PyStartPool>, id: i32, reseed: bool,
	) -> PyResult<()> {
		let start = start_point(pool, id)?;
		at_mut(&mut self.envs, i)?.set_start(start, reseed);
		Ok(())
	}

	/// The id of the start point the game of env `i` started from, `-1` for
	/// a new run. Raises `ValueError` for an `i` that is not an env.
	fn episode_start(&self, i: usize) -> PyResult<i32> {
		at(&self.envs, i).map(|env| env.episode_start().unwrap_or(-1))
	}
}
