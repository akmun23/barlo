//! What the player can know of the unseen cards.
//!
//! [`history`] records what was seen and [`solver`] counts the law of the
//! unseen cards given that record. A face-down slot also carries what was
//! witnessed of its card (its slot marks). Equal primary-sort ties use an
//! exchangeable appearance model; unobserved physical birth identities and
//! original suits are not reconstructed as facts. The solver counts that
//! bounded law exactly, which is not an exact posterior on all real-game UI
//! evidence.

#[cfg(test)]
mod coverage;
#[cfg(test)]
mod cut_tests;
pub(crate) mod history;
#[cfg(test)]
mod play_tests;
pub(crate) mod solver;

use crate::areas::Areas;
use crate::card::PlayingCard;
use crate::data::{Rank, Suit};
use crate::num;
use crate::obs::unseen_pool;

/// The faces told apart: `13 * suit + rank` as the observation's deck
/// histogram counts them (Spades, Hearts, Clubs, Diamonds; Two to Ace), then
/// [`STONE`], which shows no suit or rank.
pub const FACES: usize = Suit::ALL.len() * Rank::ALL.len() + 1;
/// The face of every Stone card.
pub const STONE: usize = FACES - 1;

/// A probability for each face.
pub type FaceProbs = [f64; FACES];

pub(crate) fn public_face(c: &PlayingCard) -> usize {
	if c.is_stone() {
		STONE
	} else {
		c.suit.index() * Rank::ALL.len() + c.rank.index()
	}
}

/// Why no world can be dealt. None of these is an expected state.
/// The limit of the exact count that a log ran past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
	/// Splits of the effects over their concealed targets.
	EffectSplits,
	/// Cases made ready to count, over all decks the log may begin with.
	Walks,
	/// States of one case.
	WalkStates,
	/// States of all cases together.
	AllStates,
	/// Sets of draws counted for the order of cards that show the same.
	Orders,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenWorldError {
	/// No deal of the cards reproduces the public record.
	Infeasible,
	/// A preview guessed an order the player cannot know.
	UnsupportedTransitionTie,
	/// Something happened to a card that the record did not explain.
	Unrecorded,
	/// The exact law is too large: `count` of what `limit` bounds.
	Resource { limit: Limit, count: usize },
	/// The count contradicts itself: a fault, and no law.
	Inconsistent(&'static str),
}
impl std::fmt::Display for HiddenWorldError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(match self {
			Self::Infeasible => "no world fits the public record",
			Self::UnsupportedTransitionTie => "a preview guessed a hidden sort order",
			Self::Unrecorded => "a change to a card that the public record does not explain",
			Self::Resource { limit, count } => {
				return write!(f, "the exact law passes its limit of {limit:?}: {count}");
			}
			Self::Inconsistent(what) => {
				return write!(f, "the exact law contradicts itself: {what}");
			}
		})
	}
}
impl std::error::Error for HiddenWorldError {}

/// Explicit successor actor ABI: one row per hand slot, never raw hidden pips.
pub const PUBLIC_SLOT_MARK_COLUMNS: usize = 8;

#[must_use]
pub fn public_hidden_slot_marks(
	g: &crate::Game,
) -> [[f32; PUBLIC_SLOT_MARK_COLUMNS]; crate::obs::MAX_HAND] {
	use crate::data::{Edition, Enhancement, Seal};
	let mut out = [[0.0; PUBLIC_SLOT_MARK_COLUMNS]; crate::obs::MAX_HAND];
	for (row, c) in out.iter_mut().zip(&g.areas.hand.cards) {
		if !c.core.face_down || !c.hidden_marks.history_known {
			continue;
		}
		let m = c.hidden_marks;
		let stone = m.enhancement == Some(Enhancement::Stone);
		*row = [
			1.0,
			m.enhancement
				.map_or(0.0, |x| f32::from(num::byte(x.index() + 1))),
			m.edition.map_or(0.0, |x| f32::from(Edition::id(x) + 1)),
			m.seal.map_or(0.0, |x| f32::from(Seal::id(x) + 1)),
			if stone {
				0.0
			} else {
				m.suit.map_or(0.0, |s| f32::from(num::byte(s.index() + 1)))
			},
			if stone { 0.0 } else { f32::from(m.ranks) },
			f32::from(u8::from(c.known_face_card)),
			if m.unsupported {
				-1.0
			} else {
				f32::from(m.relation)
			},
		];
	}
	out
}

/// The slot history is usable only if every unseen slot has a witnessed
/// history.
#[must_use]
pub fn public_hidden_marks_available(g: &crate::Game) -> bool {
	let a = &g.areas;
	let hand = a.hand.cards.iter().filter(|c| c.core.face_down);
	let mut unseen = hand.chain(a.discard.iter().filter(|c| c.wheel_flipped));
	!a.hypothetical_sort_error
		&& unseen.all(|c| c.hidden_marks.history_known && !c.hidden_marks.unsupported)
}

/// A public reveal of one still-linked copy identifies the displayed
/// appearance of its siblings. Unsupported transformed relations cannot
/// be made trustworthy by looking at their raw current cards.
pub(crate) fn witness_relation(
	areas: &mut Areas, relation: u16, appearance: crate::card::CardFace,
) {
	if relation == 0
		|| areas
			.hand
			.cards
			.iter()
			.chain(&areas.discard)
			.any(|x| x.hidden_marks.relation == relation && x.hidden_marks.unsupported)
	{
		return;
	}
	for x in areas
		.hand
		.cards
		.iter_mut()
		.chain(&mut areas.discard)
		.filter(|x| x.hidden_marks.relation == relation)
	{
		let m = &mut x.hidden_marks;
		m.enhancement = Some(appearance.enhancement);
		m.edition = Some(appearance.edition);
		m.seal = Some(appearance.seal);
		m.perma_bonus = Some(appearance.perma_bonus.to_bits());
		m.suit = appearance.pips.map(|x| x.0);
		m.ranks = appearance.pips.map_or(0, |x| 1 << x.1.index());
		m.unsupported |= appearance.pips.is_none();
	}
}

/// What the player can know of the unseen cards: for each, the probability of
/// every face given the public record. The places are not independent of each
/// other: sample worlds with
/// [`Game::resample_hidden`](crate::Game::resample_hidden) for that.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenPosterior {
	/// False if the law cannot be counted; all probabilities zero.
	pub available: bool,
	/// Whether the record says more than the pool does.
	pub conditioned: bool,
	/// The hand position of every face-down hand card, and its faces.
	pub hand: Vec<(usize, FaceProbs)>,
	/// The faces of every card discarded unseen, in pile order.
	pub discard: Vec<FaceProbs>,
	/// The faces of the next card drawn; all 0 with an empty deck.
	pub draw: FaceProbs,
}

impl HiddenPosterior {
	pub(crate) fn of(areas: &Areas) -> HiddenPosterior {
		let down = areas.hand.cards.iter().enumerate();
		let down: Vec<usize> = down
			.filter(|(_, c)| c.core.face_down)
			.map(|(i, _)| i)
			.collect();
		let thrown = areas.discard.iter().filter(|c| c.wheel_flipped).count();
		let places = down.len() + thrown;
		let probs = if areas.hypothetical_sort_error {
			None
		} else if places == 0 {
			Some(Vec::new())
		} else {
			history::marginals(areas).ok()
		};
		let available = probs.is_some();
		let probs = probs.unwrap_or_else(|| vec![[0.0; FACES]; places]);
		let mut pool = [0.0; FACES];
		for c in unseen_pool(areas) {
			pool[public_face(c)] += 1.0;
		}
		let size: f64 = pool.iter().sum();
		let conditioned = available
			&& probs
				.iter()
				.any(|p| (0..FACES).any(|f| (p[f] - pool[f] / size).abs() > 1e-9));
		// What the pool holds and no place does is in the deck.
		let mut draw = [0.0; FACES];
		if available && !areas.deck.is_empty() {
			let deck = num::float(areas.deck.len());
			for (f, x) in draw.iter_mut().enumerate() {
				let held: f64 = probs.iter().map(|p| p[f]).sum();
				*x = (pool[f] - held).max(0.0) / deck;
			}
		}
		let discard = probs[down.len()..].to_vec();
		HiddenPosterior {
			available,
			conditioned,
			hand: down.into_iter().zip(probs).collect(),
			discard,
			draw,
		}
	}
}
