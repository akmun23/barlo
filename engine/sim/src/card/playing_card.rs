//! Playing cards (`c_base` or an `m_*` enhancement on a front).

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use super::item::CardCore;
use crate::data::{Center, Edition, Enhancement, Rank, Seal, Suit};
use crate::num;

/// How `G.hand` sorts (`G.hand.config.sort`: 'desc' by rank or 'suit desc').
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandSort {
	Rank,
	Suit,
}

impl HandSort {
	/// Both orders.
	pub const ALL: [HandSort; 2] = [HandSort::Rank, HandSort::Suit];

	/// The game's name for the order (`G.hand.config.sort`).
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			HandSort::Rank => "desc",
			HandSort::Suit => "suit desc",
		}
	}

	/// The order's place in [`HandSort::ALL`].
	pub(crate) fn index(self) -> usize {
		match self {
			HandSort::Rank => 0,
			HandSort::Suit => 1,
		}
	}
}

/// Which of `Card:is_suit`'s rule sets applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuitTest {
	/// A scoring effect asks: a debuffed card has no suit.
	Scoring,
	/// The debuff is looked past (`bypass_debuff`), as the blind's own test does.
	IgnoreDebuff,
	/// Flush detection (`flush_calc`): a debuffed Wild card has only its own suit.
	Flush,
}

/// Cerulean Bell's hold on a hand card: `ability.forced_selection`, and for
/// a card that has it, whether the card is highlighted. In the order of how
/// firmly the card is held, which `min` on it relies on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Forced {
	#[default]
	No,
	/// The card has the flag but is not highlighted: a copy of a forced card
	/// (Cryptid) that no selection has held since. The game does not ask
	/// for it.
	Flagged,
	/// The card has the flag and is highlighted. The game refuses to
	/// unhighlight it (`CardArea:remove_from_highlighted`), so every
	/// selection holds it.
	Locked {
		/// The card's place in the game's highlight list
		/// (`G.hand.highlighted`), from 0: a card stays in the order it was
		/// highlighted in, whatever the hand's order becomes.
		place: u8,
	},
}

impl Forced {
	/// Whether the card has the flag.
	#[must_use]
	pub fn is_flagged(self) -> bool {
		self != Forced::No
	}

	/// Whether every selection must hold the card.
	#[must_use]
	pub fn is_locked(self) -> bool {
		matches!(self, Forced::Locked { .. })
	}
}

/// Public facts attached to an unseen slot, not to the hidden physical
/// card identity. Exact marks come only from an observed transformation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HiddenSlotMarks {
	pub history_known: bool,
	pub enhancement: Option<Enhancement>,
	pub edition: Option<Option<Edition>>,
	pub seal: Option<Option<Seal>>,
	pub(crate) perma_bonus: Option<u64>,
	pub(crate) allowed_faces: Option<u64>,
	pub suit: Option<Suit>,
	/// Allowed ranks, zero when no rank is known. Stone original pips remain hidden.
	pub ranks: u16,
	/// A public relation (e.g. Death from a concealed source) not yet modelled.
	pub unsupported: bool,
	/// A witnessed equality group from copies of still-concealed cards. Zero is none.
	pub relation: u16,
	pub(crate) transition_slot: u8,
	pub(crate) order_id: u16,
}

impl HiddenSlotMarks {
	pub(crate) fn fresh() -> Self {
		Self {
			history_known: true,
			..Self::default()
		}
	}

	pub(crate) fn from_shown(c: &PlayingCard) -> Self {
		Self {
			history_known: true,
			enhancement: Some(c.enhancement),
			edition: Some(c.core.edition),
			seal: Some(c.seal),
			perma_bonus: Some(c.perma_bonus.to_bits()),
			allowed_faces: None,
			suit: (!c.is_stone()).then_some(c.suit),
			ranks: if c.is_stone() { 0 } else { 1 << c.rank.index() },
			unsupported: false,
			relation: 0,
			transition_slot: 0,
			order_id: 0,
		}
	}

	/// Whether `c` is all that was witnessed of the slot's card.
	#[cfg(test)]
	pub(crate) fn matches(self, c: &PlayingCard) -> bool {
		!self.unsupported
			&& self
				.allowed_faces
				.is_none_or(|m| m & (1u64 << crate::belief::public_face(c)) != 0)
			&& self.enhancement.is_none_or(|x| x == c.enhancement)
			&& self.edition.is_none_or(|x| x == c.core.edition)
			&& self.seal.is_none_or(|x| x == c.seal)
			&& self
				.perma_bonus
				.is_none_or(|x| x == c.perma_bonus.to_bits())
			&& (c.is_stone() || self.suit.is_none_or(|x| x == c.suit))
			&& (c.is_stone() || self.ranks == 0 || self.ranks & (1 << c.rank.index()) != 0)
	}
}

/// A playing card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayingCard {
	pub core: CardCore,
	/// The base suit and rank (`card.base`).
	pub suit: Suit,
	pub rank: Rank,
	/// Suit the card had when its base was first set (`suit_nominal_original`).
	pub orig_suit: Suit,
	/// A Stone card whose rank and suit the player saw before it was one.
	pub(crate) front_shown: bool,
	pub(crate) hypothetical_ui_key: Option<f64>,
	/// Whether the player can know this card's place among cards that sort
	/// alike.
	pub(crate) hypothetical_origin_valid: bool,
	/// The current visible occurrence changed comparator before this public redeal.
	pub(crate) hypothetical_unwitnessed_ui: bool,
	/// Exact sampled initial/future birth ordinal, not the physical route ID.
	pub(crate) hypothetical_birth_order: Option<u32>,
	/// Persistent, distinct public-world label for uniform RNG only.
	pub(crate) hypothetical_rng_order: Option<u64>,
	pub enhancement: Enhancement,
	pub seal: Option<Seal>,
	/// `ability.perma_bonus`: permanent chip bonus (Hiker).
	pub perma_bonus: f64,
	pub forced: Forced,
	pub played_this_ante: bool,
	/// Hypothetical worlds only: [`played_this_ante`](Self::played_this_ante)
	/// (or, under an active Pillar, the debuff) is a coin flip, not derived
	/// from public evidence. The mark travels with the card.
	pub(crate) mark_guessed: bool,
	pub wheel_flipped: bool,
	/// The card's place in the hand when the hand was last sorted each way
	/// (in the order of [`HandSort::ALL`]), while it stays in the hand with
	/// the face it had: public evidence on a card that lies face down (see
	/// [`belief`](crate::belief)). A state dump has none.
	pub sort_places: [Option<u8>; HandSort::ALL.len()],
	/// The name the public record follows the card by while it is out of the
	/// deck; 0 in the deck.
	pub(crate) public_occ: u16,
	/// In the public record's decks only: the fronts a Stone card may hide,
	/// one bit each, while its pips have never shown; 0 once they are known.
	pub(crate) latent: u64,
	/// Whether The Mark dealt the card face down with no active Pareidolia,
	/// which tells it is a face card. A state dump does not say.
	pub known_face_card: bool,
	/// Observed modifications of this still-unseen slot.
	pub hidden_marks: HiddenSlotMarks,
	pub times_played: u32,
	pub shattered: bool,
	pub destroyed: bool,
	pub lucky_trigger: bool,
	/// Drained by a Vampire this hand (until its juice event runs).
	pub vampired: bool,
}

impl PlayingCard {
	/// A plain card of `suit` and `rank` (`Card:init` with a front and
	/// `c_base`), at no cost.
	#[must_use]
	pub fn new(id: u32, suit: Suit, rank: Rank) -> PlayingCard {
		PlayingCard {
			core: CardCore::new(id),
			suit,
			rank,
			orig_suit: suit,
			front_shown: false,
			hypothetical_ui_key: None,
			hypothetical_origin_valid: false,
			hypothetical_unwitnessed_ui: false,
			hypothetical_birth_order: None,
			hypothetical_rng_order: None,
			enhancement: Enhancement::Base,
			seal: None,
			perma_bonus: 0.0,
			forced: Forced::No,
			played_this_ante: false,
			mark_guessed: false,
			wheel_flipped: false,
			sort_places: [None; HandSort::ALL.len()],
			public_occ: 0,
			latent: 0,
			known_face_card: false,
			hidden_marks: HiddenSlotMarks::default(),
			times_played: 0,
			shattered: false,
			destroyed: false,
			lucky_trigger: false,
			vampired: false,
		}
	}

	/// `Card:set_base(card)` on an existing playing card (rebuilds `base`,
	/// which also resets `times_played`). The blind's debuff is the caller's
	/// to re-evaluate (`round::CardDebuff::apply`).
	pub(crate) fn set_base(&mut self, suit: Suit, rank: Rank) {
		let before = *self;
		self.suit = suit;
		self.rank = rank;
		self.times_played = 0;
		self.forget_evidence();
		self.keep_places(&before);
	}

	/// A card in view keeps the place each sort gave it for as long as what the
	/// hand sorts it by stays as it was on `before`, the card that lay there:
	/// that order has been seen, and a world dealt later must lay it so.
	pub(crate) fn keep_places(&mut self, before: &PlayingCard) {
		self.keep_places_with_witness(before, false);
	}

	/// A Stone's front is concealed even in view. Only a public occurrence
	/// witness (or an operation that cannot change its front) authorizes
	/// keeping its previously observed comparator places.
	pub(crate) fn keep_places_with_witness(&mut self, before: &PlayingCard, unchanged_stone: bool) {
		let stays = |&s: &HandSort| self.nominal(s).to_bits() == before.nominal(s).to_bits();
		if !self.core.face_down
			&& (unchanged_stone || !self.is_stone() && !before.is_stone())
			&& HandSort::ALL.iter().all(stays)
		{
			self.sort_places = before.sort_places;
		}
	}

	/// The same card in the public record's decks, hiding `fronts`.
	pub(crate) fn with_latent(mut self, fronts: u64) -> PlayingCard {
		self.latent = fronts;
		self
	}

	/// Drops what was public of the card's face from where it lies: its face
	/// changed, or this is another card.
	pub(crate) fn forget_evidence(&mut self) {
		self.hypothetical_unwitnessed_ui = false;
		self.sort_places = [None; HandSort::ALL.len()];
		self.known_face_card = false;
	}

	#[inline]
	#[must_use]
	pub fn is_stone(&self) -> bool {
		self.enhancement == Enhancement::Stone
	}

	/// The center this card counts as.
	#[must_use]
	pub fn center(&self) -> Center {
		Center::Enhanced(self.enhancement)
	}

	/// `config.center_key`.
	#[must_use]
	pub fn key(&self) -> &'static str {
		self.enhancement.key()
	}

	/// `Card:get_id()`, the rank the game's rank tests see; `None` for Stone
	/// cards (which get a fresh random negative id on every call in the
	/// game, so never compare equal).
	#[inline]
	#[must_use]
	pub fn effective_rank(&self) -> Option<Rank> {
		if self.is_stone() {
			None
		} else {
			Some(self.rank)
		}
	}

	/// `Card:get_id() == r`.
	#[inline]
	#[must_use]
	pub fn has_rank(&self, r: Rank) -> bool {
		self.effective_rank() == Some(r)
	}

	/// `Card:is_face()`: a debuffed card is no face card.
	#[inline]
	#[must_use]
	pub fn is_face(&self, pareidolia: bool) -> bool {
		!self.core.debuff && self.is_face_from_boss(pareidolia)
	}

	/// `Card:is_face(from_boss)` with `from_boss` set: the blind's own test,
	/// which looks past the debuff.
	#[inline]
	#[must_use]
	pub fn is_face_from_boss(&self, pareidolia: bool) -> bool {
		pareidolia || self.effective_rank().is_some_and(Rank::is_face)
	}

	/// `Card:is_suit(suit, bypass_debuff, flush_calc)`.
	#[inline]
	#[must_use]
	pub fn is_suit(&self, suit: Suit, test: SuitTest, smeared: bool) -> bool {
		if test == SuitTest::Flush {
			if self.is_stone() {
				return false;
			}
			if self.enhancement == Enhancement::Wild && !self.core.debuff {
				return true;
			}
		} else {
			if self.core.debuff && test != SuitTest::IgnoreDebuff {
				return false;
			}
			if self.is_stone() {
				return false;
			}
			if self.enhancement == Enhancement::Wild {
				return true;
			}
		}
		if smeared && self.suit.is_red() == suit.is_red() {
			return true;
		}
		self.suit == suit
	}

	/// Blackboard's test: a Club or a Spade, as a flush counts suits.
	#[must_use]
	pub(crate) fn is_black(&self, smeared: bool) -> bool {
		self.is_suit(Suit::Clubs, SuitTest::Flush, smeared)
			|| self.is_suit(Suit::Spades, SuitTest::Flush, smeared)
	}

	/// Stand-in for the UI node id behind `unique_val`; see
	/// [`PlayingCard::nominal`].
	#[inline]
	#[must_use]
	pub fn unique_val(&self) -> f64 {
		1.0 - (f64::from(self.core.id) * UNIQUE_ID_SCALE) / 1_603_301.0
	}

	/// `Card:get_nominal(mod)`.
	///
	/// The final tie-breaker (`unique_val`) derives from the global UI node
	/// counter in the real game, which depends on UI activity (hovering etc.)
	/// and is therefore not reproducible. We model it as monotone in creation
	/// order (the harness applies the same model to the oracle).
	#[inline]
	#[must_use]
	pub fn nominal(&self, sort: HandSort) -> f64 {
		self.sort_key(sort)
			+ 0.000_001
				* self
					.hypothetical_ui_key
					.unwrap_or_else(|| self.unique_val())
	}

	/// What `sort` orders the hand by of what the player sees of the card:
	/// not the suit it was dealt with (a tie-break), nor anything of a Stone
	/// card, whose rank and suit do not show (Stone cards sort last).
	pub(crate) fn shown_sort_key(&self, sort: HandSort) -> f64 {
		if self.is_stone() {
			return f64::NEG_INFINITY;
		}
		let mult = if sort == HandSort::Suit { 1000.0 } else { 1.0 };
		self.rank.nominal() + self.suit.nominal() * mult + self.rank.face_nominal()
	}

	/// What `sort` orders the hand by, without the tie-break between cards
	/// that look the same.
	pub(crate) fn sort_key(&self, sort: HandSort) -> f64 {
		let mut mult = if sort == HandSort::Suit { 1000.0 } else { 1.0 };
		if self.is_stone() {
			mult = -1000.0;
		}
		self.rank.nominal()
			+ self.suit.nominal() * mult
			+ self.orig_suit.nominal_original() * 0.0001 * mult
			+ self.rank.face_nominal()
	}

	/// `Card:get_chip_bonus()`.
	#[inline]
	#[must_use]
	pub fn chip_bonus(&self) -> f64 {
		if self.core.debuff {
			return 0.0;
		}
		if self.is_stone() {
			return self.enhancement.bonus() + self.perma_bonus;
		}
		self.rank.nominal() + self.enhancement.bonus() + self.perma_bonus
	}

	/// The card's `P_CARDS` key, e.g. `H_Q`.
	#[must_use]
	pub fn card_key(&self) -> String {
		format!(
			"{}_{}",
			char::from(self.suit.letter()),
			char::from(self.rank.letter())
		)
	}
}

/// Node ids grow ~this much per created card in a typical session.
pub const UNIQUE_ID_SCALE: f64 = 50.0;

/// What a player sees of a playing card's face (never its id).
///
/// It compares, orders and hashes as its [`FaceCodes`]: the canonical pool
/// order and the build previews' digests, which reach the observation, are
/// pinned to them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CardFace {
	/// `None` for a Stone card, which shows no suit or rank.
	pub(crate) pips: Option<(Suit, Rank)>,
	pub(crate) enhancement: Enhancement,
	pub(crate) edition: Option<Edition>,
	pub(crate) seal: Option<Seal>,
	/// Hiker's bonus.
	pub(crate) perma_bonus: f64,
}

/// A [`CardFace`] as numbers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FaceCodes {
	/// [`Suit::index`], 0 (Spades' index) for no suit.
	pub(crate) suit: u8,
	/// [`Rank::id`], 0 for no rank.
	pub(crate) rank: u8,
	/// [`Enhancement::index`].
	pub(crate) enhancement: u8,
	/// [`Edition::id`].
	pub(crate) edition: u8,
	/// [`Seal::id`].
	pub(crate) seal: u8,
	/// The bits of the bonus.
	pub(crate) perma_bonus: u64,
}

impl CardFace {
	pub(crate) fn of(c: &PlayingCard) -> CardFace {
		CardFace {
			pips: (!c.is_stone()).then_some((c.suit, c.rank)),
			enhancement: c.enhancement,
			edition: c.core.edition,
			seal: c.seal,
			perma_bonus: c.perma_bonus,
		}
	}

	pub(crate) fn to_codes(self) -> FaceCodes {
		let (suit, rank) = self
			.pips
			.map_or((0, 0), |(suit, rank)| (num::byte(suit.index()), rank.id()));
		FaceCodes {
			suit,
			rank,
			enhancement: num::byte(self.enhancement.index()),
			edition: Edition::id(self.edition),
			seal: Seal::id(self.seal),
			perma_bonus: self.perma_bonus.to_bits(),
		}
	}
}

impl PartialEq for CardFace {
	fn eq(&self, other: &Self) -> bool {
		self.to_codes() == other.to_codes()
	}
}

impl Eq for CardFace {}

impl PartialOrd for CardFace {
	fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for CardFace {
	fn cmp(&self, other: &Self) -> Ordering {
		self.to_codes().cmp(&other.to_codes())
	}
}

impl Hash for CardFace {
	fn hash<H: Hasher>(&self, state: &mut H) {
		self.to_codes().hash(state);
	}
}

/// The visible content of a playing card: the sort key of the canonical
/// pool order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CanonKey {
	pub(crate) face: CardFace,
	pub(crate) played_this_ante: bool,
	pub(crate) times_played: u32,
}

pub(crate) fn canon_key(c: &PlayingCard) -> CanonKey {
	CanonKey {
		face: CardFace::of(c),
		played_this_ante: c.played_this_ante,
		// History counter has no scoring use and cannot break public pool ties.
		times_played: 0,
	}
}

#[cfg(test)]
mod public_tie_tests {
	use super::*;
	#[test]
	fn synthetic_ui_key_never_changes_actual_card_identity_or_score() {
		let a = PlayingCard::new(1, Suit::Hearts, Rank::King);
		let b = PlayingCard::new(2, Suit::Hearts, Rank::King);
		assert!(a.nominal(HandSort::Rank) > b.nominal(HandSort::Rank));
		let mut x = a;
		let mut y = b;
		x.hypothetical_ui_key = Some(0.1);
		y.hypothetical_ui_key = Some(0.9);
		for sort in HandSort::ALL {
			assert!(y.nominal(sort) > x.nominal(sort));
			assert_eq!(x.shown_sort_key(sort), a.shown_sort_key(sort));
		}
		assert_eq!(x.core.id, a.core.id);
		assert_eq!(x.orig_suit, a.orig_suit);
		assert_eq!(x.chip_bonus(), a.chip_bonus());
		assert!(a.hypothetical_ui_key.is_none());
	}
}
