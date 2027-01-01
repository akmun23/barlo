//! The card areas: `G.deck`, `G.hand`, `G.play`, `G.discard`, `G.jokers`,
//! `G.consumeables`, the shop's areas and `G.pack_cards`.

use crate::card::{AnyCard, Card, CardLike, CardMask, Forced, HandSort, Kind, PlayingCard};
use crate::data::{BlindKind, Enhancement, Joker};
use crate::hand_eval::EvalFlags;
use crate::rng::PseudoRandom;
use crate::round::Blind;
use crate::{card, num};
use std::collections::{BTreeMap, BTreeSet};
use std::mem;

/// A card area (`G.jokers`, `G.hand`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
	Jokers,
	Consumables,
	Hand,
	Deck,
	Play,
	Discard,
	ShopJokers,
	ShopVouchers,
	ShopBoosters,
	PackCards,
}

impl Area {
	/// Every area, in the order a card is looked for by its id.
	pub const ALL: [Area; 10] = [
		Area::Jokers,
		Area::Consumables,
		Area::Hand,
		Area::Play,
		Area::Deck,
		Area::Discard,
		Area::ShopJokers,
		Area::ShopVouchers,
		Area::ShopBoosters,
		Area::PackCards,
	];
}

/// A card area's `config.card_limit`, with `real_card_limit` bookkeeping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limit {
	pub limit: f64,
	pub real: f64,
}

impl Limit {
	#[must_use]
	pub fn new(l: f64) -> Limit {
		Limit { limit: l, real: l }
	}

	/// Direct non-hand slot changes preserve raw arithmetic and mirror the
	/// displayed limit into dump metadata, unlike a clamped hand-size change.
	#[inline]
	pub(crate) fn change_slots(&mut self, delta: f64) {
		self.limit += delta;
		self.real = self.limit;
	}

	/// `CardArea:change_size(delta)` (the deferred part).
	#[inline]
	pub fn change(&mut self, delta: f64) {
		self.real += delta;
		self.limit = self.real.max(0.0);
	}
}

/// The limits of the joker and the consumable area, the areas a Negative
/// card adds a slot to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
	pub jokers: Limit,
	pub consumables: Limit,
}

/// The areas playing cards are drawn between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pile {
	Deck,
	Hand,
	Play,
	Discard,
}

impl Pile {
	/// Timeline spelling (`trace-keys` builds).
	#[cfg(feature = "trace-keys")]
	pub(crate) fn name(self) -> &'static str {
		match self {
			Pile::Deck => "deck",
			Pile::Hand => "hand",
			Pile::Play => "play",
			Pile::Discard => "discard",
		}
	}
}

/// `G.hand`: the cards held, the hand size and the sort order.
#[derive(Debug, PartialEq)]
pub struct Hand {
	pub cards: Vec<PlayingCard>,
	pub limit: Limit,
	pub order: HandSort,
}

/// Where a card whose key is `last` goes among `held` if `held` is in sort
/// order (after the cards whose key is at least `last`), else `None`.
fn insertion_point(held: &[PlayingCard], last: f64, order: HandSort) -> Option<usize> {
	let mut at = None;
	let mut prev: Option<f64> = None;
	for (i, c) in held.iter().enumerate() {
		let key = c.nominal(order);
		if prev.is_some_and(|p| p.total_cmp(&key).is_lt()) {
			return None;
		}
		if at.is_none() && key.total_cmp(&last).is_lt() {
			at = Some(i);
		}
		prev = Some(key);
	}
	Some(at.unwrap_or(held.len()))
}

impl Clone for Hand {
	fn clone(&self) -> Hand {
		Hand {
			cards: self.cards.clone(),
			..*self
		}
	}

	fn clone_from(&mut self, source: &Hand) {
		let Hand {
			cards,
			limit,
			order,
		} = self;
		cards.clone_from(&source.cards);
		*limit = source.limit;
		*order = source.order;
	}
}

impl Hand {
	/// The most cards a selection may hold (`G.hand.config.highlighted_limit`).
	pub const HIGHLIGHT_LIMIT: usize = 5;

	/// A card drawn into a sorted hand only needs inserting; anything else
	/// (a new sort order, a card that changed rank or suit) is sorted in full.
	fn sort_insert_at(&self, order: HandSort) -> Option<usize> {
		let (last, held) = self.cards.split_last()?;
		insertion_point(held, last.nominal(order), order)
	}

	/// The same physical permutation as the native sort. Public UI probes
	/// can follow already displayed card backs by their original slot, even
	/// if a sort adds evidence or imported cards have duplicate IDs. These
	/// local indices are never exposed to the policy or persistent belief.
	pub(crate) fn sort_permutation(&self, order: HandSort) -> Vec<usize> {
		let mut slots = (0..self.cards.len()).collect::<Vec<_>>();
		match self.sort_insert_at(order) {
			Some(at) => slots[at..].rotate_right(1),
			None => slots.sort_by(|&a, &b| self.cards[b].nominal(order).total_cmp(&self.cards[a].nominal(order))),
		}
		slots
	}

	/// `G.hand:sort()`.
	pub(crate) fn sort(&mut self) {
		let order = self.order;
		if self.cards.is_empty() { return; }
		match self.sort_insert_at(order) {
			Some(at) => self.cards[at..].rotate_right(1),
			None => self
				.cards
				.sort_by(|a, b| b.nominal(order).total_cmp(&a.nominal(order))),
		}
		for (i, c) in self.cards.iter_mut().enumerate() {
			c.sort_places[order.index()] = u8::try_from(i).ok();
		}
	}

	/// The game's highlight list after cards left it: the held cards close
	/// up, in their order, and while no card is highlighted the game
	/// highlights the first card that has the forced flag
	/// (`CardArea:update`).
	///
	/// The simulator keeps the highlight of flagged cards only, so this is
	/// for the moments a card leaves the list: a hand card is removed, the
	/// hand is unhighlighted before a consumable that takes no cards is used
	/// (as the oracle harness and the mod drive the game), and a consumable
	/// unhighlights the hand when it is done.
	pub(crate) fn highlight_forced(&mut self) {
		let cards = self.cards.iter().enumerate();
		let mut held: Vec<(u8, usize)> = cards
			.filter_map(|(i, c)| match c.forced {
				Forced::Locked { place } => Some((place, i)),
				Forced::No | Forced::Flagged => None,
			})
			.collect();
		held.sort_unstable();
		for (place, &(_, i)) in held.iter().enumerate() {
			self.cards[i].forced = Forced::Locked {
				place: num::byte(place),
			};
		}
		if held.is_empty()
			&& let Some(c) = self.cards.iter_mut().find(|c| c.forced.is_flagged())
		{
			c.forced = Forced::Locked { place: 0 };
		}
	}

	/// The cards at `picked` highlighted for an action, as the oracle
	/// harness and the mod do it: the cards the Bell holds are highlighted
	/// already, in the order they were, and the other cards are added by
	/// hand position. Returns the ids in the order of the game's highlight
	/// list (`G.hand.highlighted`), which a picked card with the forced
	/// flag stays in from now on.
	///
	/// # Panics
	///
	/// Panics if `picked` has more cards than [`Hand::HIGHLIGHT_LIMIT`].
	pub(crate) fn highlight<'a>(
		&mut self, picked: CardMask, ids: &'a mut [u32; Hand::HIGHLIGHT_LIMIT],
	) -> &'a [u32] {
		let mut list = [0; Hand::HIGHLIGHT_LIMIT];
		let n = picked.len();
		assert!(
			n <= list.len(),
			"the action check accepts at most {} hand cards for a consumable, got {n}",
			list.len()
		);
		let list = &mut list[..n];
		for (at, i) in list.iter_mut().zip(picked.indices()) {
			*at = i;
		}
		list.sort_by_key(|&i| match self.cards[i].forced {
			Forced::Locked { place } => (false, place),
			Forced::No | Forced::Flagged => (true, 0),
		});
		for (place, &i) in list.iter().enumerate() {
			let c = &mut self.cards[i];
			if c.forced.is_flagged() {
				c.forced = Forced::Locked {
					place: num::byte(place),
				};
			}
			ids[place] = c.core.id;
		}
		&ids[..n]
	}
}

/// The cards of one area.
#[derive(Clone, Copy)]
pub(crate) enum Cards<'a> {
	Playing(&'a [PlayingCard]),
	Other(&'a [Card]),
	Any(&'a [AnyCard]),
}

impl<'a> Cards<'a> {
	/// The `i`-th card; panics if there is none.
	fn at(self, i: usize) -> &'a dyn CardLike {
		match self {
			Cards::Playing(cards) => &cards[i],
			Cards::Other(cards) => &cards[i],
			Cards::Any(cards) => &cards[i],
		}
	}

	/// Where the card `id` is.
	fn position(self, id: u32) -> Option<usize> {
		match self {
			Cards::Playing(cards) => position_of(cards, id),
			Cards::Other(cards) => position_of(cards, id),
			Cards::Any(cards) => position_of(cards, id),
		}
	}
}

/// The cards of one area, to change.
pub(crate) enum CardsMut<'a> {
	Playing(&'a mut Vec<PlayingCard>),
	Other(&'a mut Vec<Card>),
	Any(&'a mut Vec<AnyCard>),
}

impl<'a> CardsMut<'a> {
	/// The `i`-th card; panics if there is none.
	pub(crate) fn at_mut(self, i: usize) -> &'a mut dyn CardLike {
		match self {
			CardsMut::Playing(cards) => &mut cards[i],
			CardsMut::Other(cards) => &mut cards[i],
			CardsMut::Any(cards) => &mut cards[i],
		}
	}

	fn remove(self, i: usize) -> AnyCard {
		match self {
			CardsMut::Playing(cards) => cards.remove(i).into(),
			CardsMut::Other(cards) => cards.remove(i).into(),
			CardsMut::Any(cards) => cards.remove(i),
		}
	}

	pub(crate) fn for_each(self, mut f: impl FnMut(&mut dyn CardLike)) {
		match self {
			CardsMut::Playing(cards) => {
				for c in cards {
					f(c);
				}
			}
			CardsMut::Other(cards) => {
				for c in cards {
					f(c);
				}
			}
			CardsMut::Any(cards) => {
				for c in cards {
					f(c);
				}
			}
		}
	}
}

/// Every card area, and the cards on their way into one.
#[derive(Debug, PartialEq)]
pub struct Areas {
	pub deck: Vec<PlayingCard>,
	pub hand: Hand,
	pub play: Vec<PlayingCard>,
	pub discard: Vec<PlayingCard>,
	pub jokers: Vec<Card>,
	pub consumables: Vec<Card>,
	pub limits: Limits,
	/// The shop's card row: jokers, consumables and, with Magic Trick or
	/// Illusion, playing cards.
	pub shop_jokers: Vec<AnyCard>,
	pub shop_vouchers: Vec<Card>,
	pub shop_boosters: Vec<Card>,
	/// An open pack's cards: playing cards in a Standard pack.
	pub pack_cards: Vec<AnyCard>,
	/// Jokers and consumables created but not yet in their area
	/// (`G.GAME.joker_buffer`, `G.GAME.consumeable_buffer`).
	pub joker_buffer: f64,
	pub consumable_buffer: f64,
	/// Cards outside any area (used consumables, opened boosters) until
	/// their dissolve animation removes them.
	pub(crate) consumed: Vec<Card>,
	/// `G.sort_id`: the last `sort_id` given to a card.
	pub last_id: u32,
	pub(crate) copy_history: PublicCopyHistory,
	/// Sticky: this hypothetical continuation depends on something public
	/// evidence does not determine (a sort tie, a missing creation order, or a
	/// guessed play mark The Pillar read), so no outcome of it may be used.
	pub(crate) hypothetical_sort_error: bool,
	pub(crate) hypothetical_approx_rng_used: bool,
	pub(crate) hypothetical_approx_ui_sort_used: bool,
	/// What the player saw since every card was last in the deck.
	pub(crate) record: Option<std::sync::Arc<crate::belief::history::Record>>,
}

impl Default for Areas {
	fn default() -> Areas {
		Areas {
			deck: Vec::with_capacity(64),
			hand: Hand {
				cards: Vec::with_capacity(16),
				limit: Limit::new(8.0),
				order: HandSort::Rank,
			},
			play: Vec::with_capacity(8),
			discard: Vec::with_capacity(64),
			jokers: Vec::with_capacity(8),
			consumables: Vec::with_capacity(4),
			limits: Limits {
				jokers: Limit::new(5.0),
				consumables: Limit::new(2.0),
			},
			shop_jokers: Vec::with_capacity(4),
			shop_vouchers: Vec::with_capacity(2),
			shop_boosters: Vec::with_capacity(2),
			pack_cards: Vec::with_capacity(5),
			joker_buffer: 0.0,
			consumable_buffer: 0.0,
			consumed: Vec::new(),
			last_id: 0,
			copy_history: PublicCopyHistory::default(),
			record: None,
			hypothetical_sort_error: false,
			hypothetical_approx_rng_used: false,
			hypothetical_approx_ui_sort_used: false,
		}
	}
}

impl Clone for Areas {
	fn clone(&self) -> Areas {
		Areas {
			deck: self.deck.clone(),
			hand: self.hand.clone(),
			play: self.play.clone(),
			discard: self.discard.clone(),
			jokers: self.jokers.clone(),
			consumables: self.consumables.clone(),
			shop_jokers: self.shop_jokers.clone(),
			shop_vouchers: self.shop_vouchers.clone(),
			shop_boosters: self.shop_boosters.clone(),
			pack_cards: self.pack_cards.clone(),
			consumed: self.consumed.clone(),
			copy_history: self.copy_history.clone(),
			record: self.record.clone(),
			..*self
		}
	}

	fn clone_from(&mut self, source: &Areas) {
		self.copy_from(source, true);
	}
}

impl Areas {
	/// Makes these areas a copy of `source` in the buffers they have. Without
	/// `records`, what the player has learned of the cards (which no rule
	/// reads) is left empty.
	pub(crate) fn copy_from(&mut self, source: &Areas, records: bool) {
		let Areas {
			deck,
			hand,
			play,
			discard,
			jokers,
			consumables,
			limits,
			shop_jokers,
			shop_vouchers,
			shop_boosters,
			pack_cards,
			joker_buffer,
			consumable_buffer,
			consumed,
			last_id,
			copy_history,
			hypothetical_sort_error,
			hypothetical_approx_rng_used,
			hypothetical_approx_ui_sort_used,
			record,
		} = self;
		deck.clone_from(&source.deck);
		hand.clone_from(&source.hand);
		play.clone_from(&source.play);
		discard.clone_from(&source.discard);
		jokers.clone_from(&source.jokers);
		consumables.clone_from(&source.consumables);
		*limits = source.limits;
		shop_jokers.clone_from(&source.shop_jokers);
		shop_vouchers.clone_from(&source.shop_vouchers);
		shop_boosters.clone_from(&source.shop_boosters);
		pack_cards.clone_from(&source.pack_cards);
		*joker_buffer = source.joker_buffer;
		*consumable_buffer = source.consumable_buffer;
		consumed.clone_from(&source.consumed);
		*last_id = source.last_id;
		if records {
			record.clone_from(&source.record);
			copy_history.clone_from(&source.copy_history);
		} else {
			*record = None;
			*copy_history = Default::default();
		}
		*hypothetical_sort_error = source.hypothetical_sort_error;
		*hypothetical_approx_rng_used = source.hypothetical_approx_rng_used;
		*hypothetical_approx_ui_sort_used = source.hypothetical_approx_ui_sort_used;
	}
}

impl Areas {
	pub(crate) fn sort_public_hand(&mut self) {
		// Public inventory certificates are updated at settled action boundaries,
		// not while cards are moved through intermediate event states.
		// Every card of a sampled world has a tie key drawn from the orders the
		// player's evidence allows, so such a sort is a fair sample of what the
		// player cannot know. It is only not an exact creation chronology.
		// A newly drawn or changed member of a mixed displayed-pip group
		// has no witnessed relative comparator yet. The sampled placement is
		// valid estimated evidence, not the actual visible order. Do not mark
		// a real game or a pair already witnessed in this same sort.
		let order = self.hand.order;
		let cards = &self.hand.cards;
		self.hypothetical_approx_ui_sort_used |= cards.iter().enumerate().any(|(i,a)| {
			!a.is_stone() && cards[i+1..].iter().any(|b| {
				!b.is_stone()
					&& (a.hypothetical_ui_key.is_some() || b.hypothetical_ui_key.is_some())
					&& (!a.hypothetical_origin_valid || !b.hypothetical_origin_valid)
					&& a.shown_sort_key(order).to_bits() == b.shown_sort_key(order).to_bits()
					&& card::CardFace::of(a) != card::CardFace::of(b)
					&& (a.sort_places[order.index()].is_none() || b.sort_places[order.index()].is_none())
			})
		});
		self.hand.sort();
		if let Some(mut record) = self.record.take() {
			std::sync::Arc::make_mut(&mut record).sorted(self);
			self.record = Some(record);
		}
	}

	/// Tells the record that every card may be back in the deck.
	pub(crate) fn commit_record(&mut self) {
		if let Some(mut record) = self.record.take() {
			std::sync::Arc::make_mut(&mut record).commit(self);
			self.record = Some(record);
		}
	}

	/// The cards of `a`.
	pub(crate) fn cards(&self, a: Area) -> Cards<'_> {
		match a {
			Area::Jokers => Cards::Other(&self.jokers),
			Area::Consumables => Cards::Other(&self.consumables),
			Area::Hand => Cards::Playing(&self.hand.cards),
			Area::Deck => Cards::Playing(&self.deck),
			Area::Play => Cards::Playing(&self.play),
			Area::Discard => Cards::Playing(&self.discard),
			Area::ShopJokers => Cards::Any(&self.shop_jokers),
			Area::ShopVouchers => Cards::Other(&self.shop_vouchers),
			Area::ShopBoosters => Cards::Other(&self.shop_boosters),
			Area::PackCards => Cards::Any(&self.pack_cards),
		}
	}

	/// The cards of `a`, and the limits (for a card that turns Negative).
	pub(crate) fn cards_and_limits_mut(&mut self, a: Area) -> (CardsMut<'_>, &mut Limits) {
		let cards = match a {
			Area::Jokers => CardsMut::Other(&mut self.jokers),
			Area::Consumables => CardsMut::Other(&mut self.consumables),
			Area::Hand => CardsMut::Playing(&mut self.hand.cards),
			Area::Deck => CardsMut::Playing(&mut self.deck),
			Area::Play => CardsMut::Playing(&mut self.play),
			Area::Discard => CardsMut::Playing(&mut self.discard),
			Area::ShopJokers => CardsMut::Any(&mut self.shop_jokers),
			Area::ShopVouchers => CardsMut::Other(&mut self.shop_vouchers),
			Area::ShopBoosters => CardsMut::Other(&mut self.shop_boosters),
			Area::PackCards => CardsMut::Any(&mut self.pack_cards),
		};
		(cards, &mut self.limits)
	}

	pub(crate) fn cards_mut(&mut self, a: Area) -> CardsMut<'_> {
		self.cards_and_limits_mut(a).0
	}

	/// The cards of the pile `p`.
	pub(crate) fn pile_mut(&mut self, p: Pile) -> &mut Vec<PlayingCard> {
		match p {
			Pile::Deck => &mut self.deck,
			Pile::Hand => &mut self.hand.cards,
			Pile::Play => &mut self.play,
			Pile::Discard => &mut self.discard,
		}
	}

	/// The `i`-th card of `a`; panics if there is none.
	pub(crate) fn card_at(&self, a: Area, i: usize) -> &dyn CardLike {
		self.cards(a).at(i)
	}

	/// The `i`-th card of `a`; panics if there is none.
	pub(crate) fn card_at_mut(&mut self, a: Area, i: usize) -> &mut dyn CardLike {
		self.cards_mut(a).at_mut(i)
	}

	/// Where the card `id` is in `a`.
	pub(crate) fn position(&self, a: Area, id: u32) -> Option<usize> {
		self.cards(a).position(id)
	}

	/// Takes the `i`-th card out of `a`.
	pub(crate) fn remove(&mut self, a: Area, i: usize) -> AnyCard {
		self.cards_mut(a).remove(i)
	}

	/// Takes the card `id` out of its area (looked for in [`Area::ALL`]
	/// order).
	pub(crate) fn take(&mut self, id: u32) -> Option<(Area, AnyCard)> {
		let (area, i) = Area::ALL
			.into_iter()
			.find_map(|a| Some((a, self.position(a, id)?)))?;
		Some((area, self.remove(area, i)))
	}

	/// The next card's `sort_id`.
	#[inline]
	pub(crate) fn next_id(&mut self) -> u32 {
		self.last_id += 1;
		self.last_id
	}

	/// Whether the joker area has a free slot.
	#[inline]
	#[must_use]
	pub fn joker_room(&self) -> bool {
		num::float(self.jokers.len()) < self.limits.jokers.limit
	}

	/// Whether the consumable area has a free slot.
	#[inline]
	#[must_use]
	pub fn consumable_room(&self) -> bool {
		num::float(self.consumables.len()) < self.limits.consumables.limit
	}

	/// Whether the consumable area has a free slot once the cards already
	/// promised by queued creations (`consumable_buffer`) arrive: what jokers
	/// and seals test before they queue one.
	#[inline]
	pub(crate) fn consumable_room_after_queued(&self) -> bool {
		(num::float(self.consumables.len()) + self.consumable_buffer)
			< self.limits.consumables.limit
	}

	/// A non-debuffed `j` in the joker area (`next(find_joker(name))`).
	#[inline]
	#[must_use]
	pub fn has_joker(&self, j: Joker) -> bool {
		card::has_joker(&self.jokers, j)
	}

	/// Whether a `j` is in the joker area, debuffed or not.
	#[inline]
	#[must_use]
	pub(crate) fn owns_joker(&self, j: Joker) -> bool {
		self.jokers.iter().any(|c| c.kind == Kind::Joker(j))
	}

	/// The non-debuffed `j`s in the joker area (`#find_joker(name)`).
	#[inline]
	#[must_use]
	pub fn count_joker(&self, j: Joker) -> usize {
		self.jokers.iter().filter(|c| c.is_active_joker(j)).count()
	}

	/// The jokers' sell value (Temperance's money; Swashbuckler's mult is
	/// the others').
	#[must_use]
	pub(crate) fn joker_sell_total(&self) -> f64 {
		let mut total = 0.0;
		for c in &self.jokers {
			if matches!(c.kind, Kind::Joker(_)) {
				total += c.core.sell_cost;
			}
		}
		total
	}

	#[inline]
	pub(crate) fn pareidolia(&self) -> bool {
		self.has_joker(Joker::Pareidolia)
	}

	#[inline]
	pub(crate) fn smeared(&self) -> bool {
		self.has_joker(Joker::Smeared)
	}

	/// The jokers that change how hands are evaluated.
	#[must_use]
	pub fn eval_flags(&self) -> EvalFlags {
		EvalFlags {
			four_fingers: self.has_joker(Joker::FourFingers),
			shortcut: self.has_joker(Joker::Shortcut),
			smeared: self.smeared(),
		}
	}

	/// All playing cards (`G.playing_cards`) in their areas.
	pub(crate) fn playing_cards(&self) -> impl Iterator<Item = &PlayingCard> {
		self.deck
			.iter()
			.chain(self.hand.cards.iter())
			.chain(self.play.iter())
			.chain(self.discard.iter())
	}

	pub(crate) fn playing_cards_mut(&mut self) -> impl Iterator<Item = &mut PlayingCard> {
		self.deck
			.iter_mut()
			.chain(self.hand.cards.iter_mut())
			.chain(self.play.iter_mut())
			.chain(self.discard.iter_mut())
	}

	/// `#G.playing_cards`.
	#[must_use]
	pub fn playing_card_count(&self) -> usize {
		self.deck.len() + self.hand.cards.len() + self.play.len() + self.discard.len()
	}

    /// Uniform eligible index and permutation laws do not depend on the
    /// choice of a stable one-to-one labelling of the participants. A public
    /// sampled label is adequate distributionally; it is not exact hidden
    /// chronology. Missing labels remain explicitly unsupported.
    fn rng_order_status<'a>(cards: impl Iterator<Item=&'a PlayingCard>) -> (bool,bool) {
        cards.fold((false,false), |(missing,approx),c| (missing || !c.creation_order_available(),approx || !c.creation_order_exact()))
    }
    pub(crate) fn require_creation_order(&mut self, area: Area) {
        let (missing,approx) = match area {
            Area::Deck => Self::rng_order_status(self.deck.iter()),
            Area::Hand => Self::rng_order_status(self.hand.cards.iter()),
            _ => (false,false),
        };
        self.hypothetical_sort_error |= missing;
        self.hypothetical_approx_rng_used |= approx;
    }
    pub(crate) fn require_target_creation_order(&mut self) {
        let (missing,approx) = Self::rng_order_status(self.playing_cards().filter(|c| !c.is_stone()));
        self.hypothetical_sort_error |= missing;
        self.hypothetical_approx_rng_used |= approx;
    }

	/// The valid (non-stone) playing cards in `sort_id` order, for the
	/// `reset_*_card` samplers.
	pub(crate) fn non_stone_sorted(&self) -> Vec<&PlayingCard> {
		let mut cards: Vec<&PlayingCard> = self.playing_cards().filter(|c| !c.is_stone()).collect();
		cards.sort_unstable_by_key(|c| c.creation_order());
		cards
	}
}

/// The index of the card `id` in `cards`, if it is there.
pub(crate) fn position_of(cards: &[impl CardLike], id: u32) -> Option<usize> {
	cards.iter().position(|c| c.core().id == id)
}

/// Remembered public play marks. The copies of one face are exchangeable to
/// the player, so what is public of a face is how many of its copies are
/// marked, apart from the cards the player can still pick out since the last
/// shuffle. Each of these counts is a `Slot`, and `factors` holds their exact
/// joint law: a mark that may have moved to another face ties the two. A face
/// whose unnamed copies the public record no longer determines is unknown. A
/// raw dump has no evidence until the ante's marks are physically cleared. No
/// raw physical copy counters are read to construct this observer.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PublicCopyHistory {
	evidenced: bool,
	counts: BTreeMap<card::CardFace, usize>,
	/// The cards in view that were played this round or changed or created in
	/// view, with their faces.
	cards: BTreeMap<u32, card::CardFace>,
	/// Independent joint laws. A slot in none has no mark.
	factors: Vec<Factor>,
	unknown: BTreeSet<card::CardFace>,
	current_round: Option<i32>,
	pending: Option<Pending>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Slot {
	/// The face's copies the player cannot tell apart.
	Loose(card::CardFace),
	/// One card of `cards`: marked or not.
	Card(u32),
}

/// `law[v]`: the probability that `v[i]` cards of `slots[i]` are marked.
#[derive(Clone, Debug, PartialEq)]
struct Factor {
	slots: Vec<Slot>,
	law: BTreeMap<Vec<u16>, f64>,
}

/// What a world shows of one face's loose copies: how many there are, how
/// many are seen and how many of those are debuffed.
pub(crate) type LooseSeen = BTreeMap<card::CardFace, [usize; 3]>;

/// The law of one factor given what is shown; `None` if nothing fits.
struct Posterior {
	slots: Vec<Slot>,
	law: Option<Vec<(Vec<u16>, f64)>>,
}

/// A witnessed action being applied to the laws.
struct Seen<'a> {
	p: &'a Pending,
	/// Every card's face now.
	after: BTreeMap<u32, card::CardFace>,
	/// The unnamed cards of each face, from its count before the action.
	loose: BTreeMap<card::CardFace, usize>,
	/// Faces whose unnamed cards' marks are no longer determined.
	spoiled: Vec<card::CardFace>,
}

impl Seen<'_> {
	/// The Pillar's debuff on a card as it was held.
	fn shown(&self, id: u32) -> Option<bool> {
		self.p.held.get(&id).and_then(|h| h.1)
	}

	/// A card of unknown mark joins the face.
	fn gains(&mut self, face: card::CardFace) {
		*self.loose.entry(face).or_default() += 1;
		self.spoiled.push(face);
	}
}

/// What was public before an action that may change playing cards.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pending {
	ids: BTreeSet<u32>,
	/// The visible hand cards: face and an active Pillar's shown debuff.
	/// Concealed destruction is inferred only from the public roster delta.
	held: BTreeMap<u32, (card::CardFace, Option<bool>)>,
	/// The played or targeted hand cards; `None` is a face-down card.
	touched: Vec<(u32, Option<card::CardFace>)>,
	touch: Touch,
	/// Complete reset witness when the scoring hand and every Joker were shown.
	play_resets: Option<BTreeSet<u32>>,
	/// A card the player could not see may have changed.
	spoil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Touch {
	/// Only destruction and new, unplayed cards.
	Other,
	Play { steamodded: bool, midas: bool, vampire: bool, pareidolia: bool },
	/// `set_ability`: the card loses its mark.
	Enhance,
	/// Suit, rank, seal and edition changes keep the card's mark.
	Keep,
	/// The other targets become copies of `source`, mark included.
	Death { source: u32 },
	/// New cards are copies of the targeted card, mark included.
	Cryptid,
}

impl PublicCopyHistory {
	pub(crate) fn fresh(&mut self, _ante: i32) {
		*self = Self { evidenced: true, ..Self::default() };
	}

	/// The simulator has just cleared every physical mark.
	pub(crate) fn clear_marks(&mut self) {
		self.evidenced = true;
		self.cards.clear();
		self.factors.clear();
		self.unknown.clear();
		self.pending = None;
	}

	fn clean(&self) -> bool {
		self.factors.is_empty() && self.unknown.is_empty()
	}

	fn known(&self, face: card::CardFace) -> bool {
		self.evidenced && !self.unknown.contains(&face)
	}

	fn forget(&mut self, face: card::CardFace) {
		self.remove(Slot::Loose(face));
		self.unknown.insert(face);
	}

	fn forget_all(&mut self) {
		self.factors.clear();
		self.cards.clear();
		self.unknown = self.counts.keys().copied().collect();
	}

	/// Whether the player can pick the card out from its copies.
	pub(crate) fn identified(&self, id: u32) -> bool {
		self.cards.contains_key(&id)
	}

	/// A public occurrence keeps its mark law when a sampled world gives it
	/// another birth identity. Rebind every named slot simultaneously; never
	/// exchange the sampled physical identities to fit the mark observer.
	pub(crate) fn rebind_named(&mut self, mapping: &BTreeMap<u32, u32>) -> Result<(), crate::belief::HiddenWorldError> {
		use crate::belief::HiddenWorldError;
		if self.pending.is_some()
			|| mapping.keys().ne(self.cards.keys())
			|| mapping.values().collect::<BTreeSet<_>>().len() != mapping.len()
			|| self.factors.iter().flat_map(|f| &f.slots)
				.any(|s| matches!(s, Slot::Card(id) if !mapping.contains_key(id)))
		{
			return Err(HiddenWorldError::Unrecorded);
		}
		self.cards = mem::take(&mut self.cards).into_iter()
			.map(|(id, face)| (mapping[&id], face)).collect();
		for slot in self.factors.iter_mut().flat_map(|f| &mut f.slots) {
			if let Slot::Card(id) = slot {
				*id = mapping[id];
			}
		}
		Ok(())
	}

	fn loose(&self, face: card::CardFace) -> usize {
		let named = self.cards.values().filter(|&&f| f == face).count();
		self.counts.get(&face).copied().unwrap_or(0).saturating_sub(named)
	}

	fn find(&self, slot: Slot) -> Option<(usize, usize)> {
		self.factors.iter().enumerate()
			.find_map(|(i, f)| f.slots.iter().position(|&s| s == slot).map(|c| (i, c)))
	}

	/// Replaces each outcome of factor `i` by `change`'s, given its weight.
	fn map(&mut self, i: usize, change: impl Fn(Vec<u16>, f64, &mut dyn FnMut(Vec<u16>, f64))) {
		let mut law = BTreeMap::new();
		for (v, p) in mem::take(&mut self.factors[i].law) {
			change(v, p, &mut |v, p| {
				if p > 0.0 {
					*law.entry(v).or_insert(0.0) += p;
				}
			});
		}
		self.factors[i].law = law;
	}

	/// Sums the slot out, which leaves the law of the others exact.
	fn remove(&mut self, slot: Slot) {
		let Some((i, c)) = self.find(slot) else { return };
		self.factors[i].slots.remove(c);
		self.map(i, |mut v, p, put| {
			v.remove(c);
			put(v, p);
		});
		self.tidy();
	}

	/// Gives each slot whose count is certain a law of its own, so that the
	/// factors hold only what may be marked, and only what is tied together.
	fn tidy(&mut self) {
		let mut certain = Vec::new();
		for f in &mut self.factors {
			let Some(first) = f.law.keys().next().cloned() else {
				f.slots.clear();
				continue;
			};
			for c in (0..f.slots.len()).rev() {
				if f.law.keys().all(|v| v[c] == first[c]) {
					let slot = f.slots.remove(c);
					f.law = mem::take(&mut f.law).into_iter()
						.map(|(mut v, p)| {
							v.remove(c);
							(v, p)
						})
						.collect();
					if first[c] > 0 {
						certain.push((slot, first[c]));
					}
				}
			}
		}
		self.factors.retain(|f| !f.slots.is_empty());
		for (slot, n) in certain {
			self.factors.push(Factor { slots: vec![slot], law: BTreeMap::from([(vec![n], 1.0)]) });
		}
	}

	/// `n` more marked cards, certainly, in a slot.
	fn add(&mut self, slot: Slot, n: u16) {
		if let Some((i, c)) = self.find(slot) {
			self.map(i, |mut v, p, put| {
				v[c] += n;
				put(v, p);
			});
		} else if n > 0 {
			self.factors.push(Factor { slots: vec![slot], law: BTreeMap::from([(vec![n], 1.0)]) });
		}
	}

	/// The card's mark, if the public record makes it certain.
	fn mark(&self, id: u32) -> Option<bool> {
		let Some((i, c)) = self.find(Slot::Card(id)) else { return Some(false) };
		let mut values = self.factors[i].law.keys().map(|v| v[c]);
		let first = values.next()?;
		values.all(|v| v == first).then_some(first != 0)
	}

	/// Conditions on a card's mark being shown. Returns whether anything fits.
	fn condition(&mut self, id: u32, mark: bool) -> bool {
		let Some((i, c)) = self.find(Slot::Card(id)) else { return !mark };
		let fits = |v: &[u16]| (v[c] != 0) == mark;
		let total: f64 = self.factors[i].law.iter().filter(|(v, _)| fits(v)).map(|(_, p)| p).sum();
		if total <= 0.0 {
			return false;
		}
		self.map(i, |v, p, put| {
			if fits(&v) {
				put(v, p / total);
			}
		});
		self.tidy();
		true
	}

	/// Picks card `id` of `face` out of its loose copies, which `loose` counts:
	/// every copy is as likely to be it. The Pillar's shown debuff conditions
	/// an uncertain mark. Returns false, naming no card, if its mark is unknown.
	fn name(&mut self, face: card::CardFace, id: u32, shown: Option<bool>,
		loose: &mut BTreeMap<card::CardFace, usize>) -> bool {
		let fresh = !self.cards.contains_key(&id);
		if fresh {
			let slot = loose.entry(face).or_default();
			let n = *slot;
			*slot = n.saturating_sub(1);
			if self.unknown.contains(&face) {
				let Some(mark) = shown else { return false };
				self.cards.insert(id, face);
				self.add(Slot::Card(id), u16::from(mark));
				return true;
			}
			self.cards.insert(id, face);
			if let Some((i, c)) = self.find(Slot::Loose(face)) {
				let n = n.max(1);
				let all = num::float(n);
				self.factors[i].slots.push(Slot::Card(id));
				self.map(i, |v, p, put| {
					let k = usize::from(v[c]);
					if k > 0 {
						let mut yes = v.clone();
						yes[c] -= 1;
						yes.push(1);
						put(yes, p * (num::float(k) / all));
					}
					if k < n {
						let mut no = v;
						no.push(0);
						put(no, p * (num::float(n - k) / all));
					}
				});
				self.tidy();
			}
		}
		// An old card's certain mark is not read again: one played this round
		// keeps the debuff it had until the game refreshes it.
		if let Some(mark) = shown
			&& (fresh || self.mark(id).is_none())
			&& !self.condition(id, mark)
		{
			self.forget(face);
		}
		true
	}

	/// The named card `to` of `face` has the mark of the named card `from`.
	fn copy(&mut self, from: u32, to: u32, face: card::CardFace) {
		self.cards.insert(to, face);
		let Some((i, c)) = self.find(Slot::Card(from)) else { return };
		self.factors[i].slots.push(Slot::Card(to));
		self.map(i, |mut v, p, put| {
			v.push(v[c]);
			put(v, p);
		});
	}

	/// The card went out of view: the player can no longer pick it out, so its
	/// mark is one more of its face's loose ones.
	fn fold(&mut self, id: u32) {
		let Some(face) = self.cards.remove(&id) else { return };
		let card = Slot::Card(id);
		let Some((mut i, mut c)) = self.find(card) else { return };
		if self.unknown.contains(&face) {
			return self.remove(card);
		}
		let Some((j, mut l)) = self.find(Slot::Loose(face)) else {
			self.factors[i].slots[c] = Slot::Loose(face);
			return;
		};
		if i == j {
			c = self.factors[i].slots.iter().position(|&s| s == card).unwrap_or(c);
		} else {
			let other = self.factors.remove(j);
			i -= usize::from(j < i);
			let width = self.factors[i].slots.len();
			self.factors[i].slots.extend(other.slots);
			self.map(i, |v, p, put| {
				for (w, q) in &other.law {
					let mut joint = v.clone();
					joint.extend(w);
					put(joint, p * q);
				}
			});
			l += width;
		}
		self.map(i, |mut v, p, put| {
			v[l] += v[c];
			v.remove(c);
			put(v, p);
		});
		self.factors[i].slots.remove(c);
		self.tidy();
	}

	fn fold_all(&mut self) {
		let ids = self.cards.keys().copied().collect::<Vec<_>>();
		for id in ids {
			self.fold(id);
		}
	}

	/// Scenario construction explicitly adds one fresh, unplayed card. Its
	/// public inventory face is known even if the inserted card is concealed.
	/// Existing marked multiplicities stay unchanged; any other inventory
	/// discrepancy still goes through the normal conservative sync.
	pub(crate) fn injected_unplayed(&mut self, areas: &Areas, ante: i32, face: card::CardFace) {
		if self.pending.is_none() {
			*self.counts.entry(face).or_default() += 1;
		}
		self.sync(areas, ante);
	}

	pub(crate) fn sync(&mut self, areas: &Areas, _ante: i32) {
		let mut counts = BTreeMap::new();
		for c in areas.playing_cards() {
			*counts.entry(card::CardFace::of(c)).or_insert(0) += 1;
		}
		let pending = self.pending.take();
		let old = std::mem::replace(&mut self.counts, counts);
		if self.evidenced {
			if pending.as_ref().is_some_and(|p| p.spoil) {
				if !self.clean() {
					self.forget_all();
				}
			} else if self.clean() {
				self.cards.clear();
			} else if let Some(p) = pending {
				self.apply(areas, &p, &old);
			} else {
				// A change nothing was witnessed of.
				let faces = old.keys().chain(self.counts.keys()).copied()
					.filter(|f| old.get(f) != self.counts.get(f))
					.collect::<Vec<_>>();
				for face in faces {
					self.forget(face);
				}
			}
		}
		self.settle(areas);
	}

	/// Moves the laws by the witnessed action.
	fn apply(&mut self, areas: &Areas, p: &Pending, old: &BTreeMap<card::CardFace, usize>) {
		let loose = old.iter()
			.map(|(&f, &n)| {
				let named = self.cards.values().filter(|&&of| of == f).count();
				(f, n.saturating_sub(named))
			})
			.collect();
		let after = areas.playing_cards().map(|c| (c.core.id, card::CardFace::of(c))).collect();
		let mut seen = Seen { p, after, loose, spoiled: Vec::new() };
		match p.touch {
			Touch::Death { source } => self.apply_death(source, &mut seen),
			Touch::Cryptid => self.apply_cryptid(&mut seen),
			touch => self.apply_changes(touch, &mut seen),
		}
		self.reconcile(old, seen);
	}

	fn apply_death(&mut self, source: u32, seen: &mut Seen) {
		let p = seen.p;
		// The face an unseen source shows on its visible copy.
		let mut copied = p.touched.iter().find(|t| t.0 == source).and_then(|t| t.1);
		let mut targets = Vec::new();
		for &(id, before) in p.touched.iter().filter(|t| t.0 != source) {
			copied = copied.or_else(|| before.and(seen.after.get(&id).copied()));
			// The target's own mark is gone.
			if let Some(from) = before {
				self.name(from, id, seen.shown(id), &mut seen.loose);
				self.remove(Slot::Card(id));
				self.cards.remove(&id);
			}
			targets.push(id);
		}
		let Some(face) = copied else { return };
		let named = self.name(face, source, seen.shown(source), &mut seen.loose);
		for id in targets {
			if named {
				self.copy(source, id, face);
			} else {
				seen.gains(face);
			}
		}
	}

	fn apply_cryptid(&mut self, seen: &mut Seen) {
		let p = seen.p;
		let new = seen.after.iter().filter(|(id, _)| !p.ids.contains(id))
			.map(|(&id, &face)| (id, face))
			.collect::<Vec<_>>();
		for &(source, before) in &p.touched {
			let Some(face) = before.or_else(|| new.first().map(|n| n.1)) else { continue };
			let named = self.name(face, source, seen.shown(source), &mut seen.loose);
			for &(id, of) in &new {
				if named && of == face {
					self.copy(source, id, face);
				} else {
					seen.gains(of);
				}
			}
		}
	}

	/// Changed and new cards of every other action.
	fn apply_changes(&mut self, touch: Touch, seen: &mut Seen) {
		let p = seen.p;
		for &(id, before) in &p.touched {
			let Some(from) = before else { continue };
			let Some(&to) = seen.after.get(&id) else { continue };
			let (reset, unsure) = match touch {
				Touch::Enhance => (true, false),
				// Steamodded's marks are not tracked.
				Touch::Play { steamodded: true, .. } => (false, to != from),
				Touch::Play { midas, vampire, pareidolia, .. } => {
					// Midas Mask and Vampire: `set_ability`.
					let reset = to.enhancement != from.enhancement
						|| p.play_resets.as_ref().is_some_and(|ids| ids.contains(&id));
					// Re-gilding a Gold card resets it too, but only if it
					// scored.
					let unsure = p.play_resets.is_none() && !reset && midas
						&& (vampire || to.enhancement == Enhancement::Gold)
						&& (pareidolia || from.pips.is_some_and(|(_, r)| r.is_face()));
					(reset, unsure)
				}
				_ => (false, false),
			};
			if !reset && !unsure && to == from {
				continue;
			}
			let named = !unsure && self.name(from, id, seen.shown(id), &mut seen.loose);
			if reset {
				self.remove(Slot::Card(id));
				self.cards.insert(id, to);
			} else if named {
				self.cards.insert(id, to);
			} else {
				if self.cards.contains_key(&id) {
					self.remove(Slot::Card(id));
					self.cards.remove(&id);
				}
				seen.gains(to);
				if unsure {
					seen.spoiled.push(from);
				}
			}
		}
		// DNA copies the card just played, which an earlier Midas Mask or
		// Vampire may have reset; other new cards are unplayed.
		let new = seen.after.iter().filter(|(id, _)| !p.ids.contains(id))
			.map(|(&id, &face)| (id, face))
			.collect::<Vec<_>>();
		for (id, face) in new {
			match touch {
				Touch::Play { midas, vampire, .. } if midas || vampire => seen.gains(face),
				Touch::Play { .. } => {
					self.cards.insert(id, face);
					self.add(Slot::Card(id), 1);
				}
				_ => {
					self.cards.insert(id, face);
				}
			}
		}
	}

	/// Takes out the destroyed cards and squares each face with its count.
	fn reconcile(&mut self, old: &BTreeMap<card::CardFace, usize>, mut seen: Seen) {
		// The player saw the destroyed cards go.
		for &id in seen.p.ids.iter().filter(|id| !seen.after.contains_key(id)) {
			let face = self.cards.get(&id).copied().or_else(|| seen.p.held.get(&id).map(|h| h.0));
			if let Some(face) = face {
				self.name(face, id, seen.shown(id), &mut seen.loose);
				self.remove(Slot::Card(id));
				self.cards.remove(&id);
			}
		}
		let faces = old.keys().chain(self.counts.keys()).copied().collect::<BTreeSet<_>>();
		for face in faces {
			let now = self.counts.get(&face).copied().unwrap_or(0);
			let have = seen.loose.get(&face).copied().unwrap_or(0)
				+ self.cards.values().filter(|&&f| f == face).count();
			// An unnamed card that left is one of the loose ones (an unseen
			// Death target); an unexplained one that came is unknown.
			for _ in now..have {
				self.name(face, u32::MAX, None, &mut seen.loose);
				self.remove(Slot::Card(u32::MAX));
				self.cards.remove(&u32::MAX);
			}
			if now > have {
				seen.spoiled.push(face);
			}
		}
		for face in seen.spoiled {
			self.forget(face);
		}
	}

	/// Folds the cards out of view and drops what no longer holds.
	fn settle(&mut self, areas: &Areas) {
		if !self.cards.is_empty() {
			let visible = areas.hand.cards.iter().filter(|c| !c.core.face_down)
				.chain(&areas.play)
				.chain(areas.discard.iter().filter(|c| !c.wheel_flipped))
				.map(|c| (c.core.id, card::CardFace::of(c)))
				.collect::<BTreeMap<_, _>>();
			let named = self.cards.iter().map(|(&id, &face)| (id, face)).collect::<Vec<_>>();
			for (id, face) in named {
				match visible.get(&id) {
					None => self.fold(id),
					Some(&now) if now == face => {},
					Some(&now) => {
						self.remove(Slot::Card(id));
						self.cards.remove(&id);
						for face in [face, now] {
							if self.counts.contains_key(&face) { self.forget(face); }
						}
					}
				}
			}
		}
		let gone = self.factors.iter().flat_map(|f| &f.slots)
			.filter(|s| matches!(s, Slot::Loose(f) if !self.counts.contains_key(f)))
			.copied()
			.collect::<Vec<_>>();
		for slot in gone {
			self.remove(slot);
		}
		self.unknown.retain(|f| self.counts.contains_key(f));
	}

	pub(crate) fn before_action(&mut self, areas: &Areas, action: crate::Action, round: i32,
		steamodded: bool, blind: &Blind, mark_rules: [bool; 3]) {
		use crate::Action as A;
		use crate::card::{CardFace, CardLike, Kind};
		use crate::data::{Spectral as S, Tarot as T};
		if self.current_round != Some(round) {
			self.current_round = Some(round);
			self.fold_all();
		}
		self.pending = None;
		let hand = &areas.hand.cards;
		let pillar = blind.active(BlindKind::Pillar);
		let shown = |c: &PlayingCard| (pillar && !c.core.face_down).then_some(c.core.debuff);
		// Played cards are turned face up, so every play is seen. Steamodded
		// marks only what scores, which is not tracked.
		if let A::Play(mask) = action {
			let mut loose = self.counts.keys().map(|&f| (f, self.loose(f)))
				.collect::<BTreeMap<_, _>>();
			for i in mask.indices() {
				let c = &hand[i];
				let face = CardFace::of(c);
				if steamodded {
					if self.evidenced {
						self.forget(face);
					}
					continue;
				}
				if self.evidenced {
					self.name(face, c.core.id, shown(c), &mut loose);
				}
				self.remove(Slot::Card(c.core.id));
				self.cards.insert(c.core.id, face);
				self.add(Slot::Card(c.core.id), 1);
			}
		}
		// With no mark anywhere, only a play can make one.
		if !self.evidenced || self.clean() {
			return;
		}
		let seen = |i: usize| {
			let c = &hand[i];
			let revealed = matches!(action, A::Play(_)) || !c.core.face_down;
			(c.core.id, revealed.then(|| CardFace::of(c)))
		};
		let used = match action {
			A::UseConsumable { index, targets } => areas.consumables.get(usize::from(index)).map(|c| (c, targets)),
			A::BuyAndUse { index, targets } => areas.shop_jokers.get(usize::from(index))
				.and_then(CardLike::as_card).map(|c| (c, targets)),
			A::PickPackCard { index, targets } => areas.pack_cards.get(usize::from(index))
				.and_then(CardLike::as_card).map(|c| (c, targets)),
			_ => None,
		};
		let mut touched = Vec::new();
		let mut touch = Touch::Other;
		if let A::Play(mask) = action {
			let [midas, vampire, pareidolia] = mark_rules;
			touch = Touch::Play { steamodded, midas, vampire, pareidolia };
			touched.extend(mask.indices().map(seen));
		} else if let Some((card, targets)) = used.filter(|(c, _)| !c.core.debuff) {
			touch = match card.kind {
				Kind::Tarot(T::Magician | T::Empress | T::Heirophant | T::Lovers | T::Chariot
					| T::Justice | T::Devil | T::Tower) => Touch::Enhance,
				Kind::Tarot(T::Strength | T::Star | T::Moon | T::Sun | T::World)
				| Kind::Spectral(S::Talisman | S::DejaVu | S::Trance | S::Medium | S::Aura
					| S::Sigil | S::Ouija) => Touch::Keep,
				Kind::Tarot(T::Death) => targets.indices().max()
					.map_or(Touch::Other, |i| Touch::Death { source: hand[i].core.id }),
				Kind::Spectral(S::Cryptid) => Touch::Cryptid,
				_ => Touch::Other,
			};
			if matches!(card.kind, Kind::Spectral(S::Sigil | S::Ouija)) {
				touched.extend((0..hand.len()).map(seen));
			} else if touch != Touch::Other {
				touched.extend(targets.indices().map(seen));
			}
		}
		let unseen = touched.iter().filter(|t| t.1.is_none()).count();
		let spoil = match touch {
			// An unseen Death target shows in the counts, given a seen source.
			Touch::Death { .. } => unseen > 1,
			// An unseen source shows on its copies.
			Touch::Cryptid => false,
			_ => unseen > 0,
		};
		let ids = areas.playing_cards().map(|c| c.core.id).collect();
		let held = hand.iter().filter(|c| !c.core.face_down).map(|c| (c.core.id, (CardFace::of(c), shown(c)))).collect();
		self.pending = Some(Pending { ids, held, touched, touch, play_resets: None, spoil });
	}

	/// Called only at the actual evaluation of a revealed play with every
	/// Joker shown. Their scoring callbacks and order are publicly determined.
	pub(crate) fn begin_visible_scoring_resets(&mut self) {
		if let Some(p) = &mut self.pending
			&& matches!(p.touch, Touch::Play { steamodded: false, .. })
		{
			p.play_resets = Some(BTreeSet::new());
		}
	}

	/// A known visible Midas/Vampire scoring callback set the enhancement,
	/// including same-enhancement resets. Identity is a witnessed played slot.
	pub(crate) fn note_visible_scoring_reset(&mut self, id: u32) {
		if let Some(p) = &mut self.pending
			&& let Some(resets) = &mut p.play_resets
		{
			resets.insert(id);
		}
	}

	/// The mean count of a slot.
	fn mean(&self, slot: Slot) -> f64 {
		self.find(slot).map_or(0.0, |(i, c)| {
			self.factors[i].law.iter().map(|(v, p)| num::float(usize::from(v[c])) * p).sum()
		})
	}

	/// The expected marked fraction of the face. Unknown maps to an explicit
	/// prior/flag.
	pub(crate) fn probability(&self, face: card::CardFace) -> (f64, bool) {
		if !self.known(face) || !self.counts.contains_key(&face) {
			return (0.5, false);
		}
		let n = self.counts[&face].max(1);
		let named: f64 = self.cards.iter().filter(|c| *c.1 == face)
			.map(|(&id, _)| self.mean(Slot::Card(id)))
			.sum();
		((named + self.mean(Slot::Loose(face))) / num::float(n), true)
	}

	fn slot_face(&self, slot: Slot) -> Option<card::CardFace> {
		match slot {
			Slot::Loose(face) => Some(face),
			Slot::Card(id) => self.cards.get(&id).copied(),
		}
	}

	/// Each factor's law given what a world shows: `loose` per face and the
	/// debuffs of the named cards in `debuffs`. Empty maps give the prior.
	/// In an order that does not depend on card ids but to break ties.
	fn posteriors(&self, loose: &LooseSeen, debuffs: &BTreeMap<u32, bool>) -> Vec<Posterior> {
		fn choose(n: usize, k: usize) -> f64 {
			if k > n { return 0.0; }
			let k = k.min(n-k);
			(1..=k).fold(1.0, |p, i| p * num::float(n-k+i) / num::float(i))
		}
		let mut factors = self.factors.iter().collect::<Vec<_>>();
		factors.sort_by_cached_key(|f| {
			f.slots.iter().map(|&s| (matches!(s, Slot::Card(_)), self.slot_face(s))).collect::<Vec<_>>()
		});
		factors.into_iter().map(|f| {
			let mut law = f.law.iter().map(|(v, &p)| {
				let weight = f.slots.iter().zip(v).fold(p, |w, (&slot, &k)| {
					let k = usize::from(k);
					match slot {
						Slot::Loose(face) => match loose.get(&face) {
							Some(&[n, seen, marked]) if n == self.loose(face) => {
								k.checked_sub(marked).map_or(0.0, |unseen| {
									w * choose(n - seen, unseen) / choose(n, k)
								})
							}
							Some(_) => 0.0,
							None => w,
						},
						// A certain mark is not read again.
						Slot::Card(id) => match debuffs.get(&id) {
							Some(&mark) if self.mark(id).is_none() && mark != (k != 0) => 0.0,
							_ => w,
						},
					}
				});
				(v.clone(), weight)
			}).filter(|(_, w)| *w > 0.0).collect::<Vec<_>>();
			let total: f64 = law.iter().map(|(_, w)| w).sum();
			for (_, w) in &mut law {
				*w /= total;
			}
			Posterior { slots: f.slots.clone(), law: (total.is_finite() && total > 0.0).then_some(law) }
		}).collect()
	}

	/// One sample of every factor given what is shown, and the faces for which
	/// nothing fits.
	fn draw(&self, loose: &LooseSeen, debuffs: &BTreeMap<u32, bool>, choice: &mut crate::rng::Xorshift)
		-> (BTreeMap<Slot, usize>, BTreeSet<card::CardFace>) {
		let mut drawn = BTreeMap::new();
		let mut failed = BTreeSet::new();
		for post in self.posteriors(loose, debuffs) {
			let Some(law) = post.law else {
				failed.extend(post.slots.iter().filter_map(|&s| self.slot_face(s)));
				continue;
			};
			let mut at = 0;
			if law.len() > 1 {
				let draw = choice.unit();
				let mut cumulative = 0.0;
				at = law.iter().position(|(_, w)| { cumulative += w; draw < cumulative })
					.unwrap_or(law.len() - 1);
			}
			drawn.extend(post.slots.into_iter().zip(law[at].0.iter().map(|&k| usize::from(k))));
		}
		(drawn, failed)
	}

	/// Under The Pillar, how many of each face's unseen loose copies are
	/// expected to be marked given the shown debuffs; `None` where the public
	/// record does not say. Never reads actual physical marks.
	pub(crate) fn pillar_unseen(&self, loose: &LooseSeen, debuffs: &BTreeMap<u32, bool>)
		-> BTreeMap<card::CardFace, Option<f64>> {
		let mut out = loose.iter()
			.map(|(&face, seen)| {
				(face, (self.known(face) && self.loose(face) == seen[0]).then_some(0.0))
			})
			.collect::<BTreeMap<_, _>>();
		for post in self.posteriors(loose, debuffs) {
			for (c, &slot) in post.slots.iter().enumerate() {
				let Slot::Loose(face) = slot else { continue };
				let Some(expected) = out.get_mut(&face) else { continue };
				let marked = loose[&face][2];
				match (&post.law, expected.as_mut()) {
					(Some(law), Some(e)) => {
						*e += law.iter()
							.map(|(v, w)| num::float(usize::from(v[c]).saturating_sub(marked)) * w)
							.sum::<f64>();
					}
					_ => *expected = None,
				}
			}
		}
		// A debuffed copy the law has no mark for contradicts it.
		for (face, &[_, _, marked]) in loose {
			if marked > 0 && self.find(Slot::Loose(*face)).is_none() {
				out.insert(*face, None);
			}
		}
		out
	}

	/// Hash only the public evidence represented by this tracker: no raw marks
	/// and no card ids.
	pub(crate) fn public_digest(&self, h: &mut impl std::hash::Hasher) {
		use std::hash::Hash;
		self.evidenced.hash(h);
		if self.evidenced {
			self.counts.hash(h);
			if !self.unknown.is_empty() {
				self.unknown.hash(h);
			}
		}
		let mut named = self.cards.values().copied().collect::<Vec<_>>();
		named.sort_unstable();
		named.hash(h);
		let mut factors = self.factors.iter().map(|f| {
			let key = |s: Slot| (matches!(s, Slot::Card(_)), self.slot_face(s));
			let mut order = (0..f.slots.len()).collect::<Vec<_>>();
			order.sort_by_key(|&c| key(f.slots[c]));
			let slots = order.iter().map(|&c| key(f.slots[c])).collect::<Vec<_>>();
			let law = f.law.iter()
				.map(|(v, p)| (order.iter().map(|&c| v[c]).collect::<Vec<_>>(), p.to_bits()))
				.collect::<BTreeMap<_, _>>();
			(slots, law)
		}).collect::<Vec<_>>();
		factors.sort_unstable();
		factors.hash(h);
	}
}

/// Sample public history for hypothetical worlds only: each factor's counts
/// are drawn from its law, and a face's loose copies are marked as a uniformly
/// exchangeable subset of that size. Unknown history uses a documented
/// independent 1/2 prior rather than reading a secret physical mark count.
/// An active Pillar's visible debuff is exact public evidence. Every mark that
/// only the 1/2 prior supplies is flagged `mark_guessed`; see
/// [`withhold_guessed_pillar`].
pub(crate) fn resample_copy_history(areas: &mut Areas, active_pillar: Option<i32>, public_seed: u64) {
	use crate::rng::{Xorshift, splitmix64};

	for c in areas.playing_cards_mut() {
		c.mark_guessed = false;
	}
	let history = areas.copy_history.clone();
	let mut choice = Xorshift::new(splitmix64(public_seed ^ 0x434f_5059_4849_5354));
	let pillar = active_pillar.is_some();
	let groups = mark_groups(areas);
	// What The Pillar shows; nothing without it.
	let mut loose = LooseSeen::new();
	let mut debuffs = BTreeMap::new();
	{
		for (&face, cards) in &groups {
			let seen = loose.entry(face).or_default();
			for (c, shown) in cards {
				if history.identified(c.core.id) {
					if pillar && *shown {
						debuffs.insert(c.core.id, c.core.debuff);
					}
				} else {
					seen[0] += 1;
					seen[1] += usize::from(pillar && *shown);
					seen[2] += usize::from(pillar && *shown && c.core.debuff);
				}
			}
		}
	}
	let (drawn, failed) = history.draw(&loose, &debuffs, &mut choice);
	for (face, cards) in groups {
		let total = cards.iter().filter(|(c, _)| !history.identified(c.core.id)).count();
		let [_, seen, seen_marked] = loose.get(&face).copied().unwrap_or_default();
		let count = drawn.get(&Slot::Loose(face)).copied().unwrap_or(0);
		let known = history.known(face) && history.loose(face) == total && !failed.contains(&face)
			&& seen_marked <= count;
		// The marked copies still to place among those to be dealt.
		let mut pick = count.saturating_sub(seen_marked);
		let mut left = total - seen;
		for (c, shown) in cards {
			let shown = pillar && shown;
			let slot = Slot::Card(c.core.id);
			let mark = if let Some(&v) = drawn.get(&slot) {
				v != 0
			} else if history.identified(c.core.id) && history.find(slot).is_none() {
				false
			} else if !history.identified(c.core.id) && shown {
				c.played_this_ante = c.core.debuff;
				continue;
			} else if !history.identified(c.core.id) && known {
				let yes = pick == left || (pick > 0 && num::pick(choice.next_u64(), left) < pick);
				pick -= usize::from(yes);
				left -= 1;
				yes
			} else {
				c.mark_guessed = true;
				choice.next_u64() & 1 != 0
			};
			c.played_this_ante = mark;
			if pillar && !shown {
				c.core.debuff = mark;
			}
		}
	}
	if pillar {
		for c in &mut areas.play {
			if !history.identified(c.core.id) {
				c.played_this_ante = true;
			}
		}
	}
}

/// The cards whose marks the history deals, by face, with whether each is
/// shown.
type Groups<'a> = BTreeMap<card::CardFace, Vec<(&'a mut PlayingCard, bool)>>;

/// Sets the marks the transition layouts and joint marks give, and groups the
/// other cards. The flag says a joint mark could not be used.
fn mark_groups(areas: &mut Areas) -> Groups<'_> {
	let mut groups = Groups::new();
	let cards = areas.deck.iter_mut().map(|c| (c, false))
		.chain(areas.hand.cards.iter_mut().map(|c| { let shown = !c.core.face_down; (c, shown) }))
		.chain(areas.play.iter_mut().map(|c| (c, true)))
		.chain(areas.discard.iter_mut().map(|c| { let shown = !c.wheel_flipped; (c, shown) }));
	for (c, shown) in cards {
		groups.entry(card::CardFace::of(c)).or_default().push((c, shown));
	}
	groups
}

/// Call where The Pillar reads the play marks. If it is active and any card's
/// mark is a guess, the continuation is unsupported; returns whether it is.
/// Real games never hold a guessed mark.
pub(crate) fn withhold_guessed_pillar(areas: &mut Areas, blind: &Blind) -> bool {
	let guessed = blind.active(BlindKind::Pillar)
		&& areas.playing_cards().any(|c| c.mark_guessed);
	areas.hypothetical_sort_error |= guessed;
	guessed
}

/// Deals the unseen cards anew (the face-down hand cards, the cards
/// discarded unseen, which keep `wheel_flipped` until the round ends, and the
/// deck): one world of the exact law of what the player has seen, with the
/// choices `seed` gives (see [`belief`](crate::belief)). The deck is left in
/// the order of `key` shuffled by `shuffle`.
pub(crate) fn redeal_unseen<K: Ord>(
	areas: &mut Areas, key: impl FnMut(&PlayingCard) -> K,
	shuffle: impl FnOnce(&mut [PlayingCard]), seed: u64,
) -> Result<(), crate::belief::HiddenWorldError> {
	crate::belief::history::deal(areas, seed)?;
	areas.deck.sort_by_key(key);
	shuffle(&mut areas.deck);
	Ok(())
}

/// `pseudorandom_element(cards, pseudoseed(key))` over the cards of `cards`
/// that `keep` accepts (by index and card), which the game samples in
/// `sort_id` order: the chosen card's index, or `None` (and no draw) if
/// `keep` accepts none.
pub(crate) fn pick_card<C: CardLike>(
	rng: &mut PseudoRandom, key: &str, cards: &[C], keep: impl Fn(usize, &C) -> bool,
) -> Option<usize> {
	let mut candidates: Vec<usize> = cards
		.iter()
		.enumerate()
		.filter(|&(i, c)| keep(i, c))
		.map(|(i, _)| i)
		.collect();
	if candidates.is_empty() {
		return None;
	}
	candidates.sort_by_key(|&i| cards[i].creation_order());
	Some(candidates[rng.element_str(key, candidates.len())])
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{Rank, Suit};

	fn sorted(mut cards: Vec<PlayingCard>, order: HandSort) -> Vec<PlayingCard> {
		cards.sort_by(|a, b| b.nominal(order).total_cmp(&a.nominal(order)));
		cards
	}

	#[test]
	fn hand_sort_is_stable_and_highest_first() {
		for order in [HandSort::Rank, HandSort::Suit] {
			for len in [0, 1, 2, 8, 52] {
				// Cards `i` and `i + 7` have the same key; `perma_bonus` tells
				// them apart.
				let cards: Vec<PlayingCard> = (0..len)
					.map(|i| {
						let k = i % 7;
						let mut c = PlayingCard::new(
							u32::try_from(k).expect("small"),
							Suit::ALL[k % 4],
							Rank::ALL[k],
						);
						c.perma_bonus = f64::from(u32::try_from(i).expect("small"));
						c
					})
					.collect();
				let mut drawn_into_sorted = sorted(cards.clone(), order);
				if len > 1 {
					let c = drawn_into_sorted.remove(len / 2);
					drawn_into_sorted.push(c);
				}
				for start in [cards, drawn_into_sorted] {
					let mut want = sorted(start.clone(), order);
					for (i, c) in want.iter_mut().enumerate() {
						c.sort_places[order.index()] = Some(num::byte(i));
					}
					let mut hand = Hand {
						cards: start,
						limit: Limit::new(8.0),
						order,
					};
					hand.sort();
					assert_eq!(hand.cards, want, "{len} cards, {order:?}");
				}
			}
		}
	}
}

#[cfg(test)]
mod copy_history_tests {
	use crate::card::{CardFace, CardMask, Consumable, Kind, PlayingCard};
	use crate::data::{Back, Enhancement, Joker, Rank, Spectral, Suit, Tarot, Voucher};
	use crate::game::{Game, Phase, State};
	use crate::inject::Inject;
	use crate::{Action, Stake};
	use crate::data::Planet;
	use crate::obs::public_copy_context_v1;
	use crate::rng::Xorshift;
	use std::hash::{DefaultHasher, Hasher};
	use std::mem;
	use std::collections::{BTreeMap, BTreeSet};
	use super::{LooseSeen, Slot};
	use crate::flow::refresh_playing_debuffs;

	const SK: (Suit, Rank) = (Suit::Spades, Rank::King);
	const SQ: (Suit, Rank) = (Suit::Spades, Rank::Queen);
	const SA: (Suit, Rank) = (Suit::Spades, Rank::Ace);
	const H5: (Suit, Rank) = (Suit::Hearts, Rank::Five);
	const D5: (Suit, Rank) = (Suit::Diamonds, Rank::Five);
	const C2: (Suit, Rank) = (Suit::Clubs, Rank::Two);

	/// A first round whose hand starts with `front`; `twin` of those slots is
	/// first made a second copy of slot 0, and `marked` slots were played in
	/// an earlier round.
	fn staged(front: &[(Suit, Rank)], twin: bool, marked: &[usize]) -> Game {
		let mut g = Game::new_run("COPYLAW", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		for (slot, &(suit, rank)) in front.iter().enumerate() {
			let is = |c: &PlayingCard| c.suit == suit && c.rank == rank;
			if let Some(i) = g.areas.hand.cards.iter().position(is) {
				g.areas.hand.cards.swap(slot, i);
			} else {
				let i = g.areas.deck.iter().position(is).unwrap();
				mem::swap(&mut g.areas.deck[i], &mut g.areas.hand.cards[slot]);
				g.areas.hand.cards[slot].core.face_down = false;
				g.areas.deck[i].core.face_down = true;
			}
		}
		if twin {
			let (suit, rank) = front[0];
			g.areas.hand.cards[1].set_base(suit, rank);
			g.areas.hand.cards[1].orig_suit = suit;
		}
		// The staged cards have no history.
		let record = crate::belief::history::Record::start(&mut g.areas);
		g.areas.record = Some(std::sync::Arc::new(record));
		let mut history = mem::take(&mut g.areas.copy_history);
		history.fresh(g.run.ante);
		history.sync(&g.areas, g.run.ante);
		for &i in marked {
			// One play per card keeps any choice of slots expressible.
			let mut one = g.areas.clone();
			one.hand.cards.swap(0, i);
			history.before_action(&one, Action::Play(CardMask::first(1)), g.run.round - 1, false, &g.blind, [false; 3]);
			history.sync(&g.areas, g.run.ante);
			g.areas.hand.cards[i].played_this_ante = true;
		}
		g.areas.copy_history = history;
		g
	}

	fn use_on(g: &mut Game, card: Consumable, targets: usize) {
		g.areas.consumables.clear();
		g.inject(Inject::Consumable { card, edition: None });
		g.step(Action::UseConsumable { index: 0, targets: CardMask::first(targets) }).unwrap();
	}

	fn law(g: &Game, pips: (Suit, Rank)) -> (f64, bool) {
		g.areas.copy_history.probability(CardFace::of(&PlayingCard::new(0, pips.0, pips.1)))
	}

	/// Every face's law is known and equals the physical marked fraction.
	fn assert_exact(g: &Game) {
		for c in g.areas.playing_cards() {
			let face = CardFace::of(c);
			let all = g.areas.playing_cards().filter(|x| CardFace::of(x) == face);
			let (n, marked) = all.fold((0, 0), |(n, m), x| (n + 1, m + u32::from(x.played_this_ante)));
			assert_eq!(g.areas.copy_history.probability(face),
				(f64::from(marked) / f64::from(n), true), "{:?} {:?}", c.suit, c.rank);
		}
	}

	/// A certain law never contradicts a physical mark.
	fn assert_sound(g: &Game, at: &str) -> usize {
		let mut certain = 0;
		for c in g.areas.playing_cards() {
			let (p, known) = g.areas.copy_history.probability(CardFace::of(c));
			if known && (p == 0.0 || p == 1.0) {
				certain += 1;
				assert_eq!(c.played_this_ante, p == 1.0, "{at}: {:?} {:?} {:?}", c.suit, c.rank, c.enhancement);
			}
		}
		certain
	}

	fn digest(g: &Game) -> u64 {
		let mut h = DefaultHasher::new();
		g.areas.copy_history.public_digest(&mut h);
		h.finish()
	}

	#[test]
	fn scenario_injection_updates_known_mark_multiplicity_before_observation() {
		let mut g = staged(&[SQ], false, &[0]);
		assert_eq!(law(&g, SQ), (1.0, true));
		g.inject(Inject::Card {
			suit: SQ.0, rank: SQ.1, enhancement: Enhancement::Base,
			edition: None, seal: None,
		});
		assert_eq!(law(&g, SQ), (0.5, true));
		assert!(!g.areas.deck[0].played_this_ante && g.areas.deck[0].core.face_down);
		assert_exact(&g);
		g.inject(Inject::Card {
			suit: C2.0, rank: C2.1, enhancement: Enhancement::Stone,
			edition: None, seal: None,
		});
		let stone = CardFace::of(&g.areas.deck[0]);
		assert_eq!(g.areas.copy_history.probability(stone), (0.0, true));
		assert_eq!(law(&g, SQ), (0.5, true));
		assert_exact(&g);
	}

	#[test]
	fn a_new_run_has_no_marked_card() {
		let g = Game::new_run("COPYLAW", Back::Red, Stake::White);
		assert_exact(&g);
		let context = public_copy_context_v1(&g);
		assert_eq!((context[48], context[49]), (0.0, 1.0));
		let mut world = g;
		world.resample_hidden("W").unwrap();
		assert!(world.areas.playing_cards().all(|c| !c.played_this_ante));
	}

	#[test]
	fn consumables_that_touch_no_card_keep_the_law() {
		let mut g = staged(&[SK, SQ], false, &[0]);
		use_on(&mut g, Consumable::Planet(Planet::Pluto), 0);
		assert_exact(&g);
	}

	#[test]
	fn cancelling_strength_and_suit_changes_move_the_marks() {
		// The King count stays 1 while its member changes.
		let mut g = staged(&[SK, SQ], false, &[0]);
		use_on(&mut g, Consumable::Tarot(Tarot::Strength), 2);
		assert_eq!(law(&g, SK), (0.0, true));
		assert_eq!(law(&g, SA), (0.5, true));
		assert_exact(&g);
		let mut g = staged(&[H5, C2], false, &[0]);
		use_on(&mut g, Consumable::Tarot(Tarot::Star), 1);
		assert_eq!(law(&g, D5), (0.5, true));
		assert_exact(&g);
	}

	#[test]
	fn enhancing_clears_the_mark_even_on_the_same_face() {
		let mut g = staged(&[SK, SQ], false, &[0, 1]);
		use_on(&mut g, Consumable::Tarot(Tarot::Magician), 1);
		assert_exact(&g);
		// Mark the Lucky King again, then enhance it to the same face.
		let i = g.areas.hand.cards.iter().position(|c| c.suit == SK.0 && c.rank == SK.1).unwrap();
		g.areas.hand.cards.swap(0, i);
		let mut history = mem::take(&mut g.areas.copy_history);
		history.before_action(&g.areas, Action::Play(CardMask::first(1)), g.run.round - 1, false, &g.blind, [false; 3]);
		history.sync(&g.areas, g.run.ante);
		g.areas.copy_history = history;
		g.areas.hand.cards[0].played_this_ante = true;
		assert_exact(&g);
		use_on(&mut g, Consumable::Tarot(Tarot::Magician), 1);
		assert_exact(&g);
	}

	/// The probability of each marked count of the face's loose copies.
	fn loose_law(g: &Game, pips: (Suit, Rank)) -> Vec<f64> {
		let slot = Slot::Loose(CardFace::of(&PlayingCard::new(0, pips.0, pips.1)));
		let history = &g.areas.copy_history;
		let (i, c) = history.find(slot).expect("a law");
		let mut law = Vec::new();
		for (v, p) in &history.factors[i].law {
			let k = usize::from(v[c]);
			law.resize(law.len().max(k + 1), 0.0);
			law[k] += p;
		}
		law
	}

	#[test]
	fn death_copies_the_mark_and_a_same_face_death_keeps_its_law() {
		for marked in [&[1][..], &[0][..]] {
			let mut g = staged(&[SK, SQ], false, marked);
			use_on(&mut g, Consumable::Tarot(Tarot::Death), 2);
			assert_exact(&g);
		}
		let mut g = staged(&[SK, SQ], true, &[0]);
		use_on(&mut g, Consumable::Tarot(Tarot::Death), 2);
		// Which King is marked is not public: both are now, or neither.
		assert_eq!(law(&g, SK), (0.5, true));
		assert_eq!(law(&g, C2), (0.0, true), "an untouched face stays exact");
	}

	#[test]
	fn destruction_and_cryptid() {
		let mut g = staged(&[SK, SQ], false, &[0]);
		use_on(&mut g, Consumable::Tarot(Tarot::HangedMan), 1);
		assert_exact(&g);
		let mut g = staged(&[SK, SQ], true, &[0]);
		use_on(&mut g, Consumable::Tarot(Tarot::HangedMan), 1);
		assert_eq!(law(&g, SK), (0.5, true));
		assert_eq!(loose_law(&g, SK), [0.5, 0.5]);
		assert_eq!(law(&g, C2), (0.0, true));
		for marked in [&[0][..], &[][..]] {
			let mut g = staged(&[SK, SQ], false, marked);
			use_on(&mut g, Consumable::Spectral(Spectral::Cryptid), 1);
			assert_exact(&g);
		}
	}

	#[test]
	fn a_hidden_target_stays_conservative_and_hidden_marks_are_not_read() {
		let run = |mark: usize| {
			let mut g = staged(&[SK, SQ], false, &[]);
			let mut history = mem::take(&mut g.areas.copy_history);
			history.before_action(&g.areas, Action::Play(CardMask::first(1)), g.run.round - 1, false, &g.blind, [false; 3]);
			history.sync(&g.areas, g.run.ante);
			g.areas.copy_history = history;
			for c in &mut g.areas.hand.cards[..2] {
				c.core.face_down = true;
			}
			g.areas.hand.cards[mark].played_this_ante = true;
			use_on(&mut g, Consumable::Tarot(Tarot::Strength), 2);
			g
		};
		let (a, b) = (run(0), run(1));
		assert_eq!(a.areas.copy_history, b.areas.copy_history);
		assert_eq!(digest(&a), digest(&b));
		assert!(a.areas.playing_cards().all(|c| !a.areas.copy_history.probability(CardFace::of(c)).1));
	}

	/// Wins blinds until the shop of the named blind count.
	fn win(g: &mut Game) {
		if g.flow.phase == Phase::Shop {
			g.step(Action::EndShop).unwrap();
		}
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::first(5))).unwrap();
		g.step(Action::CashOut).unwrap();
	}

	#[test]
	fn an_ante_lowering_voucher_keeps_marks_and_a_boss_defeat_clears_them() {
		let mut g = Game::new_run("COPYLAW", Back::Red, Stake::White);
		win(&mut g);
		let ante = g.run.ante;
		g.run.dollars = 100.0;
		g.areas.shop_vouchers[0].kind = Kind::Voucher(Voucher::Hieroglyph);
		g.step(Action::RedeemVoucher(0)).unwrap();
		assert_eq!(g.run.ante, ante - 1);
		assert_eq!(g.areas.playing_cards().filter(|c| c.played_this_ante).count(), 5);
		assert_exact(&g);
		win(&mut g);
		assert_exact(&g);
		win(&mut g);
		assert!(g.areas.playing_cards().all(|c| !c.played_this_ante));
		assert_exact(&g);
	}

	#[test]
	fn an_imported_dump_stays_unknown_until_the_marks_are_cleared() {
		let mut g = Game::new_run("COPYLAW", Back::Red, Stake::White);
		let unknown = |g: &Game| g.areas.playing_cards()
			.all(|c| !g.areas.copy_history.probability(CardFace::of(c)).1);
		g.reset_public_target_history();
		win(&mut g);
		win(&mut g);
		assert!(unknown(&g));
		win(&mut g);
		assert_exact(&g);
	}

	/// The seeds of the natural-play fixture of `belief::transition`, with
	/// the jokers that change played or discarded cards as well.
	#[test]
	fn certain_laws_agree_with_the_marks_through_natural_play() {
		let makers = [
			Consumable::Tarot(Tarot::Tower), Consumable::Tarot(Tarot::Death), Consumable::Tarot(Tarot::Strength),
			Consumable::Tarot(Tarot::Star), Consumable::Tarot(Tarot::World), Consumable::Tarot(Tarot::Magician),
			Consumable::Tarot(Tarot::HangedMan), Consumable::Spectral(Spectral::Cryptid),
			Consumable::Spectral(Spectral::Sigil), Consumable::Spectral(Spectral::Ouija),
			Consumable::Spectral(Spectral::Familiar), Consumable::Spectral(Spectral::Incantation),
		];
		let jokers = [Joker::Marble, Joker::Hiker, Joker::MidasMask, Joker::Vampire, Joker::Dna,
			Joker::SixthSense, Joker::Trading, Joker::Certificate];
		let backs = Back::simulated().collect::<Vec<_>>();
		let (mut certain, mut marked, mut states) = (0, 0, 0);
		for n in 0..backs.len() * 8 {
			let back = backs[n % backs.len()];
			let mut g = Game::new_run(&format!("LOOKALIKE{n}"), back, Stake::White);
			let mut rng = Xorshift::new(n as u64 + 1);
			g.inject(Inject::joker(jokers[n % jokers.len()]));
			let mut acts = Vec::new();
			for step in 0..240 {
				if g.is_terminal() { break; }
				if g.flow.phase == Phase::Round {
					if g.round.hands_left <= 2.0 { g.blind.chips = g.blind.chips.min(20.0); }
					if g.areas.consumables.len() < 2 && rng.below(3) == 0 {
						g.inject(Inject::Consumable { card: makers[rng.below(makers.len())], edition: None });
					}
				}
				acts.clear();
				g.legal_actions(&mut acts);
				let uses = acts.iter().copied()
					.filter(|a| matches!(a, Action::UseConsumable { .. })).collect::<Vec<_>>();
				let a = if !uses.is_empty() && rng.below(3) == 0 { uses[rng.below(uses.len())] }
					else { acts[rng.below(acts.len())] };
				g.step(a).expect("a legal action steps");
				certain += assert_sound(&g, &format!("{back:?} {n}/{step} {a:?}"));
				marked += g.areas.playing_cards().filter(|c| c.played_this_ante
					&& g.areas.copy_history.probability(CardFace::of(c)) == (1.0, true)).count();
				states += g.areas.playing_card_count();
			}
		}
		println!("{certain} certain of {states} card states, {marked} certainly marked");
		assert!(marked > 1000 && certain * 2 > states, "{certain} of {states}, {marked} marked");
	}

	// Guessed play marks and The Pillar.

	use crate::data::BlindKind;
	use crate::obs::virtual_worlds;

	/// A run at blind select whose next boss is The Pillar; without `evidence`
	/// the public record is that of a raw dump.
	fn before_pillar(evidence: bool) -> Game {
		let mut g = Game::new_run("GUESS", Back::Red, Stake::White);
		g.blind_select.boss = BlindKind::Pillar;
		if !evidence {
			g.reset_public_target_history();
		}
		g
	}

	fn to_boss(g: &mut Game) {
		g.step(Action::SkipBlind).unwrap();
		g.step(Action::SkipBlind).unwrap();
		g.step(Action::SelectBlind).unwrap();
	}

	fn guesses(g: &Game) -> usize {
		g.areas.playing_cards().filter(|c| c.mark_guessed).count()
	}

	#[test]
	fn a_guessed_mark_blocks_only_once_the_pillar_reads_it() {
		let mut g = before_pillar(false);
		g.resample_hidden("W").unwrap();
		assert_eq!(guesses(&g), 52);
		assert!(!g.hypothetical_sort_error());
		let mut other = g.clone();
		other.blind_select.boss = BlindKind::Club;
		to_boss(&mut other);
		assert_eq!(other.blind.kind, Some(BlindKind::Club));
		assert!(!other.hypothetical_sort_error());
		to_boss(&mut g);
		assert_eq!(g.blind.kind, Some(BlindKind::Pillar));
		assert!(g.hypothetical_sort_error());
		assert!(g.resample_hidden("X").is_err());
	}

	#[test]
	fn a_pillar_preview_withholds_guessed_marks() {
		let g = before_pillar(false);
		let flagged = |g: &Game, b| virtual_worlds(g.clone(), b, 1).iter().any(Game::hypothetical_sort_error);
		assert!(flagged(&g, BlindKind::Pillar));
		assert!(!flagged(&g, BlindKind::Small));
		assert!(!flagged(&before_pillar(true), BlindKind::Pillar));
	}

	#[test]
	fn boss_defeat_clears_guessed_marks() {
		let mut g = before_pillar(false);
		g.blind_select.boss = BlindKind::Club;
		g.resample_hidden("W").unwrap();
		to_boss(&mut g);
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		assert_eq!(g.flow.state, State::RoundEval);
		assert_eq!(guesses(&g), 0);
		assert!(!g.hypothetical_sort_error());
	}

	#[test]
	fn an_active_pillar_withholds_a_resample_that_guesses() {
		let mut g = before_pillar(true);
		to_boss(&mut g);
		let mut known = g.clone();
		known.resample_hidden("W").unwrap();
		assert_eq!(guesses(&known), 0);
		assert!(!known.hypothetical_sort_error());
		g.reset_public_target_history();
		assert!(!g.hypothetical_sort_error());
		g.resample_hidden("W").unwrap();
		assert!(guesses(&g) > 0 && g.hypothetical_sort_error());
	}

	#[test]
	fn a_determined_history_is_not_withheld_by_the_pillar() {
		let mut g = before_pillar(true);
		g.resample_hidden("W").unwrap();
		to_boss(&mut g);
		assert_eq!(g.blind.kind, Some(BlindKind::Pillar));
		assert!(!g.hypothetical_sort_error());
		assert!(g.areas.playing_cards().all(|c| !c.core.debuff));
	}

	#[test]
	fn chicot_leaves_guessed_marks_unread() {
		let mut g = before_pillar(false);
		g.resample_hidden("W").unwrap();
		g.inject(Inject::joker(Joker::Chicot));
		to_boss(&mut g);
		assert!(g.blind.disabled && guesses(&g) > 0);
		assert!(!g.hypothetical_sort_error());
		g.resample_hidden("X").unwrap();
		assert!(!g.hypothetical_sort_error());
	}

	/// Makes the staged round The Pillar's, debuffs shown.
	fn pillar_on(g: &mut Game) {
		g.blind.kind = Some(BlindKind::Pillar);
		g.blind.disabled = false;
		refresh_playing_debuffs(&mut g.areas, &g.blind);
	}

	#[test]
	fn a_shown_debuff_keeps_a_visible_face_change_exact() {
		// One of two Kings is marked, and The Pillar shows which.
		let mut g = staged(&[SK, SQ], true, &[0]);
		pillar_on(&mut g);
		use_on(&mut g, Consumable::Tarot(Tarot::Strength), 1);
		assert_eq!(law(&g, SK), (0.0, true));
		assert_eq!(law(&g, SA), (0.5, true));
		assert_exact(&g);
		let context = public_copy_context_v1(&g);
		assert_eq!(context[49], 1.0);
		g.resample_hidden("W").unwrap();
		assert!(!g.hypothetical_sort_error() && guesses(&g) == 0);
		assert_exact(&g);
	}

	#[test]
	fn a_refreshed_debuff_of_a_play_is_not_a_prior_mark() {
		let mut g = staged(&[SK, SQ], false, &[]);
		pillar_on(&mut g);
		g.blind.chips = 1e300;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		refresh_playing_debuffs(&mut g.areas, &g.blind);
		assert!(g.areas.discard.iter().any(|c| c.core.debuff));
		let context = public_copy_context_v1(&g);
		assert_eq!(context[49], 1.0);
		g.resample_hidden("W").unwrap();
		assert!(!g.hypothetical_sort_error() && guesses(&g) == 0);
		assert_exact(&g);
	}

	/// The Kings' and Queen's run with `joker`, the first card enhanced and
	/// then played.
	fn played_with(jokers: &[Joker], enhance: Tarot) -> Game {
		let mut g = staged(&[SK, SQ], false, &[]);
		use_on(&mut g, Consumable::Tarot(enhance), 1);
		for &j in jokers {
			g.inject(Inject::joker(j));
		}
		g.blind.chips = 1e300;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		g
	}

	fn king(g: &Game) -> &PlayingCard {
		g.areas.discard.iter().find(|c| c.rank == Rank::King).unwrap()
	}

	#[test]
	fn a_reset_play_is_not_marked_in_any_world() {
		// Vampire strips the Lucky King it scores, which clears its mark.
		let mut g = played_with(&[Joker::Vampire], Tarot::Magician);
		assert!(!king(&g).played_this_ante);
		assert_exact(&g);
		g.resample_hidden("W").unwrap();
		assert_exact(&g);
		assert!(!king(&g).played_this_ante);
		// Midas Mask gilds a Lucky King anew.
		let g = played_with(&[Joker::MidasMask], Tarot::Magician);
		assert!(!king(&g).played_this_ante);
		assert_exact(&g);
	}

	#[test]
	fn a_regilded_card_is_never_claimed_marked() {
		// Gilding a Gold card again changes no face, and Vampire before or
		// after Midas Mask leaves the same face too.
		for (jokers, enhance) in [
			(&[Joker::MidasMask][..], Tarot::Devil),
			(&[Joker::MidasMask, Joker::Vampire][..], Tarot::Devil),
			(&[Joker::Vampire, Joker::MidasMask][..], Tarot::Devil),
		] {
			let g = played_with(jokers, enhance);
			assert!(!king(&g).played_this_ante, "{jokers:?}");
			assert_sound(&g, "regilded");
			let (p, known) = g.areas.copy_history.probability(CardFace::of(king(&g)));
			assert!(known && p == 0.0, "{jokers:?}: {p}");
		}
		// A play no joker resets is certainly marked.
		let g = played_with(&[], Tarot::Devil);
		assert!(king(&g).played_this_ante);
		assert_exact(&g);
	}

	#[test]
	fn a_visible_gold_kicker_does_not_reset_its_mark() {
		let mut g = staged(&[SK, H5, D5], false, &[]);
		use_on(&mut g, Consumable::Tarot(Tarot::Devil), 1);
		g.inject(Inject::joker(Joker::MidasMask));
		g.blind.chips = 1e300;
		g.step(Action::Play(CardMask::first(3))).unwrap();
		let king = king(&g);
		assert_eq!(king.enhancement, crate::data::Enhancement::Gold);
		assert!(king.played_this_ante);
		assert_eq!(g.areas.copy_history.probability(CardFace::of(king)), (1.0, true));
	}

	#[test]
	fn a_dna_copy_of_a_play_is_marked() {
		let mut g = staged(&[SK, SQ], false, &[]);
		g.inject(Inject::joker(Joker::Dna));
		g.blind.chips = 1e300;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		assert_exact(&g);
		g.resample_hidden("W").unwrap();
		assert_exact(&g);
		assert_eq!(law(&g, SK), (1.0, true));
	}

	#[test]
	fn the_digest_tells_a_named_card_from_a_loose_mark() {
		// One of two Kings is marked, played just now or in an earlier round:
		// the resampler treats them differently.
		let now = {
			let mut g = staged(&[SK, SQ], true, &[]);
			g.blind.chips = 1e300;
			g.step(Action::Play(CardMask::first(1))).unwrap();
			g
		};
		let mut earlier = now.clone();
		earlier.areas.copy_history.fold_all();
		assert_eq!(law(&now, SK), law(&earlier, SK));
		assert_ne!(digest(&now), digest(&earlier));
		// Card ids are not hashed.
		let mut other = now.clone();
		for c in other.areas.playing_cards_mut() {
			c.core.id += 1000;
		}
		let history = &mut other.areas.copy_history;
		history.cards = mem::take(&mut history.cards).into_iter()
			.map(|(id, face)| (id + 1000, face))
			.collect();
		for slot in history.factors.iter_mut().flat_map(|f| &mut f.slots) {
			if let Slot::Card(id) = slot {
				*id += 1000;
			}
		}
		assert_eq!(digest(&now), digest(&other));
	}

	/// The exact belief by enumeration: every assignment of marks to the
	/// physical cards, weighted.
	#[derive(Default)]
	struct Worlds(BTreeMap<BTreeMap<u32, bool>, f64>);

	impl Worlds {
		fn change(&mut self, f: impl Fn(&mut BTreeMap<u32, bool>)) {
			for (mut w, p) in mem::take(&mut self.0) {
				f(&mut w);
				*self.0.entry(w).or_insert(0.0) += p;
			}
		}

		/// The deck is shuffled: only how many of a face are marked stays.
		fn shuffle(&mut self, faces: &BTreeMap<CardFace, Vec<u32>>) {
			for ids in faces.values() {
				for (mut w, p) in mem::take(&mut self.0) {
					let k = ids.iter().filter(|id| w[id]).count();
					let choices = (0u32..1 << ids.len()).filter(|m| m.count_ones() as usize == k)
						.collect::<Vec<_>>();
					for m in &choices {
						for (i, id) in ids.iter().enumerate() {
							w.insert(*id, m >> i & 1 != 0);
						}
						*self.0.entry(w.clone()).or_insert(0.0) += p / crate::num::float(choices.len());
					}
				}
			}
		}

		fn condition(&mut self, shown: &[(u32, bool)]) {
			self.0.retain(|w, _| shown.iter().all(|&(id, mark)| w[&id] == mark));
			let total: f64 = self.0.values().sum();
			assert!(total > 0.0, "the shown debuffs fit no world");
			for p in self.0.values_mut() {
				*p /= total;
			}
		}
	}

	fn faces_of(g: &Game) -> BTreeMap<CardFace, Vec<u32>> {
		let mut faces = BTreeMap::<_, Vec<u32>>::new();
		for c in g.areas.playing_cards() {
			faces.entry(CardFace::of(c)).or_default().push(c.core.id);
		}
		faces
	}

	/// The tracker's joint law, given what is shown, equals the enumeration's
	/// over the loose count of every face and the mark of every named card.
	fn assert_law(g: &Game, worlds: &Worlds, pillar: bool, at: &str) -> bool {
		let history = &g.areas.copy_history;
		let faces = faces_of(g);
		let mut loose = LooseSeen::new();
		let mut debuffs = BTreeMap::new();
		let visible = g.areas.hand.cards.iter().chain(&g.areas.discard).map(|c| c.core.id)
			.collect::<BTreeSet<_>>();
		for c in g.areas.playing_cards() {
			let seen = loose.entry(CardFace::of(c)).or_default();
			let shown = pillar && visible.contains(&c.core.id);
			if history.identified(c.core.id) {
				if shown {
					debuffs.insert(c.core.id, c.core.debuff);
				}
			} else {
				seen[0] += 1;
				seen[1] += usize::from(shown);
				seen[2] += usize::from(shown && c.core.debuff);
			}
		}
		if !pillar {
			loose.clear();
		}
		let slots = faces.keys().map(|&f| Slot::Loose(f))
			.chain(history.cards.keys().map(|&id| Slot::Card(id)))
			.collect::<Vec<_>>();
		let mut expected = BTreeMap::<Vec<u16>, f64>::new();
		for (w, p) in &worlds.0 {
			let v = slots.iter().map(|&s| match s {
				Slot::Loose(f) => faces[&f].iter()
					.filter(|&&id| !history.identified(id) && w[&id])
					.map(|_| 1)
					.sum::<u16>(),
				Slot::Card(id) => u16::from(w[&id]),
			}).collect();
			*expected.entry(v).or_insert(0.0) += p;
		}
		let mut joint = BTreeMap::from([(vec![0u16; slots.len()], 1.0)]);
		for post in history.posteriors(&loose, &debuffs) {
			let law = post.law.unwrap_or_else(|| panic!("{at}: no world fits"));
			let columns = post.slots.iter()
				.map(|s| slots.iter().position(|t| t == s).unwrap())
				.collect::<Vec<_>>();
			let mut next = BTreeMap::new();
			for (v, p) in joint {
				for (w, q) in &law {
					let mut v = v.clone();
					for (&c, &k) in columns.iter().zip(w) {
						v[c] = k;
					}
					*next.entry(v).or_insert(0.0) += p * q;
				}
			}
			joint = next;
		}
		assert!(history.unknown.is_empty(), "{at}: {:?} unknown", history.unknown.len());
		for v in expected.keys().chain(joint.keys()) {
			let (a, b) = (expected.get(v).copied().unwrap_or(0.0), joint.get(v).copied().unwrap_or(0.0));
			assert!((a - b).abs() < 1e-12, "{at}: {slots:?} {v:?} enumerated {a} tracked {b}");
		}
		history.factors.iter().any(|f| f.slots.len() > 1)
	}

	/// A small deck of look-alikes, run through the rules next to the
	/// enumeration of its marks.
	struct Enumeration {
		g: Game,
		rng: Xorshift,
		worlds: Worlds,
		pillar: bool,
		played_now: BTreeSet<u32>,
		rounds_played: usize,
		log: Vec<String>,
	}

	impl Enumeration {
		fn new(seed: u64) -> Self {
			let mut rng = Xorshift::new(seed + 1);
			let mut g = Game::new_run("LAWENUM", Back::Red, Stake::White);
			g.step(Action::SelectBlind).unwrap();
			g.areas.deck.clear();
			g.areas.hand.cards.clear();
			for i in 0..8 {
				let (suit, rank) = if i < 3 { SK } else { [SK, SA, H5, H5, D5][rng.below(5)] };
				let mut c = PlayingCard::new(g.areas.next_id(), suit, rank);
				c.core.face_down = i >= 5;
				if i < 5 { g.areas.hand.cards.push(c); } else { g.areas.deck.push(c); }
			}
			let mut history = mem::take(&mut g.areas.copy_history);
			history.fresh(g.run.ante);
			history.sync(&g.areas, g.run.ante);
			g.areas.copy_history = history;
			let mut worlds = Worlds::default();
			worlds.0.insert(g.areas.playing_cards().map(|c| (c.core.id, false)).collect(), 1.0);
			Self { g, rng, worlds, pillar: false, played_now: BTreeSet::new(), rounds_played: 0, log: Vec::new() }
		}

		/// Every card goes back and is dealt again; one round in three is The
		/// Pillar's.
		fn new_round(&mut self) {
			let g = &mut self.g;
			let mut cards = mem::take(&mut g.areas.hand.cards);
			cards.append(&mut g.areas.discard);
			cards.append(&mut g.areas.deck);
			shuffle(&mut self.rng, &mut cards);
			for c in &mut cards {
				c.core.face_down = true;
				c.wheel_flipped = false;
				c.core.debuff = false;
			}
			g.areas.deck = cards;
			g.run.round += 1;
			self.rounds_played += usize::from(!self.played_now.is_empty());
			self.played_now.clear();
			// The rules leave every card in the deck between rounds.
			let mut history = mem::take(&mut g.areas.copy_history);
			history.sync(&g.areas, g.run.ante);
			g.areas.copy_history = history;
			if self.pillar {
				// The Pillar is a boss: its defeat clears every mark.
				for c in g.areas.playing_cards_mut() {
					c.played_this_ante = false;
				}
				g.areas.copy_history.clear_marks();
				self.worlds.change(|w| w.values_mut().for_each(|m| *m = false));
			}
			for _ in 0..5.min(g.areas.deck.len()) {
				let mut c = g.areas.deck.pop().unwrap();
				c.core.face_down = false;
				g.areas.hand.cards.push(c);
			}
			self.worlds.shuffle(&faces_of(g));
			self.pillar = self.rng.below(3) == 0;
			g.blind.kind = self.pillar.then_some(BlindKind::Pillar);
			g.blind.disabled = false;
			if self.pillar {
				// The marks are one of the worlds'.
				let at = self.rng.below(self.worlds.0.len());
				let truth = self.worlds.0.keys().nth(at).unwrap().clone();
				for c in g.areas.playing_cards_mut() {
					c.played_this_ante = truth[&c.core.id];
				}
				refresh_playing_debuffs(&mut g.areas, &g.blind);
			}
			self.log.push(format!("round pillar={}", self.pillar));
		}

		/// A random play, discard or consumable on one or two hand cards.
		fn act(&mut self) {
			let held = self.g.areas.hand.cards.len();
			let n = 1 + self.rng.below(2.min(held));
			let mut at = (0..held).collect::<Vec<_>>();
			shuffle(&mut self.rng, &mut at);
			at.truncate(n);
			at.sort_unstable();
			let ids = at.iter().map(|&i| self.g.areas.hand.cards[i].core.id).collect::<Vec<_>>();
			let mask = CardMask::from_bits(at.iter().fold(0, |m, &i| m | 1 << i));
			let count = self.g.areas.playing_card_count();
			let kind = self.rng.below(9);
			let card = match kind {
				2 => Some(Consumable::Tarot(Tarot::Strength)),
				3 => Some(Consumable::Tarot(Tarot::Star)),
				4 => Some(Consumable::Tarot(Tarot::Magician)),
				5 if n == 2 => Some(Consumable::Tarot(Tarot::Death)),
				6 if n == 1 && count < 11 => Some(Consumable::Spectral(Spectral::Cryptid)),
				7 if count > 5 => Some(Consumable::Tarot(Tarot::HangedMan)),
				8 => Some(Consumable::Spectral(Spectral::Ouija)),
				_ => None,
			};
			let before = self.g.areas.playing_cards().map(|c| c.core.id).collect::<BTreeSet<_>>();
			self.log.push(format!("{kind} {ids:?}"));
			if let Some(card) = card {
				self.g.areas.consumables.clear();
				self.g.inject(Inject::Consumable { card, edition: None });
				let targets = if card == Consumable::Spectral(Spectral::Ouija) { CardMask::EMPTY } else { mask };
				self.g.step(Action::UseConsumable { index: 0, targets }).unwrap();
			} else if kind == 1 {
				self.g.step(Action::Discard(mask)).unwrap();
			} else {
				self.g.step(Action::Play(mask)).unwrap();
				self.played_now.extend(ids.iter().copied());
				self.worlds.change(|w| { for id in &ids { w.insert(*id, true); } });
			}
			let after = self.g.areas.playing_cards().map(|c| c.core.id).collect::<BTreeSet<_>>();
			self.worlds.change(|w| {
				match card {
					Some(Consumable::Tarot(Tarot::Magician)) => {
						for id in &ids { w.insert(*id, false); }
					}
					Some(Consumable::Tarot(Tarot::Death)) => {
						let source = w[&ids[1]];
						w.insert(ids[0], source);
					}
					Some(Consumable::Spectral(Spectral::Cryptid)) => {
						let source = w[&ids[0]];
						for &id in after.difference(&before) { w.insert(id, source); }
					}
					_ => {}
				}
				for id in before.difference(&after) { w.remove(id); }
			});
		}
	}

	fn shuffle<T>(rng: &mut Xorshift, items: &mut [T]) {
		for i in (1..items.len()).rev() {
			items.swap(i, rng.below(i + 1));
		}
	}

	/// Small decks of look-alikes under random plays, discards, consumables,
	/// shuffles and Pillar rounds, all through the rules.
	#[test]
	fn the_law_is_the_enumerated_one() {
		let (mut states, mut tied, mut shown, mut two_rounds) = (0, 0, 0, 0);
		for seed in 0..1500u64 {
			let mut e = Enumeration::new(seed);
			for _ in 0..24 {
				e.g.round.hands_left = 50.0;
				e.g.round.discards_left = 50.0;
				e.g.blind.chips = 1e300;
				if e.g.areas.hand.cards.len() < 2 || e.rng.below(7) == 0 {
					e.new_round();
				} else if e.g.flow.state == State::SelectingHand {
					e.act();
				} else {
					// Out of cards to draw: the run is over.
					break;
				}
				if e.pillar {
					let seen = e.g.areas.hand.cards.iter().chain(&e.g.areas.discard)
						.filter(|c| !e.played_now.contains(&c.core.id))
						.map(|c| (c.core.id, c.core.debuff))
						.collect::<Vec<_>>();
					e.worlds.condition(&seen);
					shown += usize::from(seen.iter().any(|s| s.1));
				}
				let at = format!("seed {seed} {:?}", e.log);
				tied += usize::from(assert_law(&e.g, &e.worlds, e.pillar, &at));
				states += 1;
			}
			two_rounds += usize::from(e.rounds_played > 1);
		}
		println!("{states} states, {tied} with tied counts, {shown} with shown marks, {two_rounds} runs with plays in two rounds");
		assert!(states > 30_000 && tied > 1000 && shown > 500 && two_rounds > 500,
			"{states} {tied} {shown} {two_rounds}");
	}

	#[test]
	fn public_copy_hidden_joker_reset_does_not_read_actual_kind() {
		let mut g = staged(&[SK, H5, D5], false, &[]);
		use_on(&mut g, Consumable::Tarot(Tarot::Devil), 1);
		g.inject(Inject::joker(Joker::MidasMask));
		g.areas.jokers[0].core.face_down = true;
		let mut other = g.clone();
		other.areas.jokers[0].kind = Kind::Joker(Joker::DietCola);
		let action = Action::Play(CardMask::first(3));
		for game in [&mut g, &mut other] {
			let mut history = mem::take(&mut game.areas.copy_history);
			history.before_action(&game.areas, action, game.run.round, false, &game.blind, crate::joker_belief::public_copy_mark_rules(game));
			// Pair scores; the Gold King kicker's public face is unchanged.
			for mut c in game.areas.hand.cards.drain(..3) {
				c.played_this_ante = true;
				game.areas.discard.push(c);
			}
			history.sync(&game.areas, game.run.ante);
			game.areas.copy_history = history;
		}
		assert_eq!(digest(&g), digest(&other));
		assert_eq!(g.areas.copy_history, other.areas.copy_history);
	}

	#[test]
	fn public_copy_hidden_destruction_uses_roster_delta_not_slot_front() {
		let mut g = staged(&[SK, SQ], false, &[0]);
		g.areas.consumables.clear();
		g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::HangedMan), edition: None });
		for c in &mut g.areas.hand.cards[..2] { c.core.face_down = true; }
		let mut other = g.clone();
		// Same public positions and aggregate roster; exchange concealed fronts.
		other.areas.hand.cards[0].set_base(SQ.0, SQ.1);
		other.areas.hand.cards[1].set_base(SK.0, SK.1);
		let action = Action::UseConsumable { index: 0, targets: CardMask::first(2) };
		for game in [&mut g, &mut other] {
			let mut history = mem::take(&mut game.areas.copy_history);
			history.fold_all();
			history.sync(&game.areas, game.run.ante);
			history.before_action(&game.areas, action, game.run.round, false, &game.blind, crate::joker_belief::public_copy_mark_rules(game));
			game.areas.copy_history = history;
		}
		assert_eq!(g.areas.copy_history.pending, other.areas.copy_history.pending);
		for game in [&mut g, &mut other] {
			game.areas.hand.cards.drain(..2);
			let mut history = mem::take(&mut game.areas.copy_history);
			history.sync(&game.areas, game.run.ante);
			game.areas.copy_history = history;
		}
		assert_eq!(digest(&g), digest(&other));
		assert_eq!(g.areas.copy_history, other.areas.copy_history);
	}

	#[test]
	fn named_mark_rebinding_is_atomic_and_preserves_joint_law() {
		let mut h = super::PublicCopyHistory::default();
		let [f, q] = [CardFace::of(&PlayingCard::new(1, SK.0, SK.1)),
			CardFace::of(&PlayingCard::new(2, SQ.0, SQ.1))];
		h.evidenced = true;
		h.counts = BTreeMap::from([(f, 3), (q, 2)]);
		h.cards = BTreeMap::from([(1, f), (2, q)]);
		let law = BTreeMap::from([(vec![1, 0, 0], 0.75), (vec![0, 1, 1], 0.25)]);
		h.factors.push(super::Factor { slots: vec![Slot::Card(1), Slot::Card(2), Slot::Loose(f)], law: law.clone() });
		let old = h.clone();
		for invalid in [BTreeMap::from([(1, 2)]), BTreeMap::from([(1, 7), (2, 7)]),
			BTreeMap::from([(1, 2), (2, 1), (3, 3)])] {
			assert_eq!(h.rebind_named(&invalid), Err(crate::belief::HiddenWorldError::Unrecorded));
			assert_eq!(h, old);
		}
		// Simultaneous swap, including a correlated loose count; no role or
		// outcome coordinate is lost or reassigned by sequential overwrite.
		h.rebind_named(&BTreeMap::from([(1, 2), (2, 1)])).unwrap();
		assert_eq!(h.cards, BTreeMap::from([(2, f), (1, q)]));
		assert_eq!(h.factors[0].slots, [Slot::Card(2), Slot::Card(1), Slot::Loose(f)]);
		assert_eq!(h.factors[0].law, law);
		assert_eq!(h.counts, old.counts);
		h.rebind_named(&BTreeMap::from([(1, 2), (2, 1)])).unwrap();
		assert_eq!(h, old);
	}

	#[test]
	fn partial_factor_condition_matches_enumeration() {
		let mut h = super::PublicCopyHistory::default();
		let [f, q] = [CardFace::of(&PlayingCard::new(1, SK.0, SK.1)),
			CardFace::of(&PlayingCard::new(2, SQ.0, SQ.1))];
		h.counts = BTreeMap::from([(f, 3), (q, 1)]);
		h.factors.push(super::Factor { slots: vec![Slot::Loose(f), Slot::Loose(q)],
			law: BTreeMap::from([(vec![1, 0], 0.5), (vec![2, 1], 0.5)]) });
		// Observing one of the three f copies marked: likelihoods 1/3 and
		// 2/3 respectively, posterior weights 1/3 and 2/3.
		let constraints = LooseSeen::from([(f, [3, 1, 1]), (q, [1, 0, 0])]);
		let law = h.posteriors(&constraints, &BTreeMap::new()).pop().unwrap().law.unwrap();
		assert_eq!(law.len(), 2);
		assert!((law[0].1 - 1.0/3.0).abs() < 1e-12 && (law[1].1 - 2.0/3.0).abs() < 1e-12);
	}

	#[test]
	fn a_real_game_is_never_withheld() {
		let mut g = before_pillar(false);
		to_boss(&mut g);
		assert!(guesses(&g) == 0 && !g.hypothetical_sort_error());
	}
}
