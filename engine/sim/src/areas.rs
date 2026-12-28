//! The card areas: `G.deck`, `G.hand`, `G.play`, `G.discard`, `G.jokers`,
//! `G.consumeables`, the shop's areas and `G.pack_cards`.

use crate::belief::Evidence;
use crate::card::{AnyCard, Card, CardLike, CardMask, Forced, HandSort, Kind, PlayingCard};
use crate::data::Joker;
use crate::hand_eval::EvalFlags;
use crate::rng::PseudoRandom;
use crate::{card, num};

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

	/// `G.hand:sort()`.
	pub(crate) fn sort(&mut self) {
		let order = self.order;
		let Some((last, held)) = self.cards.split_last() else {
			return;
		};
		// A card drawn into a sorted hand only needs inserting; anything else
		// (a new sort order, a card that changed rank or suit) is sorted in full.
		match insertion_point(held, last.nominal(order), order) {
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
	pub(crate) hidden_sort_anchors: Vec<crate::belief::Shown>,
	pub(crate) known_origin_suits: u32,
	pub(crate) public_origins: crate::belief::origin::PublicOriginLedger,
	pub(crate) origin_exchangeable: std::collections::BTreeSet<crate::belief::origin::Pips>,
	pub(crate) hypothetical_ui_seed: Option<u64>,
	pub(crate) hypothetical_birth_anchor: Option<(u32, f64)>,
	pub(crate) hypothetical_sort_error: bool,
	pub(crate) hypothetical_approx_rng_used: bool,
	pub(crate) hypothetical_approx_ui_sort_used: bool,
	pub(crate) hidden_transition: Option<Result<std::sync::Arc<crate::belief::transition::Transition>, crate::belief::HiddenWorldError>>,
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
			hidden_sort_anchors: Vec::new(),
			known_origin_suits: 0,
			public_origins: Default::default(),
			origin_exchangeable: Default::default(),
			hypothetical_ui_seed: None,
			hypothetical_birth_anchor: None,
			hypothetical_sort_error: false,
			hypothetical_approx_rng_used: false,
			hypothetical_approx_ui_sort_used: false,
			hidden_transition: None,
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
			hidden_sort_anchors: self.hidden_sort_anchors.clone(),
			public_origins: self.public_origins.clone(),
			origin_exchangeable: self.origin_exchangeable.clone(),
			hidden_transition: self.hidden_transition.clone(),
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
			hidden_sort_anchors,
			known_origin_suits,
			public_origins,
			origin_exchangeable,
			hypothetical_ui_seed,
			hypothetical_birth_anchor,
			hypothetical_sort_error,
			hypothetical_approx_rng_used,
			hypothetical_approx_ui_sort_used,
			hidden_transition,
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
		hidden_sort_anchors.clone_from(&source.hidden_sort_anchors);
		*known_origin_suits = source.known_origin_suits;
		if records {
			copy_history.clone_from(&source.copy_history);
			public_origins.clone_from(&source.public_origins);
			origin_exchangeable.clone_from(&source.origin_exchangeable);
		} else {
			*copy_history = Default::default();
			*public_origins = Default::default();
			origin_exchangeable.clear();
		}
		*hypothetical_ui_seed = source.hypothetical_ui_seed;
		*hypothetical_birth_anchor = source.hypothetical_birth_anchor;
		*hypothetical_sort_error = source.hypothetical_sort_error;
		*hypothetical_approx_rng_used = source.hypothetical_approx_rng_used;
		*hypothetical_approx_ui_sort_used = source.hypothetical_approx_ui_sort_used;
		hidden_transition.clone_from(&source.hidden_transition);
	}
}

impl Areas {
	pub(crate) fn sort_public_hand(&mut self) {
		// Public inventory certificates are updated at settled action boundaries,
		// not while cards are moved through intermediate event states.
		crate::belief::before_sort(self);
		// Every card of a sampled world has a tie key drawn from the orders the
		// player's evidence allows, so such a sort is a fair sample of what the
		// player cannot know. It is only not an exact creation chronology.
		self.hypothetical_approx_ui_sort_used |= self.has_uncertified_tie();
		self.hand.sort();
	}

	/// Whether the hand of a sampled world holds cards that sort alike and
	/// whose order was sampled without a certified birth of each.
	pub(crate) fn has_uncertified_tie(&self) -> bool {
		self.hypothetical_ui_seed.is_some()
			&& self.hand.cards.iter().enumerate().any(|(i, c)| {
				self.hand.cards[..i].iter().any(|x| {
					crate::belief::public_face(c) == crate::belief::public_face(x)
						&& (!c.hypothetical_origin_valid || !x.hypothetical_origin_valid)
				})
			})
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

/// Unknown original Stone pips in a determinized copy. In the absence of
/// tracked conversion history, sample independently from the public owned
/// non-Stone deck multiset with one pseudocount per possible face. This is a
/// smoothed prior, not an exact posterior: it reflects deck composition
/// (including special decks) without excluding later card acquisitions.
/// Call only after public canonical redeal/shuffle; actual game cards and
/// game RNG streams must never be changed by this preview prior.
pub(crate) fn resample_stone_pips(areas: &mut Areas, public_seed: u64) {
	use crate::data::{Rank, Suit};
	use crate::rng::{Xorshift, splitmix64};
	let offered_stone = |card: &AnyCard| matches!(card, AnyCard::Playing(c) if c.is_stone());
	if !areas.playing_cards().any(PlayingCard::is_stone)
		&& !areas
			.shop_jokers
			.iter()
			.chain(&areas.pack_cards)
			.any(offered_stone)
	{
		return;
	}
	let mut weights = [1usize; 52];
	for c in areas.playing_cards().filter(|c| !c.is_stone()) {
		weights[c.suit.index() * Rank::ALL.len() + c.rank.index()] += 1;
	}
	let total = weights.iter().sum();
	let mut choice = Xorshift::new(splitmix64(public_seed ^ 0x5354_4f4e_4550_4950));
	let mut assign = |c: &mut PlayingCard| {
		if !c.is_stone() {
			return;
		}
		let mut draw = num::pick(choice.next_u64(), total);
		for (face, &weight) in weights.iter().enumerate() {
			if draw < weight {
				c.suit = Suit::ALL[face / Rank::ALL.len()];
				c.orig_suit = c.suit;
				c.rank = Rank::ALL[face % Rank::ALL.len()];
				return;
			}
			draw -= weight;
		}
		unreachable!("the public prior has positive mass");
	};
	for c in areas.playing_cards_mut() {
		assign(c);
	}
	for card in areas.shop_jokers.iter_mut().chain(&mut areas.pack_cards) {
		if let AnyCard::Playing(c) = card {
			assign(c);
		}
	}
}

/// Stone cards sort by the rank and suit they hide. Gives the sampled pips of
/// the owned Stone cards out again so that they sort in the order of their tie
/// keys, which already obey every order the player saw. The pips are drawn
/// independently and the keys of cards without evidence are uniform, so this
/// is the prior conditioned on the evidence, not a further assumption.
pub(crate) fn order_stone_pips(areas: &mut Areas) {
	let mut stones: Vec<&mut PlayingCard> =
		areas.playing_cards_mut().filter(|c| c.is_stone()).collect();
	if stones.len() < 2 {
		return;
	}
	let mut pips: Vec<_> = stones
		.iter()
		.map(|c| (c.sort_key(HandSort::Rank), c.rank, c.suit))
		.collect();
	pips.sort_by(|a, b| b.0.total_cmp(&a.0));
	stones.sort_by(|a, b| b.hypothetical_ui_key.partial_cmp(&a.hypothetical_ui_key).expect("tie keys are finite"));
	for (c, (_, rank, suit)) in stones.into_iter().zip(pips) {
		(c.rank, c.suit, c.orig_suit) = (rank, suit, suit);
	}
}

/// Remembered public plays by visible class and round. A raw dump has no
/// evidence. An inventory transformation or unobserved played face makes
/// the affected public history unknown until the next ante. No raw physical
/// copy counters are read to construct this observer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PublicCopyHistory {
	ante: Option<i32>,
	complete: bool,
	counts: std::collections::BTreeMap<card::CardFace, usize>,
	played: std::collections::BTreeMap<card::CardFace, Vec<(i32, usize)>>,
	current_round: Option<i32>,
	current_played: std::collections::BTreeSet<u32>,
}

impl PublicCopyHistory {
	pub(crate) fn fresh(&mut self, ante: i32) {
		*self = Self { ante: Some(ante), complete: true, ..Self::default() };
	}

	pub(crate) fn sync(&mut self, areas: &Areas, ante: i32) {
		if self.ante.is_some_and(|a| a != ante) {
			self.fresh(ante);
		}
		self.ante = Some(ante);
		let mut counts = std::collections::BTreeMap::new();
		for c in areas.playing_cards() {
			*counts.entry(card::CardFace::of(c)).or_insert(0) += 1;
		}
		// Before any public play, acquisition/changes are harmless. Afterward,
		// we cannot infer which indistinguishable copied/transformed card changed.
		if !self.played.is_empty() && counts != self.counts {
			self.complete = false;
		}
		self.counts = counts;
	}

	pub(crate) fn before_action(&mut self, areas: &Areas, action: crate::Action, round: i32, steamodded: bool) {
		if self.current_round != Some(round) {
			self.current_round = Some(round);
			self.current_played.clear();
		}
		if let crate::Action::Play(mask) = action {
			for i in mask.indices() {
				let c = &areas.hand.cards[i];
				if !c.core.face_down { self.current_played.insert(c.core.id); }
			}
		}
		if !self.complete {
			return;
		}
		if !self.played.is_empty() && matches!(action, crate::Action::UseConsumable { .. }
			| crate::Action::BuyAndUse { .. } | crate::Action::PickPackCard { .. }) {
			// Even a same-face Death can change the hidden physical history.
			self.complete = false;
			return;
		}
		if let crate::Action::Play(mask) = action {
			if steamodded || mask.indices().any(|i| areas.hand.cards[i].core.face_down) {
				// A not-public face, or scoring-only marking, is not exact evidence.
				self.complete = false;
				return;
			}
			for i in mask.indices() {
				let face = card::CardFace::of(&areas.hand.cards[i]);
				let rounds = self.played.entry(face).or_default();
				if let Some((r, n)) = rounds.last_mut().filter(|(r, _)| *r == round) {
					let _ = r;
					*n += 1;
				} else {
					rounds.push((round, 1));
				}
			}
		}
	}

	/// Exchangeable expectation from public per-round play counts. Within one
	/// round, plays consume distinct cards; after reshuffles a later selection
	/// may be an already marked copy. Unknown maps to an explicit prior/flag.
	pub(crate) fn probability(&self, face: card::CardFace) -> (f64, bool) {
		if !self.complete || !self.counts.contains_key(&face) {
			return (0.5, false);
		}
		let n = self.counts[&face].max(1);
		let unplayed = self.played.get(&face).into_iter().flatten()
			.fold(1.0, |p, (_, k)| p * (1.0 - num::float((*k).min(n)) / num::float(n)));
		(1.0 - unplayed, true)
	}

	/// Public prior-round union size conditional on shown marked/unmarked copies.
	/// Independent exchangeable round subsets; never reads actual physical marks.
	pub(crate) fn pillar_prior(&self, face: card::CardFace, n: usize, seen: usize,
		marked: usize, round: i32) -> Option<Vec<f64>> {
		if !self.complete || self.counts.get(&face) != Some(&n) || marked > seen || seen > n {
			return None;
		}
		fn choose(n: usize, k: usize) -> f64 {
			if k > n { return 0.0; }
			let k = k.min(n-k);
			(1..=k).fold(1.0, |p, i| p * num::float(n-k+i) / num::float(i))
		}
		let mut union = vec![0.0; n+1];
		union[0] = 1.0;
		for &(r, count) in self.played.get(&face).into_iter().flatten() {
			if r >= round { continue; }
			let k = count.min(n);
			let mut next = vec![0.0; n+1];
			for (u, &p) in union.iter().enumerate().filter(|(_, p)| **p > 0.0) {
				for overlap in k.saturating_sub(n-u)..=k.min(u) {
					next[u+k-overlap] += p * choose(u, overlap) * choose(n-u, k-overlap) / choose(n, k);
				}
			}
			union = next;
		}
		let mut weights = (0..=n-seen).map(|unknown| {
			let u = unknown + marked;
			union[u] * choose(n-seen, unknown) / choose(n, u)
		}).collect::<Vec<_>>();
		let total: f64 = weights.iter().sum();
		if !total.is_finite() || total <= 0.0 { return None; }
		for w in &mut weights { *w /= total; }
		Some(weights)
	}

	/// Hash only the public evidence represented by this tracker (not raw marks).
	pub(crate) fn public_digest(&self, h: &mut impl std::hash::Hasher) {
		use std::hash::Hash;
		self.complete.hash(h);
		if self.complete {
			self.counts.hash(h);
			self.played.hash(h);
		}
	}
}

/// Sample public history for hypothetical worlds only. Each previous round
/// chooses a uniformly exchangeable subset of that face class; the union
/// is the uncertain distinct marked count. Unknown history uses a documented
/// independent 1/2 prior rather than reading a secret physical mark count.
/// An active Pillar's visible debuff is exact public evidence.
pub(crate) fn resample_copy_history(areas: &mut Areas, active_pillar: Option<i32>, public_seed: u64) {
	use crate::card::CardFace;
	use crate::rng::{Xorshift, splitmix64};
	use std::collections::BTreeMap;

	let history = areas.copy_history.clone();
	let mut choice = Xorshift::new(splitmix64(public_seed ^ 0x434f_5059_4849_5354));
	if let Some(round) = active_pillar {
		let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
		let cards = areas.deck.iter_mut().map(|c| (c, false))
			.chain(areas.hand.cards.iter_mut().map(|c| { let shown = !c.core.face_down; (c, shown) }))
			.chain(areas.play.iter_mut().map(|c| (c, true)))
			.chain(areas.discard.iter_mut().map(|c| { let shown = !c.wheel_flipped; (c, shown) }));
		for (c, shown) in cards {
			groups.entry(CardFace::of(c)).or_default().push((c, shown));
		}
		for (face, mut cards) in groups {
			let seen = cards.iter().filter(|(_, shown)| *shown).count();
			let marked = cards.iter().filter(|(c, shown)| *shown && c.core.debuff).count();
			let mut left = cards.len()-seen;
			// Missing/ambiguous history uses an explicit independent prior.
			let mut pick = history.pillar_prior(face, cards.len(), seen, marked, round).map(|weights| {
				let draw = choice.unit();
				let mut cumulative = 0.0;
				weights.iter().position(|&w| { cumulative += w; draw < cumulative }).unwrap_or(weights.len()-1)
			});
			for (c, shown) in &mut cards {
				if !*shown {
					c.core.debuff = if let Some(k) = &mut pick {
						let yes = *k == left || (*k > 0 && num::pick(choice.next_u64(), left) < *k);
						*k -= usize::from(yes);
						yes
					} else { choice.next_u64() & 1 != 0 };
					left -= 1;
				}
				c.played_this_ante = c.core.debuff || (*shown && history.current_round == Some(round)
					&& history.current_played.contains(&c.core.id));
			}
		}
		for c in &mut areas.play { c.played_this_ante = true; }
		return;
	}
	let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
	for c in areas.playing_cards_mut() {
		groups.entry(CardFace::of(c)).or_default().push(c);
	}
	for (face, mut cards) in groups {
		let n = cards.len();
		let known = history.complete && history.counts.get(&face) == Some(&n);
		if !known {
			for c in cards {
				c.played_this_ante = choice.next_u64() & 1 != 0;
			}
			continue;
		}
		for c in &mut cards { c.played_this_ante = false; }
		for (_, k) in history.played.get(&face).into_iter().flatten() {
			let mut left = n;
			let mut pick = (*k).min(n);
			for c in &mut cards {
				let marked = pick == left || (pick > 0 && num::pick(choice.next_u64(), left) < pick);
				c.played_this_ante |= marked;
				pick -= usize::from(marked);
				left -= 1;
			}
		}
	}
}

/// Deals the cards the player has not seen again from the unseen pool (the
/// deck, the face-down hand cards and the cards discarded unseen, which keep
/// `wheel_flipped` until the round ends): the pool is put in the order of
/// `key`, shuffled by `shuffle` and dealt into the face-down hand slots and
/// then the unseen discard slots, and the rest becomes the deck. A slot
/// keeps its flags, and a card moved to the deck takes the deck's.
///
/// Where the player knows more of a slot than the pool (see
/// [`belief`](crate::belief)), the cards are drawn from the worlds that
/// evidence allows, with the choices `seed` gives.
pub(crate) fn redeal_unseen<K: Ord>(
	areas: &mut Areas, key: impl FnMut(&PlayingCard) -> K,
	shuffle: impl FnOnce(&mut [PlayingCard]), seed: u64,
) -> Result<(), crate::belief::HiddenWorldError> {
	if areas.hypothetical_sort_error {
		return Err(crate::belief::HiddenWorldError::UnsupportedTransitionTie);
	}
	let in_hand = |c: &PlayingCard| c.core.face_down;
	let discarded = |c: &PlayingCard| c.wheel_flipped;
	let n = areas.hand.cards.iter().filter(|c| in_hand(c)).count()
		+ areas.discard.iter().filter(|c| discarded(c)).count();
	if n == 0 {
		if let Some(Err(e)) = &areas.hidden_transition {
			return Err(*e);
		}
		// The world labels cards by their place here, so the deck must first
		// leave its real order, which the player does not know.
		areas.deck.sort_by_key(key);
		let evidence = Evidence::of(areas);
		let graph = crate::belief::transition::order_graph(&evidence, &[])?
			.ok_or(crate::belief::HiddenWorldError::InfeasibleMarks)?;
		let plan = crate::belief::transition::key_plan(areas, &graph, seed, 0)?;
		plan.apply(areas);
		return Ok(());
	}
	let evidence = Evidence::of(areas);
	let transition = areas.hidden_transition.clone();
	// Hard marked-slot counting may explicitly fail; do not mutate the true
	// game or return an unconstrained world in that case.
	let original = areas.deck.clone();
	let deck_flags = areas
		.deck
		.first()
		.map_or((false, false), |c| (c.core.face_down, c.wheel_flipped));
	// The pool, in the deck's buffer: the face-down hand cards in hand order,
	// the unseen discards in pile order, then the deck.
	let unseen = areas
		.hand
		.cards
		.iter()
		.filter(|c| in_hand(c))
		.chain(areas.discard.iter().filter(|c| discarded(c)))
		.map(|c| {
			let mut c = *c;
			(c.core.face_down, c.wheel_flipped) = deck_flags;
			c.forget_evidence();
			c.hidden_marks = crate::card::HiddenSlotMarks::default();
			c
		});
	areas.deck.extend(unseen);
	areas.deck.rotate_right(n);
	areas.deck.sort_by_key(key);
	shuffle(&mut areas.deck);
	let result =
		(|| -> Result<crate::belief::transition::KeyPlan, crate::belief::HiddenWorldError> {
			let graph = if let Some(t) = transition {
				t?.deal(
					&evidence,
					&mut areas.deck,
					&mut crate::rng::Xorshift::new(crate::rng::splitmix64(seed)),
				)?
			} else {
				if !evidence.is_empty() {
					evidence.deal(&mut areas.deck, seed)?;
				}
                if areas.hidden_sort_anchors.is_empty() {
                    crate::belief::transition::condition_unmarked_birth_pair_order(
                        &areas.public_origins, &evidence, &mut areas.deck,
                    );
                }
				let row = areas.deck[..n]
					.iter()
					.map(crate::card::CardFace::of)
					.collect::<Vec<_>>();
				crate::belief::transition::order_graph(&evidence, &row)?
					.ok_or(crate::belief::HiddenWorldError::InfeasibleMarks)?
			};
			crate::belief::transition::key_plan(areas, &graph, seed, n)
		})();
	let plan = match result {
		Ok(p) => p,
		Err(e) => {
			areas.deck = original;
			return Err(e);
		}
	};

	let mut dealt = areas.deck.drain(..n);
	let slots = areas
		.hand
		.cards
		.iter_mut()
		.filter(|c| in_hand(c))
		.chain(areas.discard.iter_mut().filter(|c| discarded(c)));
	for slot in slots {
		let mut c = dealt.next().expect("as many cards dealt as slots");
		(c.core.face_down, c.wheel_flipped) = (slot.core.face_down, slot.wheel_flipped);
		(c.sort_places, c.known_face_card) = (slot.sort_places, slot.known_face_card);
		c.hidden_marks = slot.hidden_marks;
		*slot = c;
	}
	drop(dealt);
	plan.apply(areas);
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
