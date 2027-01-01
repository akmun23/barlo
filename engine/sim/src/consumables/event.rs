//! The steps of a consumable's effect: the [`ConsumableEvent`]s that
//! `Card:use_consumeable` (card.lua) queues, and what each does when it runs.

use crate::areas::{self, position_of};
use crate::card::{Forced, Kind, PlayingCard};
use crate::data::{Edition, Enhancement, Rank, Seal, Suit};
use crate::event::{EditionTiming, Event, EventQueue};
use crate::flow::Pricing;
use crate::game::{Area, Areas, Blind, CardSet, Game};
use crate::joker::LifecycleCtx;
use crate::pools::{NewCard, OwnedArea, RarityRoll};
use crate::rng::{Key, PseudoRandom};
use crate::round::CardDebuff;
use crate::run::Run;
use crate::{flow, joker, pools};

/// Room for the hand cards one consumable destroys (Immolate's five at most).
pub(super) const DESTROY_CAPACITY: usize = 8;

/// The deferred steps of a consumable's effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ConsumableEvent {
	/// `set_consumeable_usage`'s event, which queues the next one.
	LastTarotPlanetOuter {
		kind: Kind,
	},
	LastTarotPlanetInner {
		kind: Kind,
	},
	Death {
		target: u32,
		source: u32,
		/// The target's place in the game's highlight list.
		place: u8,
	},
	Strength {
		target: u32,
	},
	SuitConversion {
		target: u32,
		suit: Suit,
	},
	Enhance {
		target: u32,
		enhancement: Enhancement,
	},
	UnhighlightAll,
	SetSeal {
		target: u32,
		seal: Seal,
	},
	Aura {
		target: u32,
	},
	Cryptid {
		source: u32,
	},
	SigilSet {
		target: u32,
		suit: Suit,
	},
	OuijaSet {
		target: u32,
		rank: Rank,
	},
	DestroyCards {
		n: u8,
		ids: [u32; DESTROY_CAPACITY],
	},
	CreateSpectralCards {
		which: SpectralCreate,
	},
	Fool,
	Hermit,
	Temperance,
	EmperorPriestess {
		which: ConsumableMaker,
	},
	JudgementSoul {
		which: JokerMaker,
	},
	AnkhDestroy,
	AnkhCopy {
		chosen: u32,
	},
	Wraith,
	EditionGift {
		which: EditionGift,
	},
}

/// The consumables that give a random editionless joker an edition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditionGift {
	Wheel,
	Ectoplasm,
	Hex,
}

/// The tarots that make a consumable: The Emperor (a tarot) and The High
/// Priestess (a planet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConsumableMaker {
	Emperor,
	HighPriestess,
}

/// The cards that make a joker: Judgement (any) and The Soul (a legendary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JokerMaker {
	Judgement,
	Soul,
}

/// The spectrals that destroy a hand card and make enhanced ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpectralCreate {
	/// Face cards.
	Familiar,
	/// Aces.
	Grim,
	/// Numbered cards.
	Incantation,
}

impl SpectralCreate {
	/// The cards it makes.
	fn count(self) -> u8 {
		match self {
			SpectralCreate::Familiar => 3,
			SpectralCreate::Grim => 2,
			SpectralCreate::Incantation => 4,
		}
	}
}

/// The suits in the order the spectral cards roll one.
pub(super) const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];

pub(crate) fn run_event(g: &mut Game, e: ConsumableEvent) {
	use ConsumableEvent as E;
	match e {
		E::LastTarotPlanetOuter { kind } => {
			g.events
				.push(Event::Consumable(E::LastTarotPlanetInner { kind }));
		}
		E::LastTarotPlanetInner { kind } => g.history.last_tarot_planet = Some(kind),
		E::Death {
			target,
			source,
			place,
		} => death(&mut g.areas, g.shop.discount_percent, target, source, place),
		E::Strength { target } => rebase(&mut g.areas, &g.blind, target, PublicRebase::Strength),
		E::SuitConversion { target, suit } => {
			rebase(&mut g.areas, &g.blind, target, PublicRebase::Suit(suit));
		}
		E::SigilSet { target, suit } => {
			hide_roll(&mut g.areas, target);
			rebase(&mut g.areas, &g.blind, target, PublicRebase::Suit(suit));
		}
		E::OuijaSet { target, rank } => {
			hide_roll(&mut g.areas, target);
			rebase(&mut g.areas, &g.blind, target, PublicRebase::Rank(rank));
		}
		E::Enhance {
			target,
			enhancement,
		} => {
			if let Some(i) = position_of(&g.areas.hand.cards, target) {
				let debuff = CardDebuff::new(&g.blind, &g.areas.jokers);
				let all_unseen_nonstone = crate::obs::unseen_pool(&g.areas).all(|c| !c.is_stone());
				let c = &mut g.areas.hand.cards[i];
				if c.core.face_down && c.hidden_marks.relation != 0 {
					c.hidden_marks.unsupported = true;
				}
				let old_known_nonstone = all_unseen_nonstone
					|| c.known_face_card
					|| c.hidden_marks
						.enhancement
						.is_some_and(|e| e != Enhancement::Stone);
				let (sorted, face) = (c.sort_places, c.known_face_card);
				if c.core.face_down
					&& sorted.iter().any(Option::is_some)
					&& (!old_known_nonstone || enhancement == Enhancement::Stone)
				{
					c.hidden_marks.unsupported = true;
				}
				flow::set_enhancement(c, g.run.hands_played, debuff, enhancement);
				if c.core.face_down {
					c.hidden_marks.enhancement = Some(enhancement);
					if old_known_nonstone && enhancement != Enhancement::Stone {
						// Ranks and suits were not changed by this enhancement.
						(c.sort_places, c.known_face_card) = (sorted, face);
					}
					if enhancement == Enhancement::Stone {
						c.hidden_marks.suit = None;
						c.hidden_marks.ranks = 0;
					}
				}
			}
		}
		E::UnhighlightAll => g.areas.hand.highlight_forced(),
		E::SetSeal { target, seal } => {
			if let Some(i) = position_of(&g.areas.hand.cards, target) {
				let pricing = Pricing::new(g.shop.discount_percent, &g.areas.jokers);
				let card = &mut g.areas.hand.cards[i];
				card.seal = Some(seal);
				if card.core.face_down {
					card.hidden_marks.unsupported |= card.hidden_marks.relation != 0;
					card.hidden_marks.seal = Some(Some(seal));
				}
				pricing.set_cost(card, Some(Area::Hand));
			}
		}
		E::Aura { target } => aura(
			&mut g.areas,
			g.shop.discount_percent,
			&mut g.rng,
			&mut g.events,
			target,
		),
		E::Cryptid { source } => cryptid(g, source),
		E::DestroyCards { n, ids } => destroy_cards(
			&mut g.areas.hand.cards,
			&mut g.events,
			&ids[..usize::from(n)],
		),
		E::CreateSpectralCards { which } => create_spectral_cards(g, which),
		E::Fool => fool(g),
		E::Hermit => {
			let d = 0f64.max(g.run.dollars.min(20.0));
			flow::ease_dollars(&mut g.run, d);
		}
		E::Temperance => {
			let m = g.areas.joker_sell_total().min(50.0);
			flow::ease_dollars(&mut g.run, m);
		}
		E::EmperorPriestess { which } => make_consumable(g, which),
		E::JudgementSoul { which } => make_joker(g, which),
		E::AnkhDestroy => {
			for c in &g.areas.jokers {
				if c.ankh_deletable {
					g.events.start_dissolve(c.core.id);
				}
			}
		}
		E::AnkhCopy { chosen } => ankh_copy(g, chosen),
		E::Wraith => wraith(g),
		E::EditionGift { which } => gift_edition(
			&mut g.areas,
			&mut g.run,
			g.shop.discount_percent,
			&mut g.rng,
			&mut g.events,
			which,
		),
	}
}

/// Death: the hand card `target`, at `place` of the game's highlight list,
/// becomes a copy of `source`.
fn death(areas: &mut Areas, discount_percent: f64, target: u32, source: u32, place: u8) {
	if target != source
		&& let (Some(ti), Some(si)) = (
			position_of(&areas.hand.cards, target),
			position_of(&areas.hand.cards, source),
		) {
		copy_into(areas, discount_percent, si, ti, place);
		// Both highlighted cards are flipped around the copy, as in `rebase`.
		areas.hand.cards[ti].wheel_flipped = false;
		areas.hand.cards[si].wheel_flipped = false;
	}
}

/// The Fool: a copy of the last tarot or planet used, if there is room.
fn fool(g: &mut Game) {
	if g.areas.consumable_room() {
		let last = g.history.last_tarot_planet.expect(
			"can_use_consumable allows The Fool only after a tarot or planet, and nothing clears it",
		);
		pools::create_owned(g, NewCard::forced(last, OwnedArea::Consumables, "fool"));
	}
}

/// The Emperor's tarot or The High Priestess's planet, if there is room.
fn make_consumable(g: &mut Game, which: ConsumableMaker) {
	if g.areas.consumable_room() {
		let (set, append) = match which {
			ConsumableMaker::Emperor => (CardSet::Tarot, "emp"),
			ConsumableMaker::HighPriestess => (CardSet::Planet, "pri"),
		};
		pools::create_owned(g, NewCard::new(set, OwnedArea::Consumables, append));
	}
}

/// Judgement's joker or The Soul's legendary joker.
fn make_joker(g: &mut Game, which: JokerMaker) {
	let (rarity, append) = match which {
		JokerMaker::Judgement => (RarityRoll::Seeded, "jud"),
		JokerMaker::Soul => (
			RarityRoll::Legendary {
				rolled: !g.setup.unshimmed_steamodded(),
			},
			"sou",
		),
	};
	pools::create_owned(g, NewCard::joker(rarity, OwnedArea::Jokers, append));
}

/// Wraith: a rare joker, and the money goes.
fn wraith(g: &mut Game) {
	pools::create_owned(
		g,
		NewCard::joker(RarityRoll::Fixed(0.99), OwnedArea::Jokers, "wra"),
	);
	if g.run.dollars != 0.0 {
		let d = g.run.dollars;
		flow::ease_dollars(&mut g.run, -d);
	}
}

/// Aura: a rolled edition for the hand card `target` (the roll is drawn
/// even if the card is gone).
fn aura(
	areas: &mut Areas, discount_percent: f64, rng: &mut PseudoRandom, events: &mut EventQueue,
	target: u32,
) {
	let key = Key::new_with("aura");
	let e = pools::poll_guaranteed_edition(rng, &key);
	if let Some(i) = position_of(&areas.hand.cards, target) {
		let pricing = Pricing::new(discount_percent, &areas.jokers);
		let card = &mut areas.hand.cards[i];
		flow::set_edition(card, e, Some(Area::Hand), pricing, &mut areas.limits);
		if card.core.face_down {
			card.hidden_marks.unsupported |= card.hidden_marks.relation != 0;
			card.hidden_marks.edition = Some(e);
		}
	}
	events.edition_fx(e, EditionTiming::Immediate);
}

/// Ankh: a copy of the joker `chosen`, if it is still there (a Negative
/// one is copied without its edition).
fn ankh_copy(g: &mut Game, chosen: u32) {
	if let Some(i) = position_of(&g.areas.jokers, chosen) {
		let strip = g.areas.jokers[i].core.edition == Some(Edition::Negative);
		let original = g.areas.jokers[i];
		let mut c = flow::copy_card(
			&mut g.areas,
			&mut g.history,
			g.shop.discount_percent,
			&g.hands,
			&mut g.rng,
			original,
			strip,
		);
		g.events.materialize(1.0);
		flow::add_to_deck(g, &mut c);
		g.areas.jokers.push(c);
	}
}

/// Cryptid: two copies of the hand card `source`, if it is still there.
fn cryptid(g: &mut Game, source: u32) {
	if let Some(si) = position_of(&g.areas.hand.cards, source) {
		for _ in 0..2 {
			let original = g.areas.hand.cards[si];
			let mut c = flow::copy_playing_card(&mut g.areas, g.shop.discount_percent, original);
			flow::add_to_deck(g, &mut c);
			if original.core.face_down {
				// The generated copy is face up: it reveals the source's effective
				// public face and modifications, not a Stone's original pips.
				let old = original.hidden_marks;
				let revealed = crate::card::HiddenSlotMarks::from_shown(&c);
				g.areas.hand.cards[si].hidden_marks = crate::card::HiddenSlotMarks {
					relation: old.relation,
					transition_slot: old.transition_slot,
					order_id: old.order_id,
					unsupported: old.unsupported,
					..revealed
				};
				crate::belief::witness_relation(
					&mut g.areas, old.relation, crate::card::CardFace::of(&c),
				);
			}
			g.areas.hand.cards.push(c);
			g.events.materialize(1.0);
		}
		joker::calc_jokers(g, LifecycleCtx::PlayingCardAdded { n: 2 });
	}
}

/// Starts the destruction of the hand cards `ids` that are still there.
fn destroy_cards(hand: &mut [PlayingCard], events: &mut EventQueue, ids: &[u32]) {
	for &id in ids {
		if let Some(i) = position_of(hand, id) {
			flow::shatter_or_dissolve(&mut hand[i], events);
		}
	}
}

#[derive(Clone, Copy)]
enum PublicRebase {
	Strength,
	Suit(Suit),
	Rank(Rank),
}

/// The deck view exposes aggregate remaining appearances, not the identity of
/// a concealed target. Capture it once per action (never between callbacks).
pub(crate) struct RebaseEvidence {
	change: PublicRebase,
	random_suit: Option<bool>,
	before: std::collections::BTreeMap<crate::card::CardFace, i32>,
	targets: Vec<(usize, u16, crate::card::HiddenSlotMarks, [Option<u8>; 2], bool)>,
}

fn rebase_census(areas: &Areas) -> std::collections::BTreeMap<crate::card::CardFace, i32> {
	let mut counts = std::collections::BTreeMap::new();
	for c in crate::obs::unseen_pool(areas) {
		*counts.entry(crate::card::CardFace::of(c)).or_default() += 1;
	}
	counts
}

impl RebaseEvidence {
	pub(crate) fn capture(g: &Game, action: crate::actions::Action) -> Option<Self> {
		use crate::data::Tarot as T;
		let (kind, targets) = crate::belief::history::use_kind(g, action)?;
		use crate::data::Spectral as S;
		let random_suit = match kind {
			Kind::Spectral(S::Sigil) => Some(true),
			Kind::Spectral(S::Ouija) => Some(false),
			_ => None,
		};
		let change = match kind {
			Kind::Tarot(T::Strength) => PublicRebase::Strength,
			Kind::Tarot(T::Star) => PublicRebase::Suit(Suit::Diamonds),
			Kind::Tarot(T::Moon) => PublicRebase::Suit(Suit::Clubs),
			Kind::Tarot(T::Sun) => PublicRebase::Suit(Suit::Hearts),
			Kind::Tarot(T::World) => PublicRebase::Suit(Suit::Spades),
			// Placeholder only; the roll is resolved from public settlement.
			Kind::Spectral(S::Sigil) => PublicRebase::Suit(Suit::Spades),
			Kind::Spectral(S::Ouija) => PublicRebase::Rank(Rank::Two),
			_ => return None,
		};
		let targets = g.areas.hand.cards.iter().enumerate()
			.filter(|(i, c)| c.core.face_down && (random_suit.is_some() || targets.contains(*i)))
			.map(|(i, c)| (i, c.public_occ, c.hidden_marks, c.sort_places, c.known_face_card))
			.collect::<Vec<_>>();
		if targets.is_empty() { return None; }
		Some(Self { change, random_suit, before: rebase_census(&g.areas), targets })
	}

	pub(crate) fn settle(mut self, areas: &mut Areas) {
		use crate::card::{CardFace, HiddenSlotMarks};
		let after = rebase_census(areas);
		let removed = self.before.iter().filter_map(|(&f, &n)| {
			let d = n - after.get(&f).copied().unwrap_or(0);
			(d > 0).then_some((f, d))
		}).collect::<Vec<_>>();
		let added = after.iter().filter_map(|(&f, &n)| {
			let d = n - self.before.get(&f).copied().unwrap_or(0);
			(d > 0).then_some((f, d))
		}).collect::<Vec<_>>();
		let unchanged = self.before == after;
		if let Some(suit_roll) = self.random_suit {
			// Every newly listed non-Stone face from a uniform roll shares
			// its rolled suit/rank. A still-visible affected face is also a
			// witness. No-delta all-hidden rolls need not identify the roll.
			let shown = areas.hand.cards.iter().filter(|c| !c.core.face_down && !c.is_stone())
				.map(|c| (c.suit, c.rank));
			let listed = added.iter().filter_map(|(f, _)| f.pips);
			let mut values = shown.chain(listed).map(|(s, r)| if suit_roll { s.index() } else { r.index() });
			let witnessed = values.next().filter(|&first| values.all(|x| x == first));
			if let Some(value) = witnessed {
				self.change = if suit_roll { PublicRebase::Suit(Suit::ALL[value]) } else { PublicRebase::Rank(Rank::ALL[value]) };
			} else {
				for (i, occ, old, sorted, known_face) in self.targets {
					let Some(c) = areas.hand.cards.get_mut(i).filter(|c| c.core.face_down && c.public_occ == occ) else { continue; };
					// A uniform fixed rank or suit cannot cancel another change
					// in the same action. If the public census is identical,
					// every non-Stone kept its old appearance, irrespective of
					// the private roll or whether this slot is a Stone.
					c.hidden_marks = old;
					c.known_face_card = known_face && unchanged;
					let nonstone = self.before.keys().all(|f| f.pips.is_some()) || known_face
						|| old.enhancement.is_some_and(|e| e != Enhancement::Stone);
					if unchanged && nonstone {
						c.sort_places = sorted;
					} else {
						c.hidden_marks.suit = None;
						c.hidden_marks.ranks = 0;
						c.hidden_marks.allowed_faces = None;
						c.hidden_marks.relation = 0;
						c.hidden_marks.unsupported = !unchanged || old.unsupported || sorted.iter().any(Option::is_some);
					}
				}
				return;
			}
		}
		let transform = |mut f: CardFace| {
			if let Some((s, r)) = f.pips {
				f.pips = Some(match self.change {
					PublicRebase::Strength => (s, r.raised()),
					PublicRebase::Suit(suit) => (suit, r),
					PublicRebase::Rank(rank) => (s, rank),
				});
			}
			f
		};
		let unique = match (&removed[..], &added[..]) {
			([(a, 1)], [(b, 1)]) if self.targets.len() == 1 && a.pips.is_some() && transform(*a) == *b => Some((*a, *b)),
			_ => None,
		};
		let noop = unchanged && matches!(self.change, PublicRebase::Suit(_) | PublicRebase::Rank(_));
		let all_nonstone = self.before.keys().all(|f| f.pips.is_some());
		for (i, occ, old, sorted, known_face) in self.targets {
			let Some(c) = areas.hand.cards.get_mut(i).filter(|c| c.core.face_down && c.public_occ == occ) else { continue; };
			let nonstone = all_nonstone || known_face || old.enhancement.is_some_and(|e| e != Enhancement::Stone);
			if self.random_suit.is_some() {
				// Write the public witness, not the physical callback's roll.
				match self.change {
					PublicRebase::Suit(s) => c.hidden_marks.suit = Some(s),
					PublicRebase::Rank(r) => {
						c.hidden_marks.ranks = 1 << r.index();
						c.known_face_card = nonstone && r.is_face();
					}
					PublicRebase::Strength => unreachable!(),
				}
			}
			if !old.history_known || old.unsupported { continue; }
			if let Some((a, b)) = unique {
				let (suit, rank) = b.pips.expect("non-Stone public delta");
				c.hidden_marks = HiddenSlotMarks {
					history_known: true,
					suit: Some(suit), ranks: 1 << rank.index(),
					enhancement: Some(b.enhancement), edition: Some(b.edition), seal: Some(b.seal),
					perma_bonus: Some(b.perma_bonus.to_bits()),
					..HiddenSlotMarks::default()
				};
				c.known_face_card = rank.is_face();
				// The old equality group is still evidence for the other members.
				crate::belief::witness_relation(areas, old.relation, a);
			} else if nonstone && noop {
				// A fixed-suit conversion cannot cancel another conversion. No
				// net change proves every targeted non-Stone kept its old pips.
				c.hidden_marks.unsupported = false;
				c.hidden_marks.relation = old.relation;
				c.sort_places = sorted;
			} else if nonstone {
				// The record/solver retains the joint sort and effect law;
				// the actor's slot marks are only local projections, not a
				// second solver. Equality of the old fronts is no longer an
				// equality of the transformed fronts, so detach this member.
				c.hidden_marks.unsupported = false;
				c.hidden_marks.relation = 0;
				c.hidden_marks.allowed_faces = old.allowed_faces.map(|mask| {
					let mut out = mask & (1u64 << crate::belief::STONE);
					for suit in Suit::ALL {
						for rank in Rank::ALL {
							let n = suit.index() * Rank::ALL.len() + rank.index();
							if mask & (1 << n) == 0 { continue; }
							let (s, r) = match self.change {
								PublicRebase::Strength => (suit, rank.raised()),
								PublicRebase::Suit(s) => (s, rank),
								PublicRebase::Rank(r) => (suit, r),
							};
							out |= 1 << (s.index() * Rank::ALL.len() + r.index());
						}
					}
					out
				});
			}
		}
	}
}

/// Sigil and Ouija roll: the new front of a Stone card shows only on a card of
/// the hand that has its rank and suit in view.
fn hide_roll(areas: &mut Areas, target: u32) {
	let shown = areas.hand.cards.iter().any(|c| !c.core.face_down && !c.is_stone());
	if !shown && let Some(i) = position_of(&areas.hand.cards, target) {
		areas.hand.cards[i].front_shown = false;
	}
}

/// `Card:set_base` on the hand card, preserving only transformed public facts.
fn rebase(areas: &mut Areas, blind: &Blind, target: u32, change: PublicRebase) {
	if let Some(i) = position_of(&areas.hand.cards, target) {
		let all_unseen_nonstone = crate::obs::unseen_pool(areas).all(|c| !c.is_stone());
		let before = areas.hand.cards[i];
		let unchanged_stone = before.is_stone() && areas.record.as_ref()
			.is_some_and(|r| r.unchanged_stone_front(before.public_occ));
		let c = &mut areas.hand.cards[i];
		let old_face = c.known_face_card;
		let (suit, rank) = match change {
			PublicRebase::Strength => (c.suit, c.rank.raised()),
			PublicRebase::Suit(suit) => (suit, c.rank),
			PublicRebase::Rank(rank) => (c.suit, rank),
		};
		if c.core.face_down {
			c.hidden_marks.unsupported |=
				c.hidden_marks.relation != 0 || c.sort_places.iter().any(Option::is_some);
			match change {
				PublicRebase::Suit(suit) => {
					c.hidden_marks.suit = Some(suit);
				}
				PublicRebase::Rank(rank) => {
					c.hidden_marks.ranks = 1 << rank.index();
				}
				PublicRebase::Strength => {
					let old = c.hidden_marks.ranks;
					c.hidden_marks.ranks = Rank::ALL
						.iter()
						.copied()
						.filter(|r| {
							(old != 0 && old & (1 << r.index()) != 0)
								|| (old == 0 && old_face && r.is_face())
						})
						.fold(0, |mask, r| mask | (1 << r.raised().index()));
				}
			}
		}
		c.set_base(suit, rank);
		if unchanged_stone { c.keep_places_with_witness(&before, true); }
		// A change out of sight leaves no front the player knows.
		c.front_shown &= !c.core.face_down;
		if c.core.face_down {
			let nonstone = all_unseen_nonstone
				|| old_face
				|| c.hidden_marks
					.enhancement
					.is_some_and(|e| e != Enhancement::Stone);
			c.known_face_card = nonstone
				&& match change {
					PublicRebase::Suit(_) => old_face,
					PublicRebase::Rank(rank) => rank.is_face(),
					PublicRebase::Strength => {
						c.hidden_marks.ranks != 0
							&& Rank::ALL.iter().all(|r| {
								c.hidden_marks.ranks & (1 << r.index()) == 0 || r.is_face()
							})
					}
				};
		}
		// The game flips the card face up and back around the change, and a
		// card turning face up loses `ability.wheel_flipped`.
		c.wheel_flipped = false;
		CardDebuff::new(blind, &areas.jokers).apply(c);
	}
}

/// Familiar, Grim and Incantation: enhanced cards for the hand (face
/// cards, Aces or numbered cards).
fn create_spectral_cards(g: &mut Game, which: SpectralCreate) {
	// The enhanced pool without Stone, in pool order.
	const POOL: [Enhancement; Enhancement::POOL.len() - 1] = {
		let mut pool = [Enhancement::Base; Enhancement::POOL.len() - 1];
		let (mut i, mut n) = (0, 0);
		while i < Enhancement::POOL.len() {
			if !matches!(Enhancement::POOL[i], Enhancement::Stone) {
				pool[n] = Enhancement::POOL[i];
				n += 1;
			}
			i += 1;
		}
		pool
	};
	let n = which.count();
	for _ in 0..n {
		let (rank, suit) = match which {
			SpectralCreate::Familiar => {
				let rank = Rank::FACES[g.rng.element_str("familiar_create", Rank::FACES.len())];
				(
					rank,
					SUITS[g.rng.element_str("familiar_create", SUITS.len())],
				)
			}
			SpectralCreate::Grim => (
				Rank::Ace,
				SUITS[g.rng.element_str("grim_create", SUITS.len())],
			),
			SpectralCreate::Incantation => {
				let rank = Rank::NUMBERED[g
					.rng
					.element_str("incantation_create", Rank::NUMBERED.len())];
				(
					rank,
					SUITS[g.rng.element_str("incantation_create", SUITS.len())],
				)
			}
		};
		let e = POOL[g.rng.element_str("spe_card", POOL.len())];
		let c = flow::make_playing_card(
			&mut g.areas,
			g.run.hands_played,
			g.shop.discount_percent,
			suit,
			rank,
			e,
		);
		// Vanilla create_playing_card inserts and emplaces the card directly;
		// unlike a purchased playing card or Cryptid copy it never calls
		// Card:add_to_deck. Keep the actual flag false without changing ownership.
		g.events.materialize(1.0);
		g.areas.hand.cards.push(c);
	}
	joker::calc_jokers(g, LifecycleCtx::PlayingCardAdded { n: usize::from(n) });
}

/// The Wheel of Fortune, Ectoplasm and Hex: an edition for a random
/// editionless joker, with Hex's and Ectoplasm's price.
fn gift_edition(
	areas: &mut Areas, run: &mut Run, discount_percent: f64, rng: &mut PseudoRandom,
	events: &mut EventQueue, which: EditionGift,
) {
	let key = match which {
		EditionGift::Wheel => "wheel_of_fortune",
		EditionGift::Ectoplasm => "ectoplasm",
		EditionGift::Hex => "hex",
	};
	let pick = areas::pick_card(rng, key, &areas.jokers, |_, c| c.core.edition.is_none())
		.expect("can_use_consumable allows these only with an editionless joker, and nothing gives it an edition before this event");
	let ed = match which {
		EditionGift::Ectoplasm => Some(Edition::Negative),
		EditionGift::Hex => Some(Edition::Polychrome),
		EditionGift::Wheel => {
			let key = Key::new_with("wheel_of_fortune");
			pools::poll_guaranteed_edition(rng, &key)
		}
	};
	let pricing = Pricing::new(discount_percent, &areas.jokers);
	let joker = &mut areas.jokers[pick];
	flow::set_edition(joker, ed, Some(Area::Jokers), pricing, &mut areas.limits);
	events.edition_fx(ed, EditionTiming::Immediate);
	if which == EditionGift::Hex {
		for (i, c) in areas.jokers.iter().enumerate() {
			if i != pick && !c.ability.eternal() {
				events.start_dissolve(c.core.id);
			}
		}
	}
	if which == EditionGift::Ectoplasm {
		let m = run.ecto_minus;
		flow::change_hand_size(events, -m);
		run.ecto_minus += 1.0;
	}
}

/// `copy_card(other, new_card)` from the `si`-th hand card into the `ti`-th,
/// which is at `place` of the game's highlight list (Death).
fn copy_into(areas: &mut Areas, discount_percent: f64, si: usize, ti: usize, place: u8) {
	use crate::card::{CardFace, HiddenSlotMarks};
	let mut c = areas.hand.cards[si];
	let t = areas.hand.cards[ti];
	let source_hidden = c.core.face_down;
	let target_hidden = t.core.face_down;
	let source_display = CardFace::of(&c);
	let target_display = CardFace::of(&t);
	let unchanged_stone = c.is_stone() && t.is_stone() && areas.record.as_ref().is_some_and(|r| {
		let source = r.stone_front_witness(c.public_occ);
		source.is_some() && source == r.stone_front_witness(t.public_occ)
			&& source == Some((c.suit,c.rank)) && source == Some((t.suit,t.rank))
	});
	// The copied displayed Stone does not reveal the source's underlying
	// pips. A physical front_shown flag says its front once was witnessed,
	// not that its concealed/current occurrence owns that public front.
	c.front_shown = flow::copy_front_shown(areas, &c);
	// Death changes exactly one card. Equality or the changed displayed face
	// is visible from the public deck before/after, or the visible copy.
	let same = source_display == target_display;
	let same_pips = source_display.pips == target_display.pips;
	let source_relation = c.hidden_marks.relation;
	let target_relation = t.hidden_marks.relation;
	let mut source_marks = c.hidden_marks;
	let mut target_marks = t.hidden_marks;
	let fully_observed = !source_hidden || !target_hidden || !same;
	if fully_observed {
		let known = HiddenSlotMarks::from_shown(&c);
		if source_hidden {
			source_marks = HiddenSlotMarks {
				history_known: c.hidden_marks.history_known,
				unsupported: c.hidden_marks.unsupported,
				relation: source_relation,
				transition_slot: c.hidden_marks.transition_slot,
				..known
			};
		}
		if target_hidden {
			target_marks = HiddenSlotMarks {
				history_known: t.hidden_marks.history_known,
				unsupported: t.hidden_marks.unsupported,
				transition_slot: t.hidden_marks.transition_slot,
				..known
			};
		}
	}
	if source_hidden && target_hidden {
		let relation = if source_relation != 0 {
			Some(source_relation)
		} else if same && target_relation != 0 {
			Some(target_relation)
		} else {
			areas
				.hand
				.cards
				.iter()
				.chain(&areas.discard)
				.map(|x| x.hidden_marks.relation)
				.max()
				.unwrap_or(0)
				.checked_add(1)
		};
		if let Some(id) = relation {
			source_marks.relation = id;
			target_marks.relation = id;
			if same && target_relation != 0 && target_relation != id {
				for x in areas.hand.cards.iter_mut().chain(&mut areas.discard) {
					if x.hidden_marks.relation == target_relation {
						x.hidden_marks.relation = id;
					}
				}
			}
		} else {
			source_marks.unsupported = true;
			target_marks.unsupported = true;
		}
	}
	if (source_hidden || target_hidden)
		&& (source_display.pips.is_none() || target_display.pips.is_none())
	{
		source_marks.unsupported = true;
		target_marks.unsupported = true;
	}
	if !same && source_relation != 0 && source_relation == target_relation {
		source_marks.unsupported = true;
		target_marks.unsupported = true;
	}
	let marks = target_marks;

	let source_face = c.known_face_card || same && t.known_face_card;
	c.core.id = t.core.id;
	c.public_occ = t.public_occ;
	c.orig_suit = t.orig_suit;
	c.hypothetical_ui_key = t.hypothetical_ui_key;
	c.hypothetical_origin_valid = t.hypothetical_origin_valid;
	c.hypothetical_birth_order = t.hypothetical_birth_order;
	c.hypothetical_rng_order = t.hypothetical_rng_order;
	c.core.added_to_deck = t.core.added_to_deck;
	c.lucky_trigger = false;
	// Not part of what copy_card copies: the card keeps its facing and
	// area flags; set_base resets times_played.
	c.core.face_down = t.core.face_down;
	c.forget_evidence();
	c.keep_places_with_witness(&t, unchanged_stone);
	// Face down, the deck view shows whether ordinary pips stayed.
	// Two displayed Stones have no public pips to compare.
	if c.core.face_down && (same_pips && source_display.pips.is_some() || unchanged_stone) {
		c.sort_places = t.sort_places;
	}
	c.hidden_marks = if c.core.face_down {
		marks
	} else {
		crate::card::HiddenSlotMarks::default()
	};
	c.known_face_card = c.core.face_down && source_face;
	c.times_played = 0;
	// set_ability keeps the target's forced_selection; the copied
	// ability table only overrides it when the source has one. Both cards
	// are highlighted.
	c.forced = if c.forced.is_flagged() || t.forced.is_flagged() {
		Forced::Locked { place }
	} else {
		Forced::No
	};
	c.shattered = t.shattered;
	c.destroyed = t.destroyed;
	Pricing::new(discount_percent, &areas.jokers).set_cost(&mut c, Some(Area::Hand));
	areas.hand.cards[ti] = c;
	if source_hidden {
		if target_hidden {
			areas.hand.cards[si].hidden_marks = source_marks;
			areas.hand.cards[si].known_face_card = source_face;
		} else {
			// A visible copy publicly reveals the concealed source's attributes.
			areas.hand.cards[si].hidden_marks = crate::card::HiddenSlotMarks::from_shown(&c);
		}
	}
	if fully_observed && !source_marks.unsupported {
		crate::belief::witness_relation(areas, source_marks.relation, source_display);
	}
	if target_hidden
		&& !same
		&& !t.hidden_marks.unsupported
		&& target_relation != source_marks.relation
	{
		crate::belief::witness_relation(areas, target_relation, target_display);
	}
}

#[cfg(test)]
#[test]
fn death_stone_retains_target_origin_and_copies_source_play_mark() {
	use crate::{card::PlayingCard, data::{Rank, Suit}};
	let mut a = Areas::default();
	let mut s = PlayingCard::new(0, Suit::Diamonds, Rank::Three);
	s.enhancement = Enhancement::Stone;
	s.played_this_ante = true;
	let mut t = PlayingCard::new(1, Suit::Clubs, Rank::Two);
	t.played_this_ante = false;
	a.hand.cards.extend([s, t]);
	copy_into(&mut a, 0.0, 0, 1, 0);
	let c = &a.hand.cards[1];
	assert!(c.is_stone() && c.played_this_ante);
	assert_eq!((c.suit, c.rank, c.orig_suit), (Suit::Diamonds, Rank::Three, Suit::Clubs));
	assert_eq!(c.core.id, 1);
}

#[cfg(test)]
#[test]
fn sorted_concealed_rebase_public_delta_and_noop_marks() {
	use crate::{card::{CardFace, HiddenSlotMarks}, data::{Back, Tarot}, inject::Inject, Stake};
	use crate::actions::Action;
	use crate::card::{CardMask, Consumable};
	for (tarot, suit) in [(Tarot::Star, Some(Suit::Diamonds)), (Tarot::Moon, Some(Suit::Clubs)),
		(Tarot::Sun, Some(Suit::Hearts)), (Tarot::World, Some(Suit::Spades)), (Tarot::Strength, None)] {
		let mut g = Game::new_run("TRANS1", Back::Red, Stake::White);
		// Construct a small public-equivalent table rather than asserting the
		// hidden actual assignment is the evidence. Both deck and hidden slot
		// participate in the public remaining appearance census.
		for (old_suit, rank) in [(Suit::Spades, Rank::Seven), (suit.unwrap_or(Suit::Hearts), Rank::King)] {
			let mut a = Areas::default();
			let mut c = PlayingCard::new(0, old_suit, rank);
			c.core.face_down = true;
			c.public_occ = 1;
			c.hidden_marks = HiddenSlotMarks::fresh();
			c.sort_places = [Some(0), Some(0)];
			a.hand.cards.push(c);
			a.deck.push(PlayingCard::new(1, Suit::Hearts, Rank::Three));
			g.areas = a;
			g.inject(Inject::Consumable { card: Consumable::Tarot(tarot), edition: None });
			let ev = RebaseEvidence::capture(&g, Action::UseConsumable { index: 0, targets: CardMask::first(1) }).unwrap();
			let ch = ev.change;
			rebase(&mut g.areas, &g.blind, 0, ch);
			assert!(g.areas.hand.cards[0].hidden_marks.unsupported, "old event alone marked sorted slot unsupported");
			ev.settle(&mut g.areas);
			assert!(crate::belief::public_hidden_marks_available(&g));
			let c = &g.areas.hand.cards[0];
			let expected = CardFace::of(c);
			if suit == Some(old_suit) {
				assert_eq!(c.sort_places, [Some(0), Some(0)]);
				assert_eq!(c.hidden_marks.suit, suit);
			} else {
				assert_eq!(c.hidden_marks.suit, expected.pips.map(|p| p.0));
				assert_eq!(c.hidden_marks.ranks, 1 << c.rank.index());
			}
		}
	}
}

#[cfg(test)]
#[test]
fn concealed_multi_rebase_preserves_ambiguity_and_old_unsupported() {
	use crate::{card::{CardMask, Consumable, HiddenSlotMarks}, data::{Back, Tarot}, inject::Inject, Stake};
	use crate::actions::Action;
	for tarot in [Tarot::Strength, Tarot::Star, Tarot::Moon, Tarot::Sun, Tarot::World] {
		let outcomes = [false, true].map(|swap| {
			let mut g = Game::new_run("TRANS1", Back::Red, Stake::White);
			let mut a = Areas::default();
			// Same complete public census, same hidden slot marks, opposite
			// private assignment. Neither slot may inherit the actual rank.
			let cards = [(Suit::Hearts, Rank::Seven), (Suit::Clubs, Rank::Eight)];
			for i in 0..2 {
				let (suit, rank) = cards[i ^ usize::from(swap)];
				let mut c = PlayingCard::new(i as u32, suit, rank);
				c.public_occ = i as u16 + 1;
				c.core.face_down = true;
				c.hidden_marks = HiddenSlotMarks::fresh();
				c.sort_places = [Some(i as u8), None];
				a.hand.cards.push(c);
			}
			g.areas = a;
			g.inject(Inject::Consumable { card: Consumable::Tarot(tarot), edition: None });
			let e = RebaseEvidence::capture(&g, Action::UseConsumable { index: 0, targets: CardMask::first(2) }).unwrap();
			for i in 0..2 { rebase(&mut g.areas, &g.blind, i, e.change); }
			e.settle(&mut g.areas);
			assert!(crate::belief::public_hidden_marks_available(&g));
			assert!(g.areas.hand.cards.iter().all(|c| c.hidden_marks.ranks == 0));
			crate::belief::public_hidden_slot_marks(&g)
		});
		assert_eq!(outcomes[0], outcomes[1]);
	}
}

#[cfg(test)]
#[test]
fn actual_sorted_house_rebase_marks_reconcile_at_action_boundary() {
	use crate::{card::{CardMask, Consumable}, data::{Back, BlindKind, Tarot}, inject::Inject, Stake};
	use crate::actions::Action;
	let mut start = Game::new_run("TRANS1", Back::Red, Stake::White);
	start.blind_select.boss = BlindKind::House;
	while start.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
		start.step_observed(Action::SkipBlind).unwrap();
		while start.pack.open.is_some() { start.step_observed(Action::SkipPack).unwrap(); }
	}
	start.step_observed(Action::SelectBlind).unwrap();
	let slot = start.areas.hand.cards.iter().position(|c| c.core.face_down).unwrap();
	assert!(start.areas.hand.cards[slot].sort_places.iter().any(Option::is_some));
	let cards = [Tarot::Strength, Tarot::Star, Tarot::Moon, Tarot::Sun, Tarot::World]
		.into_iter().map(Consumable::Tarot).chain([crate::data::Spectral::Sigil, crate::data::Spectral::Ouija].into_iter().map(Consumable::Spectral));
	for card in cards {
		let mut g = start.clone();
		let mut mask = CardMask::default();
		if matches!(card, Consumable::Tarot(_)) { mask.insert(slot); }
		g.inject(Inject::Consumable { card, edition: None });
		g.step_observed(Action::UseConsumable { index: 0, targets: mask }).unwrap();
		assert!(crate::belief::public_hidden_marks_available(&g), "{card:?}");
		let observed = crate::belief::public_hidden_slot_marks(&g);
		for seed in ["T0", "T1"] {
			let mut v = g.clone();
			v.resample_hidden(seed).unwrap();
			assert_eq!(crate::belief::public_hidden_slot_marks(&v), observed, "{card:?}");
			assert!(v.areas.hand.cards[slot].hidden_marks.matches(&v.areas.hand.cards[slot]));
		}
	}
}

#[cfg(test)]
#[test]
fn random_rebase_noop_and_stone_do_not_disclose_the_roll() {
	use crate::{card::{CardMask, Consumable, HiddenSlotMarks}, data::{Back, Spectral}, inject::Inject, Stake};
	use crate::actions::Action;
	for (kind, changes) in [
		(Spectral::Sigil, [PublicRebase::Suit(Suit::Hearts), PublicRebase::Suit(Suit::Clubs)]),
		(Spectral::Ouija, [PublicRebase::Rank(Rank::Seven), PublicRebase::Rank(Rank::Eight)]),
	] {
		for stone in [false, true] {
			let marks = [0, 1].map(|i| {
				let mut g = Game::new_run("TRANS1", Back::Red, Stake::White);
				let mut a = Areas::default();
				let cards = [(Suit::Hearts, Rank::Seven), (Suit::Clubs, Rank::Eight)];
				let mut c = PlayingCard::new(0, cards[i].0, cards[i].1);
				c.public_occ = 1;
				c.core.face_down = true;
				c.hidden_marks = HiddenSlotMarks::fresh();
				c.sort_places = [Some(0), Some(0)];
				if stone { c.enhancement = Enhancement::Stone; }
				a.hand.cards.push(c);
				let mut other = PlayingCard::new(1, cards[1-i].0, cards[1-i].1);
				if stone { other.enhancement = Enhancement::Stone; }
				a.deck.push(other);
				g.areas = a;
				g.inject(Inject::Consumable { card: Consumable::Spectral(kind), edition: None });
				let e = RebaseEvidence::capture(&g, Action::UseConsumable { index: 0, targets: CardMask::default() }).unwrap();
				rebase(&mut g.areas, &g.blind, 0, changes[i]);
				e.settle(&mut g.areas);
				let m = g.areas.hand.cards[0].hidden_marks;
				assert_eq!((m.suit, m.ranks), (None, 0));
				assert_eq!(m.unsupported, stone);
				crate::belief::public_hidden_slot_marks(&g)
			});
			assert_eq!(marks[0], marks[1]);
		}
	}
}

#[cfg(test)]
#[test]
fn random_rebase_known_from_visible_or_public_delta() {
	use crate::{card::{CardMask, Consumable, HiddenSlotMarks}, data::{Back, Spectral}, inject::Inject, Stake};
	use crate::actions::Action;
	for (kind, change) in [(Spectral::Sigil, PublicRebase::Suit(Suit::Diamonds)), (Spectral::Ouija, PublicRebase::Rank(Rank::Queen))] {
		for visible in [false, true] {
			let mut g = Game::new_run("TRANS1", Back::Red, Stake::White);
			let mut a = Areas::default();
			let mut c = PlayingCard::new(0, Suit::Hearts, Rank::Seven);
			c.public_occ = 1;
			c.core.face_down = true;
			c.hidden_marks = HiddenSlotMarks::fresh();
			c.sort_places = [Some(0), Some(0)];
			if visible {
				// Hidden card already has the eventual roll: only the visible
				// card reveals it. No positive hidden-deck delta.
				match change { PublicRebase::Suit(s) => c.suit = s, PublicRebase::Rank(r) => c.rank = r, _ => unreachable!() }
				let mut v = PlayingCard::new(1, Suit::Spades, Rank::Three);
				v.public_occ = 2;
				a.hand.cards.push(v);
			}
			a.hand.cards.insert(0, c);
			a.deck.push(PlayingCard::new(2, Suit::Clubs, Rank::Eight));
			g.areas = a;
			g.inject(Inject::Consumable { card: Consumable::Spectral(kind), edition: None });
			let e = RebaseEvidence::capture(&g, Action::UseConsumable { index: 0, targets: CardMask::default() }).unwrap();
			rebase(&mut g.areas, &g.blind, 0, change);
			if visible { rebase(&mut g.areas, &g.blind, 1, change); }
			e.settle(&mut g.areas);
			let m = g.areas.hand.cards[0].hidden_marks;
			assert!(!m.unsupported);
			match change { PublicRebase::Suit(s) => assert_eq!(m.suit, Some(s)), PublicRebase::Rank(r) => assert_eq!(m.ranks, 1 << r.index()), _ => unreachable!() }
		}
	}
}

#[cfg(test)]
fn concealed_stone_copy_pair() -> ([Game; 2], usize, usize) {
	use crate::{data::{Back, BlindKind}, Stake};
	use crate::actions::Action;
	let mut pair = None;
	for n in 0..80 {
		let mut g = Game::new_run(&format!("COPY-STONE-{n}"), Back::Red, Stake::White);
		// Known public roster: two identical displayed Stones, with distinct
		// fronts witnessed when they were made. Their draw positions are private.
		g.areas.deck.truncate(15);
		for c in &mut g.areas.deck[..2] { c.enhancement = Enhancement::Stone; c.front_shown = true; }
		assert_ne!((g.areas.deck[0].suit,g.areas.deck[0].rank), (g.areas.deck[1].suit,g.areas.deck[1].rank));
		g.blind_select.boss = BlindKind::Wheel;
		while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
			g.step_observed(Action::SkipBlind).unwrap();
			while g.pack.open.is_some() { g.step_observed(Action::SkipPack).unwrap(); }
		}
		g.step_observed(Action::SelectBlind).unwrap();
		let Some(source) = g.areas.hand.cards.iter().position(|c| c.core.face_down && c.is_stone()) else { continue; };
		let Some(target) = g.areas.hand.cards[..source].iter().position(|c| !c.core.face_down && !c.is_stone()) else { continue; };
		if g.areas.hand.cards.iter().filter(|c| c.is_stone()).count() != 1 { continue; }
		let mut first: Option<Game> = None;
		for w in 0..32 {
			let mut v = g.clone();
			v.resample_hidden(&format!("COPY-STONE-W{w}")).unwrap();
			let c = &v.areas.hand.cards[source];
			if !c.is_stone() || !c.front_shown { continue; }
			if let Some(a) = &first {
				let other = &a.areas.hand.cards[source];
				if (other.suit, other.rank) != (c.suit, c.rank) { pair = Some(([a.clone(), v], target, source)); break; }
			} else { first = Some(v); }
		}
		if pair.is_some() { break; }
	}
	pair.expect("same legal hidden slot admits either public Stone birth")
}

#[cfg(test)]
#[test]
fn a_concealed_stone_death_source_does_not_disclose_front() {
	use crate::{card::{CardMask, Consumable}, data::Tarot, inject::Inject};
	use crate::actions::Action;
	let (mut worlds,target,source) = concealed_stone_copy_pair();
	let mut mask = CardMask::default(); mask.insert(target); mask.insert(source);
	for g in &mut worlds {
		g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Death), edition: None });
		g.step_observed(Action::UseConsumable { index: 0, targets: mask }).unwrap();
		let c = &g.areas.hand.cards[target];
		assert!(c.is_stone() && !c.core.face_down);
		assert!(!c.front_shown, "the visible copy did not disclose the source's private Stone front");
	}
	assert_eq!(worlds[0].hidden_posterior(), worlds[1].hidden_posterior());
	for w in 0..16 {
		let sampled = worlds.each_ref().map(|g| {
			let mut v = g.clone(); v.resample_hidden(&format!("COPY-STONE-CHECK{w}")).unwrap();
			let c = &v.areas.hand.cards[target]; (c.suit,c.rank,c.front_shown)
		});
		assert_eq!(sampled[0], sampled[1]);
		assert!(!sampled[0].2);
	}
	// The subsequent actual full-deck commit must not publish the latent
	// source choice as a known copied Stone front.
	let mut one = CardMask::default(); one.insert(target);
	for g in &mut worlds {
		g.blind.chips = 1.0;
		g.step_observed(Action::Play(one)).unwrap();
		g.step_observed(Action::CashOut).unwrap();
	}
	for w in 0..16 {
		let sampled = worlds.each_ref().map(|g| {
			let mut v = g.clone(); v.resample_hidden(&format!("COPY-STONE-COMMIT{w}")).unwrap();
			let mut fronts = v.areas.playing_cards().filter(|c| c.is_stone()).map(|c| (c.suit,c.rank,c.front_shown)).collect::<Vec<_>>();
			fronts.sort(); fronts
		});
		assert_eq!(sampled[0],sampled[1], "same public commit, sample {w}");
	}
}

#[cfg(test)]
#[test]
fn a_publicly_witnessed_visible_stone_death_keeps_its_front() {
	use crate::{card::{CardMask, Consumable}, data::{Back, Tarot}, inject::Inject, Stake};
	use crate::actions::Action;
	let mut g = Game::new_run("COPY-KNOWN-STONE", Back::Red, Stake::White);
	g.step_observed(Action::SelectBlind).unwrap();
	let (target,source) = (0,1);
	let src = g.areas.hand.cards[source];
	assert!(!src.core.face_down);
	let mut mask = CardMask::default(); mask.insert(source);
	g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Tower), edition: None });
	g.step_observed(Action::UseConsumable { index: 0, targets: mask }).unwrap();
	assert!(g.areas.hand.cards[source].front_shown);
	mask.insert(target);
	g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Death), edition: None });
	g.step_observed(Action::UseConsumable { index: 0, targets: mask }).unwrap();
	let c = &g.areas.hand.cards[target];
	assert!(c.is_stone() && c.front_shown && !c.core.face_down);
	assert_eq!((c.suit,c.rank),(src.suit,src.rank));
	for w in 0..8 {
		let mut v = g.clone(); v.resample_hidden(&format!("COPY-KNOWN-STONE-{w}")).unwrap();
		let c = &v.areas.hand.cards[target];
		assert_eq!((c.suit,c.rank,c.front_shown),(src.suit,src.rank,true));
	}
}

#[cfg(test)]
#[test]
fn a_concealed_stone_cryptid_and_dna_do_not_disclose_front() {
	use crate::{card::{CardMask, Consumable}, data::{Joker, Spectral}, inject::Inject};
	use crate::actions::Action;
	let (roots,_,source) = concealed_stone_copy_pair();
	for dna in [false,true] {
		let mut worlds = roots.clone();
		let mut one = CardMask::default(); one.insert(source);
		for g in &mut worlds {
			let prior = g.areas.playing_cards().map(|c| c.core.id).collect::<std::collections::BTreeSet<_>>();
			if dna {
				g.inject(Inject::joker(Joker::Dna));
				g.blind.chips = 1e9;
				g.step_observed(Action::Play(one)).unwrap();
			} else {
				g.inject(Inject::Consumable { card: Consumable::Spectral(Spectral::Cryptid), edition: None });
				g.step_observed(Action::UseConsumable { index: 0, targets: one }).unwrap();
			}
			let made = g.areas.playing_cards().filter(|c| !prior.contains(&c.core.id)).collect::<Vec<_>>();
			assert_eq!(made.len(), if dna { 1 } else { 2 });
			assert!(made.iter().all(|c| c.is_stone() && !c.front_shown), "public copy does not reveal the latent Stone front");
		}
		for w in 0..8 {
			let sampled = worlds.each_ref().map(|g| {
				let mut v = g.clone(); v.resample_hidden(&format!("COPY-MADE-CHECK{w}")).unwrap();
				let mut fronts = v.areas.playing_cards().filter(|c| c.is_stone()).map(|c| (c.suit,c.rank,c.front_shown)).collect::<Vec<_>>();
				fronts.sort(); fronts
			});
			assert_eq!(sampled[0],sampled[1], "DNA={dna}, sample={w}");
		}
	}
}
