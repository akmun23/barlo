//! The declared law over whole histories of rounds, against a brute force
//! that has its own rules of the events, of what a sort orders by and of the
//! random order of look-alikes.
//!
//! Each round starts from the cards as they then are: every card shows what it
//! is, save a Stone card whose front was never seen. The brute force takes
//! every front of those, hands a distinct card to each draw in every way,
//! replays the log, and weighs a deal by the share of the orders of its cards
//! that agree with what the sorts showed of look-alikes. The truth sorts by
//! the game's own [`PlayingCard::nominal`], which also breaks ties by the suit
//! a card was dealt and by its age.
//!
//! What must hold, at the level of the faces: the truth is never ruled out;
//! the count's marginals are those of the brute force; every world it deals is
//! one of the brute force's; and with nothing face down each place is certain.
//!
//! The declared law has one limit against the game. It gives look-alikes one
//! random order for the round, but where births lie far apart a rank sort
//! orders them by birth and a suit sort by the dealt suit. A round that showed
//! both is then refused as impossible. Such a history passes here only if its
//! births are far apart and it is possible with either kind of sort left out.
//! `CUT_HISTORIES=first:count` runs others; `CUT_SIZE` and `CUT_DRAWS` set the
//! deck and hand. Half of the histories space the births so far apart that a
//! birth outweighs a dealt suit in a rank sort, as in the game only cards made
//! thousands of ids apart do.

use std::collections::{BTreeMap, BTreeSet};
use std::env;

use super::history::{Change, Event, Occ, PublicLog, Seen};
use super::solver::{Solution, SolveError};
use crate::card::{CardFace, HandSort, PlayingCard};
use crate::data::{Enhancement, Rank, Suit};
use crate::num;
use crate::rng::{Xorshift, splitmix64};

/// The fronts a Stone of these histories starts with: Sun or World makes one
/// the other.
const FRONTS: [(Suit, Rank); 2] = [(Suit::Spades, Rank::King), (Suit::Hearts, Rank::King)];

type Cards = BTreeMap<u32, PlayingCard>;
type Marginals = BTreeMap<Occ, BTreeMap<CardFace, f64>>;

/// A card as a world is judged: its face and the pips a Stone card hides.
type Look = (CardFace, Suit, Rank);

/// The cards of the names and the cards left in the deck.
type End = (Vec<(Occ, Look)>, Vec<Look>);

fn look(c: &PlayingCard) -> Look {
	(CardFace::of(c), c.suit, c.rank)
}

fn end<'a>(
	drawn: impl Iterator<Item = (Occ, &'a PlayingCard)>,
	left: impl Iterator<Item = &'a PlayingCard>,
) -> End {
	let drawn = drawn.map(|(o, c)| (o, look(c))).collect();
	let mut left: Vec<Look> = left.map(look).collect();
	left.sort_unstable();
	(drawn, left)
}

/// Independent ordinal comparator of a candidate front, not the physical
/// hidden card. Stones come last and reverse suits in both sorts; rank
/// breaks their internal suit tie. Other cards use the ordinary sort.
fn shown(c: &PlayingCard, sort: HandSort) -> (usize, usize) {
	let suit = match c.suit {
		Suit::Spades => 4,
		Suit::Hearts => 3,
		Suit::Clubs => 2,
		Suit::Diamonds => 1,
	};
	let rank = 1 + c.rank.index();
	if c.is_stone() {
		return (0, (4 - suit) * 16 + rank);
	}
	match sort {
		HandSort::Suit => (suit, rank),
		HandSort::Rank => (rank, suit),
	}
}

/// Whether a change may give a card other pips.
fn moves_pips(change: Change) -> bool {
	matches!(
		change,
		Change::Strength | Change::Suit(_) | Change::Rank(_) | Change::Copy(_)
	)
}

/// The face `to` takes from `from`: everything a face says, the card staying
/// itself.
fn copy_face(to: &mut PlayingCard, from: &PlayingCard) {
	(to.suit, to.rank) = (from.suit, from.rank);
	to.enhancement = from.enhancement;
	to.core.edition = from.core.edition;
	to.seal = from.seal;
	to.perma_bonus = from.perma_bonus;
}

fn changed(c: &mut PlayingCard, map: Change, source: Option<PlayingCard>) {
	match map {
		Change::Suit(Some(s)) => c.suit = s,
		Change::Rank(Some(r)) => c.rank = r,
		Change::Strength => c.rank = c.rank.raised(),
		Change::Enhance(e) => c.enhancement = e,
		Change::Copy(_) => copy_face(c, &source.expect("a source")),
		_ => unreachable!("the histories use no other change"),
	}
}

/// Adds how a face-down card's appearance changed to `moved`.
fn moved_by(moved: &mut BTreeMap<CardFace, i32>, before: CardFace, after: Option<CardFace>) {
	if after != Some(before) {
		*moved.entry(before).or_insert(0) -= 1;
		if let Some(after) = after {
			*moved.entry(after).or_insert(0) += 1;
		}
	}
}

/// One way a round can have gone.
#[derive(Clone)]
struct Way {
	/// The cards that are there, as they are now.
	cards: Cards,
	/// Each card as it was when it came into the round.
	first: Cards,
	/// The card each name was given.
	held: BTreeMap<Occ, u32>,
	gone: Cards,
	/// The names an effect that may move pips has touched.
	hit: BTreeSet<Occ>,
	/// The first of each pair lay above its look-alike at a counted sort.
	above: BTreeSet<(u32, u32)>,
	/// A pair of equal keys whose order did not count.
	dropped: bool,
	weight: f64,
}

impl Way {
	fn card(&self, occ: Occ) -> PlayingCard {
		let id = self.held[&occ];
		*self.cards.get(&id).unwrap_or_else(|| &self.gone[&id])
	}

	/// Whether the sort that laid `a` above `b` could have, and what it says of
	/// the order of look-alikes.
	fn sorted(&mut self, sort: HandSort, a: Occ, b: Occ) -> bool {
		let (x, y) = (self.card(a), self.card(b));
		let (high, low) = (shown(&x, sort), shown(&y, sort));
		if high == low {
			let plain = |occ: Occ, c: &PlayingCard| {
				!self.hit.contains(&occ) && shown(c, sort) == shown(&self.first[&c.core.id], sort)
			};
			if plain(a, &x) && plain(b, &y) {
				self.above.insert((x.core.id, y.core.id));
			} else {
				self.dropped = true;
			}
		}
		high >= low
	}
}

/// The share of the orders of the cards of `above` that agree with it.
fn share(above: &BTreeSet<(u32, u32)>) -> f64 {
	fn of(left: &BTreeSet<u32>, above: &BTreeSet<(u32, u32)>) -> f64 {
		if left.is_empty() {
			return 1.0;
		}
		let top = |c: &u32| !above.iter().any(|(a, b)| b == c && left.contains(a));
		let mut total = 0.0;
		for &c in left.iter().filter(|c| top(c)) {
			let mut rest = left.clone();
			rest.remove(&c);
			total += of(&rest, above);
		}
		total / num::float(left.len())
	}
	of(&above.iter().flat_map(|&(a, b)| [a, b]).collect(), above)
}

fn replay(mut way: Way, events: &[Event], out: &mut dyn FnMut(Way)) {
	let Some((event, rest)) = events.split_first() else {
		way.weight *= share(&way.above);
		if way.weight > 0.0 {
			out(way);
		}
		return;
	};
	match event {
		Event::Draw(occ) => {
			let free: Vec<u32> = way
				.cards
				.keys()
				.filter(|id| way.held.values().all(|h| h != *id))
				.copied()
				.collect();
			for &id in &free {
				let mut next = way.clone();
				next.held.insert(*occ, id);
				next.weight /= num::float(free.len());
				replay(next, rest, out);
			}
		}
		Event::Seen(occ, seen) => {
			let c = way.card(*occ);
			let fits = match *seen {
				Seen::Face(face) => CardFace::of(&c) == face,
				Seen::FaceCard(yes) => (!c.is_stone() && c.rank.is_face()) == yes,
				Seen::Edition(yes) => c.core.edition.is_some() == yes,
			};
			if fits {
				replay(way, rest, out);
			}
		}
		Event::Sort(sort, hand) => {
			if hand.windows(2).all(|p| way.sorted(*sort, p[0], p[1])) {
				replay(way, rest, out);
			}
		}
		Event::Effect {
			change,
			targets,
			delta,
		} => effect(&way, (*change, targets, delta), rest, out),
		Event::Create {
			occ,
			from,
			face,
			id,
			birth,
		} => {
			let source = way.card(from.expect("the histories only copy"));
			if CardFace::of(&source) != *face {
				return;
			}
			let mut c = PlayingCard::new(*id, source.suit, source.rank);
			copy_face(&mut c, &source);
			c.orig_suit = c.suit;
			c.hypothetical_ui_key = Some(f64::from_bits(*birth));
			way.cards.insert(*id, c);
			way.first.insert(*id, c);
			way.held.insert(*occ, *id);
			replay(way, rest, out);
		}
		Event::Add { .. } => unreachable!("the histories add no card to the deck"),
	}
}

/// An effect's change, its targets with whether each lay face down, and how the
/// faces of those moved.
type Effect<'a> = (Change, &'a [(Occ, bool)], &'a [(CardFace, i32)]);

/// An effect, once for every roll it may have had, kept where the faces of the
/// face-down targets moved as the log says.
fn effect(
	way: &Way, (change, targets, delta): Effect<'_>, rest: &[Event], out: &mut dyn FnMut(Way),
) {
	let maps: Vec<Change> = match change {
		Change::Suit(None) => Suit::ALL.map(|s| Change::Suit(Some(s))).to_vec(),
		Change::Rank(None) => Rank::ALL.map(|r| Change::Rank(Some(r))).to_vec(),
		map => vec![map],
	};
	for &map in &maps {
		let mut next = way.clone();
		next.weight /= num::float(maps.len());
		let mut moved = BTreeMap::new();
		for &(occ, down) in targets {
			let mut c = next.card(occ);
			let id = next.held[&occ];
			let before = CardFace::of(&c);
			let after = if map == Change::Destroy {
				next.cards.remove(&id);
				next.gone.insert(id, c);
				None
			} else {
				let source = match map {
					Change::Copy(source) => Some(way.card(source)),
					_ => None,
				};
				changed(&mut c, map, source);
				next.cards.insert(id, c);
				Some(CardFace::of(&c))
			};
			if moves_pips(map) {
				next.hit.insert(occ);
			}
			if down {
				moved_by(&mut moved, before, after);
			}
		}
		moved.retain(|_, n| *n != 0);
		if moved == delta.iter().copied().collect() {
			replay(next, rest, out);
		}
	}
}

/// The brute force's law of a log.
#[derive(Default)]
struct Law {
	ends: BTreeSet<End>,
	marginals: Marginals,
	total: f64,
	/// Some deal weighed the order of look-alikes, or left one out.
	weighed: bool,
	dropped: bool,
}

fn brute(deck: &[PlayingCard], log: &PublicLog) -> Law {
	// Every choice of the hidden fronts, all equally likely.
	let mut decks: Vec<(Vec<PlayingCard>, f64)> = vec![(Vec::new(), 1.0)];
	for &c in deck {
		let fronts: Vec<(Suit, Rank)> = if c.latent == 0 {
			vec![(c.suit, c.rank)]
		} else {
			(0..52)
				.filter(|&b| c.latent & (1 << b) != 0)
				.map(|b| (Suit::ALL[b / 13], Rank::ALL[b % 13]))
				.collect()
		};
		let mut next = Vec::new();
		for (cards, weight) in &decks {
			for &(suit, rank) in &fronts {
				let mut x = c.with_latent(0);
				(x.suit, x.rank) = (suit, rank);
				let mut cards = cards.clone();
				cards.push(x);
				next.push((cards, weight / num::float(fronts.len())));
			}
		}
		decks = next;
	}
	let mut law = Law::default();
	for (cards, weight) in decks {
		let cards: Cards = cards.into_iter().map(|c| (c.core.id, c)).collect();
		let way = Way {
			first: cards.clone(),
			cards,
			held: BTreeMap::new(),
			gone: Cards::new(),
			hit: BTreeSet::new(),
			above: BTreeSet::new(),
			dropped: false,
			weight,
		};
		replay(way, &log.events, &mut |way| {
			law.total += way.weight;
			law.weighed |= !way.above.is_empty();
			law.dropped |= way.dropped;
			for &occ in way.held.keys() {
				let face = CardFace::of(&way.card(occ));
				*law.marginals
					.entry(occ)
					.or_default()
					.entry(face)
					.or_insert(0.0) += way.weight;
			}
			let drawn: Vec<(Occ, PlayingCard)> =
				way.held.keys().map(|&o| (o, way.card(o))).collect();
			let left = way
				.cards
				.iter()
				.filter(|(id, _)| way.held.values().all(|h| h != *id))
				.map(|x| x.1);
			law.ends
				.insert(end(drawn.iter().map(|x| (x.0, &x.1)), left));
		});
	}
	for faces in law.marginals.values_mut() {
		for p in faces.values_mut() {
			*p /= law.total;
		}
	}
	law
}

/// The largest difference of one face's probability at one place.
fn apart(a: &Marginals, b: &Marginals) -> f64 {
	let none = BTreeMap::new();
	let mut most: f64 = 0.0;
	for occ in a.keys().chain(b.keys()) {
		let (x, y) = (a.get(occ).unwrap_or(&none), b.get(occ).unwrap_or(&none));
		for f in x.keys().chain(y.keys()) {
			most = most.max((x.get(f).unwrap_or(&0.0) - y.get(f).unwrap_or(&0.0)).abs());
		}
	}
	most
}

/// Whether the log is possible without the sorts of `left_out`.
fn possible_without(deck: &[PlayingCard], log: &PublicLog, left_out: HandSort) -> bool {
	let events = (log.events.iter())
		.filter(|e| !matches!(e, Event::Sort(sort, _) if *sort == left_out))
		.cloned()
		.collect();
	brute(deck, &PublicLog { events }).total > 0.0
}

/// One history: the true cards and the log of each round.
struct Table {
	rng: Xorshift,
	cards: Cards,
	next_id: u32,
	/// The Stone cards whose front the player has seen.
	known: BTreeSet<u32>,
	/// Whether the births are far apart.
	wide: bool,
	/// The card of each name still in hand, as the round left it.
	drawn: BTreeMap<Occ, PlayingCard>,
	/// Draws that lay face down, effects that touched such a card, cards
	/// destroyed and cards made, in the last round.
	down: usize,
	concealed: usize,
	destroyed: usize,
	made: usize,
}

impl Table {
	fn pick(&mut self, n: usize) -> usize {
		num::pick(self.rng.next_u64(), n)
	}

	/// A card's birth, the later made the smaller.
	fn born(&self, c: &PlayingCard) -> f64 {
		match (self.wide, c.core.id) {
			(false, _) => c.unique_val(),
			(true, id @ 1..=8) => 0.99 - 0.12 * f64::from(id - 1),
			(true, id) => 0.1 / f64::from(id),
		}
	}

	fn new(seed: u64, size: u32, stones: bool) -> Table {
		let mut t = Table {
			rng: Xorshift::new(splitmix64(seed)),
			cards: Cards::new(),
			next_id: size + 1,
			known: BTreeSet::new(),
			wide: seed / 2 % 2 == 1,
			drawn: BTreeMap::new(),
			down: 0,
			concealed: 0,
			destroyed: 0,
			made: 0,
		};
		let hidden_stones = if stones {
			2 + u32::from(t.pick(3) == 0)
		} else {
			0
		};
		for id in 1..=size {
			let suit = [Suit::Spades, Suit::Hearts][t.pick(2)];
			let rank = [Rank::Jack, Rank::Queen][t.pick(2)];
			let mut c = PlayingCard::new(id, suit, rank);
			c.hypothetical_ui_key = Some(t.born(&c));
			if t.pick(5) == 0 {
				c.enhancement = Enhancement::Bonus;
			}
			if id <= hidden_stones {
				c.enhancement = Enhancement::Stone;
				(c.suit, c.rank) = FRONTS[t.pick(2)];
				c.orig_suit = c.suit;
			}
			t.cards.insert(id, c);
		}
		t
	}

	/// The deck a round starts with, as the player knows it. A hidden front is
	/// one of [`FRONTS`] or the true one, which a roll may have made another.
	fn deck(&self) -> Vec<PlayingCard> {
		let bit = |(s, r): (Suit, Rank)| 1_u64 << (s.index() * 13 + r.index());
		self.cards
			.values()
			.map(|&c| {
				let mut c = c;
				if c.is_stone() && !self.known.contains(&c.core.id) {
					let fronts = FRONTS
						.iter()
						.fold(bit((c.suit, c.rank)), |m, &f| m | bit(f));
					(c.suit, c.rank) = FRONTS[0];
					c.orig_suit = c.suit;
					c.latent = fronts;
				}
				c
			})
			.collect()
	}

	/// A round: draws, then sorts and consumables on what was drawn.
	fn round(&mut self, draws: usize) -> PublicLog {
		let mut events = Vec::new();
		(self.concealed, self.destroyed, self.made, self.down) = (0, 0, 0, 0);
		let mut ids: Vec<u32> = self.cards.keys().copied().collect();
		for i in (1..ids.len()).rev() {
			let j = self.pick(i + 1);
			ids.swap(i, j);
		}
		let mut hand: Vec<(Occ, u32, bool)> = Vec::new();
		let mut occ: Occ = 0;
		let all_up = self.pick(5) == 0;
		for &id in ids.iter().take(draws) {
			occ += 1;
			let down = !all_up && self.pick(3) != 0;
			self.down += usize::from(down);
			events.push(Event::Draw(occ));
			if !down {
				events.push(Event::Seen(occ, Seen::Face(CardFace::of(&self.cards[&id]))));
				// A Stone card shows no front.
			}
			hand.push((occ, id, down));
		}
		for _ in 0..5 {
			if hand.is_empty() {
				break;
			}
			if self.pick(2) == 0 {
				let sort = [HandSort::Rank, HandSort::Suit][self.pick(2)];
				let cards = &self.cards;
				hand.sort_by(|a, b| {
					cards[&b.1]
						.nominal(sort)
						.total_cmp(&cards[&a.1].nominal(sort))
				});
				events.push(Event::Sort(sort, hand.iter().map(|h| h.0).collect()));
			} else {
				self.consume(&mut events, &mut hand, &mut occ);
			}
		}
		self.drawn = hand.iter().map(|h| (h.0, self.cards[&h.1])).collect();
		PublicLog { events }
	}

	/// A front is seen where a card in view turns to Stone, and lost where pips
	/// change out of sight.
	fn see_front(
		&mut self, (id, down): (u32, bool), map: Change, was_stone: bool, source: Option<u32>,
	) {
		match map {
			Change::Enhance(Enhancement::Stone) if was_stone => {}
			Change::Enhance(Enhancement::Stone) if !down => {
				self.known.insert(id);
			}
			Change::Copy(_) if !down && source.is_some_and(|x| self.known.contains(&x)) => {
				self.known.insert(id);
			}
			Change::Enhance(Enhancement::Stone) | Change::Copy(_) => {
				self.known.remove(&id);
			}
			Change::Enhance(_) => {}
			_ if down => {
				self.known.remove(&id);
			}
			_ => {}
		}
	}

	fn consume(
		&mut self, events: &mut Vec<Event>, hand: &mut Vec<(Occ, u32, bool)>, occ: &mut Occ,
	) {
		let at = self.pick(hand.len());
		let other = (at + 1) % hand.len();
		let kind = self.pick(16);
		if kind == 0 && self.cards.len() < 8 {
			// A copy of one card of the hand.
			let (from, id, _) = hand[at];
			let c = self.cards[&id];
			let (new, made) = (*occ + 1, self.next_id);
			(*occ, self.next_id) = (new, made + 1);
			let mut copy = PlayingCard::new(made, c.suit, c.rank);
			copy_face(&mut copy, &c);
			copy.orig_suit = copy.suit;
			copy.hypothetical_ui_key = Some(self.born(&copy));
			events.push(Event::Create {
				occ: new,
				from: Some(from),
				face: CardFace::of(&c),
				id: made,
				birth: self.born(&copy).to_bits(),
			});
			if self.known.contains(&id) {
				self.known.insert(made);
			}
			self.made += 1;
			self.cards.insert(made, copy);
			hand.push((new, made, false));
			return;
		}
		let some: Vec<usize> = if other != at && self.pick(2) == 0 {
			vec![at, other]
		} else {
			vec![at]
		};
		let all: Vec<usize> = (0..hand.len()).collect();
		let suit = Suit::ALL[self.pick(4)];
		let rank = [Rank::Jack, Rank::Queen, Rank::King][self.pick(3)];
		let plain = |change: Change, targets: Vec<usize>| (change, change, targets);
		let (change, map, targets) = match kind {
			// Star, Sun, World.
			1 => plain(Change::Suit(Some(Suit::Diamonds)), some),
			2 => plain(Change::Suit(Some(Suit::Hearts)), some),
			3 => plain(Change::Suit(Some(Suit::Spades)), some),
			// Sigil and Ouija turn the whole hand.
			4 => (Change::Suit(None), Change::Suit(Some(suit)), all),
			5 => (Change::Rank(None), Change::Rank(Some(rank)), all),
			6..=8 => plain(Change::Strength, some),
			9 => plain(Change::Destroy, some),
			10 | 11 if other != at => plain(Change::Copy(hand[other].0), vec![at]),
			// Tower, and Empress on what may be Stones.
			12 | 13 => plain(Change::Enhance(Enhancement::Stone), vec![at]),
			14 | 15 => plain(Change::Enhance(Enhancement::Mult), some),
			_ => return,
		};
		let source = match map {
			Change::Copy(o) => hand.iter().find(|h| h.0 == o).map(|h| h.1),
			_ => None,
		};
		let from = source.map(|id| self.cards[&id]);
		let mut delta = BTreeMap::new();
		let mut gone = Vec::new();
		for &i in &targets {
			let (_, id, down) = hand[i];
			let mut c = self.cards[&id];
			let before = CardFace::of(&c);
			let was_stone = c.is_stone();
			let after = if map == Change::Destroy {
				self.cards.remove(&id);
				gone.push(id);
				self.destroyed += 1;
				None
			} else {
				changed(&mut c, map, from);
				self.cards.insert(id, c);
				self.see_front((id, down), map, was_stone, source);
				Some(CardFace::of(&c))
			};
			if down {
				self.concealed += 1;
				moved_by(&mut delta, before, after);
			}
		}
		delta.retain(|_, n| *n != 0);
		events.push(Event::Effect {
			change,
			targets: targets.iter().map(|&i| (hand[i].0, hand[i].2)).collect(),
			delta: delta.into_iter().collect(),
		});
		for &i in &targets {
			let (o, id, down) = hand[i];
			if !down && map != Change::Destroy {
				events.push(Event::Seen(o, Seen::Face(CardFace::of(&self.cards[&id]))));
			}
		}
		hand.retain(|h| !gone.contains(&h.1));
	}
}

/// What the rounds of a run met, so that none passes for want of cases.
#[derive(Default)]
struct Figures {
	rounds: usize,
	all_up: usize,
	worlds: usize,
	/// Places the law leaves open.
	open: usize,
	/// Rounds where the order of look-alikes weighed, and where one did not
	/// count.
	weighed: usize,
	dropped: usize,
	concealed: usize,
	destroyed: usize,
	made: usize,
	stones: usize,
	/// The truth ruled out, and of those the rounds that fell to the limit of
	/// the declared law the module names.
	no_truth: Vec<String>,
	two_orders: usize,
	differ: Vec<String>,
	off_world: Vec<String>,
	limits: Vec<String>,
}

/// The rounds of a history.
fn history(seed: u64, size: u32, draws: usize, figures: &mut Figures) {
	let mut table = Table::new(seed, size, seed % 2 == 1);
	let mut told = format!("history {seed} size {size} draws {draws}");
	for round in 0..3u64 {
		let deck = table.deck();
		let log = table.round(draws);
		told = format!(
			"{told}\n    round {round}: deck {deck:?}\n      {:?}",
			log.events
		);
		figures.rounds += 1;
		figures.all_up += usize::from(table.down == 0);
		figures.concealed += table.concealed;
		figures.destroyed += table.destroyed;
		figures.made += table.made;
		figures.stones += usize::from(deck.iter().any(|c| c.latent != 0));
		let mut rng = Xorshift::new(splitmix64(seed ^ (round << 32)));

		// The true faces of all that is in hand are still possible together.
		let mut shown = log.clone();
		for (occ, c) in &table.drawn {
			shown
				.events
				.push(Event::Seen(*occ, Seen::Face(CardFace::of(c))));
		}
		let listed = brute(&deck, &shown);
		let counted = Solution::of(&deck, &shown).and_then(|mut x| x.sample(&mut rng));
		match (listed.total > 0.0, counted) {
			(true, Ok(_)) => {}
			(false, Err(SolveError::Impossible)) => {
				if table.wide
					&& possible_without(&deck, &shown, HandSort::Rank)
					&& possible_without(&deck, &shown, HandSort::Suit)
				{
					figures.two_orders += 1;
				} else {
					figures.no_truth.push(told);
				}
				return;
			}
			(lists, x) => {
				figures
					.differ
					.push(format!("truth: brute {lists}, count {x:?}: {told}"));
				return;
			}
		}

		let law = brute(&deck, &log);
		let mut solution = match Solution::of(&deck, &log) {
			Ok(x) => x,
			Err(e) => {
				figures.limits.push(format!("{e:?}: {told}"));
				return;
			}
		};
		let marginals = match solution.marginals() {
			Ok(x) => x,
			Err(e) => {
				figures.limits.push(format!("{e:?}: {told}"));
				return;
			}
		};
		figures.weighed += usize::from(law.weighed);
		figures.dropped += usize::from(law.dropped);
		figures.open += law
			.marginals
			.values()
			.filter(|faces| faces.values().filter(|&&p| p > 1e-9).count() > 1)
			.count();
		let off = apart(&marginals, &law.marginals);
		if off > 1e-9 {
			figures.differ.push(format!(
				"by {off}: count {marginals:?} brute {:?}: {told}",
				law.marginals
			));
		}
		if table.down == 0 {
			for (occ, c) in &table.drawn {
				let p = marginals[occ].get(&CardFace::of(c)).copied().unwrap_or(0.0);
				if (p - 1.0).abs() > 1e-9 {
					figures
						.differ
						.push(format!("all in view, {occ} is {p}: {told}"));
				}
			}
		}
		for _ in 0..40 {
			let world = match solution.sample(&mut rng) {
				Ok(world) => world,
				Err(e) => {
					figures.limits.push(format!("{e:?}: {told}"));
					return;
				}
			};
			figures.worlds += 1;
			let dealt = end(world.drawn.iter().map(|(&o, c)| (o, c)), world.left.iter());
			if !law.ends.contains(&dealt) {
				figures.off_world.push(format!("{dealt:?}: {told}"));
				break;
			}
		}
	}
}

fn var(name: &str, fallback: u64) -> u64 {
	env::var(name)
		.ok()
		.map_or(fallback, |x| x.parse().expect("a number"))
}

#[test]
fn histories_of_rounds_match_brute_force_and_keep_the_truth() {
	let range = env::var("CUT_HISTORIES").ok().map(|x| {
		let (first, count) = x.split_once(':').expect("first:count");
		(
			first.parse::<u64>().expect("a history"),
			count.parse::<u64>().expect("a count"),
		)
	});
	let (first, count) = range.unwrap_or((0, 200));
	let size = u32::try_from(var("CUT_SIZE", 5)).expect("a size");
	let draws = usize::try_from(var("CUT_DRAWS", 3)).expect("a hand");
	let mut f = Figures::default();
	for seed in first..first + count {
		history(seed, size, draws, &mut f);
	}
	let met = [
		("rounds with all in view", f.all_up),
		("rounds with hidden fronts", f.stones),
		("rounds that weighed an order", f.weighed),
		("rounds that left an order out", f.dropped),
		("places left open", f.open),
		("effects out of sight", f.concealed),
		("cards destroyed", f.destroyed),
		("cards made", f.made),
	];
	println!("{} rounds, {} worlds, {met:?}", f.rounds, f.worlds);
	println!(
		"truth ruled out: {}, besides {} by two orders of look-alikes; {} differ, {} worlds off, {} limits",
		f.no_truth.len(),
		f.two_orders,
		f.differ.len(),
		f.off_world.len(),
		f.limits.len()
	);
	let failures = [&f.no_truth, &f.differ, &f.off_world, &f.limits];
	for x in failures {
		if let Some(shortest) = x.iter().min_by_key(|x| x.len()) {
			println!("{shortest}");
		}
	}
	assert!(
		range.is_some() || met.iter().all(|x| x.1 > 0),
		"cases are missing"
	);
	assert!(failures.iter().all(|x| x.is_empty()), "see above");
}

fn plain(id: u32, suit: Suit, rank: Rank) -> PlayingCard {
	let mut c = PlayingCard::new(id, suit, rank);
	c.hypothetical_ui_key = Some(c.unique_val());
	c
}

/// The odds at `occ` of `card`'s face, which the count and brute force agree on.
fn odds(deck: &[PlayingCard], events: &[Event], occ: Occ, card: &PlayingCard) -> Option<f64> {
	let log = PublicLog {
		events: events.to_vec(),
	};
	let law = brute(deck, &log);
	let counted = Solution::of(deck, &log).and_then(|mut x| x.marginals());
	if law.total == 0.0 {
		assert!(
			matches!(counted, Err(SolveError::Impossible)),
			"the count says {counted:?}: {events:?}"
		);
		return None;
	}
	let counted = counted.expect("a law");
	assert!(apart(&counted, &law.marginals) < 1e-9, "{counted:?}");
	Some(
		counted[&occ]
			.get(&CardFace::of(card))
			.copied()
			.unwrap_or(0.0),
	)
}

#[test]
fn cases_worked_by_hand() {
	use Event::{Draw, Seen as Shown, Sort};
	let by_rank = |x: &[Occ]| Sort(HandSort::Rank, x.to_vec());
	let seven = plain(1, Suit::Spades, Rank::Seven);
	let two = plain(3, Suit::Spades, Rank::Two);
	let deck = [seven, plain(2, Suit::Spades, Rank::Seven), two];
	// Two draws of two Sevens and a Two, the first kept above the second by a
	// rank sort: the Sevens lie so in one order of two, and the Two is below a
	// Seven for certain. Four ordered deals weigh 1/2, 1/2, 1 and 1.
	let sorted = vec![Draw(1), Draw(2), by_rank(&[1, 2])];
	let p = odds(&deck, &sorted, 2, &two).expect("possible");
	assert!((p - 2.0 / 3.0).abs() < 1e-9, "{p}");
	// A sort that turned the Sevens round would contradict the order.
	let both = vec![
		Draw(1),
		Draw(2),
		Shown(1, Seen::Face(CardFace::of(&seven))),
		Shown(2, Seen::Face(CardFace::of(&seven))),
		by_rank(&[1, 2]),
		by_rank(&[2, 1]),
	];
	assert_eq!(odds(&deck, &both, 1, &seven), None);
	// A card made this round lies with its like in random order too.
	let copy = |second: &[Occ]| {
		vec![
			Draw(1),
			Shown(1, Seen::Face(CardFace::of(&seven))),
			Event::Create {
				occ: 2,
				from: Some(1),
				face: CardFace::of(&seven),
				id: 9,
				birth: plain(9, Suit::Spades, Rank::Seven).unique_val().to_bits(),
			},
			by_rank(second),
		]
	};
	for second in [[1, 2], [2, 1]] {
		assert_eq!(odds(&deck, &copy(&second), 1, &seven), Some(1.0));
	}
	// Once Strength hit one Seven it is an Eight and sorts first; what the
	// Sevens showed before stays counted and what shows of the Eight does not
	// bind the order.
	let eight = plain(1, Suit::Spades, Rank::Eight);
	let raise = Event::Effect {
		change: Change::Strength,
		targets: vec![(2, true)],
		delta: {
			let mut d = vec![(CardFace::of(&seven), -1), (CardFace::of(&eight), 1)];
			d.sort_unstable();
			d
		},
	};
	let raised = vec![Draw(1), Draw(2), by_rank(&[1, 2]), raise, by_rank(&[2, 1])];
	let p = odds(&deck, &raised, 2, &eight).expect("possible");
	assert!((p - 1.0).abs() < 1e-9, "{p}");
}
