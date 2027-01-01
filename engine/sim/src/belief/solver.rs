//! The law of the cards the player has not seen, within a round.
//!
//! This is a declared simplification, not the exact history of a run. Every
//! reshuffle starts afresh: the cards of the deck are known by what shows of
//! them and lie uniformly shuffled, and a Stone card may hide any front. What
//! a round showed of which look-alike is which, or of what a Stone card
//! hides, is not carried over unless its front was publicly known.
//!
//! Given that deck and the [`PublicLog`] of the round, every way to hand a
//! distinct card to each draw that reproduces the log is equally likely, save
//! that cards a sort cannot tell apart by their comparator (the same pips, including
//! hypothesized Stone fronts) lie in one random order, fixed for the round. This counts the
//! worlds exactly and draws from them:
//!
//! 1. An effect shows how the appearances the deck view lists changed. A
//!    branch is taken for every split of that change over the targets. A
//!    target that shows no change is one of the cards the map leaves alike.
//! 2. In a branch each draw takes some set of cards, and each sort says that
//!    neighbours in the hand compare one way by what shows of them.
//! 3. The cards are walked from the highest to the lowest in rank order, and
//!    the draws that take them are counted by dynamic programming. A branch is
//!    split by suit where a suit sort would run against that walk.
//! 4. Cards that show the same make one level of the walk. After its last
//!    card the draws that took its cards weigh the chance that one random
//!    order of the cards lies as the sorts showed. An order is not counted if
//!    an effect had changed what shows of one of the two, or could have given
//!    it other pips.
//!
//! Where nothing is face down and no Stone front matters this is the exact law
//! of the faces. Too many cases is an error that says how many.
//!
//! Also left out: an order that is not counted can still say something (which
//! of two hidden cards went up by Strength under one that stayed above them),
//! and a dealt world lays only the hand as seen. The order seen between two
//! look-alikes of which one has left the hand, or between a Stone card whose
//! front was seen and one whose front is dealt, binds the count but not which
//! identity the world hands out. Known and hypothesized Stone fronts use the
//! actual opposite-suit comparator. A homogeneous unobserved class uses the
//! exchangeability quotient: its order graph conditions IID sampled fronts.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::rc::Rc;

use super::Limit;
use super::history::{Change, Event, Occ, PublicLog, Seen, hide_stone};
use crate::card::{CardFace, HandSort, PlayingCard};
use crate::data::{Edition, Enhancement, Rank, Seal, Suit};
use crate::num;
use crate::rng::Xorshift;

/// The most cases a log may split into.
const MOST_BRANCHES: usize = 1 << 17;
/// The most states one case may be counted through.
const MOST_STATES: usize = 1 << 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SolveError {
	/// No deal of the cards reproduces the log.
	Impossible,
	/// Too large to count: `count` of what `limit` bounds.
	Resource { limit: Limit, count: usize },
	/// The count contradicts itself: a fault in the solver or in the log, and
	/// no law.
	Inconsistent(&'static str),
}

/// A card's face with the pips a Stone card hides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Face {
	suit: usize,
	rank: usize,
	enhancement: usize,
	edition: u8,
	seal: u8,
	bonus: u64,
}

impl Face {
	pub(super) fn of(c: &PlayingCard) -> Face {
		Face {
			suit: c.suit.index(),
			rank: c.rank.index(),
			enhancement: c.enhancement.index(),
			edition: Edition::id(c.core.edition),
			seal: Seal::id(c.seal),
			bonus: c.perma_bonus.to_bits(),
		}
	}

	/// `card` with this face.
	///
	/// A card's `latent` fronts are not part of its face.
	pub(crate) fn on(self, card: &PlayingCard) -> PlayingCard {
		let mut c = *card;
		c.suit = Suit::ALL[self.suit];
		c.rank = Rank::ALL[self.rank];
		c.enhancement = Enhancement::ALL[self.enhancement];
		c.core.edition = Edition::ALL
			.into_iter()
			.find(|&e| Edition::id(Some(e)) == self.edition);
		c.seal = Seal::ALL
			.into_iter()
			.find(|&s| Seal::id(Some(s)) == self.seal);
		c.perma_bonus = f64::from_bits(self.bonus);
		c
	}

	/// The face without its pips.
	fn blind(self) -> Face {
		Face {
			suit: 0,
			rank: 0,
			..self
		}
	}

	fn is_stone(self) -> bool {
		self.enhancement == Enhancement::Stone.index()
	}

	pub(crate) fn appearance(self) -> CardFace {
		CardFace {
			pips: (!self.is_stone()).then(|| (Suit::ALL[self.suit], Rank::ALL[self.rank])),
			enhancement: Enhancement::ALL[self.enhancement],
			edition: Edition::ALL
				.into_iter()
				.find(|&e| Edition::id(Some(e)) == self.edition),
			seal: Seal::ALL
				.into_iter()
				.find(|&s| Seal::id(Some(s)) == self.seal),
			perma_bonus: f64::from_bits(self.bonus),
		}
	}

	pub(super) fn matches(self, seen: Seen) -> bool {
		match seen {
			Seen::Face(f) => self.appearance() == f,
			Seen::FaceCard(yes) => (!self.is_stone() && Rank::ALL[self.rank].is_face()) == yes,
			Seen::Edition(yes) => (self.edition != Edition::id(None)) == yes,
		}
	}

	pub(super) fn changed(self, map: Change) -> Face {
		let mut f = self;
		match map {
			Change::Strength => f.rank = Rank::ALL[f.rank].raised().index(),
			Change::Suit(Some(s)) => f.suit = s.index(),
			Change::Rank(Some(r)) => f.rank = r.index(),
			Change::Enhance(e) => f.enhancement = e.index(),
			Change::Seal(s) => f.seal = Seal::id(Some(s)),
			Change::Edition(Some(e)) => f.edition = Edition::id(Some(e)),
			Change::Bonus(bits) => f.bonus = bits,
			Change::Suit(None)
			| Change::Rank(None)
			| Change::Edition(None)
			| Change::Copy(_)
			| Change::Destroy => {}
		}
		f
	}

	/// What an effect's change makes of the face; `None` if it destroys the
	/// card. `source` is the face a Death copies.
	fn becomes(self, change: Change, source: Option<Face>) -> Option<Face> {
		match change {
			Change::Destroy => None,
			Change::Copy(_) => source,
			map => Some(self.changed(map)),
		}
	}

	/// The face a creation from nothing brings. Only a Stone card hides its
	/// pips, and no effect makes one that is not a copy.
	fn made(face: CardFace) -> Option<Face> {
		let (suit, rank) = face.pips?;
		let mut c = PlayingCard::new(0, suit, rank);
		c.enhancement = face.enhancement;
		c.core.edition = face.edition;
		c.seal = face.seal;
		c.perma_bonus = face.perma_bonus;
		Some(Face::of(&c))
	}

	/// The card a creation of this face brings into play.
	fn created(self, id: u32, birth: u64) -> PlayingCard {
		let mut c = self.on(&PlayingCard::new(0, Suit::ALL[self.suit], Rank::ALL[self.rank]));
		c.core.id = id;
		c.orig_suit = c.suit;
		c.hypothetical_ui_key = Some(f64::from_bits(birth));
		c
	}
}

/// The changes a random effect may have rolled, one of which it then is for
/// every target; any other change is itself.
pub(super) fn rolls(change: Change) -> Vec<Change> {
	match change {
		Change::Suit(None) => Suit::ALL.map(|s| Change::Suit(Some(s))).to_vec(),
		Change::Rank(None) => Rank::ALL.map(|r| Change::Rank(Some(r))).to_vec(),
		// An Aura rolls no Negative.
		Change::Edition(None) => [Edition::Foil, Edition::Holo, Edition::Polychrome]
			.map(|e| Change::Edition(Some(e)))
			.to_vec(),
		map => vec![map],
	}
}

/// A set of cards, by index.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Set(Vec<u64>);

impl Set {
	fn empty(n: usize) -> Set {
		Set(vec![0; n.div_ceil(64).max(1)])
	}

	fn has(&self, i: usize) -> bool {
		self.0[i / 64] & (1 << (i % 64)) != 0
	}

	fn insert(&mut self, i: usize) {
		self.0[i / 64] |= 1 << (i % 64);
	}

	fn remove(&mut self, i: usize) {
		self.0[i / 64] &= !(1 << (i % 64));
	}

	fn len(&self) -> usize {
		self.0.iter().map(|w| w.count_ones() as usize).sum()
	}

	fn iter(&self) -> impl Iterator<Item = usize> {
		self.0.iter().enumerate().flat_map(|(w, &bits)| {
			let mut left = bits;
			std::iter::from_fn(move || {
				(left != 0).then(|| {
					let i = left.trailing_zeros() as usize;
					left &= left - 1;
					w * 64 + i
				})
			})
		})
	}
}

/// The front of each bit of [`PlayingCard::latent`].
pub(super) fn front(bit: usize) -> (Suit, Rank) {
	(Suit::ALL[bit / 13], Rank::ALL[bit % 13])
}

fn fronts(latent: u64) -> impl Iterator<Item = usize> {
	(0..52).filter(move |bit| latent & (1 << bit) != 0)
}

/// The Stone cards whose pips have never shown. The cards of a class show the
/// same and may hide the same fronts, so the player cannot tell them apart:
/// each front of a class is a card of its own in the count, which as many draws
/// can take as the class has cards.
#[derive(Debug, Default)]
struct Latent {
	classes: Vec<Vec<PlayingCard>>,
	/// For each card of the count that is a front, its class.
	of: Vec<Option<usize>>,
}

impl Latent {
	fn class(&self, card: usize) -> Option<usize> {
		self.of.get(card).copied().flatten()
	}

	/// The cards of the count for `deck`.
	fn split(deck: &[PlayingCard]) -> (Vec<PlayingCard>, Latent) {
		let mut cards: Vec<PlayingCard> = deck.iter().filter(|c| c.latent == 0).copied().collect();
		let mut latent = Latent {
			of: vec![None; cards.len()],
			..Latent::default()
		};
		let mut classes: Vec<Vec<PlayingCard>> = Vec::new();
		for &c in deck.iter().filter(|c| c.latent != 0) {
			let alike = |k: &&mut Vec<PlayingCard>| {
				k[0].latent == c.latent && Face::of(&k[0]).blind() == Face::of(&c).blind()
			};
			match classes.iter_mut().find(alike) {
				Some(class) => class.push(c),
				None => classes.push(vec![c]),
			}
		}
		for class in classes {
			latent.add_class(&mut cards, class);
		}
		(cards, latent)
	}

	fn add_class(&mut self, cards: &mut Vec<PlayingCard>, class: Vec<PlayingCard>) {
		for bit in fronts(class[0].latent) {
			let mut c = class[0];
			(c.suit, c.rank) = front(bit);
			c.orig_suit = c.suit;
			cards.push(c);
			self.of.push(Some(self.classes.len()));
		}
		self.classes.push(class);
	}

	/// Puts `card`, which joined the deck later, into the count; a Stone card
	/// is a class of its own. Returns its places in the count.
	fn add(&mut self, cards: &mut Vec<PlayingCard>, card: PlayingCard) -> Range<usize> {
		let at = cards.len();
		if card.latent == 0 {
			cards.push(card);
			self.of.push(None);
		} else {
			self.add_class(cards, vec![card]);
		}
		at..cards.len()
	}

	/// The odds that one card of class `k` hides a given front.
	fn odds(&self, k: usize) -> f64 {
		1.0 / num::float(self.classes[k][0].latent.count_ones() as usize)
	}
}

/// The face a draw or creation has had made of it since: the face a Death
/// copied onto it, and the maps since then, or since the start.
#[derive(Clone, Debug, Default, PartialEq)]
struct Made {
	set: Option<Face>,
	maps: Vec<Change>,
}

impl Made {
	/// What it makes of the face the card began with.
	fn of(&self, was: Face) -> Face {
		let start = self.set.unwrap_or(was);
		self.maps.iter().fold(start, |f, &m| f.changed(m))
	}

	/// Whether an effect since may have given the card other pips.
	fn moves_pips(&self) -> bool {
		self.set.is_some()
			|| (self.maps.iter())
				.any(|m| matches!(m, Change::Strength | Change::Suit(_) | Change::Rank(_)))
	}
}

/// One draw or creation: the cards it can be, and what the effects since made
/// of its face.
#[derive(Clone, Debug)]
struct Node {
	cards: Set,
	made: Made,
	/// Destroyed.
	gone: bool,
	/// Copied onto another card: hidden pips here are those of the copy too,
	/// so they are kept one by one.
	copied: bool,
}

impl Node {
	fn new(cards: Set) -> Node {
		Node {
			cards,
			made: Made::default(),
			gone: false,
			copied: false,
		}
	}

	fn face(&self, cards: &[PlayingCard], card: usize) -> Face {
		self.made.of(Face::of(&cards[card]))
	}
}

/// `a` lay above `b` at a sort.
#[derive(Clone, Debug)]
struct Order {
	a: usize,
	b: usize,
	/// What the sort ordered by of each card the draws could then be: what
	/// shows of it. Cards equal in that may lie either way.
	ka: Rc<Vec<f64>>,
	kb: Rc<Vec<f64>>,
	/// Whether both draws then showed what the cards they took showed in the
	/// deck, and no effect on either could have given it other pips: only then
	/// is an order of equal cards one of the cards.
	plain: bool,
}

impl Order {
	fn holds(&self, ca: usize, cb: usize) -> bool {
		self.ka[ca] >= self.kb[cb]
	}
}

/// A case: a split of every effect so far over its targets.
#[derive(Clone, Debug)]
struct Branch {
	latent: Rc<Latent>,
	weight: f64,
	cards: Rc<Vec<PlayingCard>>,
	nodes: Vec<Node>,
	orders: Vec<Order>,
}

impl Branch {
	/// Drops the cards no deal of the case can give a node: a card another
	/// node must take, or one no neighbour fits. False if a node has none.
	fn propagate(&mut self) -> bool {
		let mut taken = BTreeSet::new();
		loop {
			let mut changed = false;
			for i in 0..self.nodes.len() {
				match self.nodes[i].cards.len() {
					0 => return false,
					1 => {
						let card = self.nodes[i].cards.iter().next().expect("one card");
						if self.latent.class(card).is_none() && taken.insert((card, i)) {
							for (j, node) in self.nodes.iter_mut().enumerate() {
								if j != i && node.cards.has(card) {
									node.cards.remove(card);
									changed = true;
								}
							}
						}
					}
					_ => {}
				}
			}
			// A class whose cards are all spoken for is out of the other draws' reach.
			let within: Vec<Option<usize>> = self
				.nodes
				.iter()
				.map(|node| {
					let mut classes = node.cards.iter().map(|c| self.latent.class(c));
					let first = classes.next().flatten();
					first.filter(|_| classes.all(|k| k == first))
				})
				.collect();
			for (k, class) in self.latent.classes.iter().enumerate() {
				let spoken = within.iter().filter(|&&w| w == Some(k)).count();
				if spoken > class.len() {
					return false;
				}
				if spoken < class.len() {
					continue;
				}
				for (node, _) in self
					.nodes
					.iter_mut()
					.zip(&within)
					.filter(|x| *x.1 != Some(k))
				{
					let out: Vec<usize> = node
						.cards
						.iter()
						.filter(|&c| self.latent.class(c) == Some(k))
						.collect();
					for c in out {
						node.cards.remove(c);
						changed = true;
					}
				}
			}
			for order in &self.orders {
				// The two lowest of `b`, so that a card is not its own witness;
				// a front two draws can take is one.
				let mut low = [(f64::INFINITY, usize::MAX); 2];
				for c in self.nodes[order.b].cards.iter() {
					let k = order.kb[c];
					if k < low[0].0 || low[0].1 == usize::MAX {
						low = [(k, c), low[0]];
					} else if k < low[1].0 || low[1].1 == usize::MAX {
						low[1] = (k, c);
					}
				}
				let drop: Vec<usize> = self.nodes[order.a]
					.cards
					.iter()
					.filter(|&c| {
						let own = low[0].1 == c && self.latent.class(c).is_none();
						let (k, other) = low[usize::from(own)];
						other == usize::MAX || order.ka[c] < k
					})
					.collect();
				for c in drop {
					self.nodes[order.a].cards.remove(c);
					changed = true;
				}
				let mut high = [(f64::NEG_INFINITY, usize::MAX); 2];
				for c in self.nodes[order.a].cards.iter() {
					let k = order.ka[c];
					if k > high[0].0 || high[0].1 == usize::MAX {
						high = [(k, c), high[0]];
					} else if k > high[1].0 || high[1].1 == usize::MAX {
						high[1] = (k, c);
					}
				}
				let drop: Vec<usize> = self.nodes[order.b]
					.cards
					.iter()
					.filter(|&c| {
						let own = high[0].1 == c && self.latent.class(c).is_none();
						let (k, other) = high[usize::from(own)];
						other == usize::MAX || order.kb[c] > k
					})
					.collect();
				for c in drop {
					self.nodes[order.b].cards.remove(c);
					changed = true;
				}
			}
			if !changed {
				return self.nodes.iter().all(|n| n.cards.len() > 0);
			}
		}
	}

	/// The node's cards, split by what `key` says of each.
	fn split<K: Ord>(&self, node: usize, key: impl Fn(usize) -> K) -> BTreeMap<K, Set> {
		let mut groups = BTreeMap::new();
		let cards = &self.nodes[node].cards;
		// Every set of a case is as wide as the cards it may come to hold.
		for c in cards.iter() {
			groups
				.entry(key(c))
				.or_insert_with(|| Set::empty(64 * cards.0.len()))
				.insert(c);
		}
		groups
	}

	/// This case with `node` one of `cards`, if anything is left of it.
	fn with(&self, node: usize, cards: Set) -> Option<Branch> {
		let mut b = self.clone();
		b.nodes[node].cards = cards;
		b.propagate().then_some(b)
	}
}

/// Adds `n` of `face` to a change of the listed appearances.
fn tally(delta: &mut BTreeMap<CardFace, i32>, face: CardFace, n: i32) {
	let entry = delta.entry(face).or_default();
	*entry += n;
	if *entry == 0 {
		delta.remove(&face);
	}
}

struct Splitting {
	/// The node, whether it lay face down, per target.
	targets: Vec<(usize, bool)>,
	change: Change,
	/// The face a Death copies.
	source: Option<Face>,
}

impl Splitting {
	fn after(&self, face: Face) -> Option<CardFace> {
		face.becomes(self.change, self.source).map(Face::appearance)
	}

	/// Every split of `left`, the change of the listed appearances still to be
	/// explained, over the targets from the `at`-th on.
	fn run(
		&self, branch: Branch, at: usize, left: &BTreeMap<CardFace, i32>,
		out: &mut dyn FnMut(Branch) -> Result<(), SolveError>,
	) -> Result<(), SolveError> {
		let hidden = self.targets[at..].iter().filter(|t| t.1).count();
		let gone: i32 = left.values().filter(|&&n| n < 0).map(|n| -n).sum();
		let new: i32 = left.values().filter(|&&n| n > 0).sum();
		if gone > i32::try_from(hidden).unwrap_or(i32::MAX)
			|| new > i32::try_from(hidden).unwrap_or(i32::MAX)
		{
			return Ok(());
		}
		let Some(&(node, down)) = self.targets.get(at) else {
			let mut branch = branch;
			for &(node, _) in &self.targets {
				let n = &mut branch.nodes[node];
				match self.change {
					Change::Destroy => n.gone = true,
					Change::Copy(_) => {
						n.made = Made {
							set: self.source,
							maps: Vec::new(),
						};
					}
					map => n.made.maps.push(map),
				}
			}
			return out(branch);
		};
		if !down {
			return self.run(branch, at + 1, left, out);
		}
		// `None`: the appearance stays as it was.
		let groups = branch.split(node, |c| {
			let face = branch.nodes[node].face(&branch.cards, c);
			let (before, after) = (face.appearance(), self.after(face));
			(after != Some(before)).then_some((before, after))
		});
		for (change, cards) in groups {
			let mut rest = left.clone();
			if let Some((before, after)) = change {
				tally(&mut rest, before, 1);
				if let Some(after) = after {
					tally(&mut rest, after, -1);
				}
			}
			if let Some(b) = branch.with(node, cards) {
				self.run(b, at + 1, &rest, out)?;
			}
		}
		Ok(())
	}
}

/// Sort key of a proposed public-law hypothesis, including its candidate
/// Stone front. This is not a public observation of the physical hidden card.
/// Both actual UI sort modes use the same negative suit factor on Stones.
pub(super) fn hypothesis_sort_key(card: &PlayingCard, sort: HandSort) -> f64 {
    if card.is_stone() {
        card.rank.nominal() - 1000.0 * card.suit.nominal() + card.rank.face_nominal()
    } else {
        card.shown_sort_key(sort)
    }
}

/// What `sort` orders by of every card `node` could be, and whether an order
/// it shows between equal cards is one of the cards (see [`Order::plain`]).
fn keys(branch: &Branch, node: usize, sort: HandSort) -> (Rc<Vec<f64>>, bool) {
	let n = &branch.nodes[node];
	let mut k = vec![f64::NAN; branch.cards.len()];
	let mut plain = !n.made.moves_pips();
	for c in n.cards.iter() {
		let card = &branch.cards[c];
		k[c] = hypothesis_sort_key(&n.face(&branch.cards, c).on(card), sort);
		plain &= k[c].to_bits() == hypothesis_sort_key(card, sort).to_bits();
	}
	(Rc::new(k), plain)
}

/// What the cases of one log are made with.
struct Cases<'a> {
	log: &'a PublicLog,
	/// The public name of each node, in the order the log makes them.
	occs: Vec<Occ>,
	/// What the draws can take: the deck the log began with, and each card
	/// made into it from then on.
	drawable: Vec<usize>,
	/// For each event, how much of `drawable` is there by then.
	there: Vec<usize>,
	/// How many cards a case may come to hold.
	room: usize,
}

impl Cases<'_> {
	/// Hands `visit` every case that goes on from `branch` at the `at`-th
	/// event, depth first: `made` counts the cases each event left.
	fn descend(
		&self, at: usize, branch: Branch, made: &mut [usize],
		visit: &mut dyn FnMut(Branch) -> Result<(), SolveError>,
	) -> Result<(), SolveError> {
		let Some(event) = self.log.events.get(at) else {
			return visit(branch);
		};
		self.expand(at, event, branch, &mut |next| {
			made[at] += 1;
			if made[at] > MOST_BRANCHES {
				return Err(SolveError::Resource {
					limit: Limit::EffectSplits,
					count: made[at],
				});
			}
			self.descend(at + 1, next, made, visit)
		})
	}

	/// The node of `occ` among those `branch` has by now.
	fn node_of(&self, branch: &Branch, occ: Occ) -> Result<usize, SolveError> {
		self.occs[..branch.nodes.len()]
			.iter()
			.position(|&o| o == occ)
			.ok_or(SolveError::Impossible)
	}

	/// The cases one event makes of `b`.
	fn expand(
		&self, at: usize, event: &Event, mut b: Branch,
		next: &mut dyn FnMut(Branch) -> Result<(), SolveError>,
	) -> Result<(), SolveError> {
		let room = self.room;
		match event {
			Event::Draw(_) => {
				let mut cards = Set::empty(room);
				self.drawable[..self.there[at]]
					.iter()
					.for_each(|&c| cards.insert(c));
				b.nodes.push(Node::new(cards));
				if b.propagate() {
					next(b)?;
				}
			}
			Event::Seen(occ, seen) => {
				let node = self.node_of(&b, *occ)?;
				let n = &b.nodes[node];
				let mut cards = Set::empty(room);
				for c in n.cards.iter() {
					if n.face(&b.cards, c).matches(*seen) {
						cards.insert(c);
					}
				}
				b.nodes[node].cards = cards;
				if b.propagate() {
					next(b)?;
				}
			}
			Event::Sort(sort, hand) => {
				let nodes = hand
					.iter()
					.map(|&o| self.node_of(&b, o))
					.collect::<Result<Vec<_>, _>>()?;
				for pair in nodes.windows(2) {
					let (a, z) = (pair[0], pair[1]);
					let ((ka, plain_a), (kb, plain_z)) = (keys(&b, a, *sort), keys(&b, z, *sort));
					b.orders.push(Order {
						a,
						b: z,
						ka,
						kb,
						plain: plain_a && plain_z,
					});
				}
				if b.propagate() {
					next(b)?;
				}
			}
			Event::Effect {
				change,
				targets,
				delta,
			} => {
				let targets = targets
					.iter()
					.map(|&(o, down)| Ok((self.node_of(&b, o)?, down)))
					.collect::<Result<Vec<_>, SolveError>>()?;
				let mut left = BTreeMap::new();
				for &(face, n) in delta {
					tally(&mut left, face, n);
				}
				let maps = rolls(*change);
				let odds = 1.0 / num::float(maps.len());
				for &map in &maps {
					let mut b = b.clone();
					b.weight *= odds;
					let mut splitting = Splitting {
						targets: targets.clone(),
						change: map,
						source: None,
					};
					if let Change::Copy(source) = map {
						let source = self.node_of(&b, source)?;
						let values = b.split(source, |c| b.nodes[source].face(&b.cards, c));
						for (value, cards) in values {
							if let Some(mut b) = b.with(source, cards) {
								b.nodes[source].copied = true;
								splitting.source = Some(value);
								splitting.run(b, 0, &left, next)?;
							}
						}
					} else {
						splitting.run(b, 0, &left, next)?;
					}
				}
			}
			Event::Add { .. } => next(b)?,
			Event::Create {
				from,
				face,
				id,
				birth,
				..
			} => {
				let source = from.map(|o| self.node_of(&b, o)).transpose()?;
				let mut new = |mut b: Branch, value: Face| {
					let mut cards = Set::empty(room);
					cards.insert(b.cards.len());
					Rc::make_mut(&mut b.cards).push(value.created(*id, *birth));
					b.nodes.push(Node::new(cards));
					if b.propagate() { next(b) } else { Ok(()) }
				};
				if let Some(source) = source {
					// A copy takes the source's face, pips it hides too.
					let values = b.split(source, |c| b.nodes[source].face(&b.cards, c));
					for (value, cards) in values {
						if value.appearance() == *face
							&& let Some(mut b) = b.with(source, cards)
						{
							b.nodes[source].copied = true;
							new(b, value)?;
						}
					}
				} else {
					new(b, Face::made(*face).ok_or(SolveError::Impossible)?)?;
				}
			}
		}
		Ok(())
	}
}

/// Splits the log into its cases, for the deck it began with, hands each to
/// `visit` and returns the names of the nodes.
fn cases(
	deck: &[PlayingCard], log: &PublicLog,
	visit: &mut dyn FnMut(Branch) -> Result<(), SolveError>,
) -> Result<Vec<Occ>, SolveError> {
	let creations = log
		.events
		.iter()
		.filter(|e| matches!(e, Event::Create { .. }))
		.count();
	let (mut cards, mut latent) = Latent::split(deck);
	let mut drawable: Vec<usize> = (0..cards.len()).collect();
	let mut there = Vec::with_capacity(log.events.len());
	for event in &log.events {
		there.push(drawable.len());
		if let Event::Add { face, id, birth } = *event {
			drawable.extend(latent.add(&mut cards, added(face, id, birth)));
		}
	}
	let room = cards.len() + creations;
	let root = Branch {
		latent: Rc::new(latent),
		weight: 1.0,
		cards: Rc::new(cards),
		nodes: Vec::new(),
		orders: Vec::new(),
	};
	let occs: Vec<Occ> = log
		.events
		.iter()
		.filter_map(|e| match *e {
			Event::Draw(occ) | Event::Create { occ, .. } => Some(occ),
			_ => None,
		})
		.collect();
	let all = Cases {
		log,
		occs,
		drawable,
		there,
		room,
	};
	let mut made = vec![0; log.events.len()];
	let mut any = false;
	all.descend(0, root, &mut made, &mut |b| {
		any = true;
		visit(b)
	})?;
	if !any {
		return Err(SolveError::Impossible);
	}
	Ok(all.occs)
}

/// The card an [`Event::Add`] tells of.
pub(super) fn added(face: CardFace, id: u32, birth: u64) -> PlayingCard {
	let (suit, rank) = face.pips.unwrap_or((Suit::Spades, Rank::Two));
	let mut c = PlayingCard::new(0, suit, rank);
	c.enhancement = face.enhancement;
	c.core.edition = face.edition;
	c.seal = face.seal;
	c.perma_bonus = face.perma_bonus;
	c.core.id = id;
	c.hypothetical_ui_key = Some(f64::from_bits(birth));
	hide_stone(c)
}

/// Draws of the same cards that no sort tells apart.
#[derive(Clone, Debug)]
struct Group {
	nodes: Vec<usize>,
	cards: Set,
}

/// One side of what a sort showed of two look-alikes: a card whose identity is
/// open, by its place among [`Ties::open`], or one whose identity is known.
#[derive(Debug)]
struct Walk {
	branch: Branch,
	quotient: Option<usize>,
	/// The cards left to hand out, from the highest in rank order.
	cards: Vec<usize>,
	/// For each card of the count its level: the cards that show the same make
	/// one, the highest first.
	level: Vec<usize>,
	/// Per level, the first place in `cards` of one of its cards.
	head: Vec<usize>,
	/// Draws with one card only.
	fixed: Vec<(usize, usize)>,
	/// Draws a sort bounds.
	single: Vec<usize>,
	/// For each of `single`, whether its level matters to `tied` or `above`.
	leveled: Vec<bool>,
	/// Orders the walk does not keep by itself, as `(single, single, order)`.
	checks: Vec<(usize, usize, usize)>,
	/// Orders the levels keep, as `(single that takes no lower level, single)`.
	tied: Vec<(usize, usize)>,
	/// The draws, by node, that a sort set one above the other where both can
	/// take cards that show the same.
	above: Vec<(usize, usize)>,
	/// Per level, the draws of `above` that take one of its cards in every world.
	sure: Vec<Set>,
	/// The chance that a random order of a set of draws lies as `above` says.
	fits: HashMap<Set, f64>,
	groups: Vec<Group>,
	/// The last place in `cards` each of `single` and `groups` can take.
	last: Vec<usize>,
	/// Where in a state the classes of hidden pips start.
	used: usize,
	/// The ways to finish from a place and a state.
	memo: HashMap<(usize, Vec<u16>), f64>,
	/// The orders between cards that showed the same which are not counted.
	dropped: u32,
}

/// One step of a path: what takes the card, the probability of the path up to
/// here, and the ways to finish from where it leads.
struct Step {
	what: Take,
	reached: f64,
	after: f64,
}

/// What a card goes to in one step of the walk.
#[derive(Clone, Copy)]
enum Take {
	Nothing,
	Single(usize),
	Group(usize),
}

impl Walk {
	/// The state holds, for each of `single`, 0 while it has no card, 1 once
	/// it has one, or 2 + a place while a check or its level still needs it;
	/// then the cards each group has, the cards each class of hidden pips has
	/// given, and last the draws the front at this place has been given to.
	/// Each option says whether the walk leaves the place.
	fn takes(
		&mut self, at: usize, state: &[u16],
	) -> Result<Vec<(Take, f64, Vec<u16>, bool)>, SolveError> {
		let card = self.cards[at];
		let level = self.level[card];
		let class = self.branch.latent.class(card);
		let repeats = state.len() - 1;
		let mut leave = state.to_vec();
		leave[repeats] = 0;
		let mut out = vec![(Take::Nothing, 1.0, leave, true)];
		// A front can go to as many draws as its class has cards left; the
		// draws of one front lie in the order they take it.
		let (mut share, mut after) = (1.0, state.to_vec());
		let mut available = true;
		if let Some(k) = class {
			let left = self.branch.latent.classes[k].len() - usize::from(state[self.used + k]);
			available = left > 0;
			if available {
				after[self.used + k] += 1;
				after[repeats] += 1;
				let odds = if self.quotient == Some(k) { 1.0 } else { self.branch.latent.odds(k) };
				share = num::float(left) * odds / num::float(usize::from(after[repeats]));
			}
		}
		// Even an exhausted class must close the current level when skipped.
		// Otherwise equal-front orders are omitted before a later draw.
		for (i, &node) in self.single.iter().enumerate() {
			if !available || state[i] != 0 || !self.branch.nodes[node].cards.has(card) {
				continue;
			}
			let held = |j: usize| self.cards[usize::from(state[j]) - 2];
			let fits = self.checks.iter().all(|&(a, b, o)| {
				let order = &self.branch.orders[o];
				if a == i && state[b] != 0 {
					order.holds(card, held(b))
				} else if b == i && state[a] != 0 {
					order.holds(held(a), card)
				} else {
					true
				}
			});
			let keeps = self.tied.iter().all(|&(a, b)| {
				a != i || state[b] == 0 || self.level_held(state, b) == Some(level)
			});
			if !fits || !keeps {
				continue;
			}
			let mut next = after.clone();
			// A draw that no check asks for holds its level, not its card.
			let checked = self.checks.iter().any(|&(a, b, _)| a == i || b == i);
			let place = if checked { at } else { self.head[level] };
			next[i] = u16::try_from(place + 2).expect("few cards");
			for j in 0..self.single.len() {
				let leveled = self.leveled[j] && self.level_held(&next, j) == Some(level);
				if next[j] > 1 && !leveled && !self.waits(&next, j) {
					next[j] = 1;
				}
			}
			out.push((Take::Single(i), share, next, class.is_none()));
		}
		for (g, group) in self.groups.iter().enumerate() {
			let taken = self.single.len() + g;
			let open = group.nodes.len() - usize::from(state[taken]);
			if available && open > 0 && group.cards.has(card) {
				let mut next = after.clone();
				next[taken] += 1;
				out.push((
					Take::Group(g),
					num::float(open) * share,
					next,
					class.is_none(),
				));
			}
		}
		let closes = (!self.tied.is_empty() || !self.above.is_empty())
			&& (self.cards.get(at + 1)).is_none_or(|&c| self.level[c] != level);
		if !closes {
			return Ok(out);
		}
		let mut kept = Vec::with_capacity(out.len());
		for (what, mut weight, mut next, leaves) in out {
			if leaves {
				weight *= self.close(level, &mut next)?;
			}
			if weight > 0.0 {
				kept.push((what, weight, next, leaves));
			}
		}
		Ok(kept)
	}

	/// Whether a check of `single` draw `j` has its other end still to come.
	fn waits(&self, state: &[u16], j: usize) -> bool {
		self.checks
			.iter()
			.any(|&(a, b, _)| a == j && state[b] == 0 || b == j && state[a] == 0)
	}

	/// The level of the card that `single` draw `j` holds in `state`, if the
	/// state still says.
	fn level_held(&self, state: &[u16], j: usize) -> Option<usize> {
		let place = usize::from(state[j]).checked_sub(2)?;
		Some(self.level[self.cards[place]])
	}

	/// The chance that one random order of the cards lies as the sorts showed
	/// among the draws that took cards of `level`, over that chance for those
	/// that do in every world, which [`Walk::weight`] counts.
	fn weigh(&mut self, level: usize, state: &[u16]) -> Result<f64, SolveError> {
		let sure = self.sure[level].clone();
		let mut set = sure.clone();
		for (j, &node) in self.single.iter().enumerate() {
			if self.leveled[j] && self.level_held(state, j) == Some(level) {
				set.insert(node);
			}
		}
		Ok(self.fit(&set)? / self.fit(&sure)?)
	}

	/// The chance that a random order of the draws in `set` lies as `above`
	/// says. Parts of `set` that `above` does not connect do so independently.
	fn fit(&mut self, set: &Set) -> Result<f64, SolveError> {
		if set.len() < 2 {
			return Ok(1.0);
		}
		if let Some(&p) = self.fits.get(set) {
			return Ok(p);
		}
		let here: Vec<(usize, usize)> = (self.above.iter().copied())
			.filter(|&(a, b)| set.has(a) && set.has(b))
			.collect();
		// The part of the first draw.
		let mut part = Set(vec![0; set.0.len()]);
		part.insert(set.iter().next().expect("two draws"));
		let mut grew = true;
		while grew {
			grew = false;
			for &(a, b) in &here {
				if part.has(a) != part.has(b) {
					part.insert(a);
					part.insert(b);
					grew = true;
				}
			}
		}
		let p = if part.len() == set.len() {
			// One of those nothing lies above is the highest, each as likely.
			let mut total = 0.0;
			for j in set.iter().filter(|&j| here.iter().all(|&(_, b)| b != j)) {
				let mut rest = set.clone();
				rest.remove(j);
				total += self.fit(&rest)?;
			}
			total / num::float(set.len())
		} else {
			let mut rest = set.clone();
			part.iter().for_each(|i| rest.remove(i));
			self.fit(&part)? * self.fit(&rest)?
		};
		if self.fits.len() >= MOST_STATES {
			return Err(SolveError::Resource {
				limit: Limit::Orders,
				count: self.fits.len(),
			});
		}
		self.fits.insert(set.clone(), p);
		Ok(p)
	}

	/// Closes `level` after its last card: the chance of the order its draws
	/// showed, 0 if a draw is left that had to take no lower, and `state`
	/// without what only the level asked for.
	fn close(&mut self, level: usize, state: &mut [u16]) -> Result<f64, SolveError> {
		if self.tied.iter().any(|&(a, b)| state[b] != 0 && state[a] == 0) {
			return Ok(0.0);
		}
		let share = self.weigh(level, state)?;
		for j in 0..self.single.len() {
			if self.level_held(state, j) == Some(level) && !self.waits(state, j) {
				state[j] = 1;
			}
		}
		Ok(share)
	}

	/// What a finished path weighs besides its steps: the level it stopped in.
	fn finish(&mut self, at: usize, state: &[u16]) -> Result<f64, SolveError> {
		match self.cards.get(at.min(self.cards.len().saturating_sub(1))) {
			Some(&c) if !self.above.is_empty() => self.weigh(self.level[c], state),
			_ => Ok(1.0),
		}
	}

	/// The weight of the case: that of its split, and of the orders among draws
	/// that are of one level in every world.
	fn weight(&mut self) -> Result<f64, SolveError> {
		let mut weight = self.branch.weight;
		for level in 0..self.sure.len() {
			weight *= self.fit(&self.sure[level].clone())?;
		}
		Ok(weight)
	}

	/// Whether a draw is still open.
	fn open(&self, state: &[u16], i: usize) -> bool {
		match i.checked_sub(self.single.len()) {
			None => state[i] == 0,
			Some(g) => usize::from(state[i]) < self.groups[g].nodes.len(),
		}
	}

	fn done(&self, state: &[u16]) -> bool {
		(0..self.single.len() + self.groups.len()).all(|i| !self.open(state, i))
	}

	/// Whether a draw still open has no card left from `at` on.
	fn stuck(&self, at: usize, state: &[u16]) -> bool {
		(0..self.single.len() + self.groups.len()).any(|i| self.open(state, i) && self.last[i] < at)
	}

	fn count(&mut self, at: usize, state: &[u16]) -> Result<f64, SolveError> {
		if self.done(state) {
			return self.finish(at, state);
		}
		if at == self.cards.len() || self.stuck(at, state) {
			return Ok(0.0);
		}
		let key = (at, state.to_vec());
		if let Some(&n) = self.memo.get(&key) {
			return Ok(n);
		}
		let mut total = 0.0;
		for (_, weight, next, leaves) in self.takes(at, state)? {
			total += weight * self.count(at + usize::from(leaves), &next)?;
		}
		if self.memo.len() >= MOST_STATES {
			return Err(SolveError::Resource {
				limit: Limit::WalkStates,
				count: self.memo.len(),
			});
		}
		self.memo.insert(key, total);
		Ok(total)
	}

	fn start(&self) -> Vec<u16> {
		vec![0; self.used + self.branch.latent.classes.len() + 1]
	}

	/// The ways to finish from the start.
	fn ways(&mut self) -> Result<f64, SolveError> {
		let start = self.start();
		self.count(0, &start)
	}

	/// Goes through the states that lead to a world, place by place: `take`
	/// gets each step, and `end` the place, state and probability of each
	/// finished path. The walk must have been counted.
	fn forward(
		&mut self, take: &mut dyn FnMut(&Walk, usize, &Step),
		end: &mut dyn FnMut(&Walk, usize, &[u16], f64),
	) -> Result<(), SolveError> {
		let mut here = BTreeMap::from([(self.start(), 1.0)]);
		for at in 0..=self.cards.len() {
			let mut beyond: BTreeMap<Vec<u16>, f64> = BTreeMap::new();
			while !here.is_empty() {
				let mut same: BTreeMap<Vec<u16>, f64> = BTreeMap::new();
				for (state, reached) in here {
					if self.done(&state) {
						let share = self.finish(at, &state)?;
						if share > 0.0 {
							end(self, at, &state, reached * share);
						}
						continue;
					}
					if at == self.cards.len() {
						continue;
					}
					for (what, weight, next, leaves) in self.takes(at, &state)? {
						let after = self.count(at + usize::from(leaves), &next)?;
						if after == 0.0 {
							continue;
						}
						take(self, at, &Step {
							what,
							reached: reached * weight,
							after,
						});
						let to = if leaves { &mut beyond } else { &mut same };
						*to.entry(next).or_default() += reached * weight;
					}
				}
				if same.len() + beyond.len() > MOST_STATES {
					return Err(SolveError::Resource {
						limit: Limit::WalkStates,
						count: same.len() + beyond.len(),
					});
				}
				here = same;
			}
			here = beyond;
		}
		Ok(())
	}
}

/// Makes the walks of a case, splitting it by suit until every sort either
/// runs with the walk or has to be checked card by card.
/// A single homogeneous latent Stone class can be integrated without resolving
/// its fronts in the walk, when no observation distinguishes them. Relative to
/// ordinary cards every front sorts last. Internally the IID fronts and a
/// uniform tie permutation give a uniform total order, regardless of the
/// multiset drawn. All mixed/known anchors and transformed/revealed fronts
/// retain the ordinary exact path.
fn stone_quotient(branch: &mut Branch, min_members: usize) -> Option<usize> {
	if branch.latent.classes.len() != 1 || branch.latent.classes[0].len() < min_members
		|| branch.cards.iter().enumerate().any(|(i,c)| c.is_stone() && branch.latent.class(i).is_none())
	{
		return None;
	}
	let fs: Vec<usize> = (0..branch.cards.len()).filter(|&i| branch.latent.class(i) == Some(0)).collect();
	let first = *fs.first()?;
	for n in &branch.nodes {
		let k = fs.iter().filter(|&&c| n.cards.has(c)).count();
		if k != 0 && (k != fs.len() || n.copied || n.made.set.is_some() || !n.made.maps.is_empty()) {
			return None;
		}
		// Earlier comparisons involving a newly made Stone must not be collapsed.
		if n.cards.iter().any(|c| branch.latent.class(c).is_none() && n.face(&branch.cards, c).is_stone()) {
			return None;
		}
	}
	for o in &branch.orders {
		let a = &branch.nodes[o.a];
		let b = &branch.nodes[o.b];
		let complete = |keys: &[f64]| fs.iter().all(|&c| keys.get(c).is_some_and(|k| k.to_bits() == hypothesis_sort_key(&branch.cards[c], HandSort::Rank).to_bits()));
		if (a.cards.has(first) && !complete(&o.ka)) || (b.cards.has(first) && !complete(&o.kb))
			|| (a.cards.has(first) && b.cards.has(first) && !o.plain)
		{
			return None;
		}
	}
	for n in &mut branch.nodes {
		for &c in &fs[1..] { n.cards.remove(c); }
	}
	for o in &mut branch.orders {
		for keys in [&mut o.ka, &mut o.kb] {
			let v = Rc::make_mut(keys);
			if let Some(k) = v.get_mut(first) { if k.is_finite() { *k = f64::NEG_INFINITY; } }
		}
	}
	Some(0)
}

fn walks(mut branch: Branch, out: &mut Vec<Walk>) -> Result<(), SolveError> {
	// Small cases remain on the explicit path, which also supplies an
	// independent reference for the exchangeable optimization.
	let q = stone_quotient(&mut branch, 6);
	walks_count(branch, out, q)
}

fn walks_count(branch: Branch, out: &mut Vec<Walk>, quotient: Option<usize>) -> Result<(), SolveError> {
	let mut cards: Vec<usize> = (0..branch.cards.len()).collect();
	let shows: Vec<f64> = (branch.cards.iter())
		.enumerate().map(|(i,c)| if quotient.is_some() && branch.latent.class(i) == quotient { f64::NEG_INFINITY } else { hypothesis_sort_key(c, HandSort::Rank) })
		.collect();
	cards.sort_by(|&a, &b| shows[b].total_cmp(&shows[a]));
	let mut level = vec![0; branch.cards.len()];
	let mut levels = 0;
	for (i, &c) in cards.iter().enumerate() {
		levels += usize::from(i == 0 || shows[cards[i - 1]].to_bits() != shows[c].to_bits());
		level[c] = levels - 1;
	}
	let (mut tied, mut checks, mut above) = (BTreeSet::new(), Vec::new(), BTreeSet::new());
	let mut dropped = 0;
	for (o, order) in branch.orders.iter().enumerate() {
		let (a, b) = (order.a, order.b);
		let latent = &branch.latent;
		let pairs = || {
			branch.nodes[a].cards.iter().flat_map(|x| {
				branch.nodes[b]
					.cards
					.iter()
					// Two draws can take one front, not one card.
					.filter(move |&y| {
						latent.class(x).map_or(x != y, |k| {
							latent.classes[k].len() > 1 || latent.class(y) != Some(k)
						})
					})
					.map(move |y| (x, y))
			})
		};
		if pairs().any(|(x, y)| order.ka[x].to_bits() == order.kb[y].to_bits()) {
			if order.plain {
				above.insert((a, b));
			} else {
				dropped += 1;
			}
		}
		if pairs().all(|(x, y)| order.holds(x, y)) {
			continue;
		}
		if pairs().all(|(x, y)| order.holds(x, y) == (level[x] <= level[y])) {
			tied.insert((a, b));
		} else if pairs().all(|(x, y)| order.holds(x, y) == (level[x] >= level[y])) {
			tied.insert((b, a));
		} else {
			// Cards of one suit keep the walk's order under both sorts, so
			// split an end that can have several.
			let class = |c: usize| {
				let f = Face::of(&branch.cards[c]);
				if f.is_stone() {
					Suit::ALL.len()
				} else {
					f.suit
				}
			};
			for node in [a, b] {
				let groups = branch.split(node, class);
				if groups.len() > 1 {
					for (_, set) in groups {
						if let Some(b) = branch.with(node, set) {
							walks_count(b, out, quotient)?;
						}
					}
					return Ok(());
				}
			}
			checks.push((a, b, o));
		}
	}
	// Whether the level of the card `node` takes differs between worlds.
	let unsure = |node: usize| {
		let mut levels = branch.nodes[node].cards.iter().map(|c| level[c]);
		let first = levels.next();
		levels.any(|l| Some(l) != first)
	};
	let mut sure = vec![Set::empty(branch.nodes.len()); levels];
	for &node in above.iter().flat_map(|(a, b)| [a, b]) {
		if !unsure(node) {
			let card = branch.nodes[node].cards.iter().next().expect("a card");
			sure[level[card]].insert(node);
		}
	}
	let mut bound: BTreeSet<usize> = tied.iter().flat_map(|&(a, b)| [a, b]).collect();
	bound.extend(checks.iter().flat_map(|&(a, b, _)| [a, b]));
	let weighed: BTreeSet<usize> = above.iter().flat_map(|&(a, b)| [a, b]).collect();
	bound.extend(weighed.iter().filter(|&&node| unsure(node)));
	let mut fixed = Vec::new();
	let mut single = Vec::new();
	let mut groups: Vec<Group> = Vec::new();
	for (i, node) in branch.nodes.iter().enumerate() {
		let only = node.cards.iter().next().expect("a card");
		if node.cards.len() == 1 && branch.latent.class(only).is_none() {
			fixed.push((i, only));
		} else if bound.contains(&i) {
			single.push(i);
		} else {
			// Draws of one group are the same in every way a take can show.
			let alike = |g: &&mut Group| {
				let other = &branch.nodes[g.nodes[0]];
				other.cards == node.cards
					&& other.made == node.made
					&& other.gone == node.gone
					&& other.copied == node.copied
			};
			match groups.iter_mut().find(alike) {
				Some(g) => g.nodes.push(i),
				None => groups.push(Group {
					nodes: vec![i],
					cards: node.cards.clone(),
				}),
			}
		}
	}
	let slot = |node: usize| single.iter().position(|&s| s == node);
	// A draw with one card is checked by propagation alone, which also leaves
	// no order of it for the levels to keep.
	let checks = checks
		.iter()
		.filter_map(|&(a, b, o)| Some((slot(a)?, slot(b)?, o)))
		.collect();
	let tied: Vec<(usize, usize)> = tied
		.iter()
		.map(|&(a, b)| (slot(a).expect("bound"), slot(b).expect("bound")))
		.collect();
	let leveled = (single.iter().enumerate())
		.map(|(j, node)| weighed.contains(node) || tied.iter().any(|&(a, b)| a == j || b == j))
		.collect();
	cards.retain(|&c| {
		single.iter().any(|&i| branch.nodes[i].cards.has(c))
			|| groups.iter().any(|g| g.cards.has(c))
	});
	let last_of = |set: &Set| cards.iter().rposition(|&c| set.has(c)).unwrap_or(0);
	let mut head = vec![0; levels];
	for (i, &c) in cards.iter().enumerate().rev() {
		head[level[c]] = i;
	}
	let last = single
		.iter()
		.map(|&i| last_of(&branch.nodes[i].cards))
		.chain(groups.iter().map(|g| last_of(&g.cards)))
		.collect();
	let used = single.len() + groups.len();
	if out.len() >= MOST_BRANCHES {
		return Err(SolveError::Resource {
			limit: Limit::Walks,
			count: out.len(),
		});
	}
	out.push(Walk {
		branch,
		quotient,
		cards,
		level,
		head,
		fixed,
		single,
		leveled,
		checks,
		tied,
		above: above.into_iter().collect(),
		sure,
		fits: HashMap::new(),
		groups,
		last,
		used,
		memo: HashMap::new(),
		dropped,
	});
	Ok(())
}

/// The law of a log, counted.
#[derive(Debug)]
pub(crate) struct Solution {
	/// The public name of each node.
	occs: Vec<Occ>,
	/// What the cases are made from.
	deck: Vec<PlayingCard>,
	log: PublicLog,
	/// The cases with a world.
	cases: Vec<Case>,
	/// The orders between cards that showed the same which one of the cases
	/// leaves out, at most.
	pub(super) dropped: u32,
	total: f64,
	/// States counted over all cases.
	#[cfg(test)]
	states: usize,
}

/// How many logs counted had an order of equal cards that was left out.
#[cfg(test)]
pub(super) static DROPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One case with a world.
#[derive(Debug)]
struct Case {
	share: f64,
	/// Which of the walks of the log it is.
	nth: usize,
	/// The walk as counted, while there is room to keep it; else it is made
	/// and counted again when asked for.
	walk: Option<Box<Walk>>,
}

/// So many walks, with so many states between them, stay as counted.
const KEPT_WALKS: usize = 1 << 10;
const KEPT_STATES: usize = 1 << 19;

/// Hands `visit` the walks of every case of `deck`, in a fixed order, and
/// returns the names of their nodes.
fn walks_of(
	deck: &[PlayingCard], log: &PublicLog,
	visit: &mut dyn FnMut(Walk) -> Result<(), SolveError>,
) -> Result<Vec<Occ>, SolveError> {
	let mut made = Vec::new();
	cases(deck, log, &mut |branch| {
		walks(branch, &mut made)?;
		made.drain(..).try_for_each(&mut *visit)
	})
}

/// One world: the card each draw took and the face it has now, and the cards
/// still in the deck.
#[derive(Clone, Debug)]
pub(crate) struct World {
	/// For each name, the card as it is now.
	pub drawn: BTreeMap<Occ, PlayingCard>,
	/// The cards still in the deck.
	pub left: Vec<PlayingCard>,
}

impl Solution {
	/// The law of `log` when it began with the cards `deck`.
	pub(crate) fn of(deck: &[PlayingCard], log: &PublicLog) -> Result<Solution, SolveError> {
		// A log that makes a card the deck holds already is not of this deck.
		let made: BTreeSet<u32> = (log.events.iter())
			.filter_map(|e| match *e {
				Event::Add { id, .. } | Event::Create { id, .. } => Some(id),
				_ => None,
			})
			.collect();
		if deck.iter().any(|c| made.contains(&c.core.id)) {
			return Err(SolveError::Inconsistent(
				"the log makes a card the deck already holds",
			));
		}
		let mut kept_cases = Vec::new();
		let (mut total, mut states) = (0.0, 0);
		let (mut counted, mut kept_walks, mut kept_states) = (0, 0, 0);
		let mut dropped = 0;
		let occs = walks_of(deck, log, &mut |mut walk| {
			let nth = counted;
			counted += 1;
			if counted > MOST_BRANCHES {
				return Err(SolveError::Resource {
					limit: Limit::Walks,
					count: counted,
				});
			}
			let weight = walk.weight()?;
			if weight <= 0.0 {
				return Ok(());
			}
			let share = weight * walk.ways()?;
			states += walk.memo.len();
			if states > 2 * MOST_STATES {
				return Err(SolveError::Resource {
					limit: Limit::AllStates,
					count: states,
				});
			}
			if share > 0.0 {
				dropped = dropped.max(walk.dropped);
				total += share;
				let room = kept_walks < KEPT_WALKS && kept_states + walk.memo.len() <= KEPT_STATES;
				if room {
					kept_walks += 1;
					kept_states += walk.memo.len();
				}
				kept_cases.push(Case {
					share,
					nth,
					walk: room.then(|| Box::new(walk)),
				});
			}
			Ok(())
		})?;
		#[cfg(test)]
		DROPPED.fetch_add(usize::from(dropped > 0), std::sync::atomic::Ordering::Relaxed);
		if total > 0.0 && total.is_finite() {
			Ok(Solution {
				occs,
				deck: deck.to_vec(),
				log: log.clone(),
				cases: kept_cases,
				dropped,
				total,
				#[cfg(test)]
				states,
			})
		} else {
			Err(SolveError::Impossible)
		}
	}

	/// Calls `with` on the walk of each case, in order, counted, with its
	/// share.
	fn each(
		&mut self, with: &mut dyn FnMut(&mut Walk, f64) -> Result<(), SolveError>,
	) -> Result<(), SolveError> {
		if self.cases.iter().all(|c| c.walk.is_some()) {
			for case in &mut self.cases {
				with(case.walk.as_mut().expect("kept"), case.share)?;
			}
			return Ok(());
		}
		let (mut next, mut nth) = (0, 0);
		let cases = &mut self.cases;
		walks_of(&self.deck, &self.log, &mut |mut walk| {
			if let Some(case) = cases.get_mut(next).filter(|c| c.nth == nth) {
				if let Some(kept) = case.walk.as_mut() {
					with(kept, case.share)?;
				} else {
					walk.ways()?;
					with(&mut walk, case.share)?;
				}
				next += 1;
			}
			nth += 1;
			Ok(())
		})?;
		Ok(())
	}

	/// How many cases were counted, and through how many states.
	#[cfg(test)]
	pub(crate) fn size(&self) -> (usize, usize) {
		(self.cases.len(), self.states)
	}

	/// One case, as likely as the worlds in it, and one way through it: the
	/// fixed draws and those of the walk, in the order it made them.
	fn path(
		&mut self, rng: &mut Xorshift,
	) -> Result<(usize, Box<Walk>, Vec<(usize, usize)>), SolveError> {
		let mut at_walk = rng.unit() * self.total;
		let mut chosen = self.cases.len() - 1;
		for (i, case) in self.cases.iter().enumerate() {
			if at_walk < case.share {
				chosen = i;
				break;
			}
			at_walk -= case.share;
		}
		let mut walk = match self.cases[chosen].walk.take() {
			Some(walk) => walk,
			None => {
				let nth = self.cases[chosen].nth;
				let (mut at, mut found) = (0, None);
				walks_of(&self.deck, &self.log, &mut |walk| {
					if at == nth {
						found = Some(Box::new(walk));
					}
					at += 1;
					Ok(())
				})?;
				let mut walk = found.expect("made before");
				walk.ways()?;
				walk
			}
		};
		let mut state = walk.start();
		let mut open: Vec<Vec<usize>> = walk.groups.iter().map(|g| g.nodes.clone()).collect();
		let mut taken = walk.fixed.clone();
		let mut at = 0;
		while !walk.done(&state) {
			let mut ways = Vec::new();
			let mut total = 0.0;
			for (what, weight, next, leaves) in walk.takes(at, &state)? {
				let after = walk.count(at + usize::from(leaves), &next)?;
				if weight * after > 0.0 {
					total += weight * after;
					ways.push((what, weight * after, next, leaves));
				}
			}
			let mut left = rng.unit() * total;
			let mut pick = ways.len() - 1;
			for (i, way) in ways.iter().enumerate() {
				if left < way.1 {
					pick = i;
					break;
				}
				left -= way.1;
			}
			let (what, _, next, leaves) = ways.swap_remove(pick);
			match what {
				Take::Nothing => {}
				Take::Single(i) => taken.push((walk.single[i], walk.cards[at])),
				Take::Group(g) => {
					let nth = rng.below(open[g].len());
					let node = open[g].swap_remove(nth);
					taken.push((node, walk.cards[at]));
				}
			}
			state = next;
			at += usize::from(leaves);
		}
		Ok((chosen, walk, taken))
	}

	/// Every card of the deck with the draw that took it, if one did, and, if
	/// it hid its pips, the front it has in this world.
	fn dealt(
		walk: &Walk, taken: &[(usize, usize)], rng: &mut Xorshift,
	) -> Vec<(Option<usize>, PlayingCard)> {
		let branch = &walk.branch;
		let mut used = vec![false; branch.cards.len()];
		// Which cards of a class the draws of its fronts were is uniform.
		let mut classes = branch.latent.classes.clone();
		for class in &mut classes {
			for i in (1..class.len()).rev() {
				class.swap(i, rng.below(i + 1));
			}
		}
		let mut out = Vec::with_capacity(branch.cards.len());
		let mut at = 0;
		while at < taken.len() {
			let card = taken[at].1;
			let end = at + taken[at..].iter().take_while(|x| x.1 == card).count();
			used[card] = true;
			let of_front: Vec<PlayingCard> = match branch.latent.class(card) {
				None => vec![branch.cards[card]],
				Some(k) => {
					let rest = classes[k].len() - (end - at);
					let mut members: Vec<PlayingCard> = classes[k].split_off(rest);
					let front = branch.cards[card];
					for m in &mut members {
						(m.suit, m.rank, m.orig_suit) = (front.suit, front.rank, front.orig_suit);
					}
					members
				}
			};
			for (&(node, _), c) in taken[at..end].iter().zip(of_front) {
				out.push((Some(node), c));
			}
			at = end;
		}
		out.extend(
			(0..branch.cards.len())
				.filter(|&c| !used[c] && branch.latent.class(c).is_none())
				.map(|c| (None, branch.cards[c])),
		);
		for mut c in classes.into_iter().flatten() {
			let fronts: Vec<usize> = (0..52).filter(|bit| c.latent & (1 << bit) != 0).collect();
			(c.suit, c.rank) = front(fronts[rng.below(fronts.len())]);
			c.orig_suit = c.suit;
			out.push((None, c));
		}
		out
	}

	/// Sample the latent fronts independently, then assign their sorted values
	/// to a uniformly chosen linear extension of the witnessed order graph.
	fn quotient_fronts(walk: &mut Walk, dealt: &mut [(Option<usize>, PlayingCard)], rng: &mut Xorshift) -> Result<(), SolveError> {
		let Some(k) = walk.quotient else { return Ok(()); };
		let ids: BTreeSet<u32> = walk.branch.latent.classes[k].iter().map(|c| c.core.id).collect();
		let support: Vec<usize> = fronts(walk.branch.latent.classes[k][0].latent).collect();
		let mut places = BTreeMap::new();
		let mut values = Vec::new();
		let mut remaining = Set::empty(walk.branch.nodes.len());
		for (i,(node,card)) in dealt.iter().enumerate() {
			if let Some(n) = node.filter(|_| ids.contains(&card.core.id)) {
				places.insert(n, i);
				remaining.insert(n);
				let (s,r) = front(support[rng.below(support.len())]);
				let mut c = *card;
				c.suit = s; c.rank = r; c.orig_suit = s;
				values.push(c);
			}
		}
		values.sort_by(|a,b| hypothesis_sort_key(b, HandSort::Rank).total_cmp(&hypothesis_sort_key(a, HandSort::Rank)));
		for v in values {
			let mut choices = Vec::new();
			let mut total = 0.0;
			for n in remaining.iter() {
				if walk.above.iter().any(|&(a,b)| b == n && remaining.has(a)) { continue; }
				let mut rest = remaining.clone(); rest.remove(n);
				let w = walk.fit(&rest)?;
				if w > 0.0 { total += w; choices.push((n,w)); }
			}
			let Some(&(last,_)) = choices.last() else { return Err(SolveError::Impossible); };
			let mut u = rng.unit()*total;
			let mut pick = last;
			for (n,w) in choices { if u < w { pick=n; break; } u-=w; }
			remaining.remove(pick);
			let c = &mut dealt[places[&pick]].1;
			(c.suit,c.rank,c.orig_suit) = (v.suit,v.rank,v.orig_suit);
		}
		Ok(())
	}

	/// Draws one world, each with its probability.
	pub(crate) fn sample(&mut self, rng: &mut Xorshift) -> Result<World, SolveError> {
		let (chosen, mut walk, taken) = self.path(rng)?;
		let mut dealt = Solution::dealt(&walk, &taken, rng);
		Solution::quotient_fronts(&mut walk, &mut dealt, rng)?;
		let branch = &walk.branch;
		let mut drawn = BTreeMap::new();
		let mut left = Vec::new();
		for (node, card) in dealt {
			match node {
				Some(n) => {
					let made = &branch.nodes[n].made;
					let face = made.of(Face::of(&card));
					let mut dealt = face.on(&card).with_latent(0);
					// A hypothetical branch may give an unseen Stone a specific
					// transformed front, but that is not a public revelation.
					// The observed shown-slot witness can restore certainty.
					if made.moves_pips() { dealt.front_shown = false; }
					drawn.insert(self.occs[n], dealt);
				}
				None => left.push(card.with_latent(0)),
			}
		}
		self.cases[chosen].walk = Some(walk);
		Ok(World { drawn, left })
	}

	/// For every draw the probability of each appearance it has now.
	pub(crate) fn marginals(
		&mut self,
	) -> Result<BTreeMap<Occ, BTreeMap<CardFace, f64>>, SolveError> {
		let mut out: Vec<BTreeMap<CardFace, f64>> = vec![BTreeMap::new(); self.occs.len()];
		let total = self.total;
		self.each(&mut |walk, share| {
			let all = walk.ways()?;
			let odds = share / total / all;
			for &(node, card) in &walk.fixed {
				let face = walk.branch.nodes[node].face(&walk.branch.cards, card);
				*out[node].entry(face.appearance()).or_default() += share / total;
			}
			let mut found: Vec<(usize, usize, f64)> = Vec::new();
			walk.forward(
				&mut |walk, at, step| {
					let p = step.reached * step.after * odds;
					match step.what {
						Take::Nothing => {}
						Take::Single(i) => found.push((walk.single[i], walk.cards[at], p)),
						Take::Group(g) => {
							let nodes = &walk.groups[g].nodes;
							let each = p / num::float(nodes.len());
							found.extend(nodes.iter().map(|&n| (n, walk.cards[at], each)));
						}
					}
				},
				&mut |_, _, _, _| {},
			)?;
			for (node, card, p) in found {
				let face = walk.branch.nodes[node].face(&walk.branch.cards, card);
				*out[node].entry(face.appearance()).or_default() += p;
			}
			Ok(())
		})?;
		Ok(self.occs.iter().copied().zip(out).collect())
	}
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
