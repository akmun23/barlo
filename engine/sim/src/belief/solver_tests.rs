//! The solver against brute force: small random histories on small decks, and
//! every way to hand a card to each draw (and to roll each random effect)
//! replayed and compared by its public log. Brute force holds the declared law
//! (see [`super`]): cards that show the same lie in one random order, which it
//! counts by listing the orders.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::*;

type Law = BTreeMap<Vec<(Occ, u64, u64)>, f64>;
/// Every card as it ends, by its tie key and original suit.
type Ending = Vec<(u64, u64, Face)>;

fn birth(c: &PlayingCard) -> f64 {
	c.hypothetical_ui_key.unwrap_or_else(|| c.unique_val())
}

fn ending<'a>(cards: impl Iterator<Item = &'a PlayingCard>) -> Ending {
	let mut out: Ending = cards
		.map(|c| {
			let orig = u64::try_from(c.orig_suit.index()).expect("small");
			(birth(c).to_bits(), orig, Face::of(c))
		})
		.collect();
	out.sort_unstable();
	out
}

/// One step of a history, in public terms: places in the hand.
#[derive(Clone, Debug)]
enum Op {
	/// Draw; face down always, never, or if it is a face card. An Aura may
	/// tell whether it has an edition.
	Draw { rule: Rule, aura: bool },
	Sort(HandSort),
	Move(usize, usize),
	/// A consumable on the hand places; `Change::Copy` names a place here.
	Effect(Change, Vec<usize>),
	Reveal(usize),
	Conceal(usize),
	Play(usize),
	Discard(usize),
	/// A new face-up card: a copy of the card at a place, or of this face.
	Create(Option<usize>, CardFace),
	/// A card of this face made straight into the deck; a Stone card gets
	/// random pips that never show.
	Add(CardFace),
}

#[derive(Clone, Copy, Debug)]
enum Rule {
	Shown,
	Hidden,
	Mark,
}

#[derive(Clone)]
struct Held {
	occ: Occ,
	card: PlayingCard,
	/// The card as it was drawn or made.
	base: PlayingCard,
	/// An effect since may have given it other pips.
	moved: bool,
	down: bool,
}

#[derive(Clone)]
struct Table<'a> {
	deck: &'a [PlayingCard],
	hand: Vec<Held>,
	/// Cards gone from the hand unseen: still listed as remaining.
	unseen: Vec<PlayingCard>,
	/// Cards played or discarded face up.
	shown: Vec<PlayingCard>,
	used: Vec<bool>,
	/// Cards made into the deck since, after `deck` in the draws' count.
	added: Vec<PlayingCard>,
	log: PublicLog,
	draws: usize,
	next: Occ,
	made: u32,
	/// The id and birth of the newest card there ever was. The game counts
	/// these in the open, whichever cards are gone since.
	born: (u32, f64),
	/// The log to replay: each sort takes the order it has, if the law allows
	/// it. Without one, the game's comparator sorts.
	follow: Option<&'a PublicLog>,
	/// Which card lay above which of two that showed the same, by id.
	above: BTreeSet<(u32, u32)>,
}

/// Those of a deck no card has left yet.
fn born(deck: &[PlayingCard]) -> (u32, f64) {
	let id = deck.iter().map(|c| c.core.id).max().unwrap_or(0);
	let birth = deck
		.iter()
		.map(|c| c.hypothetical_ui_key.unwrap_or_else(|| c.unique_val()))
		.fold(1.0, f64::min);
	(id, birth)
}

impl<'a> Table<'a> {
	fn new(deck: &'a [PlayingCard]) -> Table<'a> {
		Table {
			deck,
			hand: Vec::new(),
			unseen: Vec::new(),
			shown: Vec::new(),
			used: vec![false; deck.len()],
			added: Vec::new(),
			log: PublicLog::default(),
			draws: 0,
			next: 0,
			made: 0,
			born: born(deck),
			follow: None,
			above: BTreeSet::new(),
		}
	}

	/// The card a draw of number `i` takes.
	fn card(&self, i: usize) -> PlayingCard {
		self.deck.get(i).copied().unwrap_or_else(|| self.added[i - self.deck.len()])
	}

	/// The cards no draw has taken.
	fn left(&self) -> impl Iterator<Item = &PlayingCard> {
		let all = self.deck.iter().chain(&self.added);
		all.zip(&self.used).filter(|x| !x.1).map(|x| x.0)
	}

	/// What the deck view lists as remaining.
	fn listed(&self) -> BTreeMap<CardFace, i32> {
		let mut listed = BTreeMap::new();
		let left = self.left();
		let down = self.hand.iter().filter(|h| h.down).map(|h| &h.card);
		for c in left.chain(down).chain(&self.unseen) {
			*listed.entry(CardFace::of(c)).or_default() += 1;
		}
		listed
	}

	fn seen(&mut self, place: usize) {
		let h = &self.hand[place];
		self.log
			.events
			.push(Event::Seen(h.occ, Seen::Face(CardFace::of(&h.card))));
	}

	/// Runs `op`. `pick(draw)` is the card the draw takes and `roll` the
	/// value of a random effect. None if the op cannot run in this world.
	fn run(
		&mut self, op: &Op, pick: &dyn Fn(usize) -> usize, roll: &mut dyn FnMut(usize) -> usize,
	) -> Option<()> {
		match op {
			Op::Draw { rule, aura } => {
				let card = pick(self.draws);
				self.draws += 1;
				if card >= self.used.len() || self.used[card] {
					return None;
				}
				self.used[card] = true;
				let card = self.card(card);
				let face_card = !card.is_stone() && card.rank.is_face();
				let down = match rule {
					Rule::Shown => false,
					Rule::Hidden => true,
					Rule::Mark => face_card,
				};
				let occ = self.next;
				self.next += 1;
				self.log.events.push(Event::Draw(occ));
				self.hand.push(Held {
					occ,
					card,
					base: card,
					moved: false,
					down,
				});
				if matches!(rule, Rule::Mark) {
					self.log.events.push(Event::Seen(occ, Seen::FaceCard(down)));
				}
				if !down {
					self.seen(self.hand.len() - 1);
				} else if *aura {
					let has = card.core.edition.is_some();
					self.log.events.push(Event::Seen(occ, Seen::Edition(has)));
				}
			}
			Op::Sort(sort) => {
				match self.follow.and_then(|log| log.events.get(self.log.events.len())) {
					Some(Event::Sort(_, order)) => self.take_order(*sort, order)?,
					_ => self
						.hand
						.sort_by(|a, b| b.card.nominal(*sort).total_cmp(&a.card.nominal(*sort))),
				}
				let order = self.hand.iter().map(|h| h.occ).collect();
				self.log.events.push(Event::Sort(*sort, order));
			}
			Op::Move(from, to) => {
				if *from >= self.hand.len() || *to >= self.hand.len() {
					return None;
				}
				let h = self.hand.remove(*from);
				self.hand.insert(*to, h);
			}
			Op::Effect(change, places) => {
				if places.iter().any(|&p| p >= self.hand.len()) {
					return None;
				}
				let change = match *change {
					Change::Copy(source) => {
						let source = self.hand.get(usize::from(source))?;
						Change::Copy(source.occ)
					}
					other => other,
				};
				// The value a random effect takes; the log does not have it.
				let applied = match change {
					Change::Suit(None) => Change::Suit(Some(Suit::ALL[roll(4)])),
					Change::Rank(None) => Change::Rank(Some(Rank::ALL[roll(13)])),
					Change::Edition(None) => Change::Edition(Some(Edition::ALL[roll(3)])),
					other => other,
				};
				// An Aura can be used on a card without an edition only,
				// which tells of a face-down one that it has none.
				if matches!(applied, Change::Edition(_)) {
					for &p in places {
						if self.hand[p].card.core.edition.is_some() {
							return None;
						}
						if self.hand[p].down {
							let occ = self.hand[p].occ;
							self.log.events.push(Event::Seen(occ, Seen::Edition(false)));
						}
					}
				}
				let before = self.listed();
				let targets: Vec<(Occ, bool)> = places
					.iter()
					.map(|&p| (self.hand[p].occ, self.hand[p].down))
					.collect();
				let source = match applied {
					Change::Copy(occ) => self
						.hand
						.iter()
						.find(|h| h.occ == occ)
						.map(|h| Face::of(&h.card)),
					_ => None,
				};
				let moves = matches!(
					applied,
					Change::Strength | Change::Suit(_) | Change::Rank(_) | Change::Copy(_)
				);
				for &p in places {
					self.hand[p].moved |= moves;
					let c = self.hand[p].card;
					self.hand[p].card = match applied {
						Change::Copy(_) => source?.on(&c),
						map => Face::of(&c).changed(map).on(&c),
					};
				}
				if applied == Change::Destroy {
					let mut order = places.clone();
					order.sort_unstable();
					for &p in order.iter().rev() {
						self.hand.remove(p);
					}
				}
				let mut delta = self.listed();
				for (face, n) in before {
					tally(&mut delta, face, -n);
				}
				delta.retain(|_, n| *n != 0);
				self.log.events.push(Event::Effect {
					change,
					targets,
					delta: delta.into_iter().collect(),
				});
				if applied != Change::Destroy {
					for &p in places {
						if !self.hand[p].down {
							self.seen(p);
						}
					}
				}
			}
			Op::Reveal(p) => {
				if *p >= self.hand.len() {
					return None;
				}
				self.hand[*p].down = false;
				self.seen(*p);
			}
			Op::Conceal(p) => self.hand.get_mut(*p)?.down = true,
			Op::Play(p) => {
				if *p >= self.hand.len() {
					return None;
				}
				self.seen(*p);
				let h = self.hand.remove(*p);
				self.shown.push(h.card);
			}
			Op::Discard(p) => {
				if *p >= self.hand.len() {
					return None;
				}
				let h = self.hand.remove(*p);
				if h.down {
					self.unseen.push(h.card);
				} else {
					self.shown.push(h.card);
				}
			}
			Op::Add(face) => {
				self.born = (self.born.0 + 1, self.born.1 - 50.0 / 1_603_301.0);
				let (id, birth) = self.born;
				let (suit, rank) = face.pips.unwrap_or_else(|| {
					let bit = roll(52);
					(Suit::ALL[bit / 13], Rank::ALL[bit % 13])
				});
				let mut card = PlayingCard::new(0, suit, rank);
				card.enhancement = face.enhancement;
				card.core.edition = face.edition;
				card.seal = face.seal;
				card.orig_suit = card.suit;
				card.core.id = id;
				card.hypothetical_ui_key = Some(birth);
				if card.is_stone() {
					card.latent = (1 << 52) - 1;
				}
				self.log.events.push(Event::Add {
					face: CardFace::of(&card),
					id,
					birth: birth.to_bits(),
				});
				self.added.push(card);
				self.used.push(false);
			}
			Op::Create(source, face) => {
				self.made += 1;
				self.born = (self.born.0 + 1, self.born.1 - 50.0 / 1_603_301.0);
				let (from, mut card) = match source {
					Some(p) => {
						let h = self.hand.get(*p)?;
						(Some(h.occ), h.card)
					}
					None => {
						let (suit, rank) = face.pips?;
						let mut c = PlayingCard::new(0, suit, rank);
						c.enhancement = face.enhancement;
						c.core.edition = face.edition;
						c.seal = face.seal;
						(None, c)
					}
				};
				card.orig_suit = card.suit;
				// A new card has an id of its own, whatever it copies.
				let (id, birth) = self.born;
				card.core.id = id;
				card.hypothetical_ui_key = Some(birth);
				let occ = self.next;
				self.next += 1;
				self.log.events.push(Event::Create {
					occ,
					from,
					face: CardFace::of(&card),
					id: card.core.id,
					birth: birth.to_bits(),
				});
				self.hand.push(Held {
					occ,
					card,
					base: card,
					moved: false,
					down: false,
				});
			}
		}
		Some(())
	}

	/// Lays the hand in `order` if what shows of the cards allows it, and notes
	/// the order of those that showed the same as when they were drawn.
	fn take_order(&mut self, sort: HandSort, order: &[Occ]) -> Option<()> {
		let hand = order
			.iter()
			.map(|&o| self.hand.iter().find(|h| h.occ == o).cloned())
			.collect::<Option<Vec<_>>>()?;
		if hand.len() != self.hand.len() {
			return None;
		}
		// Independent integer comparator, including the candidate Stone
		// front (opposite suit order in either UI sort), not solver helper.
		let shows = |c: &PlayingCard| {
			let suit = match c.suit { Suit::Diamonds => 1, Suit::Clubs => 2, Suit::Hearts => 3, Suit::Spades => 4 };
			let rank = 1 + c.rank.index();
			if c.is_stone() { (0, (4 - suit) * 16 + rank) }
			else if sort == HandSort::Suit { (suit, rank) } else { (rank, suit) }
		};
		let plain = |h: &Held| {
			shows(&h.card) == shows(&h.base) && !h.moved
		};
		for pair in hand.windows(2) {
			let (a, b) = (&pair[0], &pair[1]);
			if shows(&a.card) < shows(&b.card) {
				return None;
			}
			if shows(&a.card) == shows(&b.card) && plain(a) && plain(b) {
				self.above.insert((a.card.core.id, b.card.core.id));
			}
		}
		self.hand = hand;
		Some(())
	}
}

/// What a draw took, as far as the law tells cards apart: its birth, or for
/// hidden pips the fronts it could be and the one it is.
fn taken(card: &PlayingCard, fronts: u64) -> (u64, u64) {
	if fronts == 0 {
		return (card.hypothetical_ui_key.unwrap_or_else(|| card.unique_val()).to_bits(), 0);
	}
	let bit = card.suit.index() * 13 + card.rank.index();
	(fronts, u64::try_from(bit).expect("small") + 1)
}

/// Every choice of the hidden pips of `deck`, all equally likely.
fn pips(deck: &[PlayingCard]) -> Vec<Vec<PlayingCard>> {
	let mut decks = vec![deck.to_vec()];
	for (i, card) in deck.iter().enumerate() {
		if card.latent == 0 {
			continue;
		}
		decks = decks
			.iter()
			.flat_map(|d| {
				(0..52).filter(|bit| card.latent & (1 << bit) != 0).map(|bit| {
					let mut d = d.clone();
					(d[i].suit, d[i].rank) = front(bit);
					d[i].orig_suit = d[i].suit;
					d[i].latent = 0;
					d
				})
			})
			.collect();
	}
	decks
}

struct Sizes {
	/// The most cards with pips that never showed.
	latent: usize,
	deck: (usize, usize),
	/// Draws over the whole history.
	draws: usize,
	ops: usize,
	/// The most cards made into the deck along the way.
	adds: usize,
	/// No further random effect once a round's have this many values.
	rolls: usize,
	/// Nothing is ever face down.
	faces_up: bool,
}

/// A log of another deck, as a dealt copy's was that gave cards other ids: in
/// release as in debug it is an error, and never a law.
#[test]
fn a_log_that_makes_a_card_the_deck_holds_is_refused() {
	let deck = [plain(1, Suit::Spades, Rank::Two), plain(2, Suit::Hearts, Rank::King)];
	let face = CardFace::of(&plain(1, Suit::Clubs, Rank::Ace));
	let log = PublicLog {
		events: vec![Event::Draw(0), Event::Add { face, id: 2, birth: 0 }],
	};
	let refused = Solution::of(&deck, &log).expect_err("no law");
	assert!(matches!(refused, SolveError::Inconsistent(_)));
}

fn small_deck(rng: &mut Xorshift, n: usize) -> Vec<PlayingCard> {
	// Few faces, so that many look alike; births in any order.
	let mut ids: Vec<u32> = (0..n).map(|i| u32::try_from(i).expect("few") + 1).collect();
	for i in (1..n).rev() {
		ids.swap(i, rng.below(i + 1));
	}
	let suits = [Suit::Spades, Suit::Hearts, Suit::Clubs];
	let ranks = [Rank::Two, Rank::Queen, Rank::King, Rank::Ace];
	let (suit_kinds, rank_kinds) = (1 + rng.below(3), 1 + rng.below(4));
	ids.into_iter()
		.map(|id| {
			let mut c = PlayingCard::new(id, suits[rng.below(suit_kinds)], ranks[rng.below(rank_kinds)]);
			if rng.below(3) == 0 {
				c.orig_suit = suits[rng.below(3)];
			}
			if rng.below(5) == 0 {
				c.enhancement = Enhancement::Stone;
			} else if rng.below(6) == 0 {
				c.enhancement = Enhancement::Gold;
			}
			if rng.below(8) == 0 {
				c.core.edition = Some(Edition::Foil);
			}
			c
		})
		.collect()
}

/// A history chosen from what shows only, run on the truth `order`.
fn history(rng: &mut Xorshift, table: &mut Table, order: &[usize], sizes: &Sizes) -> (Vec<Op>, PublicLog) {
	let mut ops = Vec::new();
	let mut rolled = 1;
	let house = rng.below(3);
	for _ in 0..sizes.ops {
		let n = table.hand.len();
		let can_draw = table.draws < sizes.draws;
		if table.added.len() < sizes.adds && rng.below(6) == 0 {
			// At most one Stone card: its pips multiply the worlds by 52.
			let mut card = PlayingCard::new(0, Suit::Spades, Rank::ALL[[0, 10, 11][rng.below(3)]]);
			if rng.below(4) == 0 && !table.added.iter().any(PlayingCard::is_stone) {
				card.enhancement = Enhancement::Stone;
			}
			let op = Op::Add(CardFace::of(&card));
			table.run(&op, &|d| order[d], &mut |k| rng.below(k)).expect("always runs");
			ops.push(op);
			continue;
		}
		let op = if can_draw && (n < 2 || rng.below(3) == 0) {
			let rule = match rng.below(6) {
				_ if sizes.faces_up => Rule::Shown,
				0 => Rule::Shown,
				1 | 2 if house == 2 => Rule::Mark,
				_ => Rule::Hidden,
			};
			Op::Draw {
				rule,
				aura: rng.below(5) == 0 && !sizes.faces_up,
			}
		} else if n == 0 {
			continue;
		} else {
			let p = rng.below(n);
			let pick = |rng: &mut Xorshift, most: usize| {
				let mut places: Vec<usize> = (0..n).collect();
				for i in (1..n).rev() {
					places.swap(i, rng.below(i + 1));
				}
				places.truncate(1 + rng.below(most.min(n)));
				places
			};
			match rng.below(14) {
				0..=3 => Op::Sort(HandSort::ALL[rng.below(2)]),
				4 | 5 => {
					let (change, targets) = match rng.below(10) {
						0 => (Change::Strength, pick(rng, 2)),
						1 => (Change::Suit(Some(Suit::ALL[rng.below(3)])), pick(rng, 3)),
						2 => (Change::Enhance(Enhancement::Stone), pick(rng, 1)),
						3 => (Change::Enhance(Enhancement::Gold), pick(rng, 2)),
						4 => (Change::Destroy, pick(rng, 2)),
						5 => (Change::Seal(Seal::Red), pick(rng, 1)),
						9 if rolled < sizes.rolls => {
							rolled *= 3;
							(Change::Edition(None), vec![p])
						}
						// Random for the whole hand.
						6 if rolled < sizes.rolls => {
							rolled *= 4;
							(Change::Suit(None), (0..n).collect())
						}
						7 if rolled == 1 && sizes.rolls >= 8 => {
							rolled *= 13;
							(Change::Rank(None), (0..n).collect())
						}
						_ => (Change::Enhance(Enhancement::Base), pick(rng, 2)),
					};
					Op::Effect(change, targets)
				}
				6 if n >= 2 => {
					let source = (p + 1 + rng.below(n - 1)) % n;
					Op::Effect(
						Change::Copy(u16::try_from(source).expect("few")),
						vec![p],
					)
				}
				7 => Op::Move(p, rng.below(n)),
				8 => Op::Reveal(p),
				9 if !sizes.faces_up => Op::Conceal(p),
				10 => Op::Play(p),
				11 => Op::Discard(p),
				12 if table.made < 2 => Op::Create(Some(p), CardFace::of(&table.hand[p].card)),
				13 if table.made < 2 => Op::Create(
					None,
					CardFace::of(&PlayingCard::new(0, Suit::Spades, Rank::ALL[rng.below(13)])),
				),
				_ => Op::Sort(HandSort::ALL[rng.below(2)]),
			}
		};
		let mut next = table.clone();
		let done = next.run(&op, &|d| order[d], &mut |k| rng.below(k));
		if done.is_some() {
			*table = next;
			ops.push(op);
		}
	}
	(ops, table.log.clone())
}

type Outcome = (Vec<(Occ, Face)>, Ending);

struct Truth {
	law: Law,
	faces: BTreeMap<Occ, BTreeMap<CardFace, f64>>,
	/// The faces of the hand and the cards of the deck that worlds end with,
	/// and how likely each is.
	held: BTreeMap<Outcome, f64>,
}

/// The chance that a random order of the cards of `above` has each first card
/// above its second, by listing the orders.
fn chance(above: &BTreeSet<(u32, u32)>) -> f64 {
	let ids: Vec<u32> = above.iter().flat_map(|&(a, b)| [a, b]).collect::<BTreeSet<_>>().into_iter().collect();
	let all = orders(ids.len(), ids.len());
	let good = all.iter().filter(|order| {
		let place = |id: u32| order.iter().position(|&i| ids[i] == id);
		above.iter().all(|&(a, b)| place(a) < place(b))
	});
	num::float(good.count()) / num::float(all.len())
}

/// Every world with the same public log, with its probability: by the declared
/// law, or with `exact` by the game's own comparator, every deal being as
/// likely as another.
fn brute(deck: &[PlayingCard], ops: &[Op], log: &PublicLog, exact: bool) -> Truth {
	let mut held: BTreeMap<Outcome, f64> = BTreeMap::new();
	let draws = ops.iter().filter(|o| matches!(o, Op::Draw { .. })).count();
	// How many values each random effect has.
	let rolls: Vec<usize> = ops
		.iter()
		.filter_map(|o| match o {
			Op::Effect(Change::Suit(None), _) => Some(4),
			Op::Effect(Change::Rank(None), _) => Some(13),
			Op::Effect(Change::Edition(None), _) => Some(3),
			Op::Add(face) if face.pips.is_none() => Some(52),
			_ => None,
		})
		.collect();
	let mut law = Law::new();
	let mut faces: BTreeMap<Occ, BTreeMap<CardFace, f64>> = BTreeMap::new();
	let mut total = 0.0;
	let mut order = Vec::new();
	let mut chances: HashMap<BTreeSet<(u32, u32)>, f64> = HashMap::new();
	fn deals(n: usize, k: usize, order: &mut Vec<usize>, each: &mut dyn FnMut(&[usize])) {
		if order.len() == k {
			return each(order);
		}
		for c in 0..n {
			if !order.contains(&c) {
				order.push(c);
				deals(n, k, order, each);
				order.pop();
			}
		}
	}
	let decks = pips(deck);
	let adds = ops.iter().filter(|o| matches!(o, Op::Add(_))).count();
	deals(deck.len() + adds, draws, &mut order, &mut |order| {
		let cases: usize = rolls.iter().product();
		for (truth, case) in decks.iter().flat_map(|d| (0..cases).map(move |c| (d, c))) {
			let mut table = Table::new(truth);
			table.follow = (!exact).then_some(log);
			let (mut left, mut at) = (case, 0);
			let mut matched = 0;
			let ran = ops.iter().all(|op| {
				let ok = table
					.run(op, &|d| order[d], &mut |k| {
						let v = left % k;
						left /= k;
						at += 1;
						v
					})
					.is_some();
				let events = &table.log.events;
				let same = ok
					&& events.len() <= log.events.len()
					&& events[matched..] == log.events[matched..events.len()];
				matched = events.len();
				same
			});
			if !ran || table.log != *log {
				continue;
			}
			let above = std::mem::take(&mut table.above);
			let weight = *chances
				.entry(above)
				.or_insert_with_key(|above| chance(above));
			if weight == 0.0 {
				continue;
			}
			total += weight;
			let key: Vec<(Occ, u64, u64)> = drawn_occs(ops, log)
				.into_iter()
				.zip(order.iter().map(|&c| {
					let card = table.card(c);
					let fronts = deck.get(c).map_or(card.latent, |d| d.latent);
					taken(&card, fronts)
				}))
				.map(|(o, (a, b))| (o, a, b))
				.collect();
			*law.entry(key).or_default() += weight;
			let mut hand: Vec<(Occ, Face)> = table.hand.iter().map(|h| (h.occ, Face::of(&h.card))).collect();
			hand.sort_unstable();
			*held.entry((hand, ending(table.left()))).or_default() += weight;
			for h in &table.hand {
				*faces
					.entry(h.occ)
					.or_default()
					.entry(CardFace::of(&h.card))
					.or_default() += weight;
			}
		}
	});
	law.values_mut().for_each(|w| *w /= total);
	faces.values_mut().flat_map(|f| f.values_mut()).for_each(|w| *w /= total);
	held.values_mut().for_each(|w| *w /= total);
	Truth { law, faces, held }
}

fn drawn_occs(_: &[Op], log: &PublicLog) -> Vec<Occ> {
	log.events
		.iter()
		.filter_map(|e| match e {
			Event::Draw(o) => Some(*o),
			_ => None,
		})
		.collect()
}

/// Every world of the solver over its draws, with its probability.
fn solved(solution: &mut Solution, draws: &[Occ]) -> Law {
	solved_by(solution, draws, |walk, c| {
		let latent = &walk.branch.latent;
		let fronts = latent.class(c).map_or(0, |k| latent.classes[k][0].latent);
		taken(&walk.branch.cards[c], fronts)
	})
}

/// The same, with each draw told apart by `name`.
fn solved_by(solution: &mut Solution, draws: &[Occ], name: impl Fn(&Walk, usize) -> (u64, u64)) -> Law {
	let mut law = Law::new();
	let (occs, total) = (solution.occs.clone(), solution.total);
	let each = solution.each(&mut |walk, share| {
		let mut paths = Vec::new();
		let start = walk.start();
		let all = walk.ways()?;
		let open: Vec<Vec<usize>> = walk.groups.iter().map(|g| g.nodes.clone()).collect();
		each_path(walk, 0, start, open, &mut Vec::new(), 1.0, &mut paths);
		for (chosen, weight) in paths {
			let cards: BTreeMap<Occ, usize> = walk
				.fixed
				.iter()
				.chain(&chosen)
				.map(|&(node, card)| (occs[node], card))
				.collect();
			let key: Vec<(Occ, u64, u64)> = draws
				.iter()
				.map(|o| {
					let (a, b) = name(walk, cards[o]);
					(*o, a, b)
				})
				.collect();
			*law.entry(key).or_default() += weight / all * share / total;
		}
		Ok(())
	});
	each.expect("counted before");
	law
}

fn each_path(
	walk: &mut Walk, at: usize, state: Vec<u16>, open: Vec<Vec<usize>>,
	taken: &mut Vec<(usize, usize)>, weight: f64, out: &mut Vec<(Vec<(usize, usize)>, f64)>,
) {
	if walk.done(&state) {
		let share = walk.finish(at, &state).expect("counted before");
		out.push((taken.clone(), weight * share));
		return;
	}
	if at == walk.cards.len() || walk.stuck(at, &state) {
		return;
	}
	for (take, share, next, leaves) in walk.takes(at, &state).expect("counted before") {
		let then = at + usize::from(leaves);
		let weight = weight * share;
		match take {
			Take::Nothing => each_path(walk, then, next, open.clone(), taken, weight, out),
			Take::Single(i) => {
				taken.push((walk.single[i], walk.cards[at]));
				each_path(walk, then, next, open.clone(), taken, weight, out);
				taken.pop();
			}
			Take::Group(g) => {
				// The share is for all the draws of the group.
				let weight = weight / num::float(open[g].len());
				for k in 0..open[g].len() {
					let mut open = open.clone();
					let node = open[g].remove(k);
					taken.push((node, walk.cards[at]));
					each_path(walk, then, next.clone(), open, taken, weight, out);
					taken.pop();
				}
			}
		}
	}
}

fn close(a: &Law, b: &Law) -> Result<(), String> {
	for key in a.keys().chain(b.keys()) {
		let (x, y) = (
			a.get(key).copied().unwrap_or(0.0),
			b.get(key).copied().unwrap_or(0.0),
		);
		if (x - y).abs() > 1e-9 {
			return Err(format!("{key:?}: brute force {x}, solver {y}"));
		}
	}
	Ok(())
}

#[derive(Default, Debug)]
struct Seen_ {
	cases: usize,
	/// Cases with hidden pips.
	latent: usize,
	sorts: usize,
	effects: BTreeMap<String, usize>,
	creates: usize,
	uncertain: usize,
	/// Cases where the order of cards that show the same moves the law.
	weighed: usize,
	largest_branches: usize,
	largest_states: usize,
}

type Marginals = BTreeMap<Occ, BTreeMap<CardFace, f64>>;

fn near(expected: &Marginals, got: &Marginals) -> Result<(), String> {
	for (occ, expected) in expected {
		let got = &got[occ];
		for face in expected.keys().chain(got.keys()) {
			let (x, y) = (
				expected.get(face).copied().unwrap_or(0.0),
				got.get(face).copied().unwrap_or(0.0),
			);
			if (x - y).abs() > 1e-9 {
				return Err(format!("marginal of {occ} at {face:?}: {x} against {y}"));
			}
		}
	}
	Ok(())
}

/// The count of `log` against brute force: the law over the cards drawn, the
/// marginals, the same bits from a second count, no say for the order of the
/// deck, and dealt worlds that replay to the log, as frequent as they are
/// likely where `frequencies` says to check.
fn check_log(
	deck: &[PlayingCard], ops: &[Op], log: &PublicLog, seed: u64, frequencies: bool,
	seen: &mut Seen_,
) -> Result<(), String> {
	let draws = drawn_occs(ops, log);
	let describe = |why: String| format!("seed {seed}: {why}\ndeck {:?}\nops {ops:?}\nlog {:?}", deck.iter().map(|c| (c.core.id, c.suit, c.rank, c.orig_suit, c.enhancement, c.core.edition, c.latent)).collect::<Vec<_>>(), log.events);
	let solve = |e: SolveError| describe(format!("{e:?}"));
	let mut solution = Solution::of(deck, log).map_err(solve)?;
	let Truth {
		law: truth,
		faces,
		held,
	} = brute(deck, ops, log, false);
	let law = solved(&mut solution, &draws);
	close(&truth, &law).map_err(describe)?;
	let marginals = solution.marginals().map_err(solve)?;
	near(&faces, &marginals).map_err(describe)?;
	let bits = |m: &Marginals| -> Vec<(Occ, CardFace, u64)> {
		m.iter().flat_map(|(&o, f)| f.iter().map(move |(&face, p)| (o, face, p.to_bits()))).collect()
	};
	let mut again = Solution::of(deck, log).map_err(solve)?;
	if bits(&again.marginals().map_err(solve)?) != bits(&marginals) {
		return Err(describe("marginals differ between two counts".into()));
	}
	let first = solution.sample(&mut Xorshift::new(seed + 7)).map_err(solve)?;
	let second = again.sample(&mut Xorshift::new(seed + 7)).map_err(solve)?;
	if format!("{first:?}") != format!("{second:?}") {
		return Err(describe("the same seed draws different worlds".into()));
	}
	let turned: Vec<PlayingCard> = deck.iter().rev().copied().collect();
	let other = Solution::of(&turned, log).and_then(|mut s| s.marginals()).map_err(solve)?;
	near(&marginals, &other).map_err(|e| describe(format!("the order of the deck: {e}")))?;
	// A sampled world replays to the same log.
	for k in 0..3 {
		let world = solution.sample(&mut Xorshift::new(seed * 31 + k + 1)).map_err(solve)?;
		let left = ending(world.left.iter());
		let fits = held.keys().any(|(hand, deck)| {
			*deck == left && hand.iter().all(|(o, face)| Face::of(&world.drawn[o]) == *face)
		});
		if !fits {
			return Err(describe(format!("sampled a world that does not fit: {world:?}")));
		}
	}
	if frequencies {
		dealt_as_often(&mut solution, &held, seed).map_err(describe)?;
	}
	seen.cases += 1;
	seen.latent += usize::from(deck.iter().any(|c| c.latent != 0));
	for e in &log.events {
		match e {
			Event::Sort(..) => seen.sorts += 1,
			Event::Effect { change, .. } => {
				let name = format!("{change:?}");
				let name = name.split('(').next().unwrap_or("").to_owned();
				*seen.effects.entry(name).or_default() += 1;
			}
			Event::Create { .. } => seen.creates += 1,
			_ => {}
		}
	}
	seen.uncertain += usize::from(truth.len() > 1);
	let mut weighed = false;
	solution
		.each(&mut |walk, _| {
			weighed |= !walk.above.is_empty();
			Ok(())
		})
		.map_err(solve)?;
	seen.weighed += usize::from(weighed);
	let (branches, states) = solution.size();
	seen.largest_branches = seen.largest_branches.max(branches);
	seen.largest_states = seen.largest_states.max(states);
	Ok(())
}

fn small_case(seed: u64, sizes: &Sizes) -> (Vec<PlayingCard>, Vec<Op>, PublicLog) {
	let mut rng = Xorshift::new(crate::rng::splitmix64(seed));
	let n = sizes.deck.0 + rng.below(sizes.deck.1 - sizes.deck.0 + 1);
	let mut deck = small_deck(&mut rng, n);
	let hidden = if sizes.latent > 0 { rng.below(sizes.latent + 1) } else { 0 };
	let mut fronts = 0;
	for i in 0..hidden {
		// Now and then two that may hide the same fronts.
		if fronts == 0 || rng.below(2) == 0 {
			fronts = 0;
			for _ in 0..1 + rng.below(3) {
				let (suit, rank) = (rng.below(3), [0, 10, 11, 12][rng.below(4)]);
				fronts |= 1 << (suit * 13 + rank);
			}
		}
		deck[i].enhancement = Enhancement::Stone;
		deck[i].core.edition = None;
		deck[i].latent = fronts;
		deck[i].orig_suit = Suit::Spades;
		(deck[i].suit, deck[i].rank) = (Suit::Spades, Rank::Two);
	}
	let worlds = pips(&deck);
	let real = worlds[rng.below(worlds.len())].clone();
	let mut order: Vec<usize> = (0..n + sizes.adds).collect();
	for i in (1..order.len()).rev() {
		order.swap(i, rng.below(i + 1));
	}
	let (ops, log) = history(&mut rng, &mut Table::new(&real), &order, sizes);
	(deck, ops, log)
}

/// Over many deals each world is as frequent as brute force says (6 standard
/// errors), and none it gives no weight is dealt.
fn dealt_as_often(
	solution: &mut Solution, held: &BTreeMap<Outcome, f64>, seed: u64,
) -> Result<(), String> {
	const DEALS: u32 = 2000;
	let hand: Vec<Occ> = held
		.keys()
		.next()
		.ok_or("no world")?
		.0
		.iter()
		.map(|x| x.0)
		.collect();
	let mut rng = Xorshift::new(seed + 11);
	let mut dealt: BTreeMap<&Outcome, u32> = BTreeMap::new();
	for _ in 0..DEALS {
		let world = solution.sample(&mut rng).map_err(|e| format!("{e:?}"))?;
		let faces = hand
			.iter()
			.map(|o| (*o, Face::of(&world.drawn[o])))
			.collect();
		let outcome = (faces, ending(world.left.iter()));
		let Some((known, _)) = held.get_key_value(&outcome) else {
			return Err(format!("dealt a world of no weight: {world:?}"));
		};
		*dealt.entry(known).or_default() += 1;
	}
	let n = f64::from(DEALS);
	for (outcome, &p) in held {
		let f = f64::from(dealt.get(outcome).copied().unwrap_or(0)) / n;
		if (f - p).abs() > 6.0 * (p * (1.0 - p) / n).sqrt() + 6.0 / n {
			return Err(format!("{outcome:?} dealt at {f}, brute force {p}"));
		}
	}
	Ok(())
}

fn report(seen: &Seen_, failures: &[String], count: u64) {
	println!("{seen:?}");
	for failure in failures {
		println!("failed: {}", failure.lines().next().unwrap_or_default());
	}
	assert!(
		failures.is_empty(),
		"{} of {count} failed; first:\n{}",
		failures.len(),
		failures.iter().min_by_key(|f| f.len()).expect("one")
	);
}

fn sweep(first: u64, count: u64, sizes: &Sizes) {
	let mut seen = Seen_::default();
	let mut failures = Vec::new();
	for seed in first..first + count {
		let (deck, ops, log) = small_case(seed, sizes);
		if let Err(e) = check_log(&deck, &ops, &log, seed, seed.is_multiple_of(25), &mut seen) {
			failures.push(e);
		}
	}
	report(&seen, &failures, count);
}

fn env(name: &str, default: u64) -> u64 {
	std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn small_histories_match_brute_force() {
	let sizes = Sizes {
		latent: 0,
		deck: (5, 6),
		draws: 4,
		ops: 14,
		adds: 0,
		rolls: 8,
		faces_up: false,
	};
	sweep(env("ORACLE_FIRST", 0), env("ORACLE_CASES", 600), &sizes);
}

#[test]
fn longer_histories_match_brute_force() {
	let sizes = Sizes {
		latent: 0,
		deck: (7, 8),
		draws: 6,
		ops: 24,
		adds: 0,
		rolls: 8,
		faces_up: false,
	};
	sweep(env("ORACLE_FIRST", 1_000_000), env("ORACLE_CASES", 60), &sizes);
}

/// The same with Stone cards whose pips never showed.
#[test]
fn hidden_pips_match_brute_force() {
	let sizes = Sizes {
		latent: 3,
		deck: (5, 6),
		draws: 4,
		ops: 16,
		adds: 0,
		rolls: 8,
		faces_up: false,
	};
	sweep(env("ORACLE_FIRST", 2_000_000), env("ORACLE_CASES", 400), &sizes);
}

/// Most of the deck hides its pips, so draws take several alike cards.
#[test]
fn many_hidden_pips_match_brute_force() {
	let sizes = Sizes {
		latent: 5,
		deck: (6, 7),
		draws: 5,
		ops: 16,
		adds: 0,
		rolls: 8,
		faces_up: false,
	};
	sweep(env("ORACLE_FIRST", 4_000_000), env("ORACLE_CASES", 300), &sizes);
}

/// The same with cards bought or made into the deck between the draws.
#[test]
fn cards_made_into_the_deck_match_brute_force() {
	let sizes = Sizes {
		latent: 2,
		deck: (4, 5),
		draws: 4,
		ops: 14,
		adds: 2,
		rolls: 8,
		faces_up: false,
	};
	sweep(env("ORACLE_FIRST", 5_000_000), env("ORACLE_CASES", 200), &sizes);
}

/// Every order of `k` of `n` cards.
fn orders(n: usize, k: usize) -> Vec<Vec<usize>> {
	let mut out = vec![Vec::new()];
	for _ in 0..k {
		out = out
			.iter()
			.flat_map(|o: &Vec<usize>| {
				(0..n).filter(|c| !o.contains(c)).map(move |c| {
					let mut o = o.clone();
					o.push(c);
					o
				})
			})
			.collect();
	}
	out
}

/// With nothing face down and no Stone front in question the law of faces is
/// the exact one, by the game's own comparator.
#[test]
fn with_nothing_face_down_the_faces_are_exact() {
	let sizes = Sizes {
		latent: 0,
		deck: (6, 7),
		draws: 5,
		ops: 20,
		adds: 0,
		rolls: 8,
		faces_up: true,
	};
	let first = env("ORACLE_FIRST", 9_000_000);
	for seed in first..first + env("ORACLE_CASES", 200) {
		let (deck, ops, log) = small_case(seed, &sizes);
		let exact = brute(&deck, &ops, &log, true);
		let mut solution = Solution::of(&deck, &log).expect("counted");
		near(&exact.faces, &solution.marginals().expect("counted")).unwrap();
		let shows = |cards: &Ending| {
			let mut faces: Vec<CardFace> = cards.iter().map(|c| c.2.appearance()).collect();
			faces.sort_unstable();
			faces
		};
		let world = solution.sample(&mut Xorshift::new(seed)).expect("dealt");
		let left = shows(&ending(world.left.iter()));
		assert!(exact.held.keys().any(|(_, deck)| shows(deck) == left), "seed {seed}");
	}
}

fn plain(id: u32, suit: Suit, rank: Rank) -> PlayingCard {
	PlayingCard::new(id, suit, rank)
}

/// `n` Sevens of Spades, which look alike, and a Two below them.
fn sevens(n: u32) -> Vec<PlayingCard> {
	let mut deck: Vec<PlayingCard> = (1..=n).map(|id| plain(id, Suit::Spades, Rank::Seven)).collect();
	deck.push(plain(n + 1, Suit::Hearts, Rank::Two));
	deck
}

/// Runs `ops` on the cards of `deck` in the order they lie, checks the count
/// against brute force and gives the chance that each draw is the Two.
fn twos(deck: &[PlayingCard], ops: &[Op]) -> Vec<f64> {
	let mut table = Table::new(deck);
	for op in ops {
		table.run(op, &|d| d, &mut |_| 0).expect("runs");
	}
	check_log(deck, ops, &table.log, 1, true, &mut Seen_::default()).unwrap();
	let two = CardFace::of(deck.last().expect("the Two"));
	let law = Solution::of(deck, &table.log).and_then(|mut s| s.marginals()).expect("counted");
	law.values().map(|faces| faces.get(&two).copied().unwrap_or(0.0)).collect()
}

const HIDDEN: Op = Op::Draw { rule: Rule::Hidden, aura: false };
const SORT: Op = Op::Sort(HandSort::Rank);

fn are(got: &[f64], expected: &[f64]) {
	let close = got.len() == expected.len() && got.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-12);
	assert!(close, "{got:?} against {expected:?}");
}

/// A pair of look-alikes is as likely sorted as a Seven above the Two, which
/// weighs 1: counted once, not once for each way the two Sevens can lie.
#[test]
fn a_look_alike_pair_weighs_as_one_order() {
	are(&twos(&sevens(2), &[HIDDEN, HIDDEN, SORT]), &[0.0, 2.0 / 3.0]);
	// The same order seen again says nothing more.
	are(&twos(&sevens(2), &[HIDDEN, HIDDEN, SORT, SORT, Op::Sort(HandSort::Suit)]), &[0.0, 2.0 / 3.0]);
}

/// A chain of `k` look-alikes has one order in `k!`.
#[test]
fn a_chain_of_look_alikes_has_one_order_in_all() {
	are(&twos(&sevens(3), &[HIDDEN, HIDDEN, HIDDEN, SORT]), &[0.0, 0.0, 0.75]);
	let five = [HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, SORT];
	are(&twos(&sevens(5), &five), &[0.0, 0.0, 0.0, 0.0, 5.0 / 6.0]);
}

/// Two pairs of one group that no sort connects fall right independently.
#[test]
fn two_pairs_no_sort_connects_weigh_a_quarter() {
	let gone = Op::Discard(0);
	let ops = [HIDDEN, HIDDEN, SORT, gone.clone(), gone, HIDDEN, HIDDEN, SORT];
	are(&twos(&sevens(4), &ops), &[0.0, 0.4, 0.0, 0.4]);
}

/// The same pips tie, whatever the enhancement, and an order between them is
/// as open.
#[test]
fn equal_pips_of_different_enhancements_tie() {
	let mut deck = sevens(2);
	deck[0].enhancement = Enhancement::Gold;
	are(&twos(&deck, &[HIDDEN, HIDDEN, SORT]), &[0.0, 2.0 / 3.0]);
}

#[test]
fn a_log_no_deal_reproduces_is_impossible() {
	let deck = sevens(2);
	let face = CardFace::of(&plain(9, Suit::Clubs, Rank::Ace));
	let log = PublicLog {
		events: vec![Event::Draw(0), Event::Seen(0, Seen::Face(face))],
	};
	assert_eq!(Solution::of(&deck, &log).expect_err("no law"), SolveError::Impossible);
}

/// Runs `ops` on `deck` in orders of chance and checks each log.
fn scripted(deck: &[PlayingCard], ops: &[Op], seeds: u64) {
	let mut seen = Seen_::default();
	let mut failures = Vec::new();
	for seed in 0..seeds {
		let mut rng = Xorshift::new(crate::rng::splitmix64(seed));
		let worlds = pips(deck);
		let real = &worlds[rng.below(worlds.len())];
		let mut order: Vec<usize> = (0..deck.len()).collect();
		for i in (1..order.len()).rev() {
			order.swap(i, rng.below(i + 1));
		}
		let mut table = Table::new(real);
		let mut ran = Vec::new();
		for op in ops {
			let mut next = table.clone();
			if next.run(op, &|d| order[d], &mut |k| rng.below(k)).is_none() {
				break;
			}
			table = next;
			ran.push(op.clone());
		}
		if let Err(e) = check_log(deck, &ran, &table.log, seed, false, &mut seen) {
			failures.push(e);
		}
	}
	report(&seen, &failures, seeds);
}

const SHOWN: Op = Op::Draw { rule: Rule::Shown, aura: false };

fn hidden_stone(id: u32, fronts: &[usize]) -> PlayingCard {
	let mut c = PlayingCard::new(id, Suit::Spades, Rank::Two);
	c.enhancement = Enhancement::Stone;
	c.orig_suit = Suit::Spades;
	c.latent = fronts.iter().fold(0, |m, &b| m | 1 << b);
	c
}

const LOW_HIGH: [usize; 2] = [0, 12];

#[test]
fn shared_rolls_match_brute_force() {
	use {Rank::*, Suit::*};
	let deck = [
		plain(1, Spades, Two),
		plain(2, Hearts, Queen),
		plain(3, Clubs, King),
		plain(4, Spades, Queen),
		plain(5, Hearts, Two),
	];
	for change in [Change::Suit(None), Change::Rank(None)] {
		let effect = Op::Effect(change, vec![0, 1, 2]);
		scripted(&deck, &[HIDDEN, HIDDEN, HIDDEN, SORT, effect, Op::Reveal(0), HIDDEN, SORT], 12);
	}
}

#[test]
fn copies_of_hidden_pips_match_brute_force() {
	let deck = [
		hidden_stone(1, &LOW_HIGH),
		hidden_stone(2, &LOW_HIGH),
		hidden_stone(3, &[13, 25]),
		plain(4, Suit::Clubs, Rank::King),
		plain(5, Suit::Hearts, Rank::Two),
	];
	// One hidden card becomes a copy of another, or a new card does.
	let death = Op::Effect(Change::Copy(0), vec![1]);
	let cryptid = Op::Create(Some(0), CardFace::of(&deck[3]));
	for copy in [death, cryptid] {
		scripted(&deck, &[HIDDEN, HIDDEN, copy, SORT, HIDDEN, SORT, Op::Reveal(0), Op::Reveal(1)], 12);
	}
}

#[test]
fn destroying_the_middle_of_an_order_keeps_the_ends_in_order() {
	let deck = [
		plain(1, Suit::Spades, Rank::Seven),
		plain(2, Suit::Spades, Rank::Seven),
		plain(3, Suit::Spades, Rank::Seven),
		plain(4, Suit::Clubs, Rank::King),
		plain(5, Suit::Hearts, Rank::Two),
	];
	let ops = [HIDDEN, HIDDEN, HIDDEN, SORT, Op::Effect(Change::Destroy, vec![1]), HIDDEN, SORT, Op::Reveal(0)];
	scripted(&deck, &ops, 40);
}

/// Stones, which look alike, set against each other and a shown card.
#[test]
fn stones_and_shown_cards_match_brute_force() {
	let mut known = plain(3, Suit::Spades, Rank::Seven);
	known.enhancement = Enhancement::Stone;
	let deck = [
		hidden_stone(1, &[0, 6, 12]),
		hidden_stone(2, &[0, 6, 12]),
		known,
		plain(4, Suit::Clubs, Rank::King),
		plain(5, Suit::Clubs, Rank::King),
	];
	let tower = Op::Effect(Change::Enhance(Enhancement::Gold), vec![0]);
	let ops = [HIDDEN, SHOWN, HIDDEN, SORT, HIDDEN, SORT, tower, SORT, Op::Reveal(1)];
	scripted(&deck, &ops, 40);
}

/// Many Stones in one sort retain the conditioned front order and all are Stone faces.
#[test]
fn many_look_alike_stones_in_one_sort_are_counted() {
	for n in [7u32, 12, 20] {
		let deck: Vec<PlayingCard> = (1..=n).map(|id| hidden_stone(id, &LOW_HIGH)).collect();
		let mut table = Table::new(&deck);
		for _ in 0..n {
			table.run(&HIDDEN, &|d| d, &mut |_| 0);
		}
		table.run(&SORT, &|d| d, &mut |_| 0);
		let mut solution = Solution::of(&deck, &table.log).expect("counted");
		let law = solution.marginals().expect("counted");
		let stone = CardFace::of(&deck[0]);
		assert!(law.values().all(|faces| (faces[&stone] - 1.0).abs() < 1e-12));
		let world = solution.sample(&mut Xorshift::new(1)).expect("dealt");
		assert_eq!(world.drawn.len(), deck.len());
		println!("{n} Stones: {:?}", solution.size());
	}
}

#[test]
fn homogeneous_stone_quotient_matches_small_exact_law() {
	// Three independently latent fronts, two constrained to relative order;
	// third is not yet in hand at the sort. Exact reference enumerates both
	// faces and the two orders of equal cards.
	let deck: Vec<PlayingCard> = (1..=3).map(|id| hidden_stone(id, &LOW_HIGH)).collect();
	let log = PublicLog { events: vec![Event::Draw(0), Event::Draw(1),
		Event::Sort(HandSort::Rank, vec![0,1]), Event::Draw(2)] };
	let mut explicit = Solution::of(&deck, &log).expect("explicit");
	let reference = solved(&mut explicit, &[0,1,2]);
	let mut exact_mass = 0.0;
	let mut walks_explicit = Vec::new();
	cases(&deck, &log, &mut |b| walks_count(b, &mut walks_explicit, None)).unwrap();
	for mut w in walks_explicit { exact_mass += w.ways().unwrap()*w.weight().unwrap(); }
	let mut walks_quotient = Vec::new();
	cases(&deck, &log, &mut |mut b| {
		let k = stone_quotient(&mut b, 0).expect("homogeneous");
		walks_count(b, &mut walks_quotient, Some(k))
	}).unwrap();
	assert_eq!(walks_quotient.len(), 1);
	let mut w = walks_quotient.pop().unwrap();
	assert!((w.ways().unwrap()*w.weight().unwrap()-exact_mass).abs() < 1e-12);
	let path: Vec<(usize, usize)> = (0..3).map(|n|(n,w.cards[0])).collect();
	let mut observed = Law::new();
	for seed in 0..8192 {
		let mut rng = Xorshift::new(seed);
		let mut dealt = Solution::dealt(&w,&path,&mut rng);
		Solution::quotient_fronts(&mut w,&mut dealt,&mut rng).unwrap();
		dealt.sort_by_key(|(n,_)| *n);
		let key = dealt.iter().map(|(n,c)| {
			let (a,b)=taken(c,deck[0].latent);
			(n.unwrap() as Occ,a,b)
		}).collect();
		*observed.entry(key).or_default() += 1.0/8192.0;
	}
	assert_eq!(reference.len(), observed.len());
	for (key,p) in reference { assert!((observed[&key]-p).abs() < 0.03, "{key:?}"); }
}

#[test]
fn mixed_stone_small_order_exact() {
	let mut known = plain(3, Suit::Spades, Rank::Seven);
	known.enhancement = Enhancement::Stone;
	let deck = [hidden_stone(1, &[0,6,12]), hidden_stone(2, &[0,6,12]), known, plain(4,Suit::Clubs,Rank::King),plain(5,Suit::Clubs,Rank::King)];
	let ops = [HIDDEN,SHOWN,HIDDEN,SORT,HIDDEN,SORT];
	let log = PublicLog { events: vec![Event::Draw(0), Event::Draw(1),Event::Seen(1, Seen::Face(CardFace::of(&deck[3]))),Event::Draw(2),Event::Sort(HandSort::Rank,vec![1,2,0]),Event::Draw(3),Event::Sort(HandSort::Rank,vec![1,2,3,0])] };
	let reference = brute(&deck,&ops,&log,false).law;
	let mut sol=Solution::of(&deck,&log).unwrap();
	let got=solved(&mut sol,&[0,1,2,3]);
	close(&reference,&got).unwrap();
}

#[test]
fn a_sampled_hidden_stone_transform_does_not_certify_its_front() {
	let mut deck=[plain(1,Suit::Spades,Rank::Seven),plain(2,Suit::Hearts,Rank::Queen)];
	for c in &mut deck { c.enhancement=Enhancement::Stone; c.front_shown=true; }
	let log=PublicLog { events: vec![Event::Draw(0), Event::Effect {
		change: Change::Suit(Some(Suit::Diamonds)), targets: vec![(0,true)], delta: vec![]
	}] };
	let mut sol=Solution::of(&deck,&log).unwrap();
	let mut observed=BTreeSet::new();
	for seed in 0..64 {
		let world=sol.sample(&mut Xorshift::new(seed)).unwrap();
		let c=world.drawn[&0];
		assert_eq!(c.suit,Suit::Diamonds);
		assert!(!c.front_shown);
		observed.insert(c.rank);
	}
	assert_eq!(observed.len(),2);
}
