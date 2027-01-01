//! What the player saw since the last moment with every card in the deck.
//! [`Record`] follows the cards and only notes what showed: nothing here
//! infers. [`solver`](super::solver) turns the [`PublicLog`] and the cards of
//! the deck it began with into the law of the unseen cards. A reshuffle starts
//! both afresh.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::HiddenWorldError;
use super::solver::{SolveError, Solution, hypothesis_sort_key};
use crate::actions::Action;
use crate::card::{CardFace, CardMask, Consumable, HandSort, Kind, PlayingCard};
use crate::data::{Back, Edition, Enhancement, P_CARDS_SORTED, Rank, Seal, Spectral, Suit, Tarot};
use crate::game::{Area, Areas, Game};
use crate::num;
use crate::rng::{Xorshift, splitmix64};

/// The public name of a card the player can follow from the deck on.
pub(crate) type Occ = u16;

/// What one look told of a card's face at that moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
	/// The card shows.
	Face(CardFace),
	/// The Mark dealt it: face down exactly if it is a face card.
	FaceCard(bool),
	/// Whether it has an edition (an Aura's legality tells).
	Edition(bool),
}

/// What a consumable does to the face of each target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change {
	Strength,
	/// `None`: a suit drawn at random, the same for all targets (Sigil).
	Suit(Option<Suit>),
	/// `None`: a rank drawn at random, the same for all targets (Ouija).
	Rank(Option<Rank>),
	Enhance(Enhancement),
	Seal(Seal),
	/// Aura; `None`: rolled.
	Edition(Option<Edition>),
	/// Death: the target takes the face the card `Occ` has now.
	Copy(Occ),
	Destroy,
	/// The bits of a new permanent bonus (Hiker on a card that shows).
	Bonus(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Event {
	/// A card left the deck. What showed of it follows as [`Event::Seen`].
	Draw(Occ),
	Seen(Occ, Seen),
	/// The hand was sorted: the order it then lay in.
	Sort(HandSort, Vec<Occ>),
	/// A consumable. `targets` say whether each lay face down, and `delta` how
	/// the appearances the deck view lists as remaining changed.
	Effect {
		change: Change,
		targets: Vec<(Occ, bool)>,
		delta: Vec<(CardFace, i32)>,
	},
	/// A card made straight into the deck, newer than every card before it:
	/// only draws from here on can take it.
	Add { face: CardFace, id: u32, birth: u64 },
	/// A new card, made face up, newer than every card before it: a copy of
	/// `from` or one with its own face.
	Create {
		occ: Occ,
		from: Option<Occ>,
		face: CardFace,
		/// Its id and the bits of its tie key, both from the order in which
		/// cards are made.
		id: u32,
		birth: u64,
	},
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PublicLog {
	pub events: Vec<Event>,
}

/// Every front a card can have.
const EVERY_FRONT: u64 = (1 << 52) - 1;

/// A card the log follows.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Followed {
	/// The card's id: it is there for as long as some card has it.
	id: u32,
	/// The face it last showed.
	face: Option<CardFace>,
	/// Whether the deck view lists it as remaining.
	listed: bool,
	/// The suit it was dealt with.
	orig: Suit,
}

/// Cards the player cannot tell apart as to which is which: the id and dealt
/// suit of each that has been among them.
type Twins = BTreeMap<u32, Suit>;

/// A consumable in flight.
#[derive(Clone, Debug, Default, PartialEq)]
struct Pending {
	/// What it does to the targets; `None` if it only destroys or copies.
	change: Option<Change>,
	targets: Vec<Occ>,
	/// The card it, or a play, makes copies of.
	source: Option<Occ>,
	/// Targets that showed and left for the deck before the action ended, with
	/// the face it left them.
	gone_back: Vec<(Occ, CardFace)>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Record {
	/// The cards of the deck the log began with, as the player knows them.
	deck: Arc<Vec<PlayingCard>>,
	log: PublicLog,
	/// The ids of the playing cards there are: any other card is new.
	known: BTreeSet<u32>,
	cards: BTreeMap<Occ, Followed>,
	/// The appearances the deck view lists as remaining.
	listed: BTreeMap<CardFace, i32>,
	next: Occ,
	pending: Option<Pending>,
	/// What the log could not explain or count. No world can be dealt then.
	broken: Option<HiddenWorldError>,
	/// The cards were taken over without their history, so the player cannot
	/// know which birth is which among cards that sort alike.
	imported: bool,
	/// The native initial public roster has the specified deterministic birth order.
	birth_roster: bool,
	/// Cards from this id on were made in sight, so their age is known: above
	/// every id once a card was changed out of sight.
	new_from: u32,
	/// Apart from each other: the cards of each looked alike when one of them
	/// was changed or destroyed, so which is left as what is not public.
	alike: Vec<Twins>,
	/// Cards seen to change, each with the face it had, until
	/// [`look`](Self::look) finds what else looked like it.
	changed: Vec<(u32, Suit, CardFace)>,
	/// Equal appearances before the observed action, not after its transformations.
	before_twins: BTreeMap<CardFace, Twins>,
}

impl From<SolveError> for HiddenWorldError {
	fn from(e: SolveError) -> HiddenWorldError {
		match e {
			SolveError::Impossible => HiddenWorldError::Infeasible,
			SolveError::Resource { limit, count } => HiddenWorldError::Resource { limit, count },
			SolveError::Inconsistent(what) => HiddenWorldError::Inconsistent(what),
		}
	}
}

/// Every playing card with whether its face shows.
fn owned(a: &Areas) -> impl Iterator<Item = (&PlayingCard, bool)> {
	let up = |c: &'_ PlayingCard| !c.core.face_down;
	a.deck
		.iter()
		.map(|c| (c, false))
		.chain(a.hand.cards.iter().map(move |c| (c, up(c))))
		.chain(a.play.iter().map(move |c| (c, up(c))))
		.chain(a.discard.iter().map(|c| (c, !c.wheel_flipped)))
}

/// The appearances the deck view lists as remaining.
fn census(a: &Areas) -> BTreeMap<CardFace, i32> {
	let mut out = BTreeMap::new();
	for (c, shows) in owned(a) {
		if !shows {
			*out.entry(CardFace::of(c)).or_default() += 1;
		}
	}
	out
}

fn add(to: &mut BTreeMap<CardFace, i32>, face: CardFace, n: i32) {
	let entry = to.entry(face).or_default();
	*entry += n;
	if *entry == 0 {
		to.remove(&face);
	}
}

/// The card as the next log knows it: its face, original suit and place in
/// the order cards were made.
fn identity(c: &PlayingCard) -> PlayingCard {
	let mut card = PlayingCard::new(c.core.id, c.suit, c.rank);
	card.orig_suit = c.orig_suit;
	card.enhancement = c.enhancement;
	card.core.edition = c.core.edition;
	card.seal = c.seal;
	card.perma_bonus = c.perma_bonus;
	card.front_shown = c.front_shown;
	card.hypothetical_ui_key = Some(c.hypothetical_ui_key.unwrap_or_else(|| c.unique_val()));
	card
}

/// What a consumable does to the face of the cards it is used on.
fn change_of(kind: Consumable) -> Option<Change> {
	use Spectral as S;
	use Tarot as T;
	Some(match kind {
		Consumable::Tarot(t) => match t {
			T::Magician => Change::Enhance(Enhancement::Lucky),
			T::Empress => Change::Enhance(Enhancement::Mult),
			T::Heirophant => Change::Enhance(Enhancement::Bonus),
			T::Lovers => Change::Enhance(Enhancement::Wild),
			T::Chariot => Change::Enhance(Enhancement::Steel),
			T::Justice => Change::Enhance(Enhancement::Glass),
			T::Devil => Change::Enhance(Enhancement::Gold),
			T::Tower => Change::Enhance(Enhancement::Stone),
			T::Star => Change::Suit(Some(Suit::Diamonds)),
			T::Moon => Change::Suit(Some(Suit::Clubs)),
			T::Sun => Change::Suit(Some(Suit::Hearts)),
			T::World => Change::Suit(Some(Suit::Spades)),
			T::Strength => Change::Strength,
			_ => return None,
		},
		Consumable::Spectral(s) => match s {
			S::Talisman => Change::Seal(Seal::Gold),
			S::DejaVu => Change::Seal(Seal::Red),
			S::Trance => Change::Seal(Seal::Blue),
			S::Medium => Change::Seal(Seal::Purple),
			S::Aura => Change::Edition(None),
			S::Sigil => Change::Suit(None),
			S::Ouija => Change::Rank(None),
			_ => return None,
		},
		_ => return None,
	})
}

impl Record {
	/// A front witnessed for this public occurrence, not the sampled/raw
	/// card that happens to occupy it. A known original Stone class with one
	/// possible front is also evidence before any mutation of that roster.
	pub(crate) fn stone_front_witness(&self, occ: Occ) -> Option<(Suit, Rank)> {
		let mut known: BTreeMap<Occ, (Suit, Rank)> = BTreeMap::new();
		let mut untouched = true;
		for event in &self.log.events {
			match event {
				Event::Seen(o, Seen::Face(face)) => {
					if let Some(pips) = face.pips {
						known.insert(*o, pips);
					} else if untouched && !known.contains_key(o) {
						let mut class = self.deck.iter().filter(|c| CardFace::of(c) == *face);
						if let Some(first) = class.next()
							&& first.front_shown && first.latent == 0
							&& class.all(|c| c.front_shown && c.latent == 0
								&& (c.suit,c.rank) == (first.suit,first.rank))
						{
							known.insert(*o, (first.suit,first.rank));
						}
					}
				}
				Event::Effect { change, targets, .. } => {
					untouched = false;
					let source = match change { Change::Copy(o) => known.get(o).copied(), _ => None };
					for &(o,_) in targets {
						let was = known.get(&o).copied();
						let now = match *change {
							Change::Strength => was.map(|(s,r)| (s,r.raised())),
							Change::Suit(Some(s)) => was.map(|(_,r)| (s,r)),
							Change::Rank(Some(r)) => was.map(|(s,_)| (s,r)),
							Change::Copy(_) => source,
							Change::Suit(None) | Change::Rank(None) | Change::Destroy => None,
							_ => was,
						};
						if let Some(front) = now { known.insert(o,front); }
						else { known.remove(&o); }
					}
				}
				Event::Create { occ, from, face, .. } => {
					untouched = false;
					if let Some(front) = face.pips.or_else(|| from.and_then(|o| known.get(&o).copied())) {
						known.insert(*occ, front);
					}
				}
				Event::Add { .. } => untouched = false,
				_ => {}
			}
		}
		known.get(&occ).copied()
	}

	/// A fixed public suit/rank change can be known to leave a witnessed
	/// Stone front unchanged. A random roll is never inferred from its raw
	/// physical outcome here, even when it happens to be a no-op.
	pub(crate) fn unchanged_stone_front(&self, occ: Occ) -> bool {
		let Some((suit,rank)) = self.stone_front_witness(occ) else { return false; };
		match self.pending.as_ref().and_then(|p| p.change) {
			Some(Change::Suit(Some(s))) => s == suit,
			Some(Change::Rank(Some(r))) => r == rank,
			_ => false,
		}
	}

	/// The record from here on. The history of cards already out of the deck
	/// is unknown, so they count as just drawn.
	pub(crate) fn start(a: &mut Areas) -> Record {
		let new_from = owned(a).map(|x| x.0.core.id).max().map_or(1, |id| id + 1);
		let deck = fresh_deck(a, new_from, &[]);
		let mut record = Record {
			log: PublicLog::default(),
			known: owned(a).map(|x| x.0.core.id).collect(),
			cards: BTreeMap::new(),
			listed: BTreeMap::new(),
			next: 1,
			pending: None,
			broken: None,
			imported: false,
			birth_roster: false,
			new_from,
			alike: Vec::new(),
			changed: Vec::new(),
			before_twins: twin_classes(a),
			deck: Arc::new(Vec::new()),
		};
		for c in &deck {
			add(&mut record.listed, CardFace::of(c), 1);
		}
		record.deck = Arc::new(deck);
		for c in &mut a.deck {
			c.public_occ = 0;
		}
		let out = a.hand.cards.iter_mut().chain(&mut a.play);
		let out = out.map(|c| {
			let shows = !c.core.face_down;
			(c, shows)
		});
		let thrown = a.discard.iter_mut().map(|c| {
			let shows = !c.wheel_flipped;
			(c, shows)
		});
		for (c, shows) in out.chain(thrown) {
			record.draw(c, shows, false);
		}
		record
	}

	/// At the actual first action of a new run, the standard/Abandoned roster
	/// is public and the source creates it in literal P_CARDS key order.
	/// A mismatch (including an injected test roster) is never an authority.
	pub(crate) fn start_run(a: &mut Areas, back: Back) -> Record {
		let mut r = Self::start(a);
		if matches!(back, Back::Checkered | Back::Erratic)
			|| !a.hand.cards.is_empty() || !a.play.is_empty() || !a.discard.is_empty() {
			return r;
		}
		let expected: Vec<_> = P_CARDS_SORTED.into_iter()
			.filter(|&(_, rank)| back != Back::Abandoned || !rank.is_face()).collect();
		r.birth_roster = r.deck.len() == expected.len() && r.deck.iter()
			.zip(expected).enumerate().all(|(i,(c,(s,q)))|
				c.core.id == u32::try_from(i + 1).expect("small deck")
				&& (c.suit,c.rank,c.orig_suit) == (s,q,s)
				&& c.enhancement == Enhancement::Base && c.core.edition.is_none()
				&& c.seal.is_none() && c.perma_bonus == 0.0);
		r
	}

	/// [`start`](Self::start) for a game taken over without its history.
	pub(crate) fn imported(a: &mut Areas) -> Record {
		let mut record = Record {
			imported: true,
			new_from: u32::MAX,
			..Record::start(a)
		};
		record.deck = Arc::new(fresh_deck(a, u32::MAX, &[]));
		record
	}

	/// The card `id` was changed or destroyed in view while it showed `old`:
	/// the player cannot tell whether it or a card that still does was the one.
	fn mix_twins(&mut self, id: u32, orig: Suit, old: CardFace) {
		// Once everything is made up from the looks there is nothing to hide.
		if self.new_from == u32::MAX
			|| self.log.events.iter().any(|e| matches!(e, Event::Effect { targets, .. } if targets.iter().any(|t| t.1)))
		{
			// A concealed effect made the current physical membership of
			// equal faces unknowable. The occurrence log already models its
			// change; never add a raw post-effect twin class. Commit will
			// retire the old birth associations at the reshuffle boundary.
			return;
		}
		// A card which acquires `old` in this very action was not an
		// indistinguishable alternative at the time the target was chosen.
		if let Some(mut ids) = self.before_twins.get(&old).cloned()
			&& ids.contains_key(&id) && ids.len() > 1
		{
			ids.insert(id, orig);
			mix(&mut self.alike, ids);
		}
	}

	/// A card left the deck.
	fn draw(&mut self, c: &mut PlayingCard, shows: bool, face_card: bool) {
		let occ = self.next;
		self.next += 1;
		c.public_occ = occ;
		self.log.events.push(Event::Draw(occ));
		if face_card {
			self.log.events.push(Event::Seen(occ, Seen::FaceCard(true)));
		}
		self.cards.insert(
			occ,
			Followed {
				id: c.core.id,
				face: None,
				listed: true,
				orig: c.orig_suit,
			},
		);
		if shows {
			self.show(occ, CardFace::of(c));
		}
	}

	/// The card `occ` shows `face` for the first time since it was hidden.
	fn show(&mut self, occ: Occ, face: CardFace) {
		let Some(card) = self.cards.get_mut(&occ) else {
			return;
		};
		if card.listed {
			add(&mut self.listed, card.face.unwrap_or(face), -1);
			card.listed = false;
		} else if let Some(old) = card.face.filter(|&old| old != face) {
			self.changed.push((card.id, card.orig, old));
		}
		card.face = Some(face);
		self.log.events.push(Event::Seen(occ, Seen::Face(face)));
	}

	/// A Joker or a rule changed the card `occ`, which shows.
	fn altered(&mut self, occ: Occ, face: CardFace) {
		// A change still being made is recorded once, as the effect it is.
		let pending = self.pending.as_ref();
		if pending.is_some_and(|p| p.change.is_some() && p.targets.contains(&occ)) {
			return;
		}
		let Some(card) = self.cards.get(&occ) else {
			return;
		};
		if let Some(old) = card.face.filter(|&old| old != face && !card.listed) {
			for change in changes(old, face) {
				self.log.events.push(Event::Effect {
					change,
					targets: vec![(occ, false)],
					delta: Vec::new(),
				});
			}
			self.show(occ, face);
		}
	}

	/// A card arrives in a pile. `shows`: its face can be seen there;
	/// `marked`: The Mark chose whether it lies face down.
	pub(crate) fn moved(&mut self, c: &mut PlayingCard, to_deck: bool, shows: bool, marked: bool) {
		// What changed it where it lay.
		self.altered(c.public_occ, CardFace::of(c));
		if to_deck {
			// A pick from a pack puts its cards back at once.
			if let Some(p) = &mut self.pending
				&& p.change.is_some()
				&& p.targets.contains(&c.public_occ)
				&& self.cards.get(&c.public_occ).is_some_and(|x| x.face.is_some() && !x.listed)
			{
				p.gone_back.push((c.public_occ, CardFace::of(c)));
			}
			if let Some(card) = self.cards.get_mut(&c.public_occ)
				&& !card.listed
			{
				add(&mut self.listed, CardFace::of(c), 1);
				card.listed = true;
			}
			c.public_occ = 0;
		} else if c.public_occ == 0 {
			// A card made this moment is noted when it is next looked at.
			if self.known.contains(&c.core.id) {
				self.draw(c, shows, marked && !shows);
			}
		} else if shows && self.cards.get(&c.public_occ).is_some_and(|x| x.face.is_none()) {
			self.show(c.public_occ, CardFace::of(c));
		}
	}

	/// The hand has just been sorted.
	pub(crate) fn sorted(&mut self, a: &mut Areas) {
		self.look(a, false);
		let hand = a.hand.cards.iter().map(|c| c.public_occ).collect();
		self.log.events.push(Event::Sort(a.hand.order, hand));
	}

	/// A consumable is about to be used on the hand places `targets`, or the
	/// hand places `targets` are about to be played.
	pub(crate) fn begin(&mut self, a: &mut Areas, kind: Option<Consumable>, targets: CardMask) {
		self.settle(a);
		let hand = &a.hand.cards;
		let mut chosen: Vec<Occ> = targets
			.indices()
			.filter_map(|i| hand.get(usize::from(i)).map(|c| c.public_occ))
			.collect();
		let mut pending = Pending::default();
		match kind {
			// The rightmost is the card the others become.
			Some(Consumable::Tarot(Tarot::Death)) => {
				pending.source = chosen.pop();
				pending.change = pending.source.map(Change::Copy);
			}
			Some(Consumable::Spectral(Spectral::Sigil | Spectral::Ouija)) => {
				chosen = hand.iter().map(|c| c.public_occ).collect();
				pending.change = kind.and_then(change_of);
			}
			Some(kind) => {
				pending.change = change_of(kind);
				pending.source = chosen.first().copied();
			}
			// A play: DNA copies the only card played.
			None => {
				pending.source = (chosen.len() == 1).then(|| chosen[0]);
				chosen.clear();
			}
		}
		if pending.change == Some(Change::Edition(None)) {
			// An Aura goes on a card without an edition only.
			for &occ in &chosen {
				if self.cards.get(&occ).is_some_and(|c| c.face.is_none()) {
					self.log.events.push(Event::Seen(occ, Seen::Edition(false)));
				}
			}
		}
		pending.targets = chosen;
		self.pending = Some(pending);
	}

	/// Takes in everything that happened: cards made or destroyed, what a
	/// consumable did and what shows. `settled`: no card is on its way.
	fn look(&mut self, a: &mut Areas, settled: bool) {
		let pending = self.pending.take().unwrap_or_default();
		// Cards made since. A copy of a hidden card may lie face down; the
		// deck view then lists it.
		let mut made = Vec::new();
		let mut made_hidden = Vec::new();
		let hand = a.hand.cards.iter_mut().map(|c| {
			let shows = !c.core.face_down;
			(c, shows)
		});
		let play = a.play.iter_mut().map(|c| {
			let shows = !c.core.face_down;
			(c, shows)
		});
		let discard = a.discard.iter_mut().map(|c| {
			let shows = !c.wheel_flipped;
			(c, shows)
		});
		for (c, shows) in hand.chain(play).chain(discard) {
			if !self.known.contains(&c.core.id) {
				c.public_occ = self.next;
				self.next += 1;
				self.known.insert(c.core.id);
				let face = CardFace::of(c);
				self.cards.insert(
					c.public_occ,
					Followed {
						id: c.core.id,
						face: shows.then_some(face),
						listed: !shows,
						orig: c.orig_suit,
					},
				);
				if !shows {
					made_hidden.push(face);
					if pending.source.is_none() {
						self.broken.get_or_insert(HiddenWorldError::Unrecorded);
					}
				}
				let key = tie_bits(c);
				made.push(Event::Create {
					occ: c.public_occ,
					// Only a copy of a hidden card says anything of it.
					from: pending.source.filter(|_| {
						face.pips.is_none()
							|| !matches!(pending.change, Some(Change::Copy(_)))
					}),
					face,
					id: c.core.id,
					birth: key,
				});
			}
		}
		// Cards bought or made straight into the deck: what they are shows.
		let mut added: Vec<&PlayingCard> =
			a.deck.iter().filter(|c| !self.known.contains(&c.core.id)).collect();
		added.sort_by_key(|c| c.core.id);
		for c in added {
			self.known.insert(c.core.id);
			let face = CardFace::of(c);
			add(&mut self.listed, face, 1);
			made.push(Event::Add {
				face,
				id: c.core.id,
				birth: tie_bits(c),
			});
		}
		// A destroyed card can be gone before the action is over, as when a
		// discard is followed by draws and a sort. The counts wait for its end.
		if !settled
			&& pending.change.is_none()
			&& owned(a).filter(|x| self.known.contains(&x.0.core.id)).count() < self.known.len()
		{
			for &face in &made_hidden {
				add(&mut self.listed, face, 1);
			}
			self.pending = Some(pending.clone());
		} else {
			// Cards destroyed.
			let mut gone = Vec::new();
			if settled {
				// One may be made as another is destroyed: ids, not counts.
				let there: BTreeSet<u32> = owned(a).map(|x| x.0.core.id).collect();
				let lost = self.cards.iter().filter(|x| !there.contains(&x.1.id));
				gone = lost.map(|x| *x.0).collect();
				self.known.retain(|id| there.contains(id));
			}
			// A card seen and turned face down since is listed again.
			for (c, shows) in owned(a) {
				if !shows
					&& let Some(card) = self.cards.get_mut(&c.public_occ)
					&& let (Some(face), false) = (card.face, card.listed)
				{
					add(&mut self.listed, face, 1);
					card.listed = true;
				}
			}
			// What the deck view lists changes by the effect alone, once the
			// cards that only now show have left it.
			let mut now = census(a);
			// New hidden cards are told of by their creation.
			for &face in &made_hidden {
				add(&mut now, face, -1);
			}
			for (c, shows) in owned(a) {
				if shows && self.cards.get(&c.public_occ).is_some_and(|x| x.listed) {
					add(&mut now, CardFace::of(c), 1);
				}
			}
			let mut delta = now.clone();
			for (&face, &n) in &self.listed {
				add(&mut delta, face, -n);
			}
			let delta: Vec<(CardFace, i32)> = delta.into_iter().collect();
			let down = |cards: &BTreeMap<Occ, Followed>, occ: Occ| {
				(occ, cards.get(&occ).is_none_or(|c| c.face.is_none()))
			};
			let mut explained = delta.is_empty();
			if !gone.is_empty() {
				let targets = gone.iter().map(|&o| down(&self.cards, o)).collect();
				let delta = if pending.change.is_none() {
					explained = true;
					delta.clone()
				} else {
					Vec::new()
				};
				self.log.events.push(Event::Effect {
					change: Change::Destroy,
					targets,
					delta,
				});
				for o in &gone {
					if let Some(card) = self.cards.remove(o)
						&& let Some(face) = card.face
					{
						self.changed.push((card.id, card.orig, face));
					}
				}
			}
			let targets: Vec<(Occ, bool)> = pending
				.targets
				.iter()
				.filter(|&&o| self.cards.contains_key(&o))
				.map(|&o| down(&self.cards, o))
				.collect();
			if let Some(change) = pending.change
				&& !targets.is_empty()
			{
				explained = true;
				self.log.events.push(Event::Effect {
					change,
					targets,
					delta,
				});
			}
			for (occ, face) in pending.gone_back {
				if let Some(card) = self.cards.get_mut(&occ) {
					if let Some(old) = card.face.replace(face).filter(|&old| old != face) {
						self.changed.push((card.id, card.orig, old));
					}
					self.log.events.push(Event::Seen(occ, Seen::Face(face)));
				}
			}
			if !explained {
				self.broken.get_or_insert(HiddenWorldError::Unrecorded);
			}
			for face in made_hidden {
				add(&mut now, face, 1);
			}
			self.listed = now;
		}
		self.log.events.append(&mut made);
		// What shows now that did not, or changed where it showed.
		let out = a.hand.cards.iter().map(|c| (c, !c.core.face_down));
		let out = out.chain(a.play.iter().map(|c| (c, !c.core.face_down)));
		let out = out.chain(a.discard.iter().map(|c| (c, !c.wheel_flipped)));
		let mut shown = Vec::new();
		for (c, shows) in out {
			if shows {
				shown.push((c.public_occ, CardFace::of(c)));
			}
		}
		for (occ, face) in shown {
			let Some(card) = self.cards.get(&occ) else {
				continue;
			};
			let (before, listed) = (card.face, card.listed);
			// What an effect hit is shown again even if it looks as before:
			// that says what the effect rolled.
			let hit = pending.change.is_some() && pending.targets.contains(&occ);
			if before == Some(face) && !listed && !hit {
				continue;
			}
			if hit {
				self.show(occ, face);
			} else if before.is_some() && !listed {
				self.altered(occ, face);
			} else {
				self.show(occ, face);
			}
		}
		for (id, orig, old) in std::mem::take(&mut self.changed) {
			self.mix_twins(id, orig, old);
		}
		if settled {
			self.before_twins = twin_classes(a);
		}
	}

	/// Looks at the table once an action has run its course.
	pub(crate) fn settle(&mut self, a: &mut Areas) {
		self.look(a, true);
	}

	/// Remove only front certainty whose association could have changed out of
	/// sight. The public census can sometimes name all before/after classes;
	/// an unobserved/no-op delta cannot prove an identity.
	fn forget_opaque_stone_fronts(&self, a: &mut Areas) {
		let mut all = false;
		let mut tainted = BTreeSet::new();
		let mut seen = BTreeMap::new();
		let mut fresh = BTreeSet::new();
		for event in &self.log.events {
			match event {
				Event::Seen(o, Seen::Face(face)) => { seen.insert(*o, *face); }
				Event::Effect { change, targets, delta } => {
					if targets.iter().any(|t| t.1) {
						fresh.clear();
						// Only a complete unseen before-census excludes other
						// Stone appearance classes. Otherwise conservatively
						// forget affected identity across all Stone looks.
						let removed: i32 = delta.iter().filter(|x| x.1 < 0).map(|x| -x.1).sum();
						if targets.iter().all(|t| t.1) && usize::try_from(removed).ok() == Some(targets.len()) {
							tainted.extend(delta.iter().filter(|(face,_)| face.pips.is_none()).map(|x| x.0));
						} else { all = true; }
					}
					for &(o, hidden) in targets {
						if !hidden && *change == Change::Enhance(Enhancement::Stone)
							&& seen.get(&o).is_some_and(|f: &CardFace| f.pips.is_some())
							&& let Some(c) = self.cards.get(&o) {
							fresh.insert(c.id);
						}
						seen.remove(&o);
					}
				}
				_ => {}
			}
		}
		for c in &mut a.deck {
			if c.is_stone() && (all || tainted.contains(&CardFace::of(c))) && !fresh.contains(&c.core.id) {
				c.front_shown = false;
			}
		}
	}

	/// Once every card is in the deck again, everything starts afresh with the
	/// cards as they show.
	pub(crate) fn commit(&mut self, a: &mut Areas) {
		self.look(a, true);
		if !(a.hand.cards.is_empty() && a.play.is_empty() && a.discard.is_empty()) {
			return;
		}
		let unseen = |e: &Event| matches!(e, Event::Effect { targets, .. } if targets.iter().any(|t| t.1));
		if self.log.events.iter().any(unseen) {
			self.new_from = u32::MAX;
			self.alike.clear();
			// A concealed effect can choose one of several indistinguishable
			// known-front Stones. The raw surviving front flag would disclose
			// which was touched when the new round starts. Retain unaffected
			// public appearance classes and fresh visible Tower witnesses.
			self.forget_opaque_stone_fronts(a);
		}
		self.deck = Arc::new(fresh_deck(a, self.new_from, &self.alike));
		self.log.events.clear();
		self.cards.clear();
		self.next = 1;
		self.listed = census(a);
		self.known = a.deck.iter().map(|c| c.core.id).collect();
		for c in &mut a.deck {
			c.public_occ = 0;
		}
	}
}

/// A class is a set of possible identities, never a post-effect assignment.
fn twin_classes(a: &Areas) -> BTreeMap<CardFace, Twins> {
    let mut classes: BTreeMap<CardFace, Twins> = BTreeMap::new();
    for (c, _) in owned(a) {
        classes.entry(CardFace::of(c)).or_default().insert(c.core.id, c.orig_suit);
    }
    classes
}

/// Merges the cards `ids` with the classes that hold one of them.
fn mix(classes: &mut Vec<Twins>, mut ids: Twins) {
	classes.retain(|other| {
		let apart = !other.keys().any(|id| ids.contains_key(id));
		if !apart {
			ids.extend(other);
		}
		apart
	});
	classes.push(ids);
}

/// The identities of a class in an order that says nothing of who wore which:
/// the ids and the dealt suits, each sorted.
fn identities(class: &Twins) -> Vec<(u32, Suit)> {
	let mut suits: Vec<Suit> = class.values().copied().collect();
	suits.sort_by_key(|s| s.index());
	class.keys().copied().zip(suits).collect()
}

/// Gives `c` an identity: its place in the order of creation, the suit it was
/// dealt and the tie key that goes with the id.
fn wear(c: &mut PlayingCard, (id, orig): (u32, Suit)) {
	(c.core.id, c.orig_suit) = (id, orig);
	c.hypothetical_ui_key = None;
	c.hypothetical_ui_key = Some(c.unique_val());
}

/// Every card there is, as a deck nothing was drawn from. Which of some cards
/// is which is not public where they look the same, nor where `alike` names
/// them: those take their identities in the order of their looks. Once a card
/// was changed out of sight (`new_from` is the highest id there can be), none
/// is public: ids and dealt suits are then made up from what the cards show.
/// Ids go in the order of the looks, and the suits dealt alternate among cards
/// of the same pips, which is how the Checkered deck begins.
fn fresh_deck(a: &Areas, new_from: u32, alike: &[Twins]) -> Vec<PlayingCard> {
	let mut deck: Vec<PlayingCard> = owned(a).map(|x| hide_stone(identity(x.0))).collect();
	// In the order they were made, which where they lie does not say.
	deck.sort_by_key(|c| c.core.id);
	let look = |c: &PlayingCard| (c.latent, c.suit, c.rank, CardFace::of(c));
	if new_from < u32::MAX {
		// Equal appearance at the present boundary does not join older
		// ambiguity classes: a visible transform can make two independently
		// tracked classes look alike. Joining them would allow a birth to
		// cross into an earlier different face. Equal-display tie order is
		// randomized within the sampled world separately.
		deck.sort_by_key(look);
		for class in alike {
			let held = deck.iter_mut().filter(|c| class.contains_key(&c.core.id));
			for (c, identity) in held.zip(identities(class)) {
				wear(c, identity);
			}
		}
		deck.sort_by_key(|c| c.core.id);
		return deck;
	}
	deck.sort_by_key(look);
	let mut same: BTreeMap<(Suit, Rank), u32> = BTreeMap::new();
	for (id, c) in (1..).zip(&mut deck) {
		let mut orig = c.suit;
		if !c.is_stone() {
			let nth = same.entry((c.suit, c.rank)).or_default();
			if *nth % 2 == 1 {
				orig = match c.suit {
					Suit::Spades => Suit::Clubs,
					Suit::Clubs => Suit::Spades,
					Suit::Hearts => Suit::Diamonds,
					Suit::Diamonds => Suit::Hearts,
				};
			}
			*nth += 1;
		}
		wear(c, (id, orig));
	}
	deck
}

/// Which card was made when, and with which suit, the player cannot see of the
/// cards `alike` names, which may also hold what a destroyed card was, nor of
/// cards that were there from the start and showed the same pips when the deck
/// was last whole (`start`): a matter of chance in every world. A card made
/// since (id `new_from` on) keeps its age. A card whose pips changed since was
/// watched changing, so it exchanges only with one that changed the same way.
fn shuffle_ties(
	mut cards: Vec<&mut PlayingCard>, start: &[PlayingCard], new_from: u32, alike: &[Twins],
	rng: &mut Xorshift,
) {
	for class in alike {
		let mut pool = identities(class);
		for n in (1..pool.len()).rev() {
			pool.swap(rng.below(n + 1), n);
		}
		let held = cards.iter_mut().filter(|c| class.contains_key(&c.core.id));
		for (c, identity) in held.zip(pool) {
			wear(c, identity);
		}
	}
	let pips = |c: &PlayingCard| c.shown_sort_key(HandSort::Rank).to_bits();
	let start: BTreeMap<u32, u64> = start.iter().map(|c| (c.core.id, pips(c))).collect();
	let mut same: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
	for (i, c) in cards.iter().enumerate().filter(|x| x.1.core.id < new_from) {
		if let Some(&then) = start.get(&c.core.id) {
			same.entry((then, pips(c))).or_default().push(i);
		}
	}
	for group in same.into_values() {
		for n in (1..group.len()).rev() {
			let (a, b) = (group[rng.below(n + 1)], group[n]);
			if a != b {
				let (head, tail) = cards.split_at_mut(a.max(b));
				let (a, b) = (&mut *head[a.min(b)], &mut *tail[0]);
				std::mem::swap(&mut a.core.id, &mut b.core.id);
				std::mem::swap(&mut a.orig_suit, &mut b.orig_suit);
				std::mem::swap(&mut a.hypothetical_ui_key, &mut b.hypothetical_ui_key);
			}
		}
	}
}

/// The shown pips that cards of different looks share: there the suit a card
/// was dealt and its tie key change what a sort shows of it.
fn mixed<'a>(cards: impl Iterator<Item = &'a PlayingCard>) -> BTreeSet<u64> {
	let mut looks = BTreeMap::new();
	let mut out = BTreeSet::new();
	for c in cards {
		let pips = c.shown_sort_key(HandSort::Rank).to_bits();
		if *looks.entry(pips).or_insert_with(|| CardFace::of(c)) != CardFace::of(c) {
			out.insert(pips);
		}
	}
	out
}

/// Keep witnessed tie order within an identical candidate sort key. The
/// solver has already counted different Stone fronts in their actual order;
/// never exchange their fronts, appearance, or witness across physical slots.
fn lie_as_seen(hand: &mut [PlayingCard], order: HandSort) {
    let mut same: BTreeMap<u64, Vec<(u8, usize)>> = BTreeMap::new();
    for (i,c) in hand.iter().enumerate() {
        if let Some(place)=c.sort_places[order.index()] {
            same.entry(hypothesis_sort_key(c,order).to_bits()).or_default().push((place,i));
        }
    }
    for mut at in same.into_values() {
        at.sort_unstable();
        let mut from: Vec<PlayingCard> = at.iter().map(|&(_,i)|hand[i]).collect();
        from.sort_by(|a,b| b.nominal(order).total_cmp(&a.nominal(order)));
        for (&(_,i),c) in at.iter().zip(from) {
            (hand[i].orig_suit,hand[i].hypothetical_ui_key) = (c.orig_suit,c.hypothetical_ui_key);
        }
    }
}

fn tie_bits(c: &PlayingCard) -> u64 {
	identity(c).hypothetical_ui_key.map_or(0, f64::to_bits)
}

/// Hides the pips of a Stone card the player never saw them of.
pub(super) fn hide_stone(mut c: PlayingCard) -> PlayingCard {
	if c.is_stone() && !c.front_shown {
		(c.suit, c.rank, c.orig_suit) = (Suit::Spades, Rank::Two, Suit::Spades);
		c.latent = EVERY_FRONT;
	}
	c
}

/// The effects that turn a shown face into another.
fn changes(old: CardFace, new: CardFace) -> Vec<Change> {
	let mut out = Vec::new();
	if old.enhancement != new.enhancement {
		out.push(Change::Enhance(new.enhancement));
	}
	if let (Some((s, r)), Some((t, q))) = (old.pips, new.pips) {
		if s != t {
			out.push(Change::Suit(Some(t)));
		}
		if r != q {
			out.push(Change::Rank(Some(q)));
		}
	}
	if let Some(seal) = new.seal
		&& old.seal != new.seal
	{
		out.push(Change::Seal(seal));
	}
	if let Some(edition) = new.edition
		&& old.edition != new.edition
	{
		out.push(Change::Edition(Some(edition)));
	}
	if old.perma_bonus.to_bits() != new.perma_bonus.to_bits() {
		out.push(Change::Bonus(new.perma_bonus.to_bits()));
	}
	out
}

/// Why no world can be dealt of the record any more, if none can.
#[cfg(test)]
pub(crate) fn broken(a: &Areas) -> Option<HiddenWorldError> {
	a.record.as_ref().and_then(|r| r.broken)
}

/// Whether the record says what every card of the whole deck is, up to cards
/// that look alike: a Stone card's front may be unknown. A look at the whole
/// deck must deal a world first if not.
pub(crate) fn certain(a: &Areas) -> bool {
	let Some(r) = &a.record else {
		return true;
	};
	let stone = Change::Enhance(Enhancement::Stone);
	let hid = r.log.events.iter().any(|e| {
		matches!(e, Event::Effect { change, targets, .. }
			if *change == stone && targets.iter().any(|t| t.1))
	});
	!r.imported
		&& r.broken.is_none()
		&& !hid
		&& r.deck.iter().all(|c| c.latent == 0)
		// Twins dealt different suits: which of them is left is not public.
		&& r.alike.iter().all(|class| {
			let first = class.values().next();
			class.values().all(|s| Some(s) == first)
		})
		&& mixed(owned(a).map(|x| x.0).filter(|c| c.core.id < r.new_from)).is_empty()
}

/// Present members whose birth identity is not individually public after a
/// transformation of visually interchangeable cards. Membership, not the
/// private face assigned to any member, is the evidence used by previews.
pub(crate) fn capacity_ambiguous_births(a: &Areas) -> Vec<u32> {
	let Some(r) = &a.record else { return Vec::new(); };
	if r.alike.is_empty() { return Vec::new(); }
	let uncertain: BTreeSet<u32> = r.alike.iter().filter(|class| class.len() > 1)
		.flat_map(|class| class.keys().copied()).collect();
	owned(a).map(|(c, _)| c.core.id).filter(|id| uncertain.contains(id)).collect()
}

/// Whether the game was followed from a known start, so a dealt world says
/// in which order its cards were made.
pub(crate) fn followed(a: &Areas) -> bool {
	a.record.as_ref().is_none_or(|r| !r.imported)
}

/// Hashes what a preview of the whole deck takes from the record.
pub(crate) fn digest(a: &Areas, h: &mut impl Hasher) {
	let certain = certain(a);
	certain.hash(h);
	if let Some(r) = a.record.as_ref().filter(|_| !certain) {
		format!("{:?}{:?}{:?}", r.deck, r.log, r.broken).hash(h);
	}
}

/// Deals the unseen cards anew: one world of the law of the record, with the
/// choices `seed` gives. Nothing changes on an error.
pub(crate) fn deal(a: &mut Areas, seed: u64) -> Result<(), HiddenWorldError> {
	settle(a);
	let mut record = a.record.take().expect("settled");
	let dealt = world(a, &record, seed).map(|drawn| {
		// The record names the cards on the table, which the world has just
		// dealt under other ids.
		let r = Arc::make_mut(&mut record);
		for (occ, card) in &mut r.cards {
			if let Some(&(id, orig)) = drawn.get(occ) {
				(card.id, card.orig) = (id, orig);
			}
		}
		r.known = owned(a).map(|x| x.0.core.id).collect();
		r.before_twins = twin_classes(a);
	});
	a.record = Some(record);
	dealt
}

/// Brings the record up to the table, starting one if there is none.
fn settle(a: &mut Areas) {
	let mut record = match a.record.take() {
		Some(r) => r,
		None => Arc::new(Record::start(a)),
	};
	Arc::make_mut(&mut record).settle(a);
	a.record = Some(record);
}

/// The table with its record brought up to date, and the law of that record.
fn law(a: &Areas) -> Result<(Cow<'_, Areas>, Solution), HiddenWorldError> {
	let mut a = Cow::Borrowed(a);
	if a.record.as_ref().is_none_or(|r| r.pending.is_some()) {
		settle(a.to_mut());
	}
	let record = a.record.as_ref().expect("settled");
	if let Some(e) = record.broken {
		return Err(e);
	}
	let law = Solution::of(&record.deck, &record.log)?;
	Ok((a, law))
}

/// How many orders between cards that showed the same the law of the unseen
/// cards leaves out as the table stands.
pub(crate) fn dropped_orders(a: &Areas) -> Result<u32, HiddenWorldError> {
	Ok(law(a)?.1.dropped)
}

/// The probability of each face for every unseen card out of the deck: the
/// face-down hand cards in hand order, then the unseen discards.
pub(super) fn marginals(a: &Areas) -> Result<Vec<super::FaceProbs>, HiddenWorldError> {
	let (a, mut solution) = law(a)?;
	let law = solution.marginals()?;
	let hand = a.hand.cards.iter().filter(|c| c.core.face_down);
	let unseen = hand.chain(a.discard.iter().filter(|c| c.wheel_flipped));
	unseen
		.map(|c| {
			let faces = law.get(&c.public_occ).ok_or(HiddenWorldError::Unrecorded)?;
			let mut out = [0.0; super::FACES];
			for (face, p) in faces {
				let at = face.pips.map_or(super::STONE, |(s, r)| {
					s.index() * Rank::ALL.len() + r.index()
				});
				out[at] += p;
			}
			Ok(out)
		})
		.collect()
}

/// A card in view keeps its own play history: takes those out of `pool`, by
/// the place each is at, and puts the rest of each face in an order of chance.
/// Every card the player can pick out from its copies is in view, as
/// `PublicCopyHistory` drops one that leaves it.
fn set_aside(
	a: &Areas, drawn: &BTreeMap<Occ, PlayingCard>, pool: &mut BTreeMap<CardFace, Vec<PlayingCard>>,
	rng: &mut Xorshift,
) -> Result<BTreeMap<Occ, PlayingCard>, HiddenWorldError> {
	let mut own: BTreeMap<Occ, PlayingCard> = BTreeMap::new();
	let shown = a
		.hand
		.cards
		.iter()
		.chain(&a.play)
		.filter(|c| !c.core.face_down);
	for slot in shown.chain(a.discard.iter().filter(|c| !c.wheel_flipped)) {
		let face = CardFace::of(slot);
		// A world shows what is in view as it is.
		if drawn.get(&slot.public_occ).map(CardFace::of) != Some(face) {
			return Err(HiddenWorldError::Unrecorded);
		}
		let like = pool.get_mut(&face).ok_or(HiddenWorldError::Unrecorded)?;
		let at = like.iter().position(|c| c.core.id == slot.core.id);
		own.insert(
			slot.public_occ,
			like.swap_remove(at.ok_or(HiddenWorldError::Unrecorded)?),
		);
	}
	// The other copies' histories go by chance: which copy held which is not
	// public, and the cards replaced must have no say.
	for like in pool.values_mut() {
		like.sort_by_key(|c| {
			(
				c.times_played,
				c.core.added_to_deck,
				c.core.hands_played_at_create.to_bits(),
				c.core.debuff,
			)
		});
		for i in (1..like.len()).rev() {
			like.swap(i, num::pick(rng.next_u64(), i + 1));
		}
	}
	Ok(own)
}

/// Puts one world on the table and says which identity each draw got.
fn world(
	a: &mut Areas, r: &Record, seed: u64,
) -> Result<BTreeMap<Occ, (u32, Suit)>, HiddenWorldError> {
	if let Some(e) = r.broken {
		return Err(e);
	}
	// The id of a card is its place in the order of creation (the first card
	// has age 0 and id 1), which without
	// the history of the cards is a label only. The order of a card dealt out
	// of sight is that of the world drawn, not of the one played: draws of
	// chance that use it are flagged.
	let mut rng = Xorshift::new(splitmix64(seed ^ 0x776f_726c_6400_0000));
	let mut world = Solution::of(&r.deck, &r.log)?.sample(&mut rng)?;
	let cards = world.drawn.values_mut().chain(&mut world.left);
	shuffle_ties(cards.collect(), &r.deck, r.new_from, &r.alike, &mut rng);
	let cards = world.drawn.values().chain(&world.left);
	let mixed = mixed(cards.filter(|c| c.core.id < r.new_from));
	// The roster, not the sampled hidden slot assignment, supplies the public
	// complete creation order. Retire that certainty for old equal-pip groups
	// (shuffle_ties) and any historical ambiguous class or concealed rebase.
	let mut uncertain: BTreeSet<u32> = r.alike.iter().flat_map(|x| x.keys().copied()).collect();
	let mut same: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
	for c in world.drawn.values().chain(&world.left).filter(|c| c.core.id < r.new_from) {
		same.entry(c.shown_sort_key(HandSort::Rank).to_bits()).or_default().push(c.core.id);
	}
	for group in same.into_values().filter(|g| g.len() > 1) { uncertain.extend(group); }
	let opaque = r.log.events.iter().any(|e| matches!(e, Event::Effect { targets, .. } if targets.iter().any(|t| t.1)));
	let exact_birth = |id: u32| r.birth_roster && r.new_from < u32::MAX && !opaque && !uncertain.contains(&id);
	let born = |id: u32| {
		(
			(!r.imported && r.new_from < u32::MAX).then(|| id.saturating_sub(1)),
			Some(u64::from(id) | u64::from(!exact_birth(id)) << 32),
		)
	};
	let unseen = |c: &mut PlayingCard| {
		if !exact_birth(c.core.id) {
			c.hypothetical_rng_order = Some(1 << 32 | u64::from(c.core.id));
		}
	};
	let mut left = world.left;
	// The cards there are, by appearance. Each gives its standing to the
	// card of the world that takes its place.
	let mut pool: BTreeMap<CardFace, Vec<PlayingCard>> = BTreeMap::new();
	for (c, _) in owned(a) {
		pool.entry(CardFace::of(c)).or_default().push(*c);
	}
	let mut own = set_aside(a, &world.drawn, &mut pool, &mut rng)?;
	let take = |pool: &mut BTreeMap<CardFace, Vec<PlayingCard>>,
	            own: Option<PlayingCard>,
	            card: &PlayingCard| {
		let mut c = own
			.or_else(|| pool.get_mut(&CardFace::of(card)).and_then(Vec::pop))
			.ok_or(HiddenWorldError::Unrecorded)?;
		c.core.id = card.core.id;
		(c.suit, c.rank, c.orig_suit) = (card.suit, card.rank, card.orig_suit);
		c.hypothetical_ui_key = card.hypothetical_ui_key;
		c.front_shown = card.front_shown;
		let pips = card.shown_sort_key(HandSort::Rank).to_bits();
		c.hypothetical_origin_valid = !r.imported && !mixed.contains(&pips);
		(c.hypothetical_birth_order, c.hypothetical_rng_order) = born(c.core.id);
		Ok::<_, HiddenWorldError>(c)
	};
	// Fill the places out of the deck, then the deck.
	let mut places = Vec::new();
	let out = a.hand.cards.iter().chain(&a.play).chain(&a.discard);
	for slot in out {
		let card = world
			.drawn
			.get(&slot.public_occ)
			.ok_or(HiddenWorldError::Unrecorded)?;
		let mut c = take(&mut pool, own.remove(&slot.public_occ), card)?;
		(c.core.face_down, c.wheel_flipped) = (slot.core.face_down, slot.wheel_flipped);
		(c.sort_places, c.known_face_card) = (slot.sort_places, slot.known_face_card);
		// Record-derived, not the sampled identity or hidden pips: a visible
		// target already changed its nominal role before this world was dealt.
		c.hypothetical_unwitnessed_ui = !slot.core.face_down && !slot.is_stone()
			&& slot.sort_places.iter().any(Option::is_none)
			&& r.log.events.iter().any(|event| matches!(event,
				Event::Effect { change: Change::Strength | Change::Rank(_) | Change::Suit(_) | Change::Copy(_), targets, .. }
				if targets.contains(&(slot.public_occ, false))));
		c.hidden_marks = slot.hidden_marks;
		c.public_occ = slot.public_occ;
		c.forced = slot.forced;
		// A front in view stays known where the world has it.
		c.front_shown |= !slot.core.face_down
			&& slot.front_shown
			&& (c.suit, c.rank) == (slot.suit, slot.rank);
		if c.core.face_down || c.wheel_flipped {
			unseen(&mut c);
		}
		places.push(c);
	}
	lie_as_seen(&mut places[..a.hand.cards.len()], a.hand.order);
	// A card that went back to the deck was drawn and is in it.
	let held: BTreeSet<Occ> = places.iter().map(|c| c.public_occ).collect();
	for (occ, card) in &world.drawn {
		if !held.contains(occ) && r.cards.get(occ).is_some() {
			left.push(*card);
		}
	}
	let flags = a
		.deck
		.first()
		.map_or((true, false), |c| (c.core.face_down, c.wheel_flipped));
	let mut deck = Vec::with_capacity(left.len());
	for card in &left {
		let mut c = take(&mut pool, None, card)?;
		(c.core.face_down, c.wheel_flipped) = flags;
		c.forget_evidence();
		c.hidden_marks = crate::card::HiddenSlotMarks::default();
		c.public_occ = 0;
		unseen(&mut c);
		deck.push(c);
	}
	if deck.len() != a.deck.len() {
		return Err(HiddenWorldError::Unrecorded);
	}
	// A publicly followed played/changed card is attached to its observed
	// occurrence, not the numerical birth assigned by this sampled world.
	// Rebind the exact mark law before writing anything; do not exchange card
	// origins/IDs with an actual concealed identity to retain a mark.
	let mut named = BTreeMap::new();
	let prior = a.hand.cards.iter().chain(&a.play).chain(&a.discard);
	for (old, new) in prior.zip(&places) {
		if a.copy_history.identified(old.core.id) {
			if CardFace::of(old) != CardFace::of(new) || old.public_occ != new.public_occ {
				return Err(HiddenWorldError::Unrecorded);
			}
			named.insert(old.core.id, new.core.id);
		}
	}
	a.copy_history.rebind_named(&named)?;
	let mut places = places.into_iter();
	let out = a.hand.cards.iter_mut().chain(&mut a.play).chain(&mut a.discard);
	for slot in out {
		*slot = places.next().expect("a card for every place");
	}
	a.deck = deck;
	Ok(world.drawn.iter().map(|(&o, c)| (o, (c.core.id, c.orig_suit))).collect())
}

/// The consumable an action uses and the hand places it targets.
pub(crate) fn use_kind(g: &Game, a: Action) -> Option<(Kind, CardMask)> {
	let (area, i, targets) = match a {
		Action::UseConsumable { index, targets } => (Area::Consumables, index, targets),
		Action::BuyAndUse { index, targets } => (Area::ShopJokers, index, targets),
		Action::PickPackCard { index, targets } => (Area::PackCards, index, targets),
		_ => return None,
	};
	Some((g.areas.card_at(area, usize::from(i)).as_card()?.kind, targets))
}

#[cfg(test)]
impl Record {
	/// Whether the record names the cards on the table `a`.
	pub(super) fn names_table(&self, a: &Areas) -> bool {
		let places = a.hand.cards.iter().chain(&a.play).chain(&a.discard);
		let at: BTreeMap<Occ, u32> = places.map(|c| (c.public_occ, c.core.id)).collect();
		self.known == owned(a).map(|x| x.0.core.id).collect()
			&& self
				.cards
				.iter()
				.all(|(occ, card)| at.get(occ).is_none_or(|&id| id == card.id))
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Stake;
	use crate::balatro::load_starts;
	use crate::data::{Back, BlindKind, Joker};
	use crate::flow::State;
	use crate::inject::Inject;

	/// Recorded in a run: two Spade Kings in view, one then made Glass, a world
	/// dealt, the hand rearranged and a card played, which sorts it again.
	#[test]
	fn a_dealt_world_of_a_recorded_run_sorts_as_the_run_would() {
		const DEAL: &str = "dbg_redeal DWPXCY9Q\n";
		let tape = include_str!("nested-visible-draw.tape");
		let table = |script: &str| {
			let lines = script.lines().count() - 1;
			let mut start = load_starts(script, &[lines]).expect("replays").remove(0);
			settle(&mut start.game.areas);
			law(&start.game.areas).expect("possible");
			let hand = &start.game.areas.hand.cards;
			let king = |c: &&PlayingCard| (c.suit, c.rank) == (Suit::Spades, Rank::King);
			hand.iter().filter(king).map(|c| c.enhancement).collect::<Vec<_>>()
		};
		// A sort in place of the play draws nothing, so the same two Kings are held.
		let sorted = tape.replace("play 2\n", "sort_rank\n");
		assert!(tape.contains(DEAL) && sorted != tape);
		let run = table(&sorted.replace(DEAL, ""));
		assert_eq!(run, [Enhancement::Base, Enhancement::Glass]);
		for n in 0..64 {
			let deal = format!("dbg_redeal SEEN{n}\n");
			assert_eq!(table(&sorted.replace(DEAL, &deal)), run, "deal {n}");
			table(&tape.replace(DEAL, &deal));
		}
		assert_eq!(table(&sorted), run);
		table(tape);
	}

	/// The newly converted card has no sort witness; the two original H9
	/// roles do. The recorded root admits different placements of the new
	/// Glass copy, not a reversal of the already witnessed pair.
	#[test]
	fn an_unwitnessed_converted_tie_is_estimated_without_reversing_witnesses() {
		const DEAL: &str = "dbg_redeal 4C1J9E3K\n";
		let tape = include_str!("nested-visible-copy.tape");
		assert!(tape.ends_with(DEAL));
		let table = |script: &str| load_starts(script, &[script.lines().count()-1])
			.expect("replays").remove(0).game;
		let real = table(&tape.replace(DEAL,""));
		let nine = |c: &PlayingCard| c.suit == Suit::Hearts && c.rank == Rank::Nine;
		let base = real.areas.hand.cards.iter().position(|c| nine(c) && c.enhancement == Enhancement::Base).expect("shown base");
		let existing = real.areas.hand.cards.iter().position(|c| nine(c) && c.enhancement == Enhancement::Glass
			&& c.sort_places[HandSort::Rank.index()].is_some()).expect("observed Glass");
		let new = real.areas.hand.cards.iter().position(|c| nine(c) && c.enhancement == Enhancement::Glass
			&& c.sort_places[HandSort::Rank.index()].is_none()).expect("new unwitnessed Glass");
		let before = real.areas.hand.cards.iter().map(CardFace::of).collect::<Vec<_>>();
		let rank = |g:&Game,order:HandSort,slot:usize| g.areas.hand.sort_permutation(order).iter()
			.position(|&i| i==slot).expect("slot");
		let mut varied = false;
		for seed in ["4C1J9E3K","KPRLLLDI","FDH5SIKN","K5W3IPH8","8YU99XUW","X7S3QJ87"] {
			let world = table(&tape.replace(DEAL,&format!("dbg_redeal {seed}\n")));
			assert_eq!(world.areas.hand.cards.iter().map(CardFace::of).collect::<Vec<_>>(), before);
			for order in HandSort::ALL {
				// The observed original pair remains ordered even when the new
				// role is placed differently by the permitted approximate law.
				assert!(rank(&world,order,base) < rank(&world,order,existing));
				varied |= (rank(&world,order,new) < rank(&world,order,base))
					!= (rank(&real,order,new) < rank(&real,order,base));
				let mut actual=real.clone();
				actual.step_observed(Action::SortHand(order)).unwrap();
				assert!(!actual.hypothetical_rng_order_reasons().1);
				let mut sorted=world.clone();
				sorted.step_observed(Action::SortHand(order)).unwrap();
				assert!(sorted.hypothetical_rng_order_reasons().1, "unwitnessed {order:?}");
				// Once that sort has actually been witnessed, repeating the
				// same sort in a fresh sampled world adds no approximation.
				sorted.resample_hidden("WITNESSED").unwrap();
				sorted.step_observed(Action::SortHand(order)).unwrap();
				assert!(!sorted.hypothetical_rng_order_reasons().1, "witnessed {order:?}");
			}
		}
		assert!(varied, "the admitted new comparator really varies");
	}

	fn used(g: &mut Game, card: Consumable, targets: CardMask) {
		g.inject(Inject::Consumable { card, edition: None });
		let index = u8::try_from(g.areas.consumables.len() - 1).expect("a few");
		g.step_observed(Action::UseConsumable { index, targets }).expect("usable");
	}

	/// The hand place of the card with `id`.
	fn place(g: &Game, id: u32) -> usize {
		let at = g.areas.hand.cards.iter().position(|c| c.core.id == id);
		at.expect("in the hand")
	}

	fn at(place: usize) -> CardMask {
		let mut m = CardMask::default();
		m.insert(place);
		m
	}

	/// Wins the round and comes back to the table of the next blind.
	fn reshuffled(g: &mut Game, play: usize) {
		g.blind.chips = 1.0;
		g.step_observed(Action::Play(at(play))).expect("plays");
		g.step_observed(Action::CashOut).expect("cashes out");
	}

	/// Every card of a table with all the engine knows of which card it is.
	fn cards(g: &Game) -> Vec<(CardFace, u32, Suit, Option<u64>, bool)> {
		let areas = &g.areas;
		let all = areas.deck.iter().chain(&areas.hand.cards).chain(&areas.discard);
		all.map(|c| {
			let key = c.hypothetical_ui_key.map(f64::to_bits);
			(CardFace::of(c), c.core.id, c.orig_suit, key, c.front_shown)
		})
		.collect()
	}

	fn seven(c: &PlayingCard) -> bool {
		(c.suit, c.rank) == (Suit::Spades, Rank::Seven)
	}

	/// A Checkered game whose deck is the two 7 of Spades and fourteen Hearts.
	fn sevens(name: &str) -> Game {
		let mut g = Game::new_run(name, Back::Checkered, Stake::White);
		let mut hearts = 0;
		g.areas.deck.retain(|c| {
			hearts += u32::from(c.suit == Suit::Hearts && c.rank != Rank::Seven);
			seven(c) || c.suit == Suit::Hearts && c.rank != Rank::Seven && hearts <= 14
		});
		g
	}

	/// Selects the first blind, or the boss blind made `boss`.
	fn selected(g: &mut Game, boss: Option<BlindKind>) {
		if let Some(boss) = boss {
			g.blind_select.boss = boss;
			while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
				g.step_observed(Action::SkipBlind).expect("skips");
				while g.pack.open.is_some() {
					g.step_observed(Action::SkipPack).expect("skips");
				}
			}
		}
		g.step_observed(Action::SelectBlind).expect("selects");
	}

	/// Two Checkered games that differ in which of two 7 of Spades was dealt
	/// which suit, which the player cannot see: exactly one of the two is in
	/// hand, and its id comes with them.
	fn twins(boss: Option<BlindKind>) -> ([Game; 2], u32) {
		for seed in 0..200 {
			let g = sevens(&format!("TWIN{seed}"));
			let pair: Vec<usize> = (0..g.areas.deck.len())
				.filter(|&i| seven(&g.areas.deck[i]))
				.collect();
			assert_eq!(pair.len(), 2);
			let mut other = g.clone();
			let suits = pair.iter().map(|&i| g.areas.deck[i].orig_suit).collect::<Vec<_>>();
			assert_ne!(suits[0], suits[1]);
			other.areas.deck[pair[0]].orig_suit = suits[1];
			other.areas.deck[pair[1]].orig_suit = suits[0];
			let mut games = [g, other];
			games.iter_mut().for_each(|g| selected(g, boss));
			let held: Vec<u32> = games[0].areas.hand.cards.iter().filter(|c| seven(c)).map(|c| c.core.id).collect();
			if let [id] = held[..] {
				return (games, id);
			}
		}
		panic!("no seed draws one of the two");
	}

	/// The two games have the same marginals and, for a seed, the same world;
	/// gives the dealt suits the 7 of Spades made from `id` had over the seeds.
	fn same_worlds(games: &[Game; 2]) -> BTreeSet<usize> {
		let [a, b] = games;
		assert_eq!(a.hidden_posterior(), b.hidden_posterior());
		let mut suits = BTreeSet::new();
		for seed in 0..64 {
			let dealt = games.each_ref().map(|g| {
				let mut w = g.clone();
				w.resample_hidden(&format!("TWIN-{seed}")).expect("a world");
				cards(&w)
			});
			assert_eq!(dealt[0], dealt[1], "seed {seed}");
			let seven = dealt[0].iter().find(|c| c.0.pips == Some((Suit::Spades, Rank::Seven)));
			suits.insert(seven.expect("one is left").2.index());
		}
		suits
	}

	#[test]
	fn which_of_two_twins_was_destroyed_or_changed_is_not_in_the_worlds() {
		for card in [
			Consumable::Tarot(Tarot::HangedMan),
			Consumable::Tarot(Tarot::Sun),
		] {
			let (mut games, id) = twins(None);
			for g in &mut games {
				let target = place(g, id);
				used(g, card, at(target));
				reshuffled(g, 0);
			}
			// Either of the two may be the 7 of Spades that is left.
			assert_eq!(same_worlds(&games).len(), 2, "{card:?}");
		}
	}

	#[test]
	fn which_of_two_twins_was_changed_face_down_is_not_in_the_worlds() {
		let (mut games, id) = twins(Some(BlindKind::House));
		for g in &mut games {
			let target = place(g, id);
			assert!(g.areas.hand.cards[target].core.face_down);
			used(g, Consumable::Tarot(Tarot::Strength), at(target));
			reshuffled(g, usize::from(target == 0));
		}
		same_worlds(&games);
	}

	#[test]
	fn a_seen_stone_front_stays_on_its_card() {
		for seed in 0..8 {
			let mut g = Game::new_run(&format!("FRONT{seed}"), Back::Red, Stake::White);
			g.areas.deck.truncate(8);
			for (i, c) in g.areas.deck.iter_mut().enumerate() {
				(c.suit, c.rank) = (Suit::Hearts, Rank::ALL[i]);
				c.orig_suit = c.suit;
			}
			// A Stone whose front nobody saw, and a card that shows and has
			// a look of its own, turned to Stone.
			g.areas.deck[0].enhancement = Enhancement::Stone;
			g.areas.deck[5].seal = Some(Seal::Gold);
			g.step_observed(Action::SelectBlind).expect("selects");
			let seven = g.areas.hand.cards.iter().position(|c| c.seal.is_some()).expect("drawn");
			let (id, rank) = (g.areas.hand.cards[seven].core.id, g.areas.hand.cards[seven].rank);
			used(&mut g, Consumable::Tarot(Tarot::Tower), at(seven));
			g.step_observed(Action::SortHand(HandSort::Suit)).expect("sorts");
			g.step_observed(Action::SortHand(HandSort::Rank)).expect("sorts");
			let held = place(&g, id);
			for world in 0..64 {
				let mut w = g.clone();
				w.resample_hidden(&format!("FRONT-{world}")).expect("a world");
				let c = &w.areas.hand.cards[held];
				assert_eq!((c.seal, c.rank, c.suit), (Some(Seal::Gold), rank, Suit::Hearts));
				reshuffled(&mut w, usize::from(held == 0));
				w.resample_hidden(&format!("FRONT-AGAIN-{world}")).expect("a world");
				let sealed = w.areas.playing_cards().find(|c| c.seal.is_some()).expect("still there");
				assert_eq!((sealed.rank, sealed.suit), (rank, Suit::Hearts));
			}
		}
	}

	/// A thread as the vector environment's workers have it.
	fn on_a_worker<T: Send>(f: impl FnOnce() -> T + Send) -> T {
		std::thread::scope(|s| {
			let worker = std::thread::Builder::new().stack_size(2 << 20);
			worker.spawn_scoped(s, f).expect("spawns").join().expect("no panic")
		})
	}

	#[test]
	fn a_thousand_sorts_in_one_round_are_counted_on_a_workers_stack() {
		let mut g = Game::new_run("SORTS", Back::Red, Stake::White);
		g.blind_select.boss = BlindKind::House;
		while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
			g.step_observed(Action::SkipBlind).expect("skips");
			while g.pack.open.is_some() {
				g.step_observed(Action::SkipPack).expect("skips");
			}
		}
		g.step_observed(Action::SelectBlind).expect("selects");
		for i in 0..1000 {
			let sort = [HandSort::Suit, HandSort::Rank][i % 2];
			g.step_observed(Action::SortHand(sort)).expect("sorts");
		}
		assert!(g.areas.record.as_ref().expect("followed").log.events.len() > 1000);
		on_a_worker(|| {
			assert!(g.hidden_posterior().available);
			g.resample_hidden("SORTS").expect("a world");
		});
	}

	#[test]
	fn many_identical_cards_face_down_stay_within_the_limits() {
		for hand in [12_u8, 14] {
			// A seed whose skipped blinds give no tag that changes the hand size.
			let dealt = (0..20).find_map(|seed| {
				let mut g = Game::new_run(&format!("SEVENS{seed}"), Back::Red, Stake::White);
				for (i, c) in g.areas.deck.iter_mut().enumerate() {
					(c.suit, c.rank) = if i < 14 {
						(Suit::Spades, Rank::Seven)
					} else {
						(Suit::ALL[i % 4], Rank::ALL[i % 5])
					};
					c.orig_suit = c.suit;
				}
				g.areas.hand.limit = crate::areas::Limit::new(f64::from(hand));
				g.blind_select.boss = BlindKind::House;
				while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
					g.step_observed(Action::SkipBlind).expect("skips");
					while g.pack.open.is_some() {
						g.step_observed(Action::SkipPack).expect("skips");
					}
				}
				g.step_observed(Action::SelectBlind).expect("selects");
				(g.areas.hand.cards.len() == usize::from(hand)).then_some(g)
			});
			let mut g = dealt.expect("such a seed");
			assert!(g.areas.hand.cards.iter().all(|c| c.core.face_down));
			let start = std::time::Instant::now();
			let record = g.areas.record.as_ref().expect("followed");
			let mut law = Solution::of(&record.deck, &record.log).expect("a law");
			law.marginals().expect("counted");
			let counted = start.elapsed();
			let (cases, states) = law.size();
			let start = std::time::Instant::now();
			g.resample_hidden("SEVENS").expect("a world");
			println!("{hand} face down: marginals {counted:?}, deal {:?}, cases {cases}, states {states}", start.elapsed());
		}
	}

	#[test]
	fn opaque_twins_then_visible_transform_do_not_read_private_births() {
		// In Checkered the two SKs have identical public faces, but different
		// lawful birth/original suits. The Mark hides either of them; Strength
		// changes the same public hidden slot into SA. A later visible SA
		// transformation must not take the actual hidden birth as its twin.
		let mut pair=None;
		for seed in 0..120 {
			let mut g=Game::new_run(&format!("OPQTWIN{seed}"),Back::Checkered,Stake::White);
			g.areas.deck.retain(|c| (c.suit==Suit::Spades && matches!(c.rank,Rank::King|Rank::Ace))
				|| (c.suit==Suit::Hearts && !c.rank.is_face() && c.rank!=Rank::Ace));
			g.blind_select.boss=BlindKind::Mark;
			while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
				g.step_observed(Action::SkipBlind).unwrap();
				while g.pack.open.is_some() { g.step_observed(Action::SkipPack).unwrap(); }
			}
			g.step_observed(Action::SelectBlind).unwrap();
			let kings:Vec<_>=g.areas.hand.cards.iter().enumerate().filter(|(_,c)| c.core.face_down).map(|(i,_)|i).collect();
			let aces:Vec<_>=g.areas.hand.cards.iter().enumerate().filter(|(_,c)| !c.core.face_down && c.suit==Suit::Spades && c.rank==Rank::Ace).map(|(i,_)|i).collect();
			if kings.len()!=1 || aces.len()!=1 { continue; }
			let (k,ace)=(kings[0],aces[0]);
			let mut first:Option<Game>=None;
			for w in 0..64 {
				let mut x=g.clone(); x.resample_hidden(&format!("OPQTWIN-W{w}")).unwrap();
				let c=&x.areas.hand.cards[k];
				if c.rank!=Rank::King || c.suit!=Suit::Spades { continue; }
				if let Some(a)=&first {
					if a.areas.hand.cards[k].core.id != c.core.id {
						pair=Some(([a.clone(),x],k,ace,g.clone())); break;
					}
				} else { first=Some(x); }
			}
			if pair.is_some(){break}
		}
		let (mut games,k,ace,base)=pair.expect("same public slot admits both true birth identities");
		for g in &mut games {
			let ace_id=g.areas.hand.cards[ace].core.id;
			used(g,Consumable::Tarot(Tarot::Strength),at(k));
			let target=place(g,ace_id);
			assert_eq!(g.areas.hand.cards[target].rank,Rank::Ace);
			assert!(!g.areas.hand.cards[target].core.face_down);
			used(g,Consumable::Tarot(Tarot::Sun),at(target));
		}
		let [a,b]=&games;
		let ra=a.areas.record.as_ref().unwrap(); let rb=b.areas.record.as_ref().unwrap();
		assert_eq!(ra.log,rb.log,"equal public observations/actions");
		assert_eq!(ra.deck,rb.deck,"same public starting roster");
		assert_eq!(census(&a.areas),census(&b.areas));
		for seed in 0..32 {
			let sampled=games.each_ref().map(|g| { let mut w=g.clone(); w.resample_hidden(&format!("OPQTWIN-CHECK{seed}")).unwrap(); cards(&w) });
			assert_eq!(sampled[0],sampled[1],"public-equivalent worlds must not inherit the selected hidden birth, seed{seed}");
		}
		// A second actual continuation plays the transformed hidden occurrence.
		// Find two independent legal worlds with the same subsequent public
		// draw/reveal and different private SK birth. The played marker belongs
		// to this occurrence, not either numerical birth.
		let mut played:Vec<(Game,u32,Occ)>=Vec::new();
		let mut pair=None;
		for seed in 0..256 {
			let mut x=base.clone();
			x.resample_hidden(&format!("OPQTWIN-PLAY{seed}")).unwrap();
			let id=x.areas.hand.cards[k].core.id;
			let occ=x.areas.hand.cards[k].public_occ;
			used(&mut x,Consumable::Tarot(Tarot::Strength),at(k));
			x.blind.chips=1e9;
			let at=place(&x,id);
			x.step_observed(Action::Play(self::at(at))).unwrap();
			if !x.areas.copy_history.identified(id){continue}
			let r=x.areas.record.as_ref().unwrap();
			if let Some((a,_,_))=played.iter().find(|(a,old,o)| *old!=id && *o==occ
				&& a.areas.record.as_ref().unwrap().log==r.log
				&& a.areas.record.as_ref().unwrap().deck==r.deck
				&& census(&a.areas)==census(&x.areas)) {
				pair=Some(([a.clone(),x],occ)); break;
			}
			played.push((x,id,occ));
		}
		let (games,occ)=pair.expect("actual same public play/reveal admits either private birth");
		for seed in 0..32 {
			let sampled=games.each_ref().map(|g| {
				let mut w=g.clone(); w.resample_hidden(&format!("OPQTWIN-MARK{seed}")).unwrap();
				let c=w.areas.discard.iter().find(|c| c.public_occ==occ).expect("played occurrence");
				assert!(c.played_this_ante && !c.mark_guessed);
				cards(&w)
			});
			assert_eq!(sampled[0],sampled[1],"named played marker must follow sampled occurrence, seed {seed}");
		}
	}

	#[test]
	fn native_initial_birth_roster_is_certified_only_when_public() {
		for back in [Back::Red, Back::Blue, Back::Yellow, Back::Green, Back::Black,
			Back::Magic, Back::Nebula, Back::Ghost, Back::Abandoned, Back::Checkered,
			Back::Zodiac, Back::Painted, Back::Anaglyph, Back::Plasma, Back::Erratic] {
			let mut g = Game::new_run("BIRTH", back, Stake::White);
			g.step_observed(Action::SelectBlind).unwrap();
			let known = !matches!(back, Back::Checkered | Back::Erratic);
			assert_eq!(g.areas.record.as_ref().unwrap().birth_roster, known, "{back:?}");
			g.resample_hidden("BIRTH-WORLD").expect("public world");
			for c in g.areas.playing_cards() {
				assert_eq!(c.hypothetical_rng_order.unwrap() >> 32 == 0, known, "{back:?}");
			}
		}
		// A privately reassigned birth roster is not the native public one.
		let mut g = Game::new_run("BIRTH-ALTERED", Back::Red, Stake::White);
		let (a,b) = g.areas.deck.split_at_mut(1);
		std::mem::swap(&mut a[0].core.id, &mut b[0].core.id);
		g.step_observed(Action::SelectBlind).unwrap();
		assert!(!g.areas.record.as_ref().unwrap().birth_roster);
		g.resample_hidden("BIRTH-WORLD").expect("uncertain world, not a certificate");
		assert!(g.areas.playing_cards().all(|c| c.hypothetical_rng_order.unwrap() >> 32 != 0));
	}

	#[test]
	fn opaque_stone_front_cannot_become_public_at_commit() {
		// Two indistinguishable known-front Stones. Which of them a concealed
		// effect touched is private; the ordinary and distinct known Stone
		// class with the separate seal are useful non-tainted controls.
		let mut g = Game::new_run("OPAQUE-STONE", Back::Red, Stake::White);
		g.areas.deck.truncate(4);
		for c in &mut g.areas.deck[..3] { c.enhancement=Enhancement::Stone; c.front_shown=true; }
		g.areas.deck[2].seal=Some(Seal::Gold);
		let mut r=Record::start(&mut g.areas);
		let mut x=g.clone(); let mut y=g;
		let face=CardFace::of(&x.areas.deck[0]);
		let mut changed=face; changed.seal=Some(Seal::Red);
		for (game, i) in [(&mut x,0),(&mut y,1)] {
			game.areas.deck[i].seal=Some(Seal::Red);
			game.areas.deck[i].front_shown=false;
		}
		r.log.events.push(Event::Draw(1));
		r.log.events.push(Event::Effect { change: Change::Seal(Seal::Red),
			targets: vec![(1,true)], delta: vec![(face,-1),(changed,1)] });
		// At the actual reshuffle boundary the effect is already settled, the
		// public census is identical and the areas are wholly returned.
		r.listed=census(&x.areas);
		assert_eq!(r.listed,census(&y.areas));
		let mut s=r.clone();
		r.commit(&mut x.areas);
		s.commit(&mut y.areas);
		assert!(r.log.events.is_empty() && s.log.events.is_empty());
		assert_eq!(r.broken,None); assert_eq!(s.broken,None);
		let views = |r:&Record| {
			let mut d=r.deck.as_ref().clone();
			d.sort_by_key(|c|(CardFace::of(c), c.suit,c.rank));
			d.iter().map(|c|(CardFace::of(c),c.suit,c.rank,c.latent)).collect::<Vec<_>>()
		};
		assert_eq!(views(&r),views(&s));
		for game in [&x,&y] {
			assert!(game.areas.deck[..2].iter().all(|c| !c.front_shown));
			assert!(game.areas.deck[2].front_shown);
		}
	}

	#[test]
	fn a_reshuffle_starts_afresh_and_hides_every_stone_front() {
		let mut g = Game::new_run("STONEORDER", Back::Red, Stake::White);
		// Two kinds of Stone card, which the player can tell apart.
		for (i, c) in g.areas.deck.iter_mut().take(16).enumerate() {
			c.enhancement = Enhancement::Stone;
			c.seal = (i % 2 == 0).then_some(Seal::Gold);
		}
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		g.step(Action::CashOut).unwrap();
		let record = g.areas.record.as_ref().expect("the run has a record");
		assert!(g.areas.hand.cards.is_empty() && record.log.events.is_empty());
		assert_eq!(record.broken, None);
		assert_eq!(record.deck.iter().filter(|c| c.latent == EVERY_FRONT).count(), 16);
		assert_eq!(record.deck.len(), g.areas.deck.len());
	}

	/// A Checkered game at its first blind: two cards of many pips are alike.
	fn checkered(name: &str) -> Game {
		let mut g = Game::new_run(name, Back::Checkered, Stake::White);
		g.step_observed(Action::SelectBlind).expect("selects");
		g
	}

	/// The pairs of cards in view, higher first, that a sort orders only by what
	/// no face shows.
	fn look_alikes(g: &Game) -> Vec<(u32, u32)> {
		let hand = &g.areas.hand.cards;
		let open = |c: &PlayingCard| !c.core.face_down && !c.is_stone();
		let pips = |c: &PlayingCard| c.shown_sort_key(HandSort::Rank).to_bits();
		let mut out = Vec::new();
		for (i, a) in hand.iter().enumerate() {
			for b in &hand[i + 1..] {
				if open(a) && open(b) && pips(a) == pips(b) {
					out.push((a.core.id, b.core.id));
				}
			}
		}
		out
	}

	/// What the hand sorts each of its cards by.
	fn sorted_by(g: &Game) -> BTreeMap<u32, [u64; 2]> {
		let hand = g.areas.hand.cards.iter();
		hand.map(|c| (c.core.id, HandSort::ALL.map(|s| c.nominal(s).to_bits()))).collect()
	}

	/// Keeps the pairs that are still in the hand and sorted by what they were.
	fn unchanged(seen: &mut Vec<(u32, u32)>, before: &BTreeMap<u32, [u64; 2]>, g: &Game) {
		let now = sorted_by(g);
		let stays = |id: &u32| now.get(id).is_some_and(|key| before.get(id) == Some(key));
		seen.retain(|(a, b)| stays(a) && stays(b));
	}

	/// Either sort of the world `w` of `g` puts every seen pair as it was seen.
	/// Dealing moves no card, so a hand place is the same card to the player.
	fn lies_as_seen(g: &Game, w: &Game, seen: &[(u32, u32)], case: &str) {
		for order in HandSort::ALL {
			let sorted = w.areas.hand.sort_permutation(order);
			let rank = |id| {
				let held = place(g, id);
				sorted.iter().position(|&at| at == held).expect("a place")
			};
			for &(a, b) in seen {
				assert!(rank(a) < rank(b), "{case}: {order:?} turns a seen pair");
			}
		}
	}

	/// Uses `card` on the hand places `targets`, if the game allows it.
	fn try_used(g: &mut Game, card: Consumable, targets: &[usize]) -> bool {
		g.areas.consumables.clear();
		g.inject(Inject::Consumable { card, edition: None });
		let mut mask = CardMask::default();
		for &t in targets {
			mask.insert(t);
		}
		let done = g.step_observed(Action::UseConsumable { index: 0, targets: mask }).is_ok();
		g.areas.consumables.clear();
		done
	}

	const HAND_CHANGERS: [Consumable; 27] = {
		use Consumable::{Spectral as S, Tarot as T};
		[
			T(Tarot::Magician), T(Tarot::Empress), T(Tarot::Heirophant), T(Tarot::Lovers),
			T(Tarot::Chariot), T(Tarot::Justice), T(Tarot::Devil), T(Tarot::Tower),
			T(Tarot::Strength), T(Tarot::Star), T(Tarot::Moon), T(Tarot::Sun), T(Tarot::World),
			T(Tarot::HangedMan), T(Tarot::Death), S(Spectral::Talisman), S(Spectral::DejaVu),
			S(Spectral::Trance), S(Spectral::Medium), S(Spectral::Aura), S(Spectral::Cryptid),
			S(Spectral::Sigil), S(Spectral::Ouija), S(Spectral::Immolate),
			S(Spectral::Familiar), S(Spectral::Grim), S(Spectral::Incantation),
		]
	};

	/// Each card that changes the hand, used on one of two look-alikes: the
	/// other pairs, and the changed one where what it sorts by stayed, lie in
	/// every dealt world as they were seen, before and after it is sorted again.
	#[test]
	fn a_dealt_world_keeps_the_seen_order_after_every_change_of_a_card() {
		for card in HAND_CHANGERS {
			let (mut used_on, mut held, mut held_target) = (0, 0, 0);
			for seed in 0..120 {
				let mut g = checkered(&format!("SEEN{seed}"));
				let mut seen = look_alikes(&g);
				let Some(&(a, b)) = seen.first() else { continue };
				let target = if seed % 2 == 0 { a } else { b };
				let held_at = place(&g, target);
				let targets = match card {
					// The left card becomes the right one: a look-alike, or any.
					Consumable::Tarot(Tarot::Death) if seed % 4 < 2 => vec![place(&g, a), place(&g, b)],
					Consumable::Tarot(Tarot::Death) => {
						let other = (held_at + 1) % g.areas.hand.cards.len();
						vec![held_at, other]
					}
					Consumable::Spectral(
						Spectral::Sigil | Spectral::Ouija | Spectral::Immolate | Spectral::Familiar
						| Spectral::Grim | Spectral::Incantation,
					) => Vec::new(),
					_ => vec![held_at],
				};
				let before = sorted_by(&g);
				if !try_used(&mut g, card, &targets) {
					continue;
				}
				used_on += 1;
				unchanged(&mut seen, &before, &g);
				lies_as_seen(&g, &g, &seen, "the run itself");
				for n in 0..8 {
					let case = format!("{card:?} seed {seed} deal {n}");
					let mut w = g.clone();
					w.resample_hidden(&format!("W{seed}-{n}")).expect("the run stays possible");
					lies_as_seen(&g, &w, &seen, &case);
					for order in [HandSort::Suit, HandSort::Rank] {
						w.step_observed(Action::SortHand(order)).expect("sorts");
					}
					w.resample_hidden("AGAIN").expect("and so does the dealt one");
				}
				held += seen.len();
				held_target += seen.iter().filter(|p| p.0 == target || p.1 == target).count();
			}
			assert!(used_on > 20 && held > 0, "{card:?}: {used_on} used, {held} pairs");
			let keeps_target = matches!(
				card,
				Consumable::Tarot(
					Tarot::Magician | Tarot::Empress | Tarot::Heirophant | Tarot::Lovers
					| Tarot::Chariot | Tarot::Justice | Tarot::Devil | Tarot::Sun | Tarot::World
				) | Consumable::Spectral(
					Spectral::Talisman | Spectral::DejaVu | Spectral::Trance | Spectral::Medium
					| Spectral::Aura | Spectral::Cryptid
				)
			);
			assert!(!keeps_target || held_target > 0, "{card:?} never kept its target");
		}
	}

	/// Random changes, rearrangements, sorts, draws and deals, on from dealt
	/// worlds too: every world sorts as seen and stays possible.
	#[test]
	fn worlds_dealt_along_random_play_sort_as_seen() {
		let (mut dealt, mut held) = (0, 0);
		for seed in 0..600 {
			let mut g = Game::new_run(&format!("WALK{seed}"), Back::Checkered, Stake::White);
			// Every other run starts with a hand dealt face down.
			if seed % 2 == 1 {
				g.blind_select.boss = BlindKind::House;
				while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
					g.step_observed(Action::SkipBlind).expect("skips");
					while g.pack.open.is_some() {
						g.step_observed(Action::SkipPack).expect("skips");
					}
				}
			}
			g.step_observed(Action::SelectBlind).expect("selects");
			g.blind.chips = 1e300;
			(g.round.hands_left, g.round.discards_left) = (20.0, 20.0);
			if seed % 4 == 0 {
				for joker in [Joker::MidasMask, Joker::Vampire] {
					g.inject(Inject::Joker { joker, edition: None, eternal: false });
				}
			}
			let mut rng = Xorshift::new(splitmix64(seed));
			let mut seen = look_alikes(&g);
			for step in 0..20 {
				let n = g.areas.hand.cards.len();
				if g.flow.state != State::SelectingHand || n < 2 {
					break;
				}
				let some = |rng: &mut Xorshift, most: usize| {
					let mut picked: Vec<usize> = (0..=rng.below(most)).map(|_| rng.below(n)).collect();
					picked.sort_unstable();
					picked.dedup();
					picked
				};
				let mask = |picked: &[usize]| {
					let mut mask = CardMask::default();
					picked.iter().for_each(|&i| mask.insert(i));
					mask
				};
				let before = sorted_by(&g);
				let sorted = match rng.below(6) {
					0 | 1 => {
						let card = HAND_CHANGERS[rng.below(HAND_CHANGERS.len())];
						let most = if matches!(card, Consumable::Tarot(Tarot::Death)) { 5 } else { 2 };
						let targets = some(&mut rng, most);
						try_used(&mut g, card, &targets);
						false
					}
					2 => {
						let order = HandSort::ALL[rng.below(2)];
						g.step_observed(Action::SortHand(order)).is_ok()
					}
					3 => {
						let (from, to) = (rng.below(n), rng.below(n));
						let (from, to) = (u8::try_from(from).expect("few"), u8::try_from(to).expect("few"));
						let _ = g.step_observed(Action::MoveHand { from, to });
						false
					}
					4 => g.step_observed(Action::Discard(mask(&some(&mut rng, 3)))).is_ok(),
					_ => g.step_observed(Action::Play(mask(&some(&mut rng, 3)))).is_ok(),
				};
				unchanged(&mut seen, &before, &g);
				// A sort shows the order; a hand drawn out of order was not sorted.
				let cards = g.areas.hand.cards.len();
				if sorted && g.areas.hand.sort_permutation(g.areas.hand.order) == (0..cards).collect::<Vec<_>>() {
					for pair in look_alikes(&g) {
						if !seen.contains(&pair) {
							seen.push(pair);
						}
					}
				}
				if rng.below(2) == 0 {
					let case = format!("walk {seed} step {step}");
					let mut w = g.clone();
					let deal = format!("WALK{seed}-{step}");
					w.resample_hidden(&deal).unwrap_or_else(|e| panic!("{case}: {e:?}"));
					assert_eq!(w.hidden_posterior(), g.hidden_posterior(), "{case}: odds");
					lies_as_seen(&g, &w, &seen, &case);
					(dealt, held) = (dealt + 1, held + seen.len());
					if rng.below(2) == 0 {
						let ids = g.areas.hand.cards.iter().zip(&w.areas.hand.cards);
						let ids: BTreeMap<u32, u32> = ids.map(|(a, b)| (a.core.id, b.core.id)).collect();
						seen = seen.iter().filter_map(|(a, b)| Some((*ids.get(a)?, *ids.get(b)?))).collect();
						g = w;
					}
				}
			}
		}
		assert!(dealt > 1_000 && held > 500, "{dealt} worlds, {held} seen pairs");
	}

	#[test]
	fn a_card_keeps_its_sort_places_only_in_view_and_sorted_as_before() {
		let placed = [Some(2), Some(1)];
		for face_down in [false, true] {
			let mut c = PlayingCard::new(7, Suit::Spades, Rank::King);
			(c.core.face_down, c.sort_places) = (face_down, placed);
			c.set_base(Suit::Spades, Rank::King);
			assert_eq!(c.sort_places, if face_down { [None; 2] } else { placed });
			c.sort_places = placed;
			c.set_base(Suit::Hearts, Rank::King);
			assert_eq!(c.sort_places, [None; 2]);
		}
		// Visible Stone appearances are identical even when their hidden
		// fronts differ. A fixed suit transform has the same public evidence
		// in both worlds and must not expose the private no-op via sort places.
		for suit in [Suit::Hearts,Suit::Spades] {
			let mut c = PlayingCard::new(7, suit, Rank::King);
			c.enhancement = Enhancement::Stone;
			c.front_shown = false;
			c.sort_places = placed;
			c.set_base(Suit::Hearts, Rank::King);
			assert_eq!(c.sort_places,[None;2]);
		}
		// A visible Tower occurrence has an independent prior ordinary
		// witness; fixed Sun on its already Hearts front is a public no-op.
		let mut g = (0..30).find_map(|seed| {
			let mut g = Game::new_run(&format!("KNOWNSTONE{seed}"), Back::Red, Stake::White);
			g.step_observed(Action::SelectBlind).unwrap();
			g.areas.hand.cards.iter().any(|c| c.suit==Suit::Hearts).then_some(g)
		}).expect("visible Hearts");
		let at0=g.areas.hand.cards.iter().position(|c| c.suit==Suit::Hearts).unwrap();
		let id=g.areas.hand.cards[at0].core.id;
		used(&mut g, Consumable::Tarot(Tarot::Tower), at(at0));
		g.step_observed(Action::SortHand(HandSort::Rank)).unwrap();
		let sort_places=g.areas.hand.cards[place(&g,id)].sort_places;
		assert!(sort_places[HandSort::Rank.index()].is_some());
		let target=place(&g,id);
		used(&mut g, Consumable::Tarot(Tarot::Sun), at(target));
		assert_eq!(g.areas.hand.cards[place(&g,id)].sort_places,sort_places);
	}

	/// Two face-down games of one roster that differ only in which of its two 7
	/// of Spades was dealt to the hand: the hidden deal.
	fn dealt_apart() -> [Game; 2] {
		for seed in 0..200 {
			let mut g = sevens(&format!("TWIN{seed}"));
			selected(&mut g, Some(BlindKind::House));
			let held: Vec<usize> = (0..g.areas.hand.cards.len()).filter(|&i| seven(&g.areas.hand.cards[i])).collect();
			let [at] = held[..] else { continue };
			let mut other = g.clone();
			let there = other.areas.deck.iter().position(seven).expect("the other");
			let (hand, deck) = (other.areas.hand.cards[at], other.areas.deck[there]);
			// Each takes the other's place, keeping what the place shows.
			let placed = |mut c: PlayingCard, slot: PlayingCard| {
				(c.core.face_down, c.public_occ, c.sort_places) = (slot.core.face_down, slot.public_occ, slot.sort_places);
				c
			};
			(other.areas.hand.cards[at], other.areas.deck[there]) = (placed(deck, hand), placed(hand, deck));
			let record = Arc::make_mut(other.areas.record.as_mut().expect("followed"));
			let followed = record.cards.get_mut(&hand.public_occ).expect("drawn");
			(followed.id, followed.orig) = (deck.core.id, deck.orig_suit);
			return [g, other];
		}
		panic!("no seed deals one of the two");
	}

	#[test]
	fn which_twin_was_really_dealt_is_not_in_the_worlds() {
		let base = dealt_apart();
		same_worlds(&base);
		for card in [Tarot::Justice, Tarot::Empress, Tarot::Strength, Tarot::Death, Tarot::HangedMan] {
			let mut games = base.clone();
			for g in &mut games {
				let target = g.areas.hand.cards.iter().position(seven).expect("held");
				assert!(g.areas.hand.cards[target].core.face_down);
				let mut targets = at(target);
				if card == Tarot::Death {
					targets.insert((target + 1) % g.areas.hand.cards.len());
				}
				used(g, Consumable::Tarot(card), targets);
			}
			same_worlds(&games);
		}
	}
}
