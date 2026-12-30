//! What public evidence says of the cards the player has not seen: the
//! face-down hand cards and the cards discarded unseen, dealt from the pool
//! the deck view lists as remaining.
//!
//! Three facts are evidence. Each is kept with the card's place or is public
//! of it, and none is read from what else lies there:
//!
//! - [`PlayingCard::sort_places`]: the hand was sorted with the card at that
//!   place, so a face-down card lies between the faces shown around it. The
//!   player sees a card being moved, so a move keeps the evidence, and a hand
//!   sorted by rank and then by suit shows where each card lies both ways.
//! - [`PlayingCard::known_face_card`]: The Mark dealt the card face down with
//!   no active Pareidolia, so it is a Jack, Queen or King.
//! - Whether the card has an edition, while the player holds an Aura: Aura can
//!   be used on a card without one only, so the legal actions tell.
//!
//! Given them every set of pool cards is equally likely, and cards that show
//! the same face lie in any order, the same one after either sort (the sort
//! breaks those ties by hidden state). [`Belief`] counts these worlds exactly,
//! by dynamic programming over the faces in sort order, and draws one of them
//! without replacement. A place without evidence takes any card left.
//!
//! Less than all evidence is used in three cases, and what is left is then
//! counted as exactly. The earlier of two sorts is dropped if a face-down card
//! came after it, or if the two leave more than [`MOST_PARTS`] cases. The
//! sorts and The Mark are dropped if they contradict the pool (an edited
//! state). The editions are dropped only if they do too, which the cards a
//! real hand holds never let happen.
//!
//! `py/tests/check_hidden_belief.py` enumerates all possible small deals in exact fractions.

use std::iter;

use crate::areas::Areas;
use crate::card::{HandSort, HiddenSlotMarks, Kind, PlayingCard};
mod marked;
pub(crate) mod origin;
mod origin_assignment;
pub(crate) mod ties;
pub(crate) mod transition;
use crate::data::{Rank, Spectral, Suit};
use crate::num;
use crate::obs::unseen_pool;
use crate::rng::{Xorshift, splitmix64};

/// The faces told apart: `13 * suit + rank` as the observation's deck
/// histogram counts them (Spades, Hearts, Clubs, Diamonds; Two to Ace), then
/// [`STONE`], which shows no suit or rank.
pub const FACES: usize = Suit::ALL.len() * Rank::ALL.len() + 1;
/// The face of every Stone card.
pub const STONE: usize = FACES - 1;

/// A probability for each face.
pub type FaceProbs = [f64; FACES];

/// The most [`Part`]s two sorts are counted in: enough for any eight cards.
const MOST_PARTS: usize = 512;

pub(crate) fn public_face(c: &PlayingCard) -> usize {
	if c.is_stone() {
		STONE
	} else {
		c.suit.index() * Rank::ALL.len() + c.rank.index()
	}
}
use self::public_face as face;

fn is_face_card(face: usize) -> bool {
	face != STONE && Rank::ALL[face % Rank::ALL.len()].is_face()
}

/// A set of faces, a bit for each.
fn face_set(faces: impl IntoIterator<Item = usize>) -> u64 {
	faces.into_iter().fold(0, |set, face| set | 1 << face)
}

/// The faces as `sort` orders them, highest first. Stone cards come last.
fn faces_in_order(sort: HandSort) -> [usize; FACES] {
	let key = |face: usize| {
		if face == STONE {
			return f64::NEG_INFINITY;
		}
		let (suit, rank) = (face / Rank::ALL.len(), face % Rank::ALL.len());
		PlayingCard::new(0, Suit::ALL[suit], Rank::ALL[rank]).shown_sort_key(sort)
	};
	let mut order = std::array::from_fn(|face| face);
	order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
	order
}

/// A conditional world that cannot be constructed without violating public evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenWorldError {
	InfeasibleMarks,
	ComplexMarks,
	UnsupportedRelation,
	UnsupportedTransitionHistory,
	UnsupportedTransitionTie,
	UnsupportedTransitionStone,
}
impl std::fmt::Display for HiddenWorldError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(match self {
			Self::InfeasibleMarks => "public hidden-slot constraints have no feasible world",
			Self::ComplexMarks => {
				"public hidden-slot exact matching exceeds the structural complexity bound"
			}
			Self::UnsupportedRelation => "public hidden-card transformed relation is not modelled",
			Self::UnsupportedTransitionHistory => {
				"public hidden transition requires additional observed draw/discard history"
			}
			Self::UnsupportedTransitionTie => {
				"public hidden sort tie has unqualified original-suit or order-history evidence"
			}
			Self::UnsupportedTransitionStone => {
				"public hidden transition involving concealed original Stone pips is not modelled"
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
/// history and the exact marked conditional world is feasible.
#[must_use]
pub fn public_hidden_marks_available(g: &crate::Game) -> bool {
	if g.areas.hypothetical_sort_error {
		return false;
	}
	let evidence = Evidence::of(&g.areas);
	if evidence
		.places
		.iter()
		.any(|p| !p.marks.history_known || p.marks.unsupported)
	{
		return false;
	}
	if !evidence.has_marks() && g.areas.hidden_transition.is_none() {
		return true;
	}
	let pool: Vec<_> = unseen_pool(&g.areas).copied().collect();
	if let Some(t) = &g.areas.hidden_transition {
		t.as_ref()
			.is_ok_and(|t| t.marginals(&evidence, &pool).is_ok())
	} else {
		marked::marginals(&evidence, &pool).is_ok()
	}
}

/// What is public of a place that holds an unseen card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Place {
	/// See [`PlayingCard::sort_places`].
	sorted: [Option<u8>; HandSort::ALL.len()],
	known_face_card: bool,
	/// Whether the card has an edition, if that shows.
	edition: Option<bool>,
	// Public deterministic order for a known heterogeneous pair with one shown member.
	origin_forbidden: u64,
	origin_exact: u64,
	marks: HiddenSlotMarks,
}

/// A hand card that shows, and lay in the hand at the last sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shown {
	/// See [`PlayingCard::sort_places`].
	sorted: [Option<u8>; HandSort::ALL.len()],
	face: usize,
	order_id: u16,
}

/// The public evidence on the unseen cards of the areas: the face-down hand
/// cards in hand order, then the unseen discards in pile order.
pub(crate) struct Evidence {
	/// The order of the last sort.
	sort: HandSort,
	origin_suits: u32,
	origin_visible_pairs: u64,
	places: Vec<Place>,
	shown: Vec<Shown>,
}

impl Evidence {
	pub(crate) fn of(areas: &Areas) -> Evidence {
		let aura = areas
			.consumables
			.iter()
			.any(|c| c.kind == Kind::Spectral(Spectral::Aura));
		let sort = areas.hand.order;
		let order_id = |i: usize, c: &PlayingCard| {
			if areas.hidden_transition.is_none() {
				u16::try_from(i + 1).unwrap_or(0)
			} else {
				c.hidden_marks.order_id
			}
		};

		let hand = areas.hand.cards.iter().enumerate();
		let discard = areas.discard.iter().enumerate();
		let mut places: Vec<Place> = hand
			.clone()
			.filter(|(_, c)| c.core.face_down)
			.map(|(i, c)| Place {
				sorted: c.sort_places,
				known_face_card: c.known_face_card,
				edition: aura.then_some(c.core.edition.is_some()),
				origin_forbidden: 0,
				origin_exact: 0,
				marks: HiddenSlotMarks {
					order_id: order_id(i, c),
					..c.hidden_marks
				},
			})
			.chain(
				discard
					.filter(|(_, c)| c.wheel_flipped)
					.map(|(i, c)| Place {
						known_face_card: c.known_face_card,
						sorted: if areas.hidden_sort_anchors.is_empty() {
							[None; 2]
						} else {
							c.sort_places
						},
						marks: HiddenSlotMarks {
							order_id: order_id(areas.hand.cards.len() + i, c),
							..c.hidden_marks
						},
						..Place::default()
					}),
			)
			.collect();
		transition::constrain_visible_births(areas, &mut places);
		let shown = hand.filter(|(_, c)| !c.core.face_down);
		Evidence {
			sort,
			origin_suits: crate::belief::transition::public_origin_mask(areas),
			origin_visible_pairs: crate::belief::transition::visible_origin_pairs(areas),
			places,
			shown: shown
				.filter(|(_, c)| c.sort_places[sort.index()].is_some())
				.map(|(i, c)| Shown {
					sorted: c.sort_places,
					face: face(c),
					order_id: order_id(i, c),
				})
				.chain(areas.hidden_sort_anchors.iter().copied())
				.collect(),
		}
	}

	/// Whether nothing is known of the unseen cards but the pool.
	pub(crate) fn is_empty(&self) -> bool {
		self.places.iter().all(|p| {
			p.sorted[self.sort.index()].is_none()
				&& !p.known_face_card
				&& p.edition.is_none()
				&& !p.marks.constrained()
		})
	}

	/// Puts at the front of `pool`, a shuffle of the unseen cards, one card
	/// for each place, drawn from the worlds the evidence allows; the rest
	/// stays shuffled.
	pub(crate) fn has_marks(&self) -> bool {
		self.places
			.iter()
			.any(|p| p.marks.constrained() || p.origin_forbidden != 0 || p.origin_exact != 0)
	}

	pub(crate) fn deal(&self, pool: &mut [PlayingCard], seed: u64) -> Result<(), HiddenWorldError> {
		let mut rng = Xorshift::new(splitmix64(seed));
		if self.has_marks() {
			marked::deal(self, pool, &mut rng)
		} else {
			Belief::new(self, pool).deal(pool, &mut rng);
			Ok(())
		}
	}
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

/// A changed displayed face at a witnessed old sort position remains a public
/// anchor for the cards that have not yet been revealed or changed.
pub(crate) fn remember_sort_anchor(
	areas: &mut Areas, sorted: [Option<u8>; 2], old: crate::card::CardFace,
) {
	if sorted.iter().any(Option::is_some)
		&& areas
			.hand
			.cards
			.iter()
			.filter(|x| x.core.face_down)
			.chain(areas.discard.iter().filter(|x| x.wheel_flipped))
			.any(|x| {
				x.sort_places
					.iter()
					.zip(sorted)
					.any(|(p, q)| p.is_some() && q.is_some() && *p != q)
			}) {
		let face = old
			.pips
			.map_or(STONE, |(s, r)| s.index() * Rank::ALL.len() + r.index());
		let anchor = Shown {
			sorted,
			face,
			order_id: 0,
		};
		if !areas.hidden_sort_anchors.contains(&anchor) {
			areas.hidden_sort_anchors.push(anchor);
			apply_anchor_bounds(areas, &[anchor], false);
		}
	}
}
/// Before a new sort replaces old positions, carry deterministic old-anchor
/// bounds forward. An old hidden tie requires its full order-history law;
/// until supported, fail closed rather than drop its likelihood factor.
pub(crate) fn before_sort(areas: &mut Areas) {
	if areas.hidden_sort_anchors.is_empty() {
		return;
	}
	let anchors = std::mem::take(&mut areas.hidden_sort_anchors);
	apply_anchor_bounds(areas, &anchors, true);
	for c in &mut areas.discard {
		c.sort_places = [None; 2];
	}
}
fn apply_anchor_bounds(areas: &mut Areas, anchors: &[Shown], gate_ties: bool) {
	let pool = unseen_pool(areas).copied().collect::<Vec<_>>();
	let orders = [
		faces_in_order(HandSort::Rank),
		faces_in_order(HandSort::Suit),
	];
	for c in areas
		.hand
		.cards
		.iter_mut()
		.filter(|x| x.core.face_down)
		.chain(areas.discard.iter_mut().filter(|x| x.wheel_flipped))
	{
		let mut allowed = c.hidden_marks.allowed_faces.unwrap_or(u64::MAX);
		let mut applied = false;
		for a in anchors {
			if c.sort_places
				.iter()
				.zip(a.sorted)
				.any(|(x, y)| x.is_some() && *x == y)
			{
				continue;
			}
			let mut anchored = false;
			for (s, order) in orders.iter().enumerate() {
				if let (Some(p), Some(q)) = (c.sort_places[s], a.sorted[s]) {
					let i = order
						.iter()
						.position(|&f| f == a.face)
						.expect("public face");
					allowed &= if p < q {
						face_set(order[..=i].iter().copied())
					} else {
						face_set(order[i..].iter().copied())
					};
					anchored = true;
				}
			}
			if c.sort_places.iter().all(Option::is_some)
				&& a.sorted.iter().all(Option::is_some)
				&& (c.sort_places[0] < a.sorted[0]) != (c.sort_places[1] < a.sorted[1])
			{
				allowed &= !(1u64 << a.face);
			}
			if anchored {
				applied = true;
				if gate_ties
					&& allowed & (1u64 << a.face) != 0
					&& pool.iter().any(|p| {
						face(p) == a.face
							&& c.hidden_marks.matches(p)
							&& (!c.known_face_card || is_face_card(face(p)))
					}) {
					c.hidden_marks.unsupported = true;
				}
			}
		}
		if applied {
			c.hidden_marks.allowed_faces = Some(allowed);
		}
	}
}

/// `n (n - 1) ...`, `k` factors.
fn falling(n: usize, k: usize) -> f64 {
	if k > n {
		return 0.0;
	}
	(n - k + 1..=n).map(num::float).product()
}

/// Draws one of the choices, whose weights sum to `total`, more than 0.
fn draw<T>(rng: &mut Xorshift, total: f64, choices: impl IntoIterator<Item = (T, f64)>) -> T {
	let mut left = rng.unit() * total;
	let mut chosen = None;
	for (choice, weight) in choices {
		if weight > 0.0 {
			// Rounding can leave a remainder past the last choice.
			chosen = Some(choice);
			if left < weight {
				break;
			}
			left -= weight;
		}
	}
	chosen.expect("some choice has a weight")
}

/// A sorted place with an unseen card.
#[derive(Clone, Copy, Debug)]
struct Link {
	/// The index in [`Evidence::places`].
	place: usize,
	/// The faces it can have (see [`face_set`]).
	faces: u64,
	/// Same-pip sort likelihood is exact, not exchangeable.
	origin_exact: u64,
	/// See [`Belief::class`].
	class: usize,
}

/// The sorted places in the order [`Belief::order`] walks them, with faces
/// that the order alone keeps within the evidence, and the ways to fill them.
struct Part {
	links: Vec<Link>,
	/// Weight of all ways to fill the links from a state on (see [`Belief::at`]).
	after: Vec<f64>,
}

/// A way to fill some of the links with cards of one face.
#[derive(Clone, Copy)]
struct Move {
	/// How many links are filled.
	filled: usize,
	/// How many cards of each class fill them.
	taken: [usize; 2],
	/// The state's `used` after them (see [`Belief::at`]).
	used: usize,
	weight: f64,
}

/// Groups of places that no sort bounds but that take some cards only: a
/// face card without an edition, one with an edition, any face card, then any
/// card without an edition and any with one.
const GROUPS: usize = 5;
/// The group that takes any face card.
const ANY_FACE_CARD: usize = 2;
/// The group that takes any card of class 0; that of class 1 follows it.
const ANY_OF_CLASS: usize = 3;

/// A card fixed at one place of a group.
#[derive(Clone, Copy)]
struct Fixed {
	group: usize,
	class: usize,
	face_card: bool,
}

/// The ways to fill places, as many in each group as `open` says, with some
/// of the cards left: `cards` of each class, `face_cards` of them face cards.
fn ways(face_cards: [usize; 2], cards: [usize; 2], open: [usize; GROUPS]) -> f64 {
	let (either, mut total) = (open[ANY_FACE_CARD], 0.0);
	// `x` of the places for any face card get one with an edition, in `choices` ways.
	let mut choices = 1.0;
	for x in 0..=either {
		let taken = [open[0] + either - x, open[1] + x];
		let class_ways = |class: usize| {
			let left = cards[class].checked_sub(taken[class]);
			let others = left.map_or(0.0, |left| falling(left, open[ANY_OF_CLASS + class]));
			falling(face_cards[class], taken[class]) * others
		};
		total += choices * class_ways(0) * class_ways(1);
		choices *= num::float(either - x) / num::float(x + 1);
	}
	total
}

/// The worlds some evidence allows, counted.
struct Belief {
	/// The faces in the sort order the links are walked in, highest first.
	order: [usize; FACES],
	/// Whether the evidence tells editions.
	shows_editions: bool,
	/// How many pool cards of each class have the face.
	pool: [[usize; 2]; FACES],
	/// How many sorted cards show the face.
	tied: [usize; FACES],
	/// How many pool cards of each class the links leave.
	cards: [usize; 2],
	/// How many pool cards of each class are face cards.
	face_cards: [usize; 2],
	/// How many links take a card of each class.
	links: [usize; 2],
	/// The places of each group (see [`GROUPS`]).
	groups: [Vec<usize>; GROUPS],
	/// The places nothing is known of.
	free_places: Vec<usize>,
	/// The worlds, each in one of the parts.
	parts: Vec<Part>,
}

impl Belief {
	/// The belief on the most evidence that can be used (see the module).
	fn new(evidence: &Evidence, cards: &[PlayingCard]) -> Belief {
		let Evidence {
			sort,
			places,
			shown,
			..
		} = evidence;
		let editions: Vec<Place> = places
			.iter()
			.map(|p| Place {
				edition: p.edition,
				..Place::default()
			})
			.collect();
		let nothing = vec![Place::default(); places.len()];
		Belief::count(
			&[HandSort::Rank, HandSort::Suit],
			*sort,
			places,
			shown,
			cards,
		)
		.or_else(|| Belief::count(&[*sort], *sort, places, shown, cards))
		.or_else(|| Belief::count(&[*sort], *sort, &editions, &[], cards))
		.or_else(|| Belief::count(&[*sort], *sort, &nothing, &[], cards))
		.expect("without evidence any deal is possible")
	}

	/// The belief that uses the places at the last sort of each of `sorts`,
	/// one of which is `last`, the order of the last sort of all. None if a
	/// link lacks one of them, or no world is left.
	fn count(
		sorts: &[HandSort], last: HandSort, places: &[Place], shown: &[Shown],
		cards: &[PlayingCard],
	) -> Option<Belief> {
		Self::count_checked(sorts, last, places, shown, cards, &mut false)
	}

	fn count_checked(
		sorts: &[HandSort], last: HandSort, places: &[Place], shown: &[Shown],
		cards: &[PlayingCard], overflow: &mut bool,
	) -> Option<Belief> {
		let is_link = |p: &Place| p.sorted[last.index()].is_some();
		let complete = |p: &Place| sorts.iter().all(|sort| p.sorted[sort.index()].is_some());
		if !places.iter().all(|p| !is_link(p) || complete(p)) {
			return None;
		}
		let mut belief = Belief {
			order: faces_in_order(sorts[0]),
			shows_editions: places.iter().any(|p| p.edition.is_some()),
			pool: [[0; 2]; FACES],
			tied: [0; FACES],
			cards: [0; 2],
			face_cards: [0; 2],
			links: [0; 2],
			groups: std::array::from_fn(|_| Vec::new()),
			free_places: Vec::new(),
			parts: Vec::new(),
		};
		for c in cards {
			let (face, class) = (face(c), belief.class(c));
			belief.pool[face][class] += 1;
			belief.cards[class] += 1;
			belief.face_cards[class] += usize::from(is_face_card(face));
		}
		let mut links = Vec::new();
		for (k, place) in places.iter().enumerate() {
			let class = place.edition.map(usize::from);
			if is_link(place) {
				let class = class.unwrap_or(0);
				belief.links[class] += 1;
				belief.cards[class] = belief.cards[class].checked_sub(1)?;
				links.push(Link {
					place: k,
					faces: belief.faces_left(class, place.known_face_card)
						& place.marks.allowed_faces.unwrap_or(u64::MAX)
						& !place.origin_forbidden,
					origin_exact: place.origin_exact,
					class,
				});
			} else if place.known_face_card {
				belief.groups[class.unwrap_or(ANY_FACE_CARD)].push(k);
			} else if let Some(class) = class {
				belief.groups[ANY_OF_CLASS + class].push(k);
			} else {
				belief.free_places.push(k);
			}
		}
		for s in shown {
			belief.tied[s.face] += 1;
		}
		bound(&mut links, sorts, places, shown)?;
		links.sort_unstable_by_key(|l| places[l.place].sorted[sorts[0].index()]);
		let parts = if sorts.len() > 1 {
			let Some(parts) = split(&mut links, places) else {
				*overflow = true;
				return None;
			};
			parts
		} else {
			vec![links]
		};
		belief.parts = parts
			.into_iter()
			.map(|links| Part {
				after: belief.count_after(&links, None),
				links,
			})
			.filter(|part| part.after[0] > 0.0)
			.collect();
		let total = belief.total();
		(total > 0.0 && total.is_finite()).then_some(belief)
	}

	/// What the evidence tells of a card besides its face: 1 if it has an
	/// edition and editions show, else 0. Where editions show they do for every
	/// hand card, so for every link; an unseen discard takes either class.
	fn class(&self, c: &PlayingCard) -> usize {
		usize::from(self.shows_editions && c.core.edition.is_some())
	}

	/// The faces of the pool cards of `class`, or of the face cards of them.
	fn faces_left(&self, class: usize, known_face_card: bool) -> u64 {
		face_set(
			(0..FACES).filter(|&face| {
				self.pool[face][class] > 0 && (is_face_card(face) || !known_face_card)
			}),
		)
	}

	/// The weight of all worlds.
	fn total(&self) -> f64 {
		self.parts.iter().map(|part| part.after[0]).sum()
	}

	/// Whether a state counts the face cards used: only the places that need
	/// one of those left make it matter.
	fn counts_used(&self) -> bool {
		!self.groups[..=ANY_FACE_CARD].iter().all(Vec::is_empty)
	}

	/// How many values a state's `used` takes.
	fn used_states(&self) -> usize {
		if self.counts_used() {
			(self.links[0] + 1) * (self.links[1] + 1)
		} else {
			1
		}
	}

	/// The table index of the state that has dealt the faces before the
	/// `i`-th to the first `j` links. `used` counts the face cards among them:
	/// those of class 0, and `links[0] + 1` times those of class 1.
	fn at(&self, i: usize, j: usize, used: usize) -> usize {
		(i * (self.links[0] + self.links[1] + 1) + j) * self.used_states() + used
	}

	/// Every `j` and `used` a state can have (see [`Belief::at`]).
	fn states(&self, links: &[Link]) -> Vec<(usize, usize)> {
		let counts = self.counts_used();
		let mut filled = [0; 2];
		let mut states = Vec::new();
		for j in 0..=links.len() {
			if counts && j > 0 {
				filled[links[j - 1].class] += 1;
			}
			for edition in 0..=filled[1] {
				for plain in 0..=filled[0] {
					states.push((j, edition * (self.links[0] + 1) + plain));
				}
			}
		}
		states
	}

	/// The ways to deal the `i`-th face in the state (`i`, `j`, `used`): to
	/// none of the next links, to one, and so on.
	///
	/// `k` of its `n` pool cards can fill `k` links in `n (n - 1) ...` ways
	/// (for each class), and of the orders of the `k + v` cards of the face,
	/// `v` of them shown, `v! / (k + v)!` have each card where it lies.
	fn moves(&self, links: &[Link], i: usize, j: usize, used: usize) -> impl Iterator<Item = Move> {
		let face = self.order[i];
		let counted = is_face_card(face) && self.counts_used();
		let none = Move {
			filled: 0,
			taken: [0; 2],
			used,
			weight: 1.0,
		};
		iter::successors(Some(none), move |m| {
			let link = links.get(j + m.filled)?;
			let left = self.pool[face][link.class] - m.taken[link.class];
			if left == 0 || link.faces & (1 << face) == 0 {
				return None;
			}
			let mut next = *m;
			next.filled += 1;
			next.taken[link.class] += 1;
			let orders = if link.origin_exact & (1 << face) != 0 {
				1
			} else {
				self.tied[face] + next.filled
			};
			next.weight *= num::float(left) / num::float(orders);
			if counted {
				next.used += [1, self.links[0] + 1][link.class];
			}
			Some(next)
		})
	}

	/// The ways to fill the groups once the links took the face cards `used`,
	/// without the place and the card of `fixed`.
	fn ways_left(&self, used: usize, fixed: Option<Fixed>) -> Option<f64> {
		let used = [used % (self.links[0] + 1), used / (self.links[0] + 1)];
		let (mut face_cards, mut cards) = (self.face_cards, self.cards);
		for (left, used) in face_cards.iter_mut().zip(used) {
			*left = left.checked_sub(used)?;
		}
		let mut open = self.groups.each_ref().map(Vec::len);
		if let Some(Fixed {
			group,
			class,
			face_card,
		}) = fixed
		{
			open[group] -= 1;
			cards[class] = cards[class].checked_sub(1)?;
			face_cards[class] = face_cards[class].checked_sub(usize::from(face_card))?;
		}
		Some(ways(face_cards, cards, open))
	}

	/// For every state, the summed weight of the ways to fill the links left,
	/// times those to fill the groups then (see [`Belief::ways_left`]).
	fn count_after(&self, links: &[Link], fixed: Option<Fixed>) -> Vec<f64> {
		let states = self.states(links);
		let mut after = vec![0.0; self.at(FACES + 1, 0, 0)];
		for &(j, used) in &states {
			if j == links.len() {
				after[self.at(FACES, j, used)] = self.ways_left(used, fixed).unwrap_or(0.0);
			}
		}
		for i in (0..FACES).rev() {
			for &(j, used) in &states {
				let total: f64 = self
					.moves(links, i, j, used)
					.map(|m| m.weight * after[self.at(i + 1, j + m.filled, m.used)])
					.sum();
				after[self.at(i, j, used)] = total;
			}
		}
		after
	}

	/// Draws a part, and the face of each of its links from their joint
	/// distribution.
	fn draw_links(&self, rng: &mut Xorshift) -> (&[Link], Vec<usize>) {
		let part = match self.parts.as_slice() {
			[part] => part,
			parts => draw(rng, self.total(), parts.iter().map(|p| (p, p.after[0]))),
		};
		let mut faces = Vec::with_capacity(part.links.len());
		let mut used = 0;
		for i in 0..FACES {
			let j = faces.len();
			let ways = self.moves(&part.links, i, j, used).map(|m| {
				let next = self.at(i + 1, j + m.filled, m.used);
				(m, m.weight * part.after[next])
			});
			let chosen = draw(rng, part.after[self.at(i, j, used)], ways);
			faces.extend(iter::repeat_n(self.order[i], chosen.filled));
			used = chosen.used;
		}
		(&part.links, faces)
	}

	/// The class of the card at each place for any face card, drawn given how
	/// many face cards of each class the links left.
	fn draw_classes(&self, mut face_cards: [usize; 2], rng: &mut Xorshift) -> Vec<usize> {
		let mut cards = self.cards;
		let mut open = self.groups.each_ref().map(Vec::len);
		let mut classes = Vec::with_capacity(open[ANY_FACE_CARD]);
		while open[ANY_FACE_CARD] > 0 {
			open[ANY_FACE_CARD] -= 1;
			let weights = [0, 1].map(|class| {
				let (mut faces, mut cards) = (face_cards, cards);
				if faces[class] == 0 || cards[class] == 0 {
					return 0.0;
				}
				faces[class] -= 1;
				cards[class] -= 1;
				num::float(face_cards[class]) * ways(faces, cards, open)
			});
			let class = if weights[1] > 0.0 {
				draw(rng, weights[0] + weights[1], [
					(0, weights[0]),
					(1, weights[1]),
				])
			} else {
				0
			};
			face_cards[class] -= 1;
			cards[class] -= 1;
			classes.push(class);
		}
		classes
	}

	/// See [`Evidence::deal`].
	fn deal(&self, pool: &mut [PlayingCard], rng: &mut Xorshift) {
		let (links, faces) = self.draw_links(rng);
		let mut face_cards = self.face_cards;
		for (link, &face) in links.iter().zip(&faces) {
			face_cards[link.class] -= usize::from(is_face_card(face));
		}
		let classes = self.draw_classes(face_cards, rng);
		let mut taken = vec![false; pool.len()];
		let places = links.len() + self.groups.iter().map(Vec::len).sum::<usize>();
		let mut dealt = vec![0; places + self.free_places.len()];
		// A uniform one of the cards left that `fits`, by face and class: the
		// first would leave the others' order biased.
		let mut take = |place: usize, rng: &mut Xorshift, fits: &dyn Fn(usize, usize) -> bool| {
			let open = |i: &usize| !taken[*i] && fits(face(&pool[*i]), self.class(&pool[*i]));
			let n = (0..pool.len()).filter(open).count();
			let nth = rng.below(n);
			let i = (0..pool.len()).filter(open).nth(nth);
			let i = i.expect("the count covers every open card");
			taken[i] = true;
			dealt[place] = i;
		};
		for (link, &drawn) in links.iter().zip(&faces) {
			take(link.place, rng, &|face, class| {
				face == drawn && class == link.class
			});
		}
		for (&place, &drawn) in self.groups[ANY_FACE_CARD].iter().zip(&classes) {
			take(place, rng, &|face, class| {
				is_face_card(face) && class == drawn
			});
		}
		for drawn in [0, 1] {
			for &place in &self.groups[drawn] {
				take(place, rng, &|face, class| {
					is_face_card(face) && class == drawn
				});
			}
		}
		for drawn in [0, 1] {
			for &place in &self.groups[ANY_OF_CLASS + drawn] {
				take(place, rng, &|_, class| class == drawn);
			}
		}
		let mut left = 0..pool.len();
		for &place in &self.free_places {
			let i = left.find(|&i| !taken[i]);
			let i = i.expect("the pool holds a card for every place");
			taken[i] = true;
			dealt[place] = i;
		}
		let rest = (0..pool.len()).filter(|&i| !taken[i]);
		let world: Vec<PlayingCard> = dealt.iter().copied().chain(rest).map(|i| pool[i]).collect();
		pool.copy_from_slice(&world);
	}

	/// Every kind of card a place of a group that has places can take.
	fn fixed_cards(&self) -> Vec<Fixed> {
		let mut all = Vec::new();
		for (group, places) in self.groups.iter().enumerate() {
			for class in [0, 1] {
				let takes = match group {
					ANY_FACE_CARD => true,
					ANY_OF_CLASS.. => group - ANY_OF_CLASS == class,
					_ => group == class,
				};
				for face_card in [true, false] {
					let takes = takes && (face_card || group >= ANY_OF_CLASS);
					let mut faces = (0..FACES).filter(|&f| is_face_card(f) == face_card);
					if takes && !places.is_empty() && faces.any(|f| self.pool[f][class] > 0) {
						all.push(Fixed {
							group,
							class,
							face_card,
						});
					}
				}
			}
		}
		all
	}

	/// The probability of each face at every place, and for the next card of
	/// the deck.
	fn marginals(&self) -> (Vec<FaceProbs>, FaceProbs) {
		let all = self.total();
		let grouped = self.groups.iter().map(Vec::len).sum::<usize>();
		let links = self.links[0] + self.links[1];
		let mut probs = vec![[0.0; FACES]; links + grouped + self.free_places.len()];
		// A place of each group, and the expected cards at all links.
		let (mut at_group, mut at_links) = ([[0.0; FACES]; GROUPS], [0.0; FACES]);
		let fixed_cards = self.fixed_cards();
		for Part { links, after } in &self.parts {
			// The ways that leave a given card at a given place of its group.
			let one_fixed: Vec<(Fixed, Vec<f64>)> = fixed_cards
				.iter()
				.map(|&fixed| (fixed, self.count_after(links, Some(fixed))))
				.collect();
			let states = self.states(links);
			let mut before = vec![0.0; after.len()];
			before[0] = 1.0;
			for (i, &face) in self.order.iter().enumerate() {
				for &(j, used) in &states {
					let reached = before[self.at(i, j, used)];
					if reached == 0.0 {
						continue;
					}
					for m in self.moves(links, i, j, used) {
						let to = self.at(i + 1, j + m.filled, m.used);
						before[to] += reached * m.weight;
						let p = reached * m.weight * after[to] / all;
						for link in &links[j..j + m.filled] {
							probs[link.place][face] += p;
						}
						at_links[face] += p * num::float(m.filled);
						for (fixed, after) in &one_fixed {
							if fixed.face_card == is_face_card(face) {
								let left = self.pool[face][fixed.class] - m.taken[fixed.class];
								at_group[fixed.group][face] +=
									reached * m.weight * num::float(left) * after[to] / all;
							}
						}
					}
				}
			}
		}
		let mut dealt = at_links;
		for (places, at_group) in self.groups.iter().zip(&at_group) {
			for &place in places {
				probs[place] = *at_group;
			}
			for (dealt, p) in dealt.iter_mut().zip(at_group) {
				*dealt += num::float(places.len()) * p;
			}
		}
		// Whatever is left is equally likely at every free place and in the deck.
		let mut rest = [0.0; FACES];
		let left = self.pool.iter().flatten().sum::<usize>() - links - grouped;
		if left > 0 {
			for (rest, (pool, dealt)) in rest.iter_mut().zip(self.pool.iter().zip(dealt)) {
				*rest = (num::float(pool[0] + pool[1]) - dealt).max(0.0) / num::float(left);
			}
		}
		for &place in &self.free_places {
			probs[place] = rest;
		}
		if left == self.free_places.len() {
			rest = [0.0; FACES];
		}
		(probs, rest)
	}
}

/// Takes from the links the faces that the shown cards around them rule out at
/// one of `sorts`. None if the faces shown are out of order themselves.
fn bound(links: &mut [Link], sorts: &[HandSort], places: &[Place], shown: &[Shown]) -> Option<()> {
	for sort in sorts {
		let order = faces_in_order(*sort);
		let index = |face: usize| order.iter().position(|&f| f == face);
		let mut seen: Vec<(u8, usize)> = shown
			.iter()
			.filter_map(|s| Some((s.sorted[sort.index()]?, index(s.face)?)))
			.collect();
		seen.sort_unstable();
		if !seen.is_sorted_by_key(|&(_, i)| i) {
			return None;
		}
		for link in &mut *links {
			let place = places[link.place].sorted[sort.index()]?;
			let next = seen.partition_point(|&(at, _)| at < place);
			let first = next.checked_sub(1).map_or(0, |last| seen[last].1);
			let last = seen.get(next).map_or(FACES - 1, |&(_, i)| i);
			link.faces &= face_set(order[first..=last].iter().copied());
		}
	}
	// Cards of one face lie in the same order after either sort.
	if sorts.len() > 1 {
		for link in links {
			let [rank, suit] = places[link.place].sorted;
			for s in shown {
				let both = s.sorted.iter().all(Option::is_some);
				if both && (s.sorted[0] < rank) != (s.sorted[1] < suit) {
					link.faces &= !(1 << s.face);
				}
			}
		}
	}
	Some(())
}

/// The links, given in the order of their rank sort, for every way to cut
/// their suit sort into suits (and Stone cards): with its suit known, a link
/// that lies in rank order lies in suit order. None if there are more than
/// [`MOST_PARTS`].
fn split(links: &mut [Link], places: &[Place]) -> Option<Vec<Vec<Link>>> {
	/// Gives the links from the `at`-th of `by_suit` on the suits from `first`
	/// on, which is the suit of the link before. False with too many parts.
	fn cut(
		links: &mut [Link], suits: &[u64], by_suit: &[usize], at: usize, first: usize,
		parts: &mut Vec<Vec<Link>>,
	) -> bool {
		let Some(&k) = by_suit.get(at) else {
			parts.push(links.to_vec());
			return parts.len() <= MOST_PARTS;
		};
		let link = links[k];
		for (suit, &faces) in suits.iter().enumerate().skip(first) {
			// Both sorts order the cards of one suit by rank.
			if suit == first && at > 0 && by_suit[at - 1] > k {
				continue;
			}
			links[k].faces = link.faces & faces;
			if links[k].faces != 0 && !cut(links, suits, by_suit, at + 1, suit, parts) {
				return false;
			}
		}
		links[k] = link;
		true
	}

	let suits: Vec<u64> = faces_in_order(HandSort::Suit)
		.chunks(Rank::ALL.len())
		.map(|suit| face_set(suit.iter().copied()))
		.collect();
	let mut by_suit: Vec<usize> = (0..links.len()).collect();
	by_suit.sort_unstable_by_key(|&k| places[links[k].place].sorted[HandSort::Suit.index()]);
	let mut parts = Vec::new();
	cut(links, &suits, &by_suit, 0, 0, &mut parts).then_some(parts)
}

/// What the player can know of the unseen cards: for each, the probability of
/// every face given the pool and the public evidence (see the module). The
/// places are not independent of each other: sample worlds with
/// [`Game::resample_hidden`](crate::Game::resample_hidden) for that.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenPosterior {
	/// False if hard public marks cannot be counted; all probabilities zero.
	pub available: bool,
	/// Whether any evidence but the pool was used.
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
		let evidence = Evidence::of(areas);
		let pool: Vec<PlayingCard> = unseen_pool(areas).copied().collect();
		let (available, conditioned, probs, draw) = if evidence.has_marks()
			|| areas.hidden_transition.is_some()
			|| areas.hypothetical_sort_error
		{
			let result = if areas.hypothetical_sort_error {
				Err(HiddenWorldError::UnsupportedTransitionTie)
			} else if let Some(t) = &areas.hidden_transition {
				t.as_ref()
					.map_err(|e| *e)
					.and_then(|t| t.marginals(&evidence, &pool))
			} else {
				marked::marginals(&evidence, &pool)
			};
			match result {
				Ok((p, d)) => (true, true, p, d),
				Err(_) => (
					false,
					false,
					vec![[0.0; FACES]; evidence.places.len()],
					[0.0; FACES],
				),
			}
		} else {
			let belief = Belief::new(&evidence, &pool);
			let (p, d) = belief.marginals();
			(true, belief.free_places.len() < p.len(), p, d)
		};
		let hand = areas.hand.cards.iter().enumerate();
		let hand: Vec<usize> = hand
			.filter(|(_, c)| c.core.face_down)
			.map(|(i, _)| i)
			.collect();
		let discard = probs[hand.len()..].to_vec();
		HiddenPosterior {
			available,
			conditioned,
			hand: hand.into_iter().zip(probs).collect(),
			discard,
			draw,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{Edition, Enhancement};
	use crate::rng::splitmix_shuffle;

	const SORTS: [HandSort; 2] = HandSort::ALL;

	/// Every way to deal `n` of the cards 0..`pool` to places in order.
	fn deals(pool: usize, n: usize) -> Vec<Vec<usize>> {
		let mut out = vec![Vec::new()];
		for _ in 0..n {
			out = out
				.iter()
				.flat_map(|d: &Vec<usize>| {
					let free = (0..pool).filter(|i| !d.contains(i));
					free.map(|i| [d.as_slice(), &[i]].concat())
						.collect::<Vec<_>>()
				})
				.collect();
		}
		out
	}

	/// How likely the places at `sorts`, the last sort first, are for a hand
	/// of these cards: 0, or one over the orders the hidden tie-break could
	/// have left the cards of each face in.
	fn likelihood(hand: &[Shown], sorts: &[HandSort]) -> f64 {
		let placed = |sort: HandSort| {
			let at = |s: &Shown| s.sorted[sort.index()];
			let mut cards: Vec<Shown> = hand.iter().copied().filter(|s| at(s).is_some()).collect();
			cards.sort_by_key(at);
			cards
		};
		for &sort in sorts {
			let order = faces_in_order(sort);
			let index = |s: &Shown| order.iter().position(|&f| f == s.face);
			if !placed(sort).is_sorted_by_key(index) {
				return 0.0;
			}
		}
		let mut likelihood = 1.0;
		for face in 0..FACES {
			let mut group = placed(sorts[0]);
			group.retain(|s| s.face == face);
			likelihood /= falling(group.len(), group.len());
			if let [_, earlier] = sorts {
				let earlier = group.iter().filter_map(|s| s.sorted[earlier.index()]);
				if !earlier.is_sorted() {
					return 0.0;
				}
			}
		}
		likelihood
	}

	/// The posterior by listing the worlds that keep the evidence.
	fn listed(
		sorts: &[HandSort], places: &[Place], shown: &[Shown], pool: &[PlayingCard],
	) -> Option<(Vec<FaceProbs>, FaceProbs)> {
		let n = places.len();
		let (mut probs, mut draw, mut all) = (vec![[0.0; FACES]; n], [0.0; FACES], 0.0);
		for deal in deals(pool.len(), n) {
			let fits = places.iter().zip(&deal).all(|(p, &i)| {
				let edition = pool[i].core.edition.is_some();
				(!p.known_face_card || is_face_card(face(&pool[i])))
					&& p.edition.is_none_or(|e| e == edition)
					&& p.marks.matches(&pool[i])
			});
			if !fits {
				continue;
			}
			let unseen = places.iter().zip(&deal).map(|(p, &i)| Shown {
				sorted: p.sorted,
				face: face(&pool[i]),
				order_id: 0,
			});
			let hand: Vec<Shown> = unseen.chain(shown.iter().copied()).collect();
			let weight = likelihood(&hand, sorts);
			all += weight;
			for (p, &i) in probs.iter_mut().zip(&deal) {
				p[face(&pool[i])] += weight;
			}
			for (_, c) in pool.iter().enumerate().filter(|(i, _)| !deal.contains(i)) {
				draw[face(c)] += weight / num::float(pool.len() - n);
			}
		}
		if all == 0.0 {
			return None;
		}
		for p in probs.iter_mut().chain([&mut draw]) {
			for x in p {
				*x /= all;
			}
		}
		Some((probs, draw))
	}

	#[test]
	fn marked_worlds_match_independent_enumeration() {
		use crate::data::Seal;
		let mut pool = vec![
			PlayingCard::new(1, Suit::Hearts, Rank::King),
			PlayingCard::new(2, Suit::Hearts, Rank::King),
			PlayingCard::new(3, Suit::Spades, Rank::Queen),
			PlayingCard::new(4, Suit::Diamonds, Rank::Jack),
			PlayingCard::new(5, Suit::Clubs, Rank::Ace),
		];
		for c in &mut pool[..3] {
			c.enhancement = Enhancement::Steel;
		}
		pool[0].seal = Some(Seal::Red);
		pool[2].seal = Some(Seal::Red);
		pool[0].core.edition = Some(Edition::Foil);
		let mut places = vec![
			Place {
				marks: HiddenSlotMarks {
					enhancement: Some(Enhancement::Steel),
					..HiddenSlotMarks::fresh()
				},
				..Place::default()
			},
			Place {
				known_face_card: true,
				marks: HiddenSlotMarks {
					seal: Some(Some(Seal::Red)),
					..HiddenSlotMarks::fresh()
				},
				..Place::default()
			},
		];
		for sorted in [false, true] {
			if sorted {
				places[0].sorted = [Some(0), Some(0)];
				places[1].sorted = [Some(1), Some(1)];
			}
			let e = Evidence {
				sort: HandSort::Rank,
				origin_suits: 0b1111,
			origin_visible_pairs: 0,
				places: places.clone(),
				shown: vec![],
			};
			// Single sort with no positions also supplies a neutral tie factor.
			let ss = if sorted { &SORTS[..] } else { &SORTS[..1] };
			let expected = listed(ss, &places, &[], &pool).expect("possible");
			let actual = marked::marginals(&e, &pool).expect("marked feasible");
			for (p, q) in actual
				.0
				.iter()
				.chain([&actual.1])
				.zip(expected.0.iter().chain([&expected.1]))
			{
				for (x, y) in p.iter().zip(q) {
					assert!((x - y).abs() < 1e-10, "{sorted}: {x} != {y}");
				}
			}
			let mut observed = [[0.0; FACES]; 2];
			for seed in 0..2048 {
				let mut world = pool.clone();
				splitmix_shuffle(&mut world, seed);
				e.deal(&mut world, seed).expect("feasible");
				for (i, p) in places.iter().enumerate() {
					assert!(p.marks.matches(&world[i]));
					observed[i][face(&world[i])] += 1.0 / 2048.0;
				}
			}
			for (p, q) in observed.iter().zip(&expected.0) {
				for (x, y) in p.iter().zip(q) {
					assert!((x - y).abs() < 0.05);
				}
			}
		}
		places[0].marks.suit = Some(Suit::Clubs);
		let e = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places,
			shown: vec![],
		};
		assert_eq!(e.deal(&mut pool, 0), Err(HiddenWorldError::InfeasibleMarks));
	}

	#[test]
	fn hidden_copy_relation_and_unsupported_transition() {
		let mut pool = vec![
			PlayingCard::new(1, Suit::Hearts, Rank::King),
			PlayingCard::new(2, Suit::Hearts, Rank::King),
			PlayingCard::new(3, Suit::Clubs, Rank::Queen),
			PlayingCard::new(4, Suit::Clubs, Rank::Queen),
			PlayingCard::new(5, Suit::Spades, Rank::Ace),
		];
		let mark = HiddenSlotMarks {
			relation: 1,
			..HiddenSlotMarks::fresh()
		};
		let mut e = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: vec![
				Place {
					marks: mark,
					..Place::default()
				};
				2
			],
			shown: vec![],
		};
		let (p, d) = marked::marginals(&e, &pool).expect("possible");
		for row in &p {
			assert!((row[face(&pool[0])] - 0.5).abs() < 1e-10);
			assert!((row[face(&pool[2])] - 0.5).abs() < 1e-10);
		}
		assert!((d[face(&pool[4])] - 1.0 / 3.0).abs() < 1e-10);
		for seed in 0..128 {
			let mut w = pool.clone();
			splitmix_shuffle(&mut w, seed);
			e.deal(&mut w, seed).expect("possible");
			assert_eq!(
				crate::card::CardFace::of(&w[0]),
				crate::card::CardFace::of(&w[1])
			);
		}
		e.places[1].marks.unsupported = true;
		let original = pool.clone();
		assert_eq!(
			e.deal(&mut pool, 0),
			Err(HiddenWorldError::UnsupportedRelation)
		);
		assert_eq!(pool, original);
	}

	#[test]
	fn changed_death_retains_removed_public_sort_anchor() {
		let a = PlayingCard::new(1, Suit::Spades, Rank::Ace);
		let m = PlayingCard::new(2, Suit::Clubs, Rank::Nine);
		let t = PlayingCard::new(3, Suit::Diamonds, Rank::Two);
		let k = PlayingCard::new(4, Suit::Hearts, Rank::King);
		let mut t2 = t;
		t2.core.id = 5;
		let mut mark = HiddenSlotMarks::from_shown(&t);
		mark.relation = 1;
		let e = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: vec![
				Place {
					marks: mark,
					..Place::default()
				},
				Place {
					sorted: [Some(1), None],
					..Place::default()
				},
				Place {
					marks: mark,
					sorted: [Some(2), None],
					..Place::default()
				},
			],
			shown: vec![Shown {
				sorted: [Some(0), None],
				face: face(&k),
				order_id: 0,
			}],
		};
		let pool = vec![a, m, t, t2];
		let (p, d) = marked::marginals(&e, &pool).expect("one possible old sort");
		assert!((p[1][face(&m)] - 1.0).abs() < 1e-10);
		assert!((d[face(&a)] - 1.0).abs() < 1e-10);
		for seed in 0..64 {
			let mut w = pool.clone();
			splitmix_shuffle(&mut w, seed);
			e.deal(&mut w, seed).expect("feasible");
			assert_eq!(face(&w[1]), face(&m));
		}
	}

	#[test]
	fn unchanged_death_sorted_endpoints_force_middle_same_face() {
		let a = PlayingCard::new(1, Suit::Spades, Rank::Ace);
		let k = PlayingCard::new(2, Suit::Hearts, Rank::King);
		let pool = vec![a, a, a, k, k, k];
		let mark = HiddenSlotMarks {
			relation: 1,
			..HiddenSlotMarks::fresh()
		};
		let e = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: vec![
				Place {
					marks: mark,
					sorted: [Some(0), None],
					..Place::default()
				},
				Place {
					sorted: [Some(1), None],
					..Place::default()
				},
				Place {
					marks: mark,
					sorted: [Some(2), None],
					..Place::default()
				},
			],
			shown: vec![],
		};
		let (p, _) = marked::marginals(&e, &pool).expect("two possible equal worlds");
		for row in p {
			assert!((row[face(&a)] - 0.5).abs() < 1e-10);
			assert!((row[face(&k)] - 0.5).abs() < 1e-10);
		}
		for seed in 0..128 {
			let mut w = pool.clone();
			splitmix_shuffle(&mut w, seed);
			e.deal(&mut w, seed).expect("feasible");
			assert_eq!(face(&w[0]), face(&w[1]));
			assert_eq!(face(&w[1]), face(&w[2]));
		}
	}

	/// A card of a few faces, so that many tie, some Stone, some with an edition.
	fn card(rng: &mut Xorshift, id: usize) -> PlayingCard {
		let suit = Suit::ALL[rng.below(2)];
		let rank = [Rank::Nine, Rank::Jack, Rank::King, Rank::Ace][rng.below(4)];
		let mut c = PlayingCard::new(num::index32(id), suit, rank);
		if rng.below(8) == 0 {
			c.enhancement = Enhancement::Stone;
		}
		if rng.below(3) == 0 {
			c.core.edition = Some(Edition::Foil);
		}
		c
	}

	/// A pool of six cards, one to four of them unseen in the hand or
	/// discarded, and the evidence on them: a hand that was mostly sorted one
	/// way, then the other. One case in ten shows other faces than were sorted.
	fn case(rng: &mut Xorshift) -> (Evidence, Vec<PlayingCard>) {
		let pool: Vec<PlayingCard> = (0..6).map(|i| card(rng, i)).collect();
		let n = 1 + rng.below(4);
		let held = n - rng.below(2).min(n - 1);
		let up: Vec<PlayingCard> = (0..rng.below(4)).map(|i| card(rng, i)).collect();
		let hand: Vec<PlayingCard> = pool[..held].iter().chain(&up).copied().collect();
		let mut sorted = vec![[None; 2]; hand.len()];
		// The order of the cards at first is the hidden tie-break.
		let mut shuffled: Vec<usize> = (0..hand.len()).collect();
		splitmix_shuffle(&mut shuffled, rng.next_u64());
		let last = SORTS[rng.below(2)];
		let loose: Vec<bool> = hand.iter().map(|_| rng.below(8) == 0).collect();
		let late: Vec<bool> = hand.iter().map(|_| rng.below(8) == 0).collect();
		for sort in SORTS {
			let mut cards = shuffled.clone();
			cards.retain(|&k| !loose[k] && (sort == last || !late[k]));
			cards.sort_by(|&a, &b| {
				let key = |k: usize| hand[k].shown_sort_key(sort);
				key(b).total_cmp(&key(a))
			});
			for (at, &k) in cards.iter().enumerate() {
				sorted[k][sort.index()] = Some(num::byte(at));
			}
		}
		let (aura, mark) = (rng.below(2) == 0, rng.below(3) == 0);
		let places = pool[..n].iter().enumerate().map(|(k, c)| Place {
			sorted: if k < held { sorted[k] } else { [None; 2] },
			known_face_card: mark && is_face_card(face(c)),
			edition: (aura && k < held).then_some(c.core.edition.is_some()),
			..Place::default()
		});
		let edited = rng.below(10) == 0;
		let shown = up.iter().zip(&sorted[held..]).map(|(c, &sorted)| Shown {
			sorted,
			face: if edited { face(&card(rng, 0)) } else { face(c) },
			order_id: 0,
		});
		let evidence = Evidence {
			sort: last,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: places.collect(),
			shown: shown.filter(|s| s.sorted[last.index()].is_some()).collect(),
		};
		(evidence, pool)
	}

	#[test]
	fn the_posterior_is_the_listed_worlds() {
		let mut rng = Xorshift::new(11);
		let mut used = [0; 4];
		let mut split = 0;
		for _ in 0..1500 {
			let (evidence, pool) = case(&mut rng);
			let Evidence {
				sort,
				places,
				shown,
				..
			} = &evidence;
			let earlier = SORTS[1 - sort.index()];
			let editions: Vec<Place> = places
				.iter()
				.map(|p| Place {
					edition: p.edition,
					..Place::default()
				})
				.collect();
			let nothing = vec![Place::default(); places.len()];
			let complete = places
				.iter()
				.all(|p| p.sorted[sort.index()].is_none() || p.sorted[earlier.index()].is_some());
			let both = complete.then(|| listed(&[*sort, earlier], places, shown, &pool));
			let (level, want) = [
				both.flatten(),
				listed(&[*sort], places, shown, &pool),
				listed(&[*sort], &editions, &[], &pool),
				listed(&[*sort], &nothing, &[], &pool),
			]
			.into_iter()
			.enumerate()
			.find_map(|(level, want)| Some((level, want?)))
			.expect("any deal is possible");
			used[level] += 1;
			let belief = Belief::new(&evidence, &pool);
			split += usize::from(belief.parts.len() > 1);
			let got = belief.marginals();
			let pairs = got.0.iter().zip(&want.0).chain([(&got.1, &want.1)]);
			for (got, want) in pairs {
				for (g, w) in got.iter().zip(want) {
					assert!(
						(g - w).abs() < 1e-12,
						"{g} for {w}, {level}: {places:?} {shown:?}"
					);
				}
			}
		}
		assert!(used[0] > 500 && used[1] > 100 && used[2] > 20, "{used:?}");
		assert!(split > 100, "{split}");
	}

	#[test]
	fn deals_follow_the_posterior() {
		let mut rng = Xorshift::new(5);
		for _ in 0..24 {
			let (evidence, pool) = case(&mut rng);
			let (probs, draw) = Belief::new(&evidence, &pool).marginals();
			let n = evidence.places.len();
			let mut seen = vec![[0.0; FACES]; n + 1];
			let worlds = 20_000;
			for seed in 0..worlds {
				let mut world = pool.clone();
				splitmix_shuffle(&mut world, seed);
				evidence.deal(&mut world, seed ^ 0xabcd).expect("feasible");
				for (s, c) in seen.iter_mut().zip(&world) {
					s[face(c)] += 1.0;
				}
				for (p, c) in evidence.places.iter().zip(&world) {
					assert!(
						p.edition.is_none_or(|e| e == c.core.edition.is_some()),
						"an edition"
					);
				}
				let mut ids: Vec<u32> = world.iter().map(|c| c.core.id).collect();
				ids.sort_unstable();
				assert!(ids.into_iter().eq(0..6), "cards were lost");
			}
			for (s, p) in seen.iter().zip(probs.iter().chain([&draw])) {
				for (s, p) in s.iter().zip(p) {
					assert!(
						(s / 20_000.0 - p).abs() < 0.02,
						"drawn {s}, probability {p}"
					);
				}
			}
		}
	}

	/// Seven of the eight editions in the pool lie in the hand: about one
	/// uniform deal in 17 million has them where they show.
	#[test]
	fn rare_editions_are_dealt_where_they_show() {
		let pool: Vec<PlayingCard> = (0..52)
			.map(|i| {
				let mut c = PlayingCard::new(num::index32(i), Suit::ALL[i / 13], Rank::ALL[i % 13]);
				c.core.edition = (i % 13 < 2).then_some(Edition::Foil);
				c
			})
			.collect();
		let places = (0..8).map(|k| Place {
			edition: Some(k > 0),
			..Place::default()
		});
		let evidence = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: places.collect(),
			shown: Vec::new(),
		};
		for seed in 0..200 {
			let mut world = pool.clone();
			splitmix_shuffle(&mut world, seed);
			evidence.deal(&mut world, seed).expect("feasible");
			let editions = world[..8].iter().map(|c| c.core.edition.is_some());
			assert!(editions.eq((0..8).map(|k| k > 0)), "seed {seed}");
		}
	}
}
