//! Which face-down joker lies where (Amber Acorn), from what the player saw.
//!
//! Every joker is known before the Acorn turns them over and shuffles them.
//! Afterwards each order that keeps the eternal jokers in the slots that
//! cannot be sold is equally likely, until an action tells them apart. The
//! belief is a weighted list of rows, each a whole joker area with the state
//! its jokers have grown to. An action the player took is played in the
//! simulator with every row, in worlds with randomness of their own, and a
//! row is weighted by how often it shows what the player then saw
//! ([`Sight`]). No joker is modelled by hand and nothing here picks an action.
//!
//! What it reads of the game, all of it on the player's screen:
//! - the jokers before the blind is selected, and the ones that lie face up;
//! - which face-down slots can be sold (eternal jokers cannot);
//! - which slot a joker leaves or moves to. Card ids are compared for this
//!   motion alone, never kept from a face-down slot;
//! - the state without its hidden part, which [`Game::resample_hidden`]
//!   replaces before anything is stored.
//!
//! It is followed only through [`Game::step_observed`], the actions really
//! taken. [`Game::step`], which searches use on copies, forgets it (but for
//! rearranging, which is exact). Where it cannot be followed, [`Unmodelled`]
//! says why and the games fall back to a random order that respects which
//! slots can be sold. Which jokers still lie face down may then be hidden too
//! (after a sale, or a Hex that left one of them), so a game that was followed
//! deals them from the ones last known to the player ([`JokerBelief::pool`]),
//! never from its own. In a loaded state they are taken as known, in an
//! unknown order, and are that list once an action may have changed them.
//!
//! The Wheel of Fortune, Ectoplasm, Hex, Ankh and a sold Invisible Joker pick
//! a joker at random. Every row is tried with each pick the game can make
//! ([`Evidence::weigh_picks`]), and goes on with those that show what was seen.
//!
//! Seen by a player but not used, as the simulator does not report it: which
//! slot lights up as a hand is scored or an edition is given, whether The
//! Wheel of Fortune missed, and the backs sliding in the shuffle.

use std::mem;
use std::sync::Arc;

use crate::actions::{self, Action, ActionError};
use crate::card::{Card, Kind, Sticker};
use crate::data::{BlindKind, Edition, Enhancement, JOKER_COUNT, Joker, Spectral, Tarot};
use crate::game::{Game, History, Phase, Scratch};
use crate::rng::PseudoRandom;
use crate::{num, rng};

/// Every order is listed up to this many (6 different jokers); beyond it
/// orders are drawn.
const LISTED: usize = 720;
/// Orders drawn at a time where they are not listed.
const DRAWS: usize = 1024;
/// More are drawn until they are worth this many equally weighted ones.
const ALIVE: f64 = 128.0;
/// Most rows kept between actions, and twice as many once a random pick split
/// them: 5 jokers in every order with every edition a Wheel can give.
const ROWS: usize = 1024;
/// Worlds that tell how often a random pick falls on each joker.
const PICKS: usize = 2048;
/// Plays simulated for the chance rows of an action, and again for drawing
/// more orders. Every chance row gets at least [`BLOCK`] worlds all the same.
const PLAYS: usize = 32_768;
/// Worlds between two looks at whether there are enough.
const BLOCK: usize = 32;
/// Most worlds per row.
const WORLDS: usize = 4096;
/// Enough worlds: the likeliest row showed what was seen this often.
const HITS: u32 = 64;
/// Added to the hits of a chance row, so that an unlucky sample never rules
/// out an order.
const FLOOR: f64 = 0.25;
/// Worlds the blind is selected in to learn which jokers lie face down.
const START_WORLDS: usize = 8;

/// Why face-down jokers are not followed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unmodelled {
	/// The game was not followed from before the blind was selected: a loaded
	/// state, a state made by hand, or a step taken with [`Game::step`].
	Unobserved,
	/// Which jokers lie face down was itself decided by chance, or jokers
	/// lay face down or shared an id before.
	Start,
	/// The jokers were changed by something other than an action.
	Changed,
	/// No order explains what was seen.
	Unexplained,
}

impl Unmodelled {
	/// The reason's name in the bindings.
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			Unmodelled::Unobserved => "unobserved",
			Unmodelled::Start => "start",
			Unmodelled::Changed => "changed",
			Unmodelled::Unexplained => "unexplained",
		}
	}
}

/// Where the probabilities of a [`JokerPosterior`] come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JokerSource {
	/// No joker lies face down.
	Shown,
	/// The jokers are followed, but no action has told orders apart yet.
	Prior,
	/// What the actions since the blind was selected showed.
	Evidence,
	/// Each joker that may lie there equally often, as they are not followed.
	Fallback(Unmodelled),
}

/// Which joker lies in which slot, see [`Game::joker_posterior`].
#[derive(Clone, Debug, PartialEq)]
pub struct JokerPosterior {
	pub source: JokerSource,
	/// Per slot the jokers it can hold, with their probabilities.
	pub slots: Vec<Vec<(Joker, f64)>>,
}

/// What a [`Game`] carries of its face-down jokers. Cloning it is cheap.
#[derive(Clone, Debug, Default)]
pub(crate) enum JokerBelief {
	/// Nothing is followed.
	#[default]
	Untracked,
	/// `places[i]` is where the joker now in slot `i` lay when the rows of
	/// the posterior were last brought up to date.
	Tracked {
		posterior: Arc<Posterior>,
		places: Vec<usize>,
	},
	/// Followed until something could not be modelled.
	Lost {
		why: Unmodelled,
		/// The jokers the player last knew of, which the face-down ones are
		/// among. `None` if those are known: only their order is not.
		pool: Option<Arc<Vec<Card>>>,
	},
}

impl JokerBelief {
	/// A joker was moved, which the player sees whatever side it shows.
	pub(crate) fn moved(&mut self, from: usize, to: usize) {
		if let JokerBelief::Tracked { places, .. } = self {
			let place = places.remove(from);
			places.insert(to, place);
		}
	}

	/// The posterior, if an action has told orders apart and it still
	/// describes `jokers`.
	pub(crate) fn informed(&self, jokers: &[Card]) -> Option<(&Posterior, &[usize])> {
		match self {
			JokerBelief::Tracked { posterior, places }
				if !posterior.history.is_empty() && posterior.fits(places, jokers) =>
			{
				Some((&**posterior, places.as_slice()))
			}
			_ => None,
		}
	}

	/// The jokers the player last knew of, where they are no longer followed
	/// and the ones that lie face down now may be only some of them.
	fn pool(&self, jokers: &[Card]) -> Option<Vec<Card>> {
		match self {
			JokerBelief::Tracked { posterior, places } if !posterior.fits(places, jokers) => {
				Some(posterior.prior.cards.concat())
			}
			JokerBelief::Lost { pool, .. } => pool.as_deref().cloned(),
			_ => None,
		}
	}

	/// Whether [`deal`](Self::deal) deals `jokers`, rather than leaving them
	/// to be shuffled.
	pub(crate) fn deals(&self, jokers: &[Card]) -> bool {
		self.informed(jokers).is_some() || self.pool(jokers).is_some()
	}

	/// Deals the face-down `jokers` again: from the posterior, where `at` in
	/// `[0, 1)` picks the row by weight, or from the jokers last known, in an
	/// order drawn by `at`. Returns whether it did: where only the order of the
	/// jokers is hidden and nothing is known of it, the caller shuffles them.
	pub(crate) fn deal(&self, jokers: &mut [Card], history: &mut History, at: f64) -> bool {
		if let Some((posterior, places)) = self.informed(jokers) {
			let row = pick(&posterior.rows, at);
			for (slot, &p) in jokers.iter_mut().zip(places) {
				if slot.core.face_down {
					*slot = row.cards[p];
				}
			}
			mark_used(history, posterior.prior.cards.iter().flatten(), jokers);
			return true;
		}
		let Some(pool) = self.pool(jokers) else {
			return false;
		};
		for eternal in [false, true] {
			let mut cards = able(&pool, eternal);
			let seed = rng::splitmix64(at.to_bits() ^ u64::from(eternal));
			rng::splitmix_shuffle(&mut cards, seed);
			// Around again only in a state changed by hand: the pool has a joker
			// for every slot that was followed.
			let mut next = cards.iter().cycle();
			for slot in jokers.iter_mut() {
				if slot.core.face_down && slot.ability.eternal() == eternal {
					*slot = *next
						.next()
						.expect("jokers were followed, so the pool has some");
					slot.core.face_down = true;
				}
			}
		}
		mark_used(history, &pool, jokers);
		true
	}
}

/// The jokers of `pool` that can lie in a slot that offers no sale (`eternal`)
/// or one that does. If there are none, which takes a state changed by hand,
/// all of them with the sticker the slot asks for.
fn able(pool: &[Card], eternal: bool) -> Vec<Card> {
	let mut cards = pool.to_vec();
	cards.retain(|c| c.ability.eternal() == eternal);
	if cards.is_empty() {
		cards.extend_from_slice(pool);
		for card in &mut cards {
			card.ability.sticker = eternal.then_some(Sticker::Eternal);
		}
	}
	cards
}

/// Makes `history` list `jokers` in place of `known`, all that may lie face
/// down: after a sale it would tell which joker it was.
fn mark_used<'card>(
	history: &mut History, known: impl IntoIterator<Item = &'card Card>, jokers: &[Card],
) {
	for card in known {
		history.used_jokers.remove(card.center());
	}
	for card in jokers {
		history.used_jokers.insert(card.center());
	}
}

/// See [`Game::step_observed`].
pub(crate) fn step_observed(g: &mut Game, a: Action) -> Result<(), ActionError> {
	g.check(a)?;
	if matches!(
		a,
		Action::MoveJoker { .. } | Action::MoveHand { .. } | Action::SortHand(_)
	) {
		actions::run(g, a);
		return Ok(());
	}
	let mark_rules = public_copy_mark_rules(g);
	let belief = mem::take(&mut g.joker_belief);
	let starts = a == Action::SelectBlind && g.blind_select.boss == BlindKind::FinalAcorn;
	let lost = matches!(belief, JokerBelief::Lost { .. });
	let down = g.areas.jokers.iter().any(|c| c.core.face_down);
	let before = (starts || down && !lost).then(|| g.clone());
	actions::run_with_mark_rules(g, a, mark_rules);
	let hidden =
		g.flow.phase == Phase::Round && g.areas.jokers.iter().any(|c| c.core.face_down);
	g.joker_belief = match (belief, before) {
		_ if !hidden => JokerBelief::Untracked,
		(JokerBelief::Tracked { posterior, places }, Some(before)) => {
			observe(posterior, places, before, a, g)
		}
		(JokerBelief::Untracked, Some(before)) if starts => start(&before, g),
		(JokerBelief::Untracked, Some(before)) => unfollowed(&before, a, g),
		(belief, _) => belief,
	};
	Ok(())
}

/// The face-down ones of `jokers`, in an order that tells nothing of theirs.
fn face_down(jokers: &[Card]) -> Vec<Card> {
	let mut down = jokers.to_vec();
	down.retain(|c| c.core.face_down);
	down.sort_by_key(|c| c.core.id);
	down
}

/// The belief of a game that was not followed (a loaded state) after `action`,
/// which led from `before` to `after`: its face-down jokers are taken as known
/// until an action may have changed which they are.
fn unfollowed(before: &Game, action: Action, after: &Game) -> JokerBelief {
	let known = face_down(&before.areas.jokers);
	let left = face_down(&after.areas.jokers).len();
	if left == known.len() && !picks_joker(before, action, after) {
		return JokerBelief::Untracked;
	}
	JokerBelief::Lost {
		why: Unmodelled::Unobserved,
		pool: Some(Arc::new(known)),
	}
}

/// The legacy public hand/remaining-deck rows show face and suit scoring
/// flags even when their Joker lies face down. An effect is identifiable
/// only if a visible row actually distinguishes it; an all-face hand/deck
/// cannot by itself prove Pareidolia, nor all-Wild/Stone cards Smeared.
fn deck_view_evidence(g: &Game) -> [Option<bool>; 2] {
	let mut witness = [false; 2];
	let shown = g.areas.hand.cards.iter().filter(|c| !c.core.face_down);
	for c in shown.chain(crate::obs::unseen_pool(&g.areas)) {
		if !c.core.debuff {
			witness[0] |= !c.is_face_from_boss(false);
			witness[1] |= !c.is_stone() && c.enhancement != Enhancement::Wild;
		}
		if witness == [true, true] {
			break;
		}
	}
	[
		witness[0].then_some(g.areas.pareidolia()),
		witness[1].then_some(g.areas.smeared()),
	]
}

/// A hand-changing joker is available only when supported by public evidence.
pub fn public_joker_active(g: &Game, joker: Joker) -> Option<bool> {
	let clue = match joker {
		Joker::Pareidolia => deck_view_evidence(g)[0],
		Joker::Smeared => deck_view_evidence(g)[1],
		_ => None,
	};
	if clue.is_some() {
		return clue;
	}
	let cards = &g.areas.jokers;
	if !cards.iter().any(|c| c.core.face_down) { return Some(g.areas.has_joker(joker)); }
	if cards.iter().any(|c| !c.core.face_down && c.is_active_joker(joker)) { return Some(true); }
	let active = |pool: &[Card]| pool.iter().any(|c| c.is_active_joker(joker));
	match &g.joker_belief {
		JokerBelief::Tracked { posterior, places } if posterior.fits(places, cards) => {
			// The observed unordered inventory remains known through non-destructive
			// actions, even when the posterior samples possible scoring outcomes.
			if posterior.history.iter().all(|e| !e.picks && e.slots.len() == posterior.prior.row.len()) {
				return Some(posterior.prior.cards.iter().any(|pool| active(pool)));
			}
			// Initially enumerated orders are exhaustive only through deterministic
			// evidence: chance branches are sampled and can also be thinned.
			if posterior.listed && posterior.history.iter().all(|e| e.worlds.is_none()) {
				let mut possible = posterior.rows.iter().filter(|row| row.weight > 0.0)
					.map(|row| places.iter().any(|&p| row.cards[p].is_active_joker(joker)));
				let first = possible.next()?;
				return possible.all(|value| value == first).then_some(first);
			}
			None
		}
		JokerBelief::Untracked | JokerBelief::Lost { pool: None, .. } => {
			// Without a deck-view witness the new effect queries cannot assume
			// a loaded snapshot retained the originally observed inventory.
			if matches!(joker, Joker::Pareidolia | Joker::Smeared) {
				None
			} else {
				// Other existing callers retain their documented loaded prior.
				Some(g.areas.has_joker(joker))
			}
		}
		_ => {
			let pool = g.joker_belief.pool(cards)?;
			if !active(&pool) { Some(false) } else { None }
		}
	}
}

/// Reset-capable effects that may be active from the player's public evidence.
/// Unlike the legacy active-Joker helper, a loaded/untracked concealed row is
/// NOT a known physical roster. Unknown is conservative possible, never false.
pub(crate) fn public_copy_mark_rules(g: &Game) -> [bool; 3] {
	let possible = |joker| {
		if g.areas.jokers.iter().any(|c| !c.core.face_down && c.is_active_joker(joker)) { return true; }
		if !g.areas.jokers.iter().any(|c| c.core.face_down) { return false; }
		if joker == Joker::Pareidolia || matches!(g.joker_belief, JokerBelief::Tracked { .. }) {
			return public_joker_active(g, joker).unwrap_or(true);
		}
		true
	};
	[Joker::MidasMask, Joker::Vampire, Joker::Pareidolia].map(possible)
}

/// Availability followed by the expected count of each hidden Joker in
/// native Joker-index order. This unordered public memory does not expose
/// a hidden slot's true identity and is unavailable for untracked snapshots.
pub const PUBLIC_JOKER_MEMORY_COLUMNS: usize = JOKER_COUNT + 1;

/// The player's observed inventory (before Acorn) or its tracked posterior
/// after evidence. Face-up cards are already represented by their own rows.
/// A failed evidence update retains the last publicly observed roster as a
/// conservative unordered estimate; it does not claim to know the order.
/// An unobserved snapshot stays unavailable, never borrowing its hidden cards.
#[must_use]
pub fn public_joker_memory(g: &Game) -> [f32; PUBLIC_JOKER_MEMORY_COLUMNS] {
	let mut out = [0.0; PUBLIC_JOKER_MEMORY_COLUMNS];
	let jokers = &g.areas.jokers;
	if jokers.iter().all(|c| !c.core.face_down) {
		out[0] = 1.0;
		return out;
	}
	let mut counts = [0.0; JOKER_COUNT];
	if let JokerBelief::Tracked { posterior, places } = &g.joker_belief
		&& posterior.fits(places, jokers)
	{
		if posterior.history.is_empty() {
			for c in posterior.prior.cards.iter().flatten() {
				if let Some(j) = c.joker() {
					counts[j.index()] += 1.0;
				}
			}
		} else {
			let sum = total(&posterior.rows);
			if !sum.is_finite() || sum <= 0.0 {
				return out;
			}
			for row in &posterior.rows {
				let weight = row.weight / sum;
				for (&place, slot) in places.iter().zip(jokers) {
					if slot.core.face_down
						&& let Some(j) = row.cards[place].joker()
					{
						counts[j.index()] += weight;
					}
				}
			}
		}
	} else {
		// The fallback pool must originate from the public pre-Acorn roster,
		// never from a loaded game's hidden slots. Remove publicly visible
		// members and use only the observable saleability classes.
		if matches!(
			g.joker_belief,
			JokerBelief::Untracked | JokerBelief::Lost { why: Unmodelled::Unobserved, .. }
		) {
			return out;
		}
		let Some(mut pool) = g.joker_belief.pool(jokers) else {
			return out;
		};
		pool.retain(|c| {
			!jokers.iter().any(|shown| !shown.core.face_down && shown.core.id == c.core.id)
		});
		for eternal in [false, true] {
			let hidden = jokers.iter().filter(|c| c.core.face_down && c.ability.eternal() == eternal).count();
			if hidden == 0 {
				continue;
			}
			let candidates = || pool.iter().filter(|c| c.ability.eternal() == eternal);
			let n = candidates().count();
			if n < hidden {
				return out;
			}
			let weight = num::float(hidden) / num::float(n);
			for c in candidates() {
				if let Some(j) = c.joker() {
					counts[j.index()] += weight;
				}
			}
		}
	}
	out[0] = 1.0;
	for (v, count) in out[1..].iter_mut().zip(counts) {
		*v = num::feat(count);
	}
	out
}

/// See [`Game::joker_posterior`].
pub(crate) fn posterior(g: &Game) -> JokerPosterior {
	let jokers = &g.areas.jokers;
	if let Some((posterior, places)) = g.joker_belief.informed(jokers) {
		return JokerPosterior {
			source: JokerSource::Evidence,
			slots: posterior.marginal(places),
		};
	}
	let source = if jokers.iter().any(|c| c.core.face_down) {
		match &g.joker_belief {
			JokerBelief::Tracked { posterior, places } if posterior.fits(places, jokers) => {
				JokerSource::Prior
			}
			JokerBelief::Tracked { .. } => JokerSource::Fallback(Unmodelled::Changed),
			JokerBelief::Lost { why, .. } => JokerSource::Fallback(*why),
			JokerBelief::Untracked => JokerSource::Fallback(Unmodelled::Unobserved),
		}
	} else {
		JokerSource::Shown
	};
	let pool = g.joker_belief.pool(jokers);
	let pool = pool.unwrap_or_else(|| face_down(jokers));
	JokerPosterior {
		source,
		slots: shares(jokers, &pool),
	}
}

/// The prior in closed form: a face-down slot holds each of the jokers of
/// `pool` of its sellability class equally often.
fn shares(jokers: &[Card], pool: &[Card]) -> Vec<Vec<(Joker, f64)>> {
	jokers
		.iter()
		.map(|slot| {
			let class = if slot.core.face_down {
				able(pool, slot.ability.eternal())
			} else {
				vec![*slot]
			};
			let share = 1.0 / num::float(class.len());
			tally(class.iter().map(|c| (c, share)))
		})
		.collect()
}

/// The weights added up by joker, in the order of the jokers' numbers.
fn tally<'card>(cards: impl Iterator<Item = (&'card Card, f64)>) -> Vec<(Joker, f64)> {
	let mut out: Vec<(Joker, f64)> = Vec::new();
	for (card, weight) in cards {
		let joker = card.joker().expect("the joker area holds only jokers");
		match out.iter_mut().find(|(j, _)| *j == joker) {
			Some((_, sum)) => *sum += weight,
			None => out.push((joker, weight)),
		}
	}
	out.sort_unstable_by_key(|(j, _)| j.index());
	out
}

/// What the player sees of a joker slot.
#[derive(Clone, Copy, Debug)]
struct Slot {
	/// The joker, unless it lies face down.
	shown: Option<Card>,
	/// An eternal joker's slot offers no sale, whichever side it shows.
	eternal: bool,
}

impl Slot {
	fn of(card: &Card) -> Slot {
		Slot {
			shown: (!card.core.face_down).then_some(*card),
			eternal: card.ability.eternal(),
		}
	}

	/// Whether `card` can lie in the slot, which shows the same side.
	fn takes(&self, card: &Card) -> bool {
		match &self.shown {
			// Not by the whole card: some of its values are only refreshed
			// when the state is read.
			Some(shown) => {
				!card.core.face_down && shown.core.id == card.core.id && shown.kind == card.kind
			}
			None => card.core.face_down && card.ability.eternal() == self.eternal,
		}
	}
}

fn slots(jokers: &[Card]) -> Vec<Slot> {
	jokers.iter().map(Slot::of).collect()
}

/// Whether two jokers look the same face up, but for the values they grow.
fn alike(a: &Card, b: &Card) -> bool {
	a.kind == b.kind
		&& a.core.edition == b.core.edition
		&& a.ability.sticker == b.ability.sticker
		&& a.ability.rental == b.ability.rental
}

/// Whether two cards differ in nothing but their id.
fn same(a: &Card, b: &Card) -> bool {
	let mut a = *a;
	a.core.id = b.core.id;
	a == *b
}

/// For each card of `after`, the slot it had in `before`, if it was there.
fn motion(before: &[Card], after: &[Card]) -> Vec<Option<usize>> {
	let slot = |c: &Card| before.iter().position(|b| b.core.id == c.core.id);
	after.iter().map(slot).collect()
}

/// The orders before any evidence.
#[derive(Clone, Debug)]
struct Prior {
	row: Vec<Slot>,
	/// The face-down jokers, those that can be sold and the eternal ones.
	cards: [Vec<Card>; 2],
}

impl Prior {
	/// `None` if the jokers `down` do not fit the face-down slots of `row`.
	fn new(row: Vec<Slot>, down: Vec<Card>) -> Option<Prior> {
		let (eternal, sellable): (Vec<Card>, Vec<Card>) =
			down.into_iter().partition(|c| c.ability.eternal());
		let count = |want: bool| {
			row.iter()
				.filter(|s| s.shown.is_none() && s.eternal == want)
				.count()
		};
		let fits = count(false) == sellable.len() && count(true) == eternal.len();
		fits.then_some(Prior {
			row,
			cards: [sellable, eternal],
		})
	}

	/// How many different orders there are.
	fn count(&self) -> f64 {
		// n! over the factorial of each group of equal cards.
		let class = |cards: &[Card]| -> f64 {
			(0..cards.len())
				.map(|i| {
					let equal = cards[..=i].iter().filter(|c| same(c, &cards[i])).count();
					num::float(i + 1) / num::float(equal)
				})
				.product()
		};
		class(&self.cards[0]) * class(&self.cards[1])
	}

	/// The joker area with the face-down jokers in the given orders.
	fn fill(&self, sellable: &[Card], eternal: &[Card]) -> Vec<Card> {
		let mut next = [sellable.iter(), eternal.iter()];
		self.row
			.iter()
			.map(|slot| {
				slot.shown.unwrap_or_else(|| {
					*next[usize::from(slot.eternal)]
						.next()
						.expect("a class has a joker for each of its slots")
				})
			})
			.collect()
	}

	/// Every different order once.
	fn all(&self) -> Vec<Row> {
		let eternal = orders(&self.cards[1]);
		orders(&self.cards[0])
			.iter()
			.flat_map(|s| eternal.iter().map(|e| Row::new(self.fill(s, e))))
			.collect()
	}

	/// The `n`-th random order.
	fn draw(&self, n: usize) -> Row {
		let [mut sellable, mut eternal] = self.cards.clone();
		let seed = rng::splitmix64(num::index64(n));
		rng::splitmix_shuffle(&mut sellable, seed);
		rng::splitmix_shuffle(&mut eternal, rng::splitmix64(!seed));
		Row::new(self.fill(&sellable, &eternal))
	}
}

/// Every different order of `cards` once.
fn orders(cards: &[Card]) -> Vec<Vec<Card>> {
	let mut rows: Vec<Vec<usize>> = vec![Vec::new()];
	for _ in cards {
		let mut longer = Vec::new();
		for row in &rows {
			for i in 0..cards.len() {
				let free = |j: usize| !row.contains(&j);
				// Of equal cards, the first one left goes first.
				if free(i) && !(0..i).any(|j| free(j) && same(&cards[j], &cards[i])) {
					let mut next = row.clone();
					next.push(i);
					longer.push(next);
				}
			}
		}
		rows = longer;
	}
	rows.iter()
		.map(|row| row.iter().map(|&i| cards[i]).collect())
		.collect()
}

/// A joker area the evidence allows.
#[derive(Clone, Debug)]
struct Row {
	cards: Vec<Card>,
	weight: f64,
}

impl Row {
	fn new(cards: Vec<Card>) -> Row {
		Row { cards, weight: 1.0 }
	}
}

fn total(rows: &[Row]) -> f64 {
	rows.iter().map(|r| r.weight).sum()
}

/// The row at the share `at` in `[0, 1)` of the total weight.
fn pick(rows: &[Row], at: f64) -> &Row {
	let mut left = at * total(rows);
	for row in rows {
		left -= row.weight;
		if left < 0.0 {
			return row;
		}
	}
	rows.last().expect("a posterior has a row")
}

/// How many equally weighted rows the weighted ones are worth.
fn effective(rows: &[Row]) -> f64 {
	let squares: f64 = rows.iter().map(|r| r.weight * r.weight).sum();
	if squares > 0.0 {
		total(rows).powi(2) / squares
	} else {
		0.0
	}
}

/// `n` equally weighted rows drawn evenly through the weights of `rows`, with
/// the same total weight.
fn thin(rows: &[Row], n: usize) -> Vec<Row> {
	let weight = total(rows) / num::float(n);
	let (mut next, mut passed) = (weight / 2.0, 0.0);
	let mut kept = Vec::with_capacity(n);
	for row in rows {
		passed += row.weight;
		while next < passed && kept.len() < n {
			kept.push(Row {
				cards: row.cards.clone(),
				weight,
			});
			next += weight;
		}
	}
	kept
}

/// What an action leaves on the player's screen, besides the joker slots.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sight {
	/// The round score.
	chips: f64,
	dollars: f64,
	hands_left: f64,
	discards_left: f64,
	/// Joker slots (a Negative joker gives one) and the hand size.
	limits: [f64; 2],
	/// The odds, the debt allowed, the free rerolls and the interest: what a
	/// joker that leaves takes along (Oops! All 6s, Credit Card, Chaos the
	/// Clown, To the Moon).
	perks: [f64; 4],
	/// Playing cards owned; the Glass cards and face cards among them. Which
	/// cards broke is what Glass Joker and Canio grow by.
	cards: [usize; 3],
}

impl Sight {
	fn of(g: &Game) -> Sight {
		let count = |glass: bool| {
			g.areas
				.playing_cards()
				.filter(|c| {
					if glass {
						c.enhancement == Enhancement::Glass
					} else {
						c.is_face_from_boss(/* pareidolia= */ false)
					}
				})
				.count()
		};
		Sight {
			chips: g.round.chips,
			dollars: g.run.dollars,
			hands_left: g.round.hands_left,
			discards_left: g.round.discards_left,
			limits: [g.areas.limits.jokers.limit, g.areas.hand.limit.limit],
			perks: [
				g.run.probabilities,
				g.run.bankrupt_at,
				g.shop.free_rerolls,
				g.run.interest_amount,
			],
			cards: [g.areas.playing_card_count(), count(true), count(false)],
		}
	}
}

/// An action the player took and what came of it.
#[derive(Clone, Debug)]
struct Evidence {
	/// The state before it, its hidden part replaced.
	view: Game,
	action: Action,
	/// As [`JokerBelief::Tracked`]'s, when it was taken.
	places: Vec<usize>,
	sight: Sight,
	/// Public scoring flags witnessed by a card row after this action. These
	/// are hard evidence, not a chance-likelihood sample or a score proxy.
	deck_view: [Option<bool>; 2],
	motion: Vec<Option<usize>>,
	slots: Vec<Slot>,
	/// The action's only chance is which joker it picks, see [`picks_joker`].
	picks: bool,
	/// The worlds chance rows were weighed in, the same for orders drawn
	/// later; `None` until there was such a row.
	worlds: Option<usize>,
}

/// How a row fared in the worlds of an [`Evidence`].
#[derive(Default)]
struct Trial {
	/// Its worlds differ: random numbers were drawn, or hand cards are hidden.
	chance: bool,
	hits: u32,
	/// The joker areas its hits ended with, and how often each.
	ends: Vec<(Vec<Card>, u32)>,
	/// The first joker area that fits the slots, if the rest did not show
	/// what was seen.
	near: Option<Vec<Card>>,
}

impl Evidence {
	/// World `k` of the action, the same for every row.
	fn world(&self, k: usize) -> Option<Game> {
		let mut world = self.view.clone();
		world.resample_hidden(&format!("ROW{k}")).ok()?;
		Some(world)
	}

	/// Takes the action in `world` with the random numbers of `rng` and the
	/// jokers `cards`: the game after it, whether it was legal and whether it
	/// drew a random number.
	fn act<'s>(
		&self, prior: &Prior, scratch: &'s mut Scratch, world: &Game, rng: &PseudoRandom,
		cards: &[Card],
	) -> (&'s mut Game, bool, bool) {
		let w = scratch.copy(world, rng);
		w.areas.jokers.clear();
		w.areas.jokers.extend_from_slice(cards);
		mark_used(&mut w.history, prior.cards.iter().flatten(), cards);
		let draws = w.rng.draws();
		let legal = actions::step(w, self.action).is_ok();
		let chance = w.rng.draws() != draws;
		(w, legal, chance)
	}

	/// Takes the action as [`act`](Self::act) does and compares what it shows
	/// with what the player saw.
	fn play(
		&self, prior: &Prior, scratch: &mut Scratch, world: &Game, rng: &PseudoRandom,
		cards: &[Card], trial: &mut Trial,
	) {
		let (w, legal, chance) = self.act(prior, scratch, world, rng, cards);
		trial.chance |= chance;
		if !legal
			|| w.flow.phase != Phase::Round
			|| motion(cards, &w.areas.jokers) != self.motion
		{
			return;
		}
		// What lies face up is known, whatever this world made of it.
		for (card, slot) in w.areas.jokers.iter_mut().zip(&self.slots) {
			if let Some(shown) = slot.shown {
				// Here it tells what was picked: a copy shows its original.
				if self.picks && !alike(card, &shown) {
					return;
				}
				*card = shown;
			} else if !slot.takes(card) {
				return;
			}
		}
		w.update_derived();
		// A future with different witnessed face/suit flags cannot explain
		// the displayed deck view. Reject before the chance-floor fallback.
		let actual = [w.areas.pareidolia(), w.areas.smeared()];
		if self
			.deck_view
			.iter()
			.zip(actual)
			.any(|(want, got)| want.is_some_and(|x| x != got))
		{
			return;
		}
		let end = &w.areas.jokers;
		if Sight::of(w) != self.sight {
			if trial.near.is_none() {
				trial.near = Some(end.clone());
			}
			return;
		}
		trial.hits += 1;
		match trial.ends.iter_mut().find(|(seen, _)| seen == end) {
			Some((_, n)) => *n += 1,
			None => trial.ends.push((end.clone(), 1)),
		}
	}

	/// The rows after the action, weighted by the chance of what was seen. A
	/// row that draws no random number gives it or not. Any other is tried in
	/// worlds shared by all, and goes on as each joker area its hits ended with.
	fn weigh(&mut self, prior: &Prior, rows: Vec<Row>) -> Vec<Row> {
		if self.picks {
			return self.weigh_picks(prior, &rows);
		}
		let placed: Vec<Vec<Card>> = rows.iter().map(|row| self.placed(row)).collect();
		let hidden_hand = self.view.areas.hand.cards.iter().any(|c| c.core.face_down);
		let mut scratch = Scratch::default();
		let mut trials: Vec<Trial> = Vec::with_capacity(rows.len());
		let Some(first) = self.world(0) else { return Vec::new(); };
		for cards in &placed {
			let mut trial = Trial {
				chance: hidden_hand,
				..Trial::default()
			};
			self.play(prior, &mut scratch, &first, &first.rng, cards, &mut trial);
			trials.push(trial);
		}
		let open: Vec<usize> = (0..rows.len()).filter(|&i| trials[i].chance).collect();
		let mut n = 1;
		if !open.is_empty() {
			let limit = self
				.worlds
				.unwrap_or((PLAYS / open.len()).clamp(BLOCK, WORLDS));
			while n < limit {
				let Some(world) = self.world(n) else { return Vec::new(); };
				for &i in &open {
					let (cards, trial) = (&placed[i], &mut trials[i]);
					self.play(prior, &mut scratch, &world, &world.rng, cards, trial);
				}
				n += 1;
				if self.worlds.is_none()
					&& n.is_multiple_of(BLOCK)
					&& open.iter().any(|&i| trials[i].hits >= HITS)
				{
					break;
				}
			}
			self.worlds = Some(n);
		}
		let mut out = Vec::new();
		for (row, trial) in rows.into_iter().zip(trials) {
			let hits = f64::from(trial.hits);
			let like = if trial.chance {
				(hits + FLOOR) / (num::float(n) + FLOOR)
			} else {
				hits
			};
			if trial.hits > 0 {
				out.extend(trial.ends.into_iter().map(|(cards, m)| Row {
					cards,
					weight: row.weight * like * f64::from(m) / hits,
				}));
			} else if trial.chance
				&& let Some(cards) = trial.near
			{
				out.push(Row {
					cards,
					weight: row.weight * like,
				});
			}
		}
		out
	}

	/// The jokers of `row` where they lay when the action was taken.
	fn placed(&self, row: &Row) -> Vec<Card> {
		self.places.iter().map(|&p| row.cards[p]).collect()
	}

	/// [`weigh`](Self::weigh) for an action that picks a random joker. The
	/// game picks by card id, whatever the order, so rows that offer the same
	/// jokers share the picks and their chances ([`picks`](Self::picks)). Each
	/// row is tried once with every pick: a rare one rules out no order, and an
	/// uneven sample favours none.
	fn weigh_picks(&mut self, prior: &Prior, rows: &[Row]) -> Vec<Row> {
		let mut scratch = Scratch::default();
		let mut offers: Vec<(Offer, Vec<(PseudoRandom, f64)>)> = Vec::new();
		let mut out = Vec::new();
		let mut plays = 0;
		for row in rows {
			let cards = self.placed(row);
			let offer = Offer::of(self.action, &cards);
			let known = offers.iter().position(|(seen, _)| *seen == offer);
			let at = known.unwrap_or(offers.len());
			if known.is_none() {
				offers.push((offer, self.picks(prior, &mut scratch, &cards)));
				plays += PICKS;
			}
			for (rng, share) in &offers[at].1 {
				let mut trial = Trial::default();
				self.play(prior, &mut scratch, &self.view, rng, &cards, &mut trial);
				plays += 1;
				let weight = row.weight * share;
				out.extend(trial.ends.into_iter().map(|(cards, _)| Row { cards, weight }));
			}
		}
		self.worlds = Some((plays / rows.len().max(1)).max(1));
		out
	}

	/// The different jokers the action can leave of `cards`: for each, random
	/// numbers that lead there and how often it happens.
	fn picks(
		&self, prior: &Prior, scratch: &mut Scratch, cards: &[Card],
	) -> Vec<(PseudoRandom, f64)> {
		let mut ends: Vec<(Vec<Card>, PseudoRandom, usize)> = Vec::new();
		let mut n = 0;
		while n < PICKS {
			let rng = PseudoRandom::new_untraced(&format!("ROW{n}"));
			let (w, _, chance) = self.act(prior, scratch, &self.view, &rng, cards);
			let mut end = w.areas.jokers.clone();
			end.sort_by_key(|c| c.core.id);
			match ends.iter_mut().find(|(seen, ..)| *seen == end) {
				Some((.., count)) => *count += 1,
				None => ends.push((end, rng, 1)),
			}
			n += 1;
			if !chance {
				break;
			}
		}
		ends.into_iter()
			.map(|(_, rng, count)| (rng, num::float(count) / num::float(n)))
			.collect()
	}
}

/// What decides which joker an action can pick and how the pick falls: the
/// jokers by id with their editions, and the one sold.
#[derive(PartialEq)]
struct Offer {
	jokers: Vec<(u32, Option<Edition>)>,
	sold: Option<u32>,
}

impl Offer {
	fn of(action: Action, cards: &[Card]) -> Offer {
		let mut jokers: Vec<(u32, Option<Edition>)> =
			cards.iter().map(|c| (c.core.id, c.core.edition)).collect();
		jokers.sort_unstable_by_key(|&(id, _)| id);
		let sold = match action {
			Action::SellJoker(i) => cards.get(usize::from(i)).map(|c| c.core.id),
			_ => None,
		};
		Offer { jokers, sold }
	}
}

/// The orders of the face-down jokers after some evidence.
#[derive(Clone, Debug)]
pub(crate) struct Posterior {
	prior: Prior,
	history: Vec<Evidence>,
	/// Made at the first evidence: before it the prior says everything.
	rows: Vec<Row>,
	/// The slots the rows describe.
	slots: Vec<Slot>,
	/// Every order was listed, rather than some drawn.
	listed: bool,
	drawn: usize,
}

impl Posterior {
	fn new(prior: Prior) -> Posterior {
		Posterior {
			slots: prior.row.clone(),
			listed: prior.count() < num::float(LISTED) + 0.5,
			prior,
			history: Vec::new(),
			rows: Vec::new(),
			drawn: 0,
		}
	}

	/// Whether `jokers` look like the slots the rows describe, moved as
	/// `places` says.
	fn fits(&self, places: &[usize], jokers: &[Card]) -> bool {
		places.len() == jokers.len()
			&& places
				.iter()
				.zip(jokers)
				.all(|(&p, card)| self.slots[p].takes(card))
	}

	fn draw(&mut self) -> Vec<Row> {
		let from = self.drawn;
		self.drawn += DRAWS;
		(from..self.drawn).map(|n| self.prior.draw(n)).collect()
	}

	/// Takes in an action. The rows are empty if none explains it.
	fn learn(&mut self, mut evidence: Evidence) {
		let rows = if !self.history.is_empty() {
			mem::take(&mut self.rows)
		} else if self.listed {
			self.prior.all()
		} else {
			self.draw()
		};
		self.slots.clone_from(&evidence.slots);
		self.rows = evidence.weigh(&self.prior, rows);
		self.history.push(evidence);
		if self.listed {
			let sum = total(&self.rows);
			for row in &mut self.rows {
				row.weight /= sum;
			}
		} else {
			// Orders drawn now and taken through the whole history are more of
			// the same sample.
			let mut plays = 0;
			while effective(&self.rows) < ALIVE && plays < PLAYS {
				let mut more = self.draw();
				for evidence in &mut self.history {
					plays += DRAWS * evidence.worlds.unwrap_or(1);
					more = evidence.weigh(&self.prior, more);
				}
				self.rows.extend(more);
			}
		}
		let split = self.history.iter().any(|evidence| evidence.picks);
		let most = if split { 2 * ROWS } else { ROWS };
		if self.rows.len() > most {
			self.rows = thin(&self.rows, most);
		}
	}

	/// Per slot the jokers it can hold, with their probabilities.
	fn marginal(&self, places: &[usize]) -> Vec<Vec<(Joker, f64)>> {
		let sum = total(&self.rows);
		places
			.iter()
			.map(|&p| tally(self.rows.iter().map(|r| (&r.cards[p], r.weight / sum))))
			.collect()
	}
}

/// The belief once the Acorn is selected, which led from `before` to
/// `after`. The jokers that lie face down follow from selecting it in worlds
/// of our own.
fn start(before: &Game, after: &Game) -> JokerBelief {
	let lost = |pool| JokerBelief::Lost {
		why: Unmodelled::Start,
		pool,
	};
	let jokers = &before.areas.jokers;
	if jokers.iter().any(|c| c.core.face_down) {
		return lost(None);
	}
	let mut known: Option<Vec<Card>> = None;
	for k in 0..START_WORLDS {
		let mut world = before.clone();
		world.set_tracing(false);
		if world.resample_hidden(&format!("ACORN{k}")).is_err() {
			// Every Joker was publicly visible before selecting the blind. A
			// failed hidden-card redraw cannot erase that unordered roster.
			return lost(Some(Arc::new(jokers.clone())));
		}
		actions::run(&mut world, Action::SelectBlind);
		let down = face_down(&world.areas.jokers);
		if *known.get_or_insert_with(|| down.clone()) != down {
			// Which jokers lie face down is hidden as well: some of these.
			return lost(Some(Arc::new(jokers.clone())));
		}
	}
	let repeated = |i: usize| jokers[..i].iter().any(|c| c.core.id == jokers[i].core.id);
	if (0..jokers.len()).any(repeated) {
		return lost(None);
	}
	match known.and_then(|down| Prior::new(slots(&after.areas.jokers), down)) {
		Some(prior) => JokerBelief::Tracked {
			places: (0..prior.row.len()).collect(),
			posterior: Arc::new(Posterior::new(prior)),
		},
		None => lost(Some(Arc::new(jokers.clone()))),
	}
}

/// Whether `action` changed or copied a joker the game picked at random, and
/// left nothing else to chance.
fn picks_joker(before: &Game, action: Action, after: &Game) -> bool {
	match action {
		Action::UseConsumable { index, .. } => {
			let used = before.areas.consumables.get(usize::from(index));
			used.is_some_and(|c| {
				matches!(
					c.kind,
					Kind::Tarot(Tarot::WheelOfFortune)
						| Kind::Spectral(Spectral::Ankh | Spectral::Hex | Spectral::Ectoplasm)
				)
			})
		}
		// An Invisible Joker leaves a copy of another in its place.
		Action::SellJoker(_) => after.areas.jokers.len() + 1 != before.areas.jokers.len(),
		_ => false,
	}
}

/// The belief after `action`, which led from `before` to `after`.
fn observe(
	posterior: Arc<Posterior>, places: Vec<usize>, before: Game, action: Action, after: &Game,
) -> JokerBelief {
	let lost = |why, prior: &Prior| JokerBelief::Lost {
		why,
		pool: Some(Arc::new(prior.cards.concat())),
	};
	if !posterior.fits(&places, &before.areas.jokers) {
		return lost(Unmodelled::Changed, &posterior.prior);
	}
	let picks = picks_joker(&before, action, after);
	let mut posterior = Arc::unwrap_or_clone(posterior);
	let motion = motion(&before.areas.jokers, &after.areas.jokers);
	let mut view = before;
	view.set_tracing(false);
	// Any row the player holds possible takes the place of the true one, and
	// each trial puts its own there.
	let any = match posterior.rows.first() {
		Some(row) => row.cards.clone(),
		None => posterior
			.prior
			.fill(&posterior.prior.cards[0], &posterior.prior.cards[1]),
	};
	view.areas.jokers = places.iter().map(|&p| any[p]).collect();
	mark_used(
		&mut view.history,
		posterior.prior.cards.iter().flatten(),
		&view.areas.jokers,
	);
	if view.resample_hidden("JOKERS").is_err() { return lost(Unmodelled::Unexplained, &posterior.prior); }
	posterior.learn(Evidence {
		view,
		action,
		places,
		sight: Sight::of(after),
		deck_view: deck_view_evidence(after),
		motion,
		slots: slots(&after.areas.jokers),
		picks,
		worlds: None,
	});
	if posterior.rows.is_empty() {
		return lost(Unmodelled::Unexplained, &posterior.prior);
	}
	JokerBelief::Tracked {
		places: (0..after.areas.jokers.len()).collect(),
		posterior: Arc::new(posterior),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn card(id: u32, joker: Joker, eternal: bool) -> Card {
		let mut card = Card::new(id, Kind::Joker(joker));
		card.core.face_down = true;
		card.ability.sticker = eternal.then_some(Sticker::Eternal);
		card
	}

	fn kinds(row: &Row) -> Vec<Kind> {
		row.cards.iter().map(|c| c.kind).collect()
	}

	/// Two equal jokers, a third, and two eternal ones around a shown one.
	fn prior() -> Prior {
		let down = vec![
			card(1, Joker::Joker, false),
			card(2, Joker::Joker, false),
			card(3, Joker::Half, false),
			card(4, Joker::Banner, true),
			card(5, Joker::Cavendish, true),
		];
		let mut shown = card(6, Joker::Misprint, false);
		shown.core.face_down = false;
		let [sold, kept] = [false, true].map(|eternal| Slot {
			shown: None,
			eternal,
		});
		let row = vec![kept, sold, Slot::of(&shown), sold, kept, sold];
		Prior::new(row, down).expect("the jokers fit the slots")
	}

	#[test]
	fn public_copy_mark_rules_known_roster_and_unknown_swap() {
		let mut g = Game::new_run("MARKRULES", crate::data::Back::Red, crate::Stake::White);
		g.areas.jokers = vec![card(101, Joker::DietCola, false), card(102, Joker::Joker, false)];
		let prior = Prior::new(slots(&g.areas.jokers), g.areas.jokers.clone()).unwrap();
		g.joker_belief = JokerBelief::Tracked { posterior: Arc::new(Posterior::new(prior)), places: vec![0, 1] };
		assert_eq!(public_copy_mark_rules(&g), [false; 3]);
		g.joker_belief = JokerBelief::Untracked;
		let unknown = public_copy_mark_rules(&g);
		assert!(unknown[0] && unknown[1]);
		g.areas.jokers[0].kind = Kind::Joker(Joker::MidasMask);
		assert_eq!(public_copy_mark_rules(&g), unknown);
	}

	#[test]
	fn failed_acorn_evidence_preserves_public_roster_not_private_order() {
		let mut g = Game::new_run("MEMORY", crate::data::Back::Red, crate::Stake::White);
		let pool = vec![card(1, Joker::Golden, false), card(2, Joker::Half, false), card(3, Joker::Banner, true), card(4, Joker::Cavendish, true)];
		g.areas.jokers = pool.clone();
		for why in [Unmodelled::Unexplained, Unmodelled::Changed, Unmodelled::Start] {
			g.joker_belief = JokerBelief::Lost { why, pool: Some(Arc::new(pool.clone())) };
			let full = public_joker_memory(&g);
			assert_eq!(full[0], 1.0);
			for c in &pool { assert_eq!(full[c.joker().unwrap().index() + 1], 1.0); }
			g.areas.jokers.swap(0, 1);
			g.areas.jokers.swap(2, 3);
			assert_eq!(public_joker_memory(&g), full);
			// A sale of a concealed Joker leaves two possible non-eternals.
			let sold = g.areas.jokers.remove(0);
			let partial = public_joker_memory(&g);
			assert_eq!(partial[Joker::Golden.index() + 1], 0.5);
			assert_eq!(partial[Joker::Half.index() + 1], 0.5);
			assert_eq!(partial[Joker::Banner.index() + 1], 1.0);
			assert_eq!(partial[Joker::Cavendish.index() + 1], 1.0);
			g.areas.jokers.insert(0, sold);
		}
		g.joker_belief = JokerBelief::Lost { why: Unmodelled::Unobserved, pool: Some(Arc::new(pool)) };
		assert_eq!(public_joker_memory(&g), [0.0; PUBLIC_JOKER_MEMORY_COLUMNS]);
	}

	#[test]
	fn every_different_order_is_listed_once() {
		let prior = prior();
		let rows = prior.all();
		assert_eq!(prior.count(), 6.0);
		assert_eq!(rows.len(), 6);
		for (i, row) in rows.iter().enumerate() {
			assert!(rows[..i].iter().all(|other| kinds(other) != kinds(row)));
			for (slot, card) in prior.row.iter().zip(&row.cards) {
				assert!(slot.takes(card), "{slot:?} holds {card:?}");
			}
		}
		assert!(Prior::new(prior.row, vec![card(1, Joker::Joker, false)]).is_none());
	}

	#[test]
	fn drawn_orders_are_as_frequent_as_listed_ones() {
		let prior = prior();
		let n = 6000;
		let drawn: Vec<Vec<Kind>> = (0..n).map(|i| kinds(&prior.draw(i))).collect();
		for row in prior.all() {
			let want = kinds(&row);
			let share = num::float(drawn.iter().filter(|&d| *d == want).count()) / num::float(n);
			assert!((share - 1.0 / 6.0).abs() < 0.03, "{want:?}: {share}");
		}
	}

	#[test]
	fn thinning_keeps_the_weights() {
		let row = |joker, weight| Row {
			cards: vec![card(1, joker, false)],
			weight,
		};
		let rows = [row(Joker::Joker, 3.0), row(Joker::Half, 1.0)];
		let kept = thin(&rows, ROWS);
		assert_eq!(kept.len(), ROWS);
		assert!((total(&kept) - 4.0).abs() < 1e-9);
		let first = kept.iter().filter(|r| kinds(r) == kinds(&rows[0]));
		assert_eq!(first.count(), ROWS * 3 / 4);
		assert!((effective(&rows) - 1.6).abs() < 1e-12);
		assert_eq!(kinds(pick(&rows, 0.74)), kinds(&rows[0]));
		assert_eq!(kinds(pick(&rows, 0.76)), kinds(&rows[1]));
	}
}
