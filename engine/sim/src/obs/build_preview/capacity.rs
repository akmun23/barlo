//! Capacities: outside rounds (shops, packs, blind select), the scoring
//! capacity of the current build against the coming blinds.
//!
//! Like the play candidates, everything is estimated on worlds derived from
//! visible state only: the playing cards the player knows (deck, hand and
//! discard pile as one pool) are put in a canonical order and shuffled with a
//! seed taken from the ante and round, a hand is dealt against the blind
//! (its boss effects included) and scored with a reseeded RNG. The best play
//! of each of `PREVIEW_HANDS` sampled hands (over the `PREVIEW_PLAYS` plays
//! with the highest joker-free estimate) gives the capacity; see
//! [`super::items`] for item deltas on the same hands.
//!
//! Jokers are previewed in a canonical order (additive effects before
//! multiplicative ones, then by content: see `virtual_round`), so the
//! preview measures the build, not its current arrangement, and moving
//! jokers around does not change (or recompute) it.

use std::{array, slice};

use super::digest::{card_hash, hand_digest};
use crate::belief::history;
use crate::actions::Action;
use crate::card::{Card, CardLike, CardMask, Forced, Kind, canon_key};
use crate::data::{BlindKind, Edition, HandSet, HandType, Joker};
use crate::event::Event;
use crate::flow::FlowEvent;
use crate::game::{Areas, BlindSlot, BlindStatus, Game, Hand, Phase, Scratch, State};
use crate::joker::{JokerEvent, LifecycleCtx};
use crate::obs::candidates::{
	PREVIEW_PLAYS, PREVIEW_SAMPLES, face_down_jokers, kicker_plays, preview_in, rough_score,
	shortlist, stone_revealing_jokers,
};
use crate::obs::layout::shown_hand;
use crate::rng::{self, Key, PseudoRandom};
use crate::{actions, areas, event, flow, joker, num, round};

/// Hands a build preview (shops, packs, blind select) samples per blind.
pub const PREVIEW_HANDS: usize = 4;
/// The bound of the previews' log-ratio features (a capacity's
/// [`Capacity::log_ratio`], an item's [`ItemPreview::gain`](super::ItemPreview::gain)): they lie in
/// `-PREVIEW_LOG_MAX..=PREVIEW_LOG_MAX`.
pub const PREVIEW_LOG_MAX: f64 = 4.0;
/// The cap of the previews' capacity-ratio features ([`Capacity::ratio_feat`]).
pub const PREVIEW_RATIO_MAX: f64 = 4.0;

/// Scoring capacity against one blind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capacity {
	/// All common sampled worlds support the public sorting law.
	pub available: bool,
	/// Mean over the sampled hands of the best play's score.
	pub mean: f64,
	/// Hands the round would start with (after the blind's effect).
	pub hands: f64,
	/// The blind's chips.
	pub chips: f64,
	/// Fraction of sampled hands (of their equally likely worlds: see
	/// [`virtual_worlds`]) whose best play times `hands` reaches `chips`.
	pub p_clear: f64,
}

impl Capacity {
	fn unavailable() -> Self {
		Self { available: false, mean: 0.0, hands: 0.0, chips: 0.0, p_clear: 0.0 }
	}

	/// How many times over the blind is covered.
	#[must_use]
	pub fn ratio(&self) -> f64 {
		self.hands * self.mean / self.chips.max(1.0)
	}

	/// Log of `hands` x `mean` plus 1 over `chips` (at least 1), as a
	/// feature within `-PREVIEW_LOG_MAX..=PREVIEW_LOG_MAX`.
	#[must_use]
	pub fn log_ratio(&self) -> f32 {
		clamped_feat(
			((self.hands * self.mean + 1.0) / self.chips.max(1.0)).ln(),
			-PREVIEW_LOG_MAX,
			PREVIEW_LOG_MAX,
		)
	}

	/// [`Capacity::ratio`] as a feature, capped at [`PREVIEW_RATIO_MAX`].
	#[must_use]
	pub fn ratio_feat(&self) -> f32 {
		num::feat(self.ratio().min(PREVIEW_RATIO_MAX))
	}
}

/// One sampled hand against the boss: its best score and clear fraction
/// (both means over its [`virtual_worlds`]), the plays ranked for it (reused
/// by item previews that deal the same hand) and a digest of its cards.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Sample {
	pub(super) best: f64,
	clear: f64,
	pub(super) plays: Vec<CardMask>,
	pub(super) digest: u64,
}

// A preview renumbers the cards it orders (the game breaks ties by id) into
// ranges above any real card's.
/// The ids of a virtual round's pool of playing cards.
const PREVIEW_CARD_IDS: u32 = 1_000_000;
/// The ids of a virtual round's jokers, in their canonical order.
const PREVIEW_JOKER_IDS: u32 = 2_000_000;
/// The ids of the joker rows `place_copies` tries.
const TRIAL_JOKER_IDS: u32 = 3_000_000;

/// Numbers `cards` in order from `base`.
fn renumber(cards: &mut [impl CardLike], base: u32) {
	for (i, c) in cards.iter_mut().enumerate() {
		c.core_mut().id = base + num::index32(i);
	}
}

/// `x` clamped to `lo..=hi` as a feature; NaN, which a ratio of two
/// overflowed (infinite) scores in endless mode gives, is 0.
pub(super) fn clamped_feat(x: f64, lo: f64, hi: f64) -> f32 {
	if x.is_nan() {
		0.0
	} else {
		num::feat(x.clamp(lo, hi))
	}
}

/// Jokers whose scoring effect multiplies (they go last in the canonical
/// order, where they are worth most).
fn multiplies(c: &Card) -> bool {
	use Joker as J;
	c.ability.x_mult > 1.0
		|| c.ability.caino_xmult > 0.0
		|| matches!(
			c.kind,
			Kind::Joker(
				J::Stencil
					| J::LoyaltyCard
					| J::SteelJoker
					| J::Blackboard
					| J::Constellation
					| J::Cavendish
					| J::CardSharp
					| J::Madness
					| J::Vampire
					| J::Hologram
					| J::Baron
					| J::Obelisk
					| J::Photograph
					| J::LuckyCat
					| J::Baseball
					| J::Ancient
					| J::Ramen
					| J::Campfire
					| J::Acrobat
					| J::Throwback
					| J::Bloodstone
					| J::Glass
					| J::FlowerPot
					| J::Idol
					| J::SeeingDouble
					| J::HitTheRoad
					| J::Duo
					| J::Trio
					| J::Family
					| J::Order
					| J::Tribe
					| J::DriversLicense
					| J::Caino
					| J::Triboulet
					| J::Yorick
			)
		)
}

/// Applies the numeric effects of the queued events (hands, discards, hand
/// size, ante) and drops the rest: a copy that previews a round never runs
/// its animations.
pub(super) fn settle(v: &mut Game) {
	while let Some(e) = v.events.pop_front() {
		match e {
			Event::EaseHands(d) => v.round.hands_left += d,
			Event::EaseDiscard(d) => v.round.discards_left += d,
			Event::HandSize(d) => v.areas.hand.limit.change(d),
			Event::EaseAnte(d) => v.run.ante += d,
			Event::Flow(FlowEvent::AcornOuter) => {
				flow::shuffle_area(&mut v.areas.jokers, &mut v.rng, &Key::new_with("aajk"));
			}
			// Round-start jokers (see `virtual_round`); disabling a blind queues its own effects.
			Event::Joker(JokerEvent::Burglar) => {
				v.round.hands_left += 3.0;
				v.round.discards_left = 0.0;
			}
			Event::Joker(JokerEvent::ChicotOuter) => round::disable_blind(v),
			Event::Joker(
				e @ (JokerEvent::EatenOuter { .. } | JokerEvent::RemoveJokerLater { .. }),
			) => {
				joker::run_event(v, e);
			}
			_ => {}
		}
	}
}

/// Gathers every playing card into the deck, face down, in the canonical
/// order shuffled with `seed`. If the player cannot know which card is which,
/// a world is dealt from the record first.
fn pool_into_deck(areas: &mut Areas, seed: u64, preserve_marks: bool) {
	let followed = history::followed(areas);
	let mut uncertain = if history::certain(areas) {
		history::capacity_ambiguous_births(areas)
	} else {
		// In this arm tie order comes from a public-history world sampled
		// by seed, not from the source game being previewed.
		if history::deal(areas, seed).is_err() {
			areas.hypothetical_sort_error = true;
		}
		Vec::new()
	};
	uncertain.sort_unstable();
	areas.deck.append(&mut areas.hand.cards);
	areas.deck.append(&mut areas.play);
	areas.deck.append(&mut areas.discard);
	for c in &mut areas.deck {
        // Only The Pillar consults play marks. After the history world is
        // sampled, a loose same-face mark may be paired with another card's
        // birth comparator by the source pool. Do not let that irrelevant
        // correlation select synthetic capacity routes for other blinds.
        // This is a virtual scoring clone, never the real game/history.
        if !preserve_marks {
            c.played_this_ante = false;
            c.mark_guessed = false;
        }
		c.core.face_down = true;
		c.wheel_flipped = false;
		c.forced = Forced::No;
		c.sort_places = [None; 2];
		let ambiguous = uncertain.binary_search(&c.core.id).is_ok();
		if ambiguous {
			// A member of a formerly identical class has no public birth
			// assignment. Sort the pool by face only within this class, and
			// let the sampled hand qualify both remaining comparator orders
			// (when invariant) or withhold the numeric preview.
			c.hypothetical_ui_key = None;
			c.orig_suit = c.suit;
		} else {
			c.hypothetical_ui_key = Some(c.hypothetical_ui_key.unwrap_or_else(|| c.unique_val()));
		}
		c.hypothetical_origin_valid = followed && !c.is_stone() && !ambiguous;
	}
	areas.deck.sort_by_key(|c| {
		let birth = c.hypothetical_ui_key.map(f64::to_bits);
		(canon_key(c), c.orig_suit.index(), birth)
	});
	renumber(&mut areas.deck, PREVIEW_CARD_IDS);
	areas.record = None;
	// Capacity-only worlds already use canonical public synthetic route IDs.
	// Preserve that isolated scoring RNG order, never as a terminal birth.
	for c in &mut areas.deck {
		c.hypothetical_birth_order = Some(c.core.id);
		c.hypothetical_rng_order = Some(u64::from(c.core.id));
	}
	rng::splitmix_shuffle(&mut areas.deck, seed);
}

/// A virtual capacity hand scores only to `flow.scored`. Equal cards in
/// this sampled hand are interchangeable, even when their hidden original
/// suits differ. Never apply this to actual gameplay or a terminal rollout:
/// later transformations can make indistinguishable lineages distinct.
fn same_score_state(a: &crate::card::PlayingCard, b: &crate::card::PlayingCard) -> bool {
	crate::card::CardFace::of(a) == crate::card::CardFace::of(b)
		&& a.core.debuff == b.core.debuff
		&& a.forced == b.forced
		&& a.played_this_ante == b.played_this_ante
		&& a.core.face_down == b.core.face_down
		&& a.wheel_flipped == b.wheel_flipped
		&& a.shattered == b.shattered
		&& a.destroyed == b.destroyed
		&& a.lucky_trigger == b.lucky_trigger
		&& a.vampired == b.vampired
	// The raw per-card times_played counter has no scoring use. It
	// is not a public identity witness and must not gate a preview.
}

fn canonicalize_equivalent_preview_ties(hand: &mut Hand) {
	if hand.cards.iter().all(|c| c.hypothetical_origin_valid) {
		return;
	}
	for face in 0..52 {
		let mut group = hand.cards.iter().filter(|c| crate::belief::public_face(c) == face);
		let Some(first) = group.next() else { continue; };
		let equal = group.clone().next().is_some() && group.clone().all(|c| same_score_state(first, c));
		let unresolved = !first.hypothetical_origin_valid
			|| group.any(|c| !c.hypothetical_origin_valid);
		if equal && unresolved {
			for c in hand.cards.iter_mut().filter(|c| crate::belief::public_face(c) == face) {
				c.orig_suit = c.suit;
				// Virtual pool IDs have already been assigned in canonical public
				// class order. Only ties within an equal class are quotiented.
				c.hypothetical_ui_key = Some(c.unique_val());
				c.hypothetical_origin_valid = true;
			}
		}
	}
}

/// Scalar capacity can quotient a dealt group of entirely identical Stones
/// if no possible scoring Joker reveals their latent fronts. The synthetic
/// representative is not a physical birth certificate: retain the sticky
/// approximate UI reason even when its numerical score is invariant.
fn canonicalize_inert_stone_preview(v: &mut Game, latent_sensitive: bool) {
	if latent_sensitive { return; }
	let mut stones = v.areas.hand.cards.iter().filter(|c| c.is_stone());
	let Some(first) = stones.next() else { return; };
	if stones.clone().next().is_none() || !stones.clone().all(|c| same_score_state(first,c))
		|| (first.hypothetical_origin_valid && stones.all(|c| c.hypothetical_origin_valid)) {
		return;
	}
	let slots = num::float(v.areas.hand.cards.len()+1);
	for (i,c) in v.areas.hand.cards.iter_mut().enumerate().filter(|(_,c)| c.is_stone()) {
		(c.suit,c.rank,c.orig_suit)=(crate::data::Suit::Spades,crate::data::Rank::Two,crate::data::Suit::Spades);
		// Slot order in this public sample, independent even of the pool's
		// already renumbered synthetic physical IDs.
		c.hypothetical_ui_key=Some(1.0-num::float(i)/slots);
		c.hypothetical_origin_valid=true; // numeric comparator equivalence only
	}
	v.areas.hypothetical_approx_ui_sort_used=true;
}

/// Forecast predictable expiry assuming the preceding unfinished blinds are
/// played (already defeated or skipped blinds do not age an owned card).
/// Hand-dependent growth, future purchases, cash and random events are not
/// forecast; this is still a capacity preview, not a trajectory simulation.
fn age_round_limited_jokers(v: &mut Game, blind: BlindKind) {
	let slot = BlindSlot::of(blind);
	let rounds = BlindSlot::ALL[..slot.index()]
		.iter()
		.filter(|&&s| !v.blind_select.states[s].is_done())
		.count();
	for _ in 0..rounds {
		for i in 0..v.areas.jokers.len() {
			if matches!(
				v.areas.jokers[i].kind,
				Kind::Joker(Joker::Popcorn | Joker::TurtleBean)
			) {
				joker::calc_joker(v, i, LifecycleCtx::EndOfRound { game_over: false });
			}
			round::tick_perishable(v, i);
		}
		settle(v);
	}
}

/// A future blind can activate currently debuffed Jokers. Do not compute
/// capacity from a Stone placeholder if a scoring callback can expose the
/// latent front, or a concealed Joker could be one of those callbacks.
pub(super) fn unknown_stone_build(g: &Game) -> bool {
	(stone_revealing_jokers(&g.areas, true) || face_down_jokers(&g.areas))
		&& g.areas.playing_cards().any(crate::card::PlayingCard::is_stone)
}

/// `v` (a copy of a game) at the first decision of a round against `blind`: the
/// pool of playing cards in a canonical order shuffled with `seed`, the
/// hand dealt (face up: it is a sample), the jokers in the canonical order
/// with ids renumbered (the game breaks ties by id), the blind set with its
/// effects (hands, discards, hand size, debuffs, flipped jokers, Cerulean
/// Bell), the RNG reseeded from `seed`. Depends on visible state only.
///
/// Returns equally likely worlds, at least one, that share the hand dealt:
/// one for each joker The Crimson Heart can disable, or for each outcome of
/// the sale chosen against The Verdant Leaf; against any other blind just one.
#[must_use]
pub fn virtual_worlds(v: Game, blind: BlindKind, seed: u64) -> Vec<Game> {
	finish_virtual_round(prepare_virtual_round(v, blind, seed), seed)
}

fn prepare_virtual_round(mut v: Game, blind: BlindKind, seed: u64) -> Game {
	v.rng = PseudoRandom::new_untraced(&format!("BP{seed:X}"));
	// Leave the shop or pack and its pending animation behind.
	v.events.clear();
	v.areas.consumed.clear();
	v.pack.open = None;
	v.areas.pack_cards.clear();
	v.shop.open = false;
	v.flow.state = State::SelectingHand;
	v.flow.state_complete = true;
	v.flow.phase = Phase::Round;
	v.flow.end_round_pending = false;
	v.flow.scored = false;
	age_round_limited_jokers(&mut v, blind);
	flow::reset_round_counters(&mut v.round, &mut v.hands);
	let pillar = v.blind.active(BlindKind::Pillar).then_some(v.run.round);
	areas::resample_copy_history(&mut v.areas, pillar, seed);
    // A visible, surviving Chicot deterministically disables this boss
    // before hand scoring. Current temporary boss debuffs are refreshed on
    // setting the target; a perished Chicot remains debuffed. Do not infer
    // this from a concealed Joker or a copier.
    let disables_pillar = v.areas.jokers.iter().any(|c| {
        c.kind == Kind::Joker(Joker::Chicot) && !c.core.face_down
            && (!c.ability.perishable() || c.ability.perish_tally() > 0.0)
    });
    pool_into_deck(&mut v.areas, seed, blind == BlindKind::Pillar && !disables_pillar);
	// A latent Stone front can only affect the scalar capacity when a score
	// callback reveals it, or an unresolved multiple-Stone comparator is
	// encountered in a dealt hand. The latter remains checked after dealing.
	let latent_sensitive = unknown_stone_build(&v);
	v.areas.hypothetical_sort_error |= latent_sensitive;
	// Jokers in a canonical order that ignores the player's (cached previews
	// are keyed by the joker multiset): additive before multiplicative, a
	// Polychrome last among the additive and a Holo first among the
	// multiplicative (where their editions are worth most), then by content.
	v.areas.jokers.sort_by_cached_key(|c| {
		let m = multiplies(c);
		(
			m,
			if m {
				c.core.edition != Some(Edition::Holo)
			} else {
				c.core.edition == Some(Edition::Polychrome)
			},
			card_hash(c),
		)
	});
	renumber(&mut v.areas.jokers, PREVIEW_JOKER_IDS);
	v.blind_select.states[BlindSlot::of(blind)] = BlindStatus::Current;
	v.blind_select.selected = Some(blind);
	v.round.facing_blind = true;
	round::set_blind(&mut v, Some(blind));
	settle(&mut v);
	// The round-start joker effects that are certain: Burglar trades the
	// discards for three hands, Chicot disables the boss. (The others
	// destroy or create cards at random and are left out.) A copy joker
	// repeats Burglar when it stands by it as the blind is selected, which
	// is how a player has them then; Chicot cannot be copied.
	for i in 0..v.areas.jokers.len() {
		if matches!(
			v.areas.jokers[i].kind,
			Kind::Joker(Joker::Burglar | Joker::Chicot)
		) {
			joker::calc_joker(&mut v, i, LifecycleCtx::SettingBlind {
				boss: blind.is_boss(),
			});
		}
	}
	settle(&mut v);
	if v.areas
		.jokers
		.iter()
		.any(|c| c.kind == Kind::Joker(Joker::Burglar) && !c.core.debuff)
	{
		v.round.hands_left += 3.0
			* num::float(
				v.areas
					.jokers
					.iter()
					.filter(|c| is_copy_joker(c.kind) && !c.core.debuff)
					.count(),
			);
	}
	let n = num::trunc(v.areas.hand.limit.limit.max(0.0)).min(v.areas.deck.len());
	let top = v.areas.deck.len() - n;
	for mut c in v.areas.deck.drain(top..).rev() {
		c.core.face_down = false;
		v.areas.hand.cards.push(c);
	}
	canonicalize_equivalent_preview_ties(&mut v.areas.hand);
	canonicalize_inert_stone_preview(&mut v,latent_sensitive);
	v
}

fn finish_virtual_round(mut v: Game, seed: u64) -> Vec<Game> {
	// A preview is one number for the player: it must hold for every order of
	// a tie the player cannot resolve, so a sampled order does not do here.
	let hand = &v.areas.hand.cards;
	v.areas.hypothetical_sort_error |= hand.iter().enumerate().any(|(i, c)| {
		hand[..i].iter().any(|x| {
			crate::belief::public_face(c) == crate::belief::public_face(x)
				&& !(c.hypothetical_origin_valid && x.hypothetical_origin_valid)
		})
	});
	v.areas.sort_public_hand();
	if v.blind.active(BlindKind::FinalHeart) {
		return heart_worlds(v);
	}
	round::drawn_to_hand(&mut v);
	place_copies(&mut v);
	if v.blind.active(BlindKind::FinalLeaf) {
		return leaf_worlds(v, seed);
	}
	vec![v]
}

/// The one unresolved, non-Stone, two-card comparator tie, if present.
/// More than two orders are deliberately still unavailable. Equal scoring
/// classes have already been resolved by `canonicalize_equivalent_preview_ties`.
fn unresolved_preview_pair(hand: &Hand) -> Option<(usize, usize)> {
	if hand.cards.iter().all(|c| c.hypothetical_origin_valid) {
		return None;
	}
	let mut pair = None;
	for (i, c) in hand.cards.iter().enumerate() {
		for (j, other) in hand.cards[..i].iter().enumerate() {
			if crate::belief::public_face(c) == crate::belief::public_face(other)
				&& (!c.hypothetical_origin_valid || !other.hypothetical_origin_valid)
			{
				if pair.is_some() || c.is_stone() {
					return None;
				}
				pair = Some((j, i));
			}
		}
	}
	pair
}

/// Realize a comparator order on the virtual copy only. Its canonical
/// physical IDs remain unchanged (Hook/Bell and scoring RNG are unchanged).
/// Synthetic keys only select one of the two relative orders, not a posterior
/// assignment of the physical cards' original suits.
fn impose_preview_pair_order(hand: &mut Hand, (i, j): (usize, usize), reverse: bool) {
	let mut keys = [hand.cards[i].unique_val(), hand.cards[j].unique_val()];
	if keys[0] < keys[1] {
		keys.swap(0, 1);
	}
	if reverse {
		keys.swap(0, 1);
	}
	for (at, key) in [i, j].into_iter().zip(keys) {
		let c = &mut hand.cards[at];
		c.orig_suit = c.suit;
		c.hypothetical_ui_key = Some(key);
		c.hypothetical_origin_valid = true;
	}
}

/// A numeric preview may use a representative virtual world only after
/// both possible comparator orders give exactly the same per-seed best
/// score, clear and metadata. No probability is assigned to either order.
/// This does not certify a particular action or order, and must not feed
/// actual gameplay/terminal worlds. Whole-round typed constraints and the
/// Heart/Leaf's additional chance branches remain fail-closed here.
pub(super) fn certified_preview_worlds(
	v: Game, blind: BlindKind, seed: u64, scratch: &mut Scratch,
) -> Option<Vec<Game>> {
	let mut v = prepare_virtual_round(v, blind, seed);
	if !v.hypothetical_sort_error()
		&& !matches!(blind,
			BlindKind::Eye | BlindKind::Mouth | BlindKind::FinalHeart | BlindKind::FinalLeaf)
		&& let Some(pair) = unresolved_preview_pair(&v.areas.hand)
	{
		let mut alternate = v.clone();
		impose_preview_pair_order(&mut v.areas.hand, pair, false);
		impose_preview_pair_order(&mut alternate.areas.hand, pair, true);
		let first = finish_virtual_round(v, seed);
		let second = finish_virtual_round(alternate, seed);
		let measure = |worlds: &[Game], scratch: &mut Scratch| {
			let [w] = worlds else { return None; };
			if w.hypothetical_sort_error() {
				return None;
			}
			let plays = rank_plays(w);
			let digest = hand_digest(&w.areas, &w.blind, &w.hands);
			let (best, clear) = score_worlds(scratch, worlds, &plays, digest, 1.0)?;
			let debuffed = w.areas.jokers.iter().filter(|c| c.core.debuff).count();
			Some((best, clear, w.round.hands_left, w.blind.chips, w.blind.disabled, debuffed))
		};
		let a = measure(&first, scratch)?;
		let b = measure(&second, scratch)?;
		// With the same best score and metadata, any item's round-share
		// clear/ratio comparison is also invariant. Never average the pair.
		return (a == b).then_some(first);
	}
	let worlds = finish_virtual_round(v, seed);
	(!worlds.iter().any(Game::hypothetical_sort_error)).then_some(worlds)
}

/// The first of the [`virtual_worlds`] of `v`: the only one, except against
/// The Crimson Heart and for a Verdant Leaf sale with a random outcome.
///
/// # Panics
///
/// Never: there is at least one world.
#[must_use]
pub fn virtual_round(v: Game, blind: BlindKind, seed: u64) -> Game {
	virtual_worlds(v, blind, seed).swap_remove(0)
}

/// The dealt round `v` against The Crimson Heart, once for each joker its
/// draw can disable. Sampling the target instead would compare builds with
/// rows of different lengths under unrelated targets, and a harmless joker
/// bought could look like a loss. The player sees the target before playing,
/// so each world has its own best play and copy-joker order.
///
/// The target of the first hand stands for the whole round (the usual
/// first-hand times hands-left approximation): the Heart really picks again
/// after each play, never the same joker twice in a row if there is another.
fn heart_worlds(mut v: Game) -> Vec<Game> {
	let targets = round::heart_targets(&mut v);
	v.blind.prepped = false;
	let world = |target: Option<usize>| {
		let mut w = v.clone();
		if let Some(i) = target {
			flow::set_debuff_joker(&mut w, i, true);
		}
		// What losing the joker does before the hand is played: Stuntman's
		// cards are drawn back.
		event::begin_action(&mut w.rng, &mut w.events);
		event::run_queue(&mut w);
		place_copies(&mut w);
		w
	};
	if targets.is_empty() {
		// No joker is owned, or every one has perished: nothing to disable.
		return vec![world(None)];
	}
	targets.into_iter().map(|i| world(Some(i))).collect()
}

/// The dealt round `v` against The Verdant Leaf, which selling one joker
/// before playing disables: the equally likely outcomes of the choice (no
/// sale, or one legal sale) with the best expected score on the visible hand.
/// The choice is made before any luck is known: a random sale outcome is
/// averaged, and scoring luck is averaged over scenarios that every choice
/// shares and that are not the one the capacity is then measured in.
///
/// Each sampled first hand is a separate projected round that sells at most
/// once, before its first play; first-hand times hands-left does not allow
/// choosing again within the round. The capacity's own best play and the
/// copy jokers' order still see the one scoring scenario they are measured
/// in, as against every blind. This is not a long-term sale/economy policy.
fn leaf_worlds(v: Game, seed: u64) -> Vec<Game> {
	let alts: [PseudoRandom; PREVIEW_SAMPLES] =
		array::from_fn(|i| PseudoRandom::new_untraced(&format!("BL{seed:X}~{i}")));
	let mut scratch = Scratch::default();
	let mut expected = |worlds: &[Game]| {
		let mut total = 0.0;
		for w in worlds {
			total += expected_best_play(&mut scratch, w, &alts)?;
		}
		Some(total / num::float(worlds.len()))
	};
	let unavailable = |mut v: Game| {
		v.areas.hypothetical_sort_error = true;
		vec![v]
	};
	let Some(mut best) = expected(slice::from_ref(&v)) else { return unavailable(v); };
	let mut chosen = None;
	for i in 0..v.areas.jokers.len() {
		if v.check(Action::SellJoker(num::byte(i))).is_err() {
			continue;
		}
		let sold = sale_worlds(&v, i);
		let Some(score) = expected(&sold) else { return unavailable(v); };
		if score > best {
			best = score;
			chosen = Some(sold);
		}
	}
	chosen.unwrap_or_else(|| vec![v])
}

/// The equally likely outcomes of legally selling the joker at `i`: one for
/// each joker a ready Invisible Joker can duplicate, else a single one.
fn sale_worlds(v: &Game, i: usize) -> Vec<Game> {
	let sell = |mut w: Game| {
		w.step(Action::SellJoker(num::byte(i)))
			.expect("the sale was checked");
		place_copies(&mut w);
		w
	};
	let targets = joker::invisible_targets(&v.areas, i);
	if targets.is_empty() {
		return vec![sell(v.clone())];
	}
	targets
		.into_iter()
		.map(|t| {
			let mut w = v.clone();
			actions::preview_invisible_sale(&mut w, num::byte(i), t)
				.expect("sale and copy target were checked");
			place_copies(&mut w);
			w
		})
		.collect()
}

/// The best expected score of a play of the hand of `v`, over the plays
/// [`best_play`] tries: a play whose score depends on luck is averaged over
/// `alts`, any other is simulated once.
fn expected_best_play(scratch: &mut Scratch, v: &Game, alts: &[PseudoRandom]) -> Option<f64> {
	if v.hypothetical_sort_error() { return None; }
	let mut best=0.0_f64;
	for m in rank_plays(v) {
		let first_copy = scratch.trial(v, &alts[0]);
		let first = preview_in(first_copy, m);
		if first_copy.hypothetical_sort_error() { return None; }
		let Some(first) = first else { continue; };
		let mut total=first.score;
		if first.chance {
			for alt in &alts[1..] {
				let copy = scratch.trial(v, alt);
				let outcome = preview_in(copy, m);
				if copy.hypothetical_sort_error() { return None; }
				total += outcome?.score;
			}
			total /= num::float(alts.len());
		}
		best=best.max(total);
	}
	Some(best)
}

/// Outer None is unsupported; inner None is illegal.
fn score_checked(copy: &mut Game, m: CardMask) -> Option<Option<f64>> {
	if copy.hypothetical_sort_error() { return None; }
	let score = copy.preview_play(m).ok();
	(!copy.hypothetical_sort_error()).then_some(score)
}

/// Whether `kind` is a copy joker (Blueprint or Brainstorm).
fn is_copy_joker(kind: Kind) -> bool {
	matches!(kind, Kind::Joker(Joker::Blueprint | Joker::Brainstorm))
}

/// Moves the copy jokers of a dealt round to where its hand scores most (a
/// player arranges them before playing; in the canonical order alone they
/// would copy a neighbour picked by a hash): Brainstorm gets the best joker
/// to lead the row (and stays put or goes last), then each Blueprint the
/// best joker to stand before, each tried on the hand's two best plays.
/// Face-down jokers stay as dealt (their order is hidden).
fn place_copies(v: &mut Game) {
	if place_copies_checked(v).is_none() {
		v.areas.hypothetical_sort_error = true;
	}
}

fn place_copies_checked(v: &mut Game) -> Option<()> {
	if !v.areas.jokers.iter().any(|c| is_copy_joker(c.kind))
		|| v.areas.jokers.len() < 2
		|| face_down_jokers(&v.areas)
	{
		return Some(());
	}
	let mut scratch = Scratch::default();
	let mut plays = Vec::new();
	for m in rank_plays(v) {
		if let Some(score) = score_checked(scratch.trial(v, &v.rng), m)? {
			plays.push((score, m));
		}
	}
	plays.sort_by(|(a, _), (b, _)| b.total_cmp(a));
	plays.truncate(2);
	// Ids name the jokers while they move; the game breaks ties by id, so a row is scored (and left) renumbered.
	let ids: Vec<(u32, Kind)> = v.areas.jokers.iter().map(|c| (c.core.id, c.kind)).collect();
	let score = |scratch: &mut Scratch, v: &Game, row: &[Card]| {
		let mut best = 0.0_f64;
		for &(_, m) in &plays {
			let copy = scratch.trial(v, &v.rng);
			copy.areas.jokers.clone_from_slice(row);
			renumber(&mut copy.areas.jokers, TRIAL_JOKER_IDS);
			if let Some(score) = score_checked(copy, m)? {
				best = best.max(score);
			}
		}
		Some(best)
	};
	let pos = |row: &[Card], id: u32| {
		areas::position_of(row, id).expect("every order holds the same jokers")
	};
	let mut best = score(&mut scratch, v, &v.areas.jokers)?;
	let mut keep = |row: &[Card], v: &mut Game| {
		let s = score(&mut scratch, v, row)?;
		if s > best {
			best = s;
			v.areas.jokers.clone_from_slice(row);
		}
		Some(())
	};
	// The row being tried, refreshed from the current one each time.
	let mut row: Vec<Card> = Vec::with_capacity(v.areas.jokers.len());
	if ids
		.iter()
		.any(|&(_, kind)| kind == Kind::Joker(Joker::Brainstorm))
	{
		for &(t, k) in &ids {
			if !is_copy_joker(k) {
				// Its own slot matters too: a copied multiplier is worth most at the end of the row.
				for last in [false, true] {
					row.clone_from(&v.areas.jokers);
					let c = row.remove(pos(&row, t));
					row.insert(0, c);
					if last {
						let i = row
							.iter()
							.position(|c| c.kind == Kind::Joker(Joker::Brainstorm))
							.expect("this branch runs only when a Brainstorm is owned");
						let c = row.remove(i);
						row.push(c);
					}
					keep(&row, v)?;
				}
			}
		}
	}
	let blueprints = ids
		.iter()
		.filter(|&&(_, kind)| kind == Kind::Joker(Joker::Blueprint));
	for &(b, _) in blueprints {
		let targets = ids.iter().filter(|&&(id, _)| id != b);
		for &(t, _) in targets {
			row.clone_from(&v.areas.jokers);
			let c = row.remove(pos(&row, b));
			let at = pos(&row, t);
			row.insert(at, c);
			keep(&row, v)?;
		}
	}
	renumber(&mut v.areas.jokers, PREVIEW_JOKER_IDS);
	Some(())
}

fn rank_plays(v: &Game) -> Vec<CardMask> {
	let flags = v.areas.eval_flags();
	let nh = shown_hand(&v.areas.hand.cards).len();
	let Some(forced) = actions::forced_mask(&v.areas.hand.cards) else {
		return Vec::new();
	};
	// The Psychic scores any play of fewer than five cards 0 (skipped, unless
	// the hand has fewer than five).
	let min = if v.blind.active(BlindKind::Psychic) && nh >= 5 {
		5
	} else {
		1
	};
	let mut plays = Vec::new();
	CardMask::for_each_subset(nh, Hand::HIGHLIGHT_LIMIT, |m| {
		if m.contains_all(forced) && m.fits(nh) && m.len() >= min {
			plays.push(rough_score(&v.areas, &v.blind, &v.hands, m, flags));
		}
	});
	let mut out = shortlist(plays, PREVIEW_PLAYS);
	for m in kicker_plays(&v.areas, &out, nh) {
		if !out.contains(&m) && v.check(Action::Play(m)).is_ok() {
			out.push(m);
		}
	}
	out
}

fn best_of(scratch: &mut Scratch, v: &Game, plays: &[CardMask]) -> Option<f64> {
	if v.hypothetical_sort_error() { return None; }
	let mut best=0.0_f64;
	for &m in plays {
		if let Some(score) = score_checked(scratch.trial(v, &v.rng), m)? {
			best = best.max(score);
		}
	}
	Some(best)
}

/// The mean best score of equally likely `worlds`, and the fraction of them
/// that clear the blind with it when a hand of the round is worth `share` of
/// its best play. `plays` are the plays ranked for the hand with `digest`,
/// ranked anew for a world where the hand differs.
pub(super) fn score_worlds(
	scratch: &mut Scratch, worlds: &[Game], plays: &[CardMask], digest: u64, share: f64,
) -> Option<(f64, f64)> {
	// `Capacity` factors a single hands/target and round-share scalar out
	// of the expected score. Fail qualification rather than silently choose
	// one world's scalar if the public outcome distribution differs there.
	let first = worlds.first()?;
	if !worlds.iter().all(|w| !w.hypothetical_sort_error()
		&& w.round.hands_left == first.round.hands_left
		&& w.blind.chips == first.blind.chips && w.blind.disabled == first.blind.disabled) {
		return None;
	}
	let (mut total, mut clear) = (0.0, 0usize);
	for w in worlds {
		let best = if hand_digest(&w.areas, &w.blind, &w.hands) == digest {
			best_of(scratch, w, plays)?
		} else {
			best_of(scratch, w, &rank_plays(w))?
		};
		total += best;
		clear += usize::from(w.round.hands_left * best * share >= w.blind.chips);
	}
	let n = num::float(worlds.len());
	Some((total / n, num::float(clear) / n))
}

/// The best score of the hand of `v` over the plays a build preview tries
/// (the [`PREVIEW_PLAYS`] best by a joker-free estimate, plus the kicker plays
/// Blackboard and Raised Fist ask for), each on a copy with the RNG of `v`;
/// 0 if none can be played; NaN if a trial cannot be publicly resolved.
#[must_use]
pub fn best_play(v: &Game) -> f64 {
	best_of(&mut Scratch::default(), v, &rank_plays(v)).unwrap_or(f64::NAN)
}

/// The capacity of the build of `g` against `blind`, over a
/// hand per seed, dealt in its [`virtual_worlds`].
#[must_use]
pub fn capacity(g: &Game, blind: BlindKind, seeds: &[u64]) -> Capacity {
	capacity_samples(g, blind, seeds).0
}

pub(super) fn capacity_samples(
	g: &Game, blind: BlindKind, seeds: &[u64],
) -> (Capacity, Vec<Sample>) {
	let (mut hands, mut chips) = (0.0, 0.0);
	// The Eye and The Mouth are previewed on whole rounds of the sampled hands,
	// which are kept; otherwise one copy of the game is refreshed for each.
	let whole_rounds = matches!(blind, BlindKind::Eye | BlindKind::Mouth);
	let mut samples = Vec::with_capacity(seeds.len());
	let mut rounds = Vec::with_capacity(if whole_rounds { seeds.len() } else { 0 });
	let mut spare: Option<Game> = None;
	let mut scratch = Scratch::default();
	let mut previous_metadata = None;
	for &s in seeds {
		let copy = if let Some(mut v) = spare.take() {
			v.clone_from(g);
			v
		} else {
			g.clone()
		};
		let Some(mut worlds) = certified_preview_worlds(copy, blind, s, &mut scratch) else {
			return (Capacity::unavailable(), Vec::new());
		};
		let v = &worlds[0];
		hands = v.round.hands_left;
		chips = v.blind.chips;
		if matches!(blind, BlindKind::FinalHeart | BlindKind::FinalLeaf) {
			let metadata = (hands, chips);
			if previous_metadata.is_some_and(|old| old != metadata) {
				return (Capacity::unavailable(), Vec::new());
			}
			previous_metadata = Some(metadata);
		}
		let plays = rank_plays(v);
		let digest = hand_digest(&v.areas, &v.blind, &v.hands);
		let Some((best, clear)) = score_worlds(&mut scratch, &worlds, &plays, digest, 1.0) else {
			return (Capacity::unavailable(), Vec::new());
		};
		samples.push(Sample {
			best,
			clear,
			plays,
			digest,
		});
		if whole_rounds {
			rounds.append(&mut worlds);
		} else {
			spare = worlds.pop();
		}
	}
	let n = num::float(seeds.len().max(1));
	let per_round = num::trunc(hands.max(1.0));
	if !(whole_rounds && per_round > 1 && seeds.len() > 1 && !rounds[0].blind.disabled) {
		return (
			Capacity {
				available: true,
				mean: samples.iter().map(|s| s.best).sum::<f64>() / n,
				hands,
				chips,
				p_clear: samples.iter().map(|s| s.clear).sum::<f64>() / n,
			},
			samples,
		);
	}
	// Against The Eye and The Mouth a hand is not worth its best play: the
	// sampled hands are played as rounds of the round's own number of hands
	// (dealt again from the first when it has more hands than were sampled),
	// and a round clears or not as a whole.
	let n_sampled = rounds.len();
	let mut deals = rounds;
	for i in n_sampled..per_round {
		let again = deals[i % n_sampled].clone();
		deals.push(again);
	}
	let (mut total, mut played, mut clear, mut n_rounds) = (0.0, 0usize, 0usize, 0usize);
	for round in deals.chunks_mut(per_round) {
		let sum = if blind == BlindKind::Eye {
			eye_round(&mut scratch, round)
		} else {
			mouth_round(&mut scratch, round)
		};
		let Some(sum) = sum else { return (Capacity::unavailable(), Vec::new()); };
		total += sum;
		played += round.len();
		n_rounds += 1;
		clear += usize::from(sum * hands / num::float(round.len()) >= chips); // a short last round counts at full length
	}
	(
		Capacity {
			available: true,
			mean: total / num::float(played),
			hands,
			chips,
			p_clear: num::float(clear) / num::float(n_rounds),
		},
		samples,
	)
}

fn best_typed(scratch: &mut Scratch, v: &Game) -> Option<(f64, Option<HandType>)> {
	if v.hypothetical_sort_error() { return None; }
	let flags = v.areas.eval_flags();
	let mut best = (0.0, None);
	for m in rank_plays(v) {
		if let Some(s) = score_checked(scratch.trial(v, &v.rng), m)?
			&& s > best.0
		{
			best = (
				s,
				rough_score(&v.areas, &v.blind, &v.hands, m, flags)
					.core
					.map(|(hand, _)| hand),
			);
		}
	}
	Some(best)
}

/// The Eye: no hand type scores twice in a round, so each sampled hand
/// plays its best type that the earlier ones left. Returns the round's score.
fn eye_round(scratch: &mut Scratch, rounds: &mut [Game]) -> Option<f64> {
	let mut used = HandSet::default();
	let mut total = 0.0;
	for v in rounds {
		v.blind.eye_hands = used;
		let (s, t) = best_typed(scratch, v)?;
		if let Some(t) = t {
			used.insert(t);
		}
		total += s;
	}
	Some(total)
}

/// The Mouth: only the first hand's type scores all round. Each sampled
/// hand's best type is tried as that type on every hand; returns the best
/// round's score.
fn mouth_round(scratch: &mut Scratch, rounds: &mut [Game]) -> Option<f64> {
	let mut types = Vec::new();
	for v in rounds.iter() {
		if let Some(t) = best_typed(scratch, v)?.1 {
			types.push(t);
		}
	}
	types.sort_unstable();
	types.dedup();
	let mut best = 0.0;
	for t in types {
		let mut total = 0.0;
		for v in rounds.iter_mut() {
			v.blind.only_hand = Some(t);
			total += best_typed(scratch, v)?.0;
		}
		if total > best {
			best = total;
		}
	}
	Some(best)
}


#[cfg(test)]
mod invisible_sale_physical_tests {
	use super::*;
	use crate::data::Back;
	use crate::inject::Inject;
	use crate::Stake;
	use std::collections::BTreeMap;

	fn fixture(with_chicot: bool) -> Game {
		let mut g = Game::new_run("LEAFSALE", Back::Red, Stake::White);
		g.set_tracing(false);
		g.areas.limits.jokers.limit = 12.0;
		for (j, edition) in [
			(Joker::Invisible, None), (Joker::Campfire, Some(Edition::Negative)),
			(Joker::Blueprint, None), (Joker::TodoList, None),
			(Joker::Troubadour, None), (Joker::Burglar, None),
		] {
			g.inject(Inject::Joker { joker: j, edition, eternal: false });
		}
		if with_chicot { g.inject(Inject::joker(Joker::Chicot)); }
		g.areas.jokers[0].ability.invis_rounds = 2.0;
		g.run.ante = 8;
		g.blind_select.boss = BlindKind::FinalLeaf;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.blind_select.states[BlindSlot::Small] = BlindStatus::Skipped;
		g.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
		g.blind_select.states[BlindSlot::Boss] = BlindStatus::Select;
		g.step(Action::SelectBlind).unwrap();
		g
	}

	#[test]
	fn followed_equal_birth_twins_do_not_leak_private_tie_order() {
		use crate::card::Consumable;
		use crate::data::{Enhancement, Tarot};
		for back in [Back::Red, Back::Blue, Back::Abandoned] {
			let mut g = Game::new_run("PUBTWINS", back, Stake::White);
			g.areas.deck.truncate(1);
			let twin = g.areas.deck[0];
			g.areas.record = Some(std::sync::Arc::new(history::Record::start(&mut g.areas)));
			g.inject(Inject::Card { suit: twin.suit, rank: twin.rank, enhancement: Enhancement::Base,
				edition: None, seal: None });
			g.areas.deck[0].orig_suit = twin.orig_suit;
			g.inject(Inject::joker(Joker::HangingChad));
			g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Empress), edition: None });
			g.step_observed("select".parse().unwrap()).unwrap();
			g.step_observed("use 0 1".parse().unwrap()).unwrap();
			assert!(history::certain(&g.areas), "fixture must exercise the fast path");
			assert_eq!(history::capacity_ambiguous_births(&g.areas).len(), 2);
			assert_eq!(g.areas.hand.cards.len(), 2);
			assert!(g.areas.hand.cards.iter().any(|c| c.enhancement == Enhancement::Mult));
			let mut twin_orders = g.clone();
			let a = &mut twin_orders.areas.hand.cards;
			let id = a[0].core.id;
			a[0].core.id = a[1].core.id;
			a[1].core.id = id;
			assert_ne!(g.to_dump(), twin_orders.to_dump());
			let unknown = capacity(&g, BlindKind::Small, &[1, 2]);
			let swapped = capacity(&twin_orders, BlindKind::Small, &[1, 2]);
			assert_eq!(unknown, swapped, "private birth mapping changed {back:?}");
			assert!(!unknown.available, "score depends on the unresolved comparator");
			let mut raw = g.clone();
			let mut raw_swapped = twin_orders.clone();
			raw.areas.record = None;
			raw_swapped.areas.record = None;
			assert_ne!(capacity(&raw, BlindKind::Small, &[1, 2]),
				capacity(&raw_swapped, BlindKind::Small, &[1, 2]), "physical-only control");
			// Without the retrigger, both comparator orders agree and can be
			// qualified. Test actual cold and warm cache outputs, not just keys.
			for game in [&mut g, &mut twin_orders] {
				game.areas.jokers.clear();
				game.flow.phase = Phase::BlindSelect;
				game.blind_select.boss = BlindKind::Water;
			}
			let mut cache = Vec::new();
			let mut other = Vec::new();
			let cold = super::super::items::build_preview(&g, &mut cache).expect("invariant preview").clone();
			let swapped_cold = super::super::items::build_preview(&twin_orders, &mut other)
				.expect("same invariant preview");
			let warm = super::super::items::build_preview(&twin_orders, &mut cache)
				.expect("same warm preview");
			assert_eq!(&cold, swapped_cold);
			assert_eq!(&cold, warm);

		}
	}

	#[test]
	fn unsupported_score_world_cannot_be_a_zero_or_partial_average() {
		let mut g = Game::new_run("BADWORLDS", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		let mut blocked = g.clone();
		blocked.areas.hypothetical_sort_error = true;
		let plays = rank_plays(&g);
		let digest = hand_digest(&g.areas, &g.blind, &g.hands);
		assert!(score_worlds(&mut Scratch::default(), &[g,blocked], &plays, digest, 1.0).is_none());
	}

	#[test]
	fn natural_suit_conversion_equal_copies_keep_capacity_available() {
		let mut g = Game::new_run("PB34", Back::Red, Stake::White);
		for a in ["skip", "pick 2 96", "pick 3 131"] {
			g.step(a.parse().expect("public action")).expect("legal actual PB34");
		}
		assert_eq!(g.flow.phase, Phase::BlindSelect);
		let before = g.to_dump();
		let mut changed = g.clone();
		// Swap only hidden original suits of visibly equal copies.
		for i in 0..changed.areas.deck.len() {
			if let Some(j) = (i + 1..changed.areas.deck.len()).find(|&j| {
				crate::card::CardFace::of(&changed.areas.deck[i]) == crate::card::CardFace::of(&changed.areas.deck[j])
			}) {
				let origin = changed.areas.deck[i].orig_suit;
				changed.areas.deck[i].orig_suit = changed.areas.deck[j].orig_suit;
				changed.areas.deck[j].orig_suit = origin;
			}
		}
		assert_ne!(changed.to_dump(), before);
		for blind in [BlindKind::Small, BlindKind::Manacle, BlindKind::Hook, BlindKind::FinalBell] {
			let a = capacity(&g, blind, &[1, 2, 3, 4]);
			let b = capacity(&changed, blind, &[1, 2, 3, 4]);
			assert!(a.available && b.available, "PB34 {blind:?}");
			assert_eq!(a, b);
		}
		let mut cache = Vec::new();
		assert!(super::super::items::build_preview(&g, &mut cache).is_some());
		assert_eq!(g.to_dump(), before, "preview must not mutate actual identity");
	}

	#[test]
	fn only_complete_scoring_equivalence_can_resolve_virtual_ties() {
		use crate::card::PlayingCard;
		use crate::data::{Enhancement, Rank, Suit};
		let mut a = PlayingCard::new(1, Suit::Hearts, Rank::King);
		a.orig_suit = Suit::Clubs;
		let b = PlayingCard::new(2, Suit::Hearts, Rank::King);
		let mut hand = Game::new_run("EQPREV", Back::Red, Stake::White).areas.hand;
		hand.cards = vec![a, b];
		canonicalize_equivalent_preview_ties(&mut hand);
		assert!(hand.cards.iter().all(|c| c.hypothetical_origin_valid));
		for kind in 0..5 {
			let mut different = b;
			match kind {
				0 => different.enhancement = Enhancement::Steel,
				1 => different.core.debuff = true,
				2 => different.played_this_ante = true,
				3 => different.core.edition = Some(Edition::Foil),
				_ => { a.enhancement = Enhancement::Stone; different.enhancement = Enhancement::Stone; },
			}
			hand.cards = vec![a, different];
			canonicalize_equivalent_preview_ties(&mut hand);
			assert!(hand.cards.iter().all(|c| !c.hypothetical_origin_valid), "negative class {kind}");
		}
	}

	#[test]
	fn inert_stone_preview_quotient_requires_complete_scoring_equivalence() {
		use crate::card::PlayingCard;
		use crate::data::{Enhancement,Rank,Suit};
		let mut g = Game::new_run("STONEEQ",Back::Red,Stake::White);
		let mut a=PlayingCard::new(1,Suit::Hearts,Rank::Ace);
		let mut b=PlayingCard::new(2,Suit::Clubs,Rank::King);
		a.enhancement=Enhancement::Stone;
		b.enhancement=Enhancement::Stone;
		g.areas.hand.cards=vec![a,b];
		let mut exact=g.clone();
		canonicalize_inert_stone_preview(&mut exact,false);
		assert!(exact.areas.hand.cards.iter().all(|c|c.hypothetical_origin_valid));
		assert!(exact.hypothetical_rng_order_reasons().1);
		let mut private=g.clone();
		private.areas.hand.cards[0].core.id=200;
		private.areas.hand.cards[1].core.id=100;
		canonicalize_inert_stone_preview(&mut private,false);
		assert_eq!(exact.areas.hand.cards.iter().map(|c|c.hypothetical_ui_key).collect::<Vec<_>>(),
			private.areas.hand.cards.iter().map(|c|c.hypothetical_ui_key).collect::<Vec<_>>());
		for kind in 0..5 {
			let mut other=g.clone();
			let c=&mut other.areas.hand.cards[1];
			match kind {
				0 => c.core.edition=Some(Edition::Polychrome),
				1 => c.played_this_ante=true,
				2 => c.core.debuff=true,
				3 => c.forced=Forced::Flagged,
				_ => {},
			}
			canonicalize_inert_stone_preview(&mut other,kind==4);
			assert!(other.areas.hand.cards.iter().all(|c|!c.hypothetical_origin_valid));
		}
	}

	#[test]
	fn unsupported_virtual_sort_withholds_entire_capacity() {
		let mut g = Game::new_run("SORTPREV", Back::Red, Stake::White);
		// Synthetic diagnostic: same displayed pips, unequal scoring state,
		// uncertain origin. The preview must not average unresolved ties.
		let card = g.areas.deck[0];
		for (i, c) in g.areas.deck.iter_mut().enumerate() {
			c.rank = card.rank;
			c.suit = card.suit;
			c.enhancement = if i % 2 == 0 { crate::data::Enhancement::Steel } else { crate::data::Enhancement::Base };
		}
		// Staged cards: no birth of them is public.
		g.reset_public_target_history();
		assert!(virtual_worlds(g.clone(), BlindKind::Small, 1)
			.iter().all(Game::hypothetical_sort_error));
		let (capacity, samples) = capacity_samples(&g, BlindKind::Small, &[1, 2]);
		assert!(!capacity.available && samples.is_empty());
		assert!(super::super::items::build_preview(&g, &mut Vec::new()).is_none());
	}

    #[test]
    fn archived_compound_root_preview_recovers_exact_visible_acquisition_order() {
        use std::hash::{Hash,Hasher};
        use crate::data::{Rank,Suit};
        use crate::card::CardFace;
        use super::super::digest::{SipHasher13,blinds_done};
        let mut g=Game::new_run("XLBMIL7A",Back::Abandoned,Stake::Gold);
        let tape="skip;pick 1 2;pick 2 0;skip;select;move_hand 4 5;move_hand 3 5;move_hand 2 5;
play 188;use 0 4;discard 248;move_hand 6 7;move_hand 5 7;move_hand 0 7;move_hand 1 7;play 248;
discard 241;move_hand 5 7;move_hand 4 7;move_hand 0 7;play 241;cash_out;redeem 0;open 0;
pick 0 0;open 0;pick 1 0;buy 1;end_shop;select;discard 128;discard 107;
move_hand 2 6;move_hand 0 6;play 240;move_hand 3 7;move_hand 3 7;move_hand 3 7;move_hand 3 7;play 248;
cash_out;open 1;pick 1 0;buy 0;sell_joker 1;end_shop;select;discard 128;
move_hand 2 4;play 124;discard 248;move_hand 1 2;move_hand 6 7;move_hand 5 7;play 230;cash_out;
reroll;open 1;pick 0 0;open 0;pick 0 1;buy 1;reroll;buy 1;
buy 0;end_shop;select;move_joker 1 0;move_joker 4 2;move_hand 3 7;move_hand 5 7;move_hand 4 7;
play 240;move_hand 5 7;move_hand 5 7;move_hand 4 7;play 240;move_hand 4 7;move_hand 4 7;move_hand 0 7;
move_hand 0 7;play 248;cash_out;open 0;pick 1 1;open 0;sell_joker 4;pick 1 0;
buy 1;redeem 0;end_shop;select;discard 128;move_hand 3 6;move_hand 3 6;move_hand 0 6;
play 120;play 24;move_joker 3 1;move_hand 5 7;move_hand 4 7;move_hand 4 7;play 248;cash_out;
open 0;pick 1 0;open 0;pick 2 0;end_shop;select;discard 64;move_hand 6 7;
move_hand 2 7;play 236;move_hand 3 7;move_hand 4 7;play 224;sell_joker 2;play 128;cash_out;
open 1;pick 0 0;open 0;pick 1 0;reroll;end_shop;select;move_hand 3 7;
move_hand 5 7;move_hand 2 7;move_hand 2 7;play 248;move_hand 4 7;move_hand 5 7;move_hand 1 7;move_hand 3 7;
play 248;move_hand 6 7;move_hand 0 7;play 248;move_joker 2 0;move_hand 2 7;move_hand 3 7;move_hand 4 7;
move_hand 0 7;play 248;cash_out;open 1;pick 3 0;sell_joker 2;pick 1 0;sell_joker 4;
open 0;pick 2 0;redeem 0;reroll;buy 1;sell_joker 2;end_shop;select;
move_hand 5 6;move_hand 4 6;play 124;move_hand 4 6;move_hand 2 6;move_hand 2 6;play 120;move_joker 1 0;
move_joker 2 1;move_joker 3 2;discard 108;move_joker 2 0;move_joker 3 2;discard 120;move_joker 2 0;move_hand 0 5;
move_hand 2 5;move_hand 1 5;play 62;cash_out;open 1;pick 2 0;open 0;pick 2 0;
reroll;sell_joker 4;buy 0;end_shop;select;move_hand 2 6;move_hand 2 6;move_hand 3 6;
move_hand 1 6;play 124;move_joker 3 0;move_joker 4 1;move_joker 3 2;move_hand 2 6;play 124;cash_out;
open 1;sell_joker 0;pick 0 0;buy 0;open 0;pick 3 0;end_shop;select;
move_joker 3 0;move_joker 2 1;move_joker 4 2;move_joker 4 3;move_hand 5 7;play 232;move_joker 4 1;move_joker 3 2;
move_joker 4 3;sell_joker 4;move_hand 6 7;move_hand 2 7;move_hand 0 7;play 248;discard 232;move_hand 6 7;
play 216;cash_out;redeem 0;reroll;open 1;skip_pack;open 0;pick 0 0;
reroll;buy 0;buy 0;end_shop;select;move_joker 1 0;move_joker 4 1;move_joker 5 3;
use 0 1;move_hand 5 6;move_hand 4 6;move_hand 2 6;move_hand 1 6;play 124;move_hand 4 5;move_hand 3 5;
move_hand 2 5;move_hand 1 5;play 62;cash_out;open 0;move_joker 5 3;move_joker 5 4;pick 1 0;
open 0;pick 2 0;buy 1;reroll;move_joker 2 1;move_joker 5 2;move_joker 5 3;end_shop;
select;move_hand 4 5;move_hand 2 6;move_hand 2 6;play 124;discard 124;move_joker 1 0;discard 108;
move_joker 1 0;move_joker 5 4;discard 114;move_joker 1 0;move_joker 4 1;move_joker 3 2;move_joker 4 3;move_joker 5 4;
move_hand 4 7;move_hand 5 7;move_hand 4 7;play 240;cash_out;reroll;sell_joker 5;buy 0;
move_joker 1 0;move_joker 4 1;move_joker 3 2;move_joker 5 3;open 1;pick 4 0;sell_joker 5;buy 0;
reroll;buy 0;use 1 0;open 0;pick 0 0;end_shop;select;move_hand 2 7;
move_hand 5 7;move_hand 2 7;move_hand 1 7;play 248;move_hand 4 7;move_hand 5 7;move_hand 1 7;move_hand 0 7;
play 248;move_joker 5 4;discard 217;move_joker 4 3;discard 114;move_hand 6 7;move_hand 5 6;move_hand 4 5;
move_hand 3 4;move_hand 2 3;move_hand 1 2;move_hand 0 1;use 0 3;move_hand 0 1;play 19;cash_out;
use 0 0;open 1;move_joker 1 0;move_joker 2 1;move_joker 4 3;move_joker 5 4;skip_pack;reroll;
redeem 0;reroll;open 0;pick 2 0;end_shop;select;move_hand 4 6;move_hand 2 6;
move_hand 3 6;move_hand 2 6;play 124;move_hand 2 4;move_hand 0 4;play 92;cash_out;sell_joker 0;
sell_joker 0;buy 1;use 0 0;reroll";
        for (i,line) in tape.split(';').map(str::trim).enumerate() {
            g.step_observed(line.parse::<Action>().expect("recorded root action")).unwrap_or_else(|e|panic!("{} {line} {e:?}",i+1));
        }
        let pips=(Suit::Hearts,Rank::Seven);
        let mut h=SipHasher13::new();
        (g.run.ante,g.run.round,blinds_done(g.blind_select.states),g.blind_select.boss).hash(&mut h);
        for l in &g.hands {l.played.to_bits().hash(&mut h);}
        let seeds: [u64;PREVIEW_HANDS]=array::from_fn(|k|rng::splitmix64(h.finish()^(num::index64(k)+1)));
        let boss=g.blind_select.boss;
        let next=g.blind_select.kind(g.blind_select.next_slot());
        let mut ties=0;
        for (blind,used) in [(boss,seeds.as_slice()),(next,&seeds[..super::super::items::PREVIEW_ITEM_HANDS])] {
            let mut scores=Vec::new();
            for &seed in used {
                let worlds=virtual_worlds(g.clone(),blind,seed);
                assert_eq!(worlds.len(),1);
                let w=&worlds[0];assert!(!w.hypothetical_sort_error());
                let pair=w.areas.hand.cards.iter().filter(|c|CardFace::of(c).pips==Some(pips)).collect::<Vec<_>>();
                if pair.len()>1 {
                    ties+=1;
                    assert!(pair.iter().all(|c|c.hypothetical_origin_valid));
                    let ordinal=|c:&crate::card::PlayingCard|match c.seal {None=>0,Some(crate::data::Seal::Gold)=>1,Some(crate::data::Seal::Blue)=>2,_=>panic!("unexpected H7 seal")};
                    assert!(pair.windows(2).all(|pair|ordinal(pair[0])<ordinal(pair[1])));
                }
                scores.push(best_play(w));
            }
            let actual=capacity(&g,blind,used);
            assert!(actual.available);
            let direct=scores.iter().sum::<f64>()/scores.len() as f64;
            assert_eq!(actual.mean,direct);
        }
        assert!(ties>0,"recorded preview seeds must expose the repaired class");
        // The four already-spent compound receipt worlds must encode the
        // same exact present preview; compare the fixed packet values, not
        // the obsolete unavailable hash or future terminal outcomes.
        use crate::obs::ItemZone;
        let expected=[0.9982905_f32,2.7135832,1.0,1.0867146,2.9644444,1.0];
        let item_expected=[[-1.2877887,0.61333334,0.0,1.0],[-0.667371,1.1406667,1.0,1.0],[0.0,2.2233334,1.0,1.0],[0.0,2.2233334,1.0,1.0],[-0.6931222,1.1116667,1.0,1.0],[0.0,2.2233334,1.0,1.0]];
        for token in ["H8R8ZTXW","4ZDZ14RI","6BYGCMYN","87Y8ZYFL"] {
            let mut world=g.clone();world.resample_hidden(token).unwrap();
            let mut cache=Vec::new();let preview=super::super::items::build_preview(&world,&mut cache).expect("new exact build preview");
            assert!(preview.cap_next.available && preview.cap_boss.available);
            let boss=preview.cap_boss;let next=preview.cap_next;
            let values=[boss.log_ratio(),boss.ratio_feat(),boss.p_clear as f32,next.log_ratio(),next.ratio_feat(),next.p_clear as f32];
            assert!(values.iter().zip(expected).all(|(a,b)|(a-b).abs()<2e-6),"{values:?}");
            for (i,(zone,slot)) in (0..5).map(|i|(ItemZone::Joker,i)).chain([(ItemZone::ShopCard,0)]).enumerate() {
                let columns=preview.item_feats(&world,zone,slot).expect("qualified item").to_columns();
                assert!(columns.iter().zip(item_expected[i]).all(|(a,b)|(a-b).abs()<2e-6),"item {i}: {columns:?}");
            }
        }
    }


    #[test]
    fn natural_non_pillar_capacity_ignores_private_mark_birth_pairing() {
        use crate::balatro::load_starts;
        use crate::obs::ItemZone;
        use super::super::digest::{SipHasher13,blinds_done};
        use std::hash::{Hash,Hasher};
        let tape = r#"seed MBNTX4SD deck b_checkered stake 8
skip
select
discard 2 4 5 6 7
move_hand 1 2
move_hand 4 5
play 0 1 2 4 5
move_hand 1 2
move_hand 4 7
play 1 2 5 6 7
cash_out
buy 0
buy 0
open 0
skip_pack
open 0
pick 4
redeem 0
end_shop
select
discard 0 4 5 6 7
discard 5 6 7
move_hand 1 3
move_hand 1 3
move_hand 5 6
play 1 2 3 5 6
move_hand 6 7
play 1 2 3 6 7
cash_out
buy 1
end_shop
select
discard 4 5 6 7
move_hand 2 5
play 0 4 5 6 7
move_hand 0 5
move_hand 1 5
move_hand 1 5
play 0 2 3 4 5
discard 3 7
move_hand 3 7
play 0 1 2 6 7
cash_out
use 0
buy 0
open 1
pick 0
open 0
pick 0
use 0
use 0
move_joker 2 0
move_joker 3 2
move_joker 4 3
end_shop
select
move_hand 1 2
move_hand 3 6
move_hand 4 6
play 1 2 4 5 6
use 0
move_hand 3 4
move_hand 0 4
move_hand 1 4
play 1 2 3 4
cash_out
buy 1
open 1
pick 0
open 0
pick 1 0 3
reroll
reroll
sell_joker 4
buy 1
sell_joker 3
end_shop
select
move_joker 3 1
move_hand 6 7
move_hand 5 7
play 5 6 7
discard 4 6 7
move_hand 4 7
move_hand 3 7
play 5 6 7
cash_out
open 1
sell_cons 0
skip_pack
open 0
pick 2
end_shop
select
use 0
discard 5 7
discard 5 7
move_hand 3 4
move_hand 2 4
move_hand 0 5
play 1 2 3 4 5
cash_out
open 1
skip_pack
open 0
pick 0
buy 1
redeem 0
end_shop
select
sell_cons 1
use 0 6 7
discard 0 4 5
move_hand 2 5
move_hand 0 6
play 1 3 4 5 6
cash_out
open 1
pick 1
open 0
pick 1
buy 0
sell_joker 4
"#;
        let g=load_starts(tape,&[122]).unwrap().remove(0).game;
        assert_eq!(g.flow.phase,crate::game::Phase::Shop);
        let boss=g.blind_select.boss;
        let next=g.blind_select.kind(g.blind_select.next_slot());
        assert_ne!(boss,BlindKind::Pillar);
        assert_ne!(next,BlindKind::Pillar);
        let mut h=SipHasher13::new();
        (g.run.ante,g.run.round,blinds_done(g.blind_select.states),boss).hash(&mut h);
        for l in &g.hands {l.played.to_bits().hash(&mut h);}
        let seeds:[u64;PREVIEW_HANDS]=array::from_fn(|k|rng::splitmix64(h.finish()^(num::index64(k)+1)));
        let mut cache=Vec::new();
        let base=super::super::items::build_preview(&g,&mut cache).expect("available source");
        let (cap_boss,cap_next)=(base.cap_boss,base.cap_next);
        let items:Vec<_>=(0..g.areas.jokers.len()).map(|i|(ItemZone::Joker,i))
            .chain((0..g.areas.shop_jokers.len()).map(|i|(ItemZone::ShopCard,i)))
            .collect();
        let expected:Vec<_>=items.iter().map(|&(z,i)|base.item_feats(&g,z,i)).collect();
        // Compare mark-preserving versus normalized canonical route order on
        // the actual registered public seeds. Ignore the mark bit itself;
        // the changed quantity is which birth accompanies a sampled face.
        let pool=|source:&Game,seed:u64,preserve:bool| {
            let mut a=source.areas.clone();
            areas::resample_copy_history(&mut a,None,seed);
            pool_into_deck(&mut a,seed,preserve);
            a.deck.iter().map(|c|(crate::card::CardFace::of(c),c.orig_suit,
                c.hypothetical_ui_key.map(f64::to_bits),c.hypothetical_origin_valid))
                .collect::<Vec<_>>()
        };
        let mut old_differences=0;
        for token in ["TCLIIXN4", "7ZS5FEW1", "DUT8IGLK", "FRZQFIK9", "I5QRAB8L", "4RSM9WKV", "E399DFFT", "2TIWSLKQ"] {
            let mut world=g.clone();world.resample_hidden(token).unwrap();
            let before=world.to_dump();
            let mut cold=Vec::new();
            let observed=super::super::items::build_preview(&world,&mut cold).expect("available redraw");
            assert_eq!((observed.cap_boss,observed.cap_next),(cap_boss,cap_next),"{token}");
            for (j,&(z,i)) in items.iter().enumerate(){
                assert_eq!(observed.item_feats(&world,z,i),expected[j],"{token} item {i}");
            }
            let warm=super::super::items::build_preview(&world,&mut cache).unwrap();
            assert_eq!((warm.cap_boss,warm.cap_next),(cap_boss,cap_next));
            for &seed in &seeds {
                old_differences+=usize::from(pool(&world,seed,true)!=pool(&g,seed,true));
                assert_eq!(pool(&world,seed,false),pool(&g,seed,false),"{token} seed normalization");
            }
            assert_eq!(world.to_dump(),before);
            eprintln!("{token} certain {} vs {}",history::certain(&g.areas),history::certain(&world.areas));
        }
        let mut disabled=g.clone();
        disabled.inject(Inject::joker(Joker::Chicot));
        let cap=capacity(&disabled,BlindKind::Pillar,&seeds);
        assert!(cap.available);
        for token in ["TCLIIXN4","7ZS5FEW1","DUT8IGLK","FRZQFIK9","I5QRAB8L","4RSM9WKV","E399DFFT","2TIWSLKQ"] {
            let mut world=disabled.clone();world.resample_hidden(token).unwrap();
            assert_eq!(capacity(&world,BlindKind::Pillar,&seeds),cap,"disabled pillar {token}");
        }
        assert!(old_differences>0,"mark-correlated route order must vary before repair");
        eprintln!("old mark-preserving route differences {old_differences}; fixed capacity {cap_boss:?} {cap_next:?}");
    }

    #[test]
    fn pillar_capacity_preserves_actual_marks_and_disabling_removes_debuff() {
        let mut g=Game::new_run("CAPMARKS",Back::Red,Stake::White);
        g.blind_select.boss=BlindKind::Pillar;
        g.step(Action::SelectBlind).unwrap();
        g.blind.chips=1.0;
        g.step(Action::Play(CardMask::first(1))).unwrap();
        g.step(Action::CashOut).unwrap();
        assert!(g.areas.playing_cards().any(|c|c.played_this_ante));
        let before=g.to_dump();
        for seed in 1..=16 {
            let active=virtual_round(g.clone(),BlindKind::Pillar,seed);
            assert!(active.blind.active(BlindKind::Pillar));
            assert!(active.areas.playing_cards().any(|c|c.played_this_ante));
            assert!(active.areas.playing_cards().all(|c|c.core.debuff==c.played_this_ante));
            let non=virtual_round(g.clone(),BlindKind::Small,seed);
            assert!(non.areas.playing_cards().all(|c|!c.played_this_ante&&!c.mark_guessed));
        }
        assert_eq!(g.to_dump(),before);
        g.inject(Inject::joker(Joker::Chicot));
        for seed in 1..=16 {
            let disabled=virtual_round(g.clone(),BlindKind::Pillar,seed);
            assert!(disabled.blind.disabled);
            assert!(disabled.areas.playing_cards().all(|c|!c.core.debuff));
            assert!(disabled.areas.playing_cards().all(|c|!c.played_this_ante&&!c.mark_guessed));
        }
        // Perished Chicot cannot disable Pillar: marked cards stay debuffed.
        g.areas.jokers.last_mut().unwrap().ability.sticker=Some(crate::card::Sticker::Perishable{tally:0.0});
        for seed in 1..=16 {
            let active=virtual_round(g.clone(),BlindKind::Pillar,seed);
            assert!(active.blind.active(BlindKind::Pillar));
            assert!(active.areas.playing_cards().any(|c|c.played_this_ante));
            assert!(active.areas.playing_cards().all(|c|c.core.debuff==c.played_this_ante));
        }
        assert!(g.areas.playing_cards().any(|c|c.played_this_ante));
    }


	#[test]
	fn natural_checkered_mixed_pair_preview_uses_public_two_order_posterior() {
		use crate::data::{Enhancement, Rank, Suit};
		use crate::obs::ItemZone;
		let mut g = Game::new_run("NS00003", Back::Checkered, Stake::White);
		for code in [
			"select", "play 204", "play 173", "cash_out", "buy 0", "buy 0", "end_shop",
			"select", "use 0 0", "play 192", "play 214", "cash_out", "buy 0", "end_shop",
			"select", "play 61", "play 229", "cash_out", "buy 0", "buy 0", "end_shop",
			"select", "play 167", "cash_out", "buy 0", "end_shop", "select", "use 0 1",
			"play 124", "cash_out", "buy 0", "end_shop", "select", "use 0 0", "play 107",
			"cash_out", "buy 0", "end_shop",
		] {
			g.step_observed(code.parse().expect("observed action")).expect("legal natural NS00003");
		}
		assert_eq!((g.run.ante, g.run.round, g.flow.phase, g.blind_select.boss),
			(3, 6, Phase::BlindSelect, BlindKind::Water));
		let pair: Vec<_> = g.areas.deck.iter().enumerate()
			.filter(|(_, c)| c.suit == Suit::Hearts && c.rank == Rank::Ace).map(|(i, _)| i).collect();
		assert_eq!(pair.len(), 2);
		assert!(pair.iter().any(|&i| g.areas.deck[i].enhancement == Enhancement::Wild));
		assert!(pair.iter().any(|&i| g.areas.deck[i].enhancement == Enhancement::Base));
		let before = g.to_dump();
		let mut swapped = g.clone();
		let (i, j) = (pair[0], pair[1]);
		let orig = swapped.areas.deck[i].orig_suit;
		swapped.areas.deck[i].orig_suit = swapped.areas.deck[j].orig_suit;
		swapped.areas.deck[j].orig_suit = orig;
		assert_ne!(swapped.to_dump(), before);
        let pips = (Suit::Hearts, Rank::Ace);
        let slots = [i,j].map(|i|crate::card::CardFace::of(&g.areas.deck[i]));
        let mut witnessed=std::collections::BTreeSet::new();
        let mut paired_seeds=Vec::new();
        for seed in 1..=128 {
            let prepared=prepare_virtual_round(g.clone(),BlindKind::Water,seed);
            let cards=prepared.areas.hand.cards.iter().filter(|c|c.suit==pips.0 && c.rank==pips.1).collect::<Vec<_>>();
            if cards.len()!=2 {continue;}
            assert!(cards.iter().all(|c|c.hypothetical_origin_valid));
            let actual=slots.map(|slot|cards.iter().find(|c|crate::card::CardFace::of(c)==slot).unwrap().orig_suit);
            witnessed.insert(actual);
            paired_seeds.push(seed);
            let expected=finish_virtual_round(prepared,seed);
            assert!(!expected[0].hypothetical_sort_error());
            let a=capacity(&g,BlindKind::Water,&[seed]);
            let b=capacity(&swapped,BlindKind::Water,&[seed]);
            assert!(a.available);
            assert_eq!(a,b,"physical hidden origin swap cannot change public preview");
            assert_eq!(a.mean,best_play(&expected[0]),"scored public-world witness");
        }
        assert!(!paired_seeds.is_empty(),"fixture must sample pair together");
        assert_eq!(witnessed.len(),2,"both assignments must be realized");
		let mut cache_a = Vec::new();
		let mut cache_b = Vec::new();
		let pa = super::super::items::build_preview(&g, &mut cache_a).expect("NS00003 invariant numeric preview");
		let pb = super::super::items::build_preview(&swapped, &mut cache_b).expect("same public mixed pair");
		assert_eq!((pa.cap_next, pa.cap_boss),(pb.cap_next, pb.cap_boss));
		let mut known_items = 0;
		for i in 0..g.areas.jokers.len() {
			let a = pa.item_feats(&g, ItemZone::Joker, i);
			let b = pb.item_feats(&swapped, ItemZone::Joker, i);
			assert_eq!(a,b,"same public item delta {i}");
			known_items += usize::from(a.is_some());
		}
		assert!(known_items > 0);
		assert_eq!(g.to_dump(), before);
	}

	fn synthetic_mixed_pair() -> Game {
		use crate::data::{Enhancement, Rank, Suit};
		let mut g = Game::new_run("MIXPAIR", Back::Red, Stake::White);
		g.areas.deck.truncate(2);
		for (i, c) in g.areas.deck.iter_mut().enumerate() {
			c.rank = Rank::Queen;
			c.suit = Suit::Hearts;
			c.enhancement = if i == 0 { Enhancement::Glass } else { Enhancement::Base };
		}
		// These cards were staged, so no birth of them is public.
		g.reset_public_target_history();
		g.blind_select.boss = BlindKind::Water;
		g
	}

	#[test]
	fn mixed_pair_retrigger_must_not_average_unknown_order_or_item_delta() {
		use crate::card::AnyCard;
		use crate::obs::ItemZone;
		let mut g = synthetic_mixed_pair();
		let before = g.to_dump();
		assert!(capacity(&g, BlindKind::Small, &[1,2]).available);
		// Current scope intentionally cannot certify typed-round and chance
		// branch interactions: the unresolved tie stays explicitly unavailable.
		for blind in [BlindKind::Eye, BlindKind::Mouth, BlindKind::FinalHeart, BlindKind::FinalLeaf] {
			assert!(!capacity(&g, blind, &[1,2]).available, "unsupported {blind:?}");
		}
		assert_eq!(g.to_dump(), before);
		g.inject(Inject::joker(Joker::HangingChad));
		let prepared = prepare_virtual_round(g.clone(), BlindKind::Small, 1);
		let pair = unresolved_preview_pair(&prepared.areas.hand).expect("mixed pair");
		let mut a = prepared.clone();
		let mut b = prepared;
		impose_preview_pair_order(&mut a.areas.hand, pair, false);
		impose_preview_pair_order(&mut b.areas.hand, pair, true);
		let a = finish_virtual_round(a, 1);
		let b = finish_virtual_round(b, 1);
		assert_eq!((a.len(), b.len()),(1,1));
		assert!(!a[0].hypothetical_sort_error() && !b[0].hypothetical_sort_error());
		assert_ne!(a[0].areas.hand.cards[0].enhancement,b[0].areas.hand.cards[0].enhancement);
		assert_ne!(best_play(&a[0]),best_play(&b[0]),"native retrigger order changes score");
		assert!(!capacity(&g, BlindKind::Small, &[1,2]).available);
		// Stage only a visible legal shop offer, not a clean training root.
		let chad = g.areas.jokers.pop().expect("Hanging Chad");
		g.areas.shop_jokers.push(AnyCard::Card(chad));
		g.inject(Inject::joker(Joker::Golden));
		let golden = g.areas.jokers.pop().expect("Golden Joker");
		g.areas.shop_jokers.push(AnyCard::Card(golden));
		g.flow.phase = Phase::Shop;
		g.flow.state = State::Shop;
		g.shop.open = true;
		let mut cache = Vec::new();
		let preview = super::super::items::build_preview(&g, &mut cache).expect("order-invariant build before item");
		assert!(preview.item_feats(&g, ItemZone::ShopCard, 0).is_none(),"do not publish uncertain item delta");
		assert!(preview.item_feats(&g, ItemZone::ShopCard, 1).is_some(),"unrelated invariant item remains available");
	}

	#[test]
	fn every_forced_invisible_target_matches_normal_physical_sale() {
		for chicot in [false, true] {
			let root = fixture(chicot);
			let targets = joker::invisible_targets(&root.areas, 0);
			assert_eq!(targets.len(), if chicot { 6 } else { 5 });
			let stream = Key::new_with("invisible");
			for target in targets.iter().copied() {
				// Test-only seed-state search selects the desired ordinary native
				// branch without altering any other random stream. The production
				// preview does no search or RNG replacement to force a target.
				let matched = (0..4096).find_map(|i| {
					let mut rng = root.rng.clone();
					rng.set_state(&stream, f64::from(i) / 4096.0);
					let mut probe = rng.clone();
					let picked = areas::pick_card(&mut probe, "invisible", &root.areas.jokers, |j, _| targets.contains(&j));
					(picked == Some(target)).then_some(rng)
				}).expect("fixture has a native RNG state for every target");
				let mut physical = root.clone();
				physical.rng = matched;
				let mut same_rng = physical.clone();
				physical.step(Action::SellJoker(0)).unwrap();
				actions::preview_invisible_sale(&mut same_rng, 0, target).unwrap();
				assert_eq!(physical.to_dump(), same_rng.to_dump(), "same RNG target {target}");
				assert_eq!(format!("{:?}", physical.events), format!("{:?}", same_rng.events));
				assert_eq!(physical.rng.draws(), same_rng.rng.draws());
				let mut forced = root.clone();
				actions::preview_invisible_sale(&mut forced, 0, target).unwrap();
				let dump_without_rng = |g: &Game| { let mut d = g.to_dump(); d.as_object_mut().unwrap().remove("rng"); d };
				assert_eq!(dump_without_rng(&physical), dump_without_rng(&forced), "only Invisible stream differs for target {target}");
				assert_eq!(format!("{:?}", physical.events), format!("{:?}", forced.events), "event queue/timers for target {target}");
				let streams = |g: &Game| g.rng.named_streams().filter(|(k, _)| k != "invisible").collect::<BTreeMap<_, _>>();
				assert_eq!(streams(&physical), streams(&forced));
				assert_eq!(physical.rng.draws(), forced.rng.draws());
				assert_eq!(best_play(&physical), best_play(&forced));
			}
		}
	}
}
