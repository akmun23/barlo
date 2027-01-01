//! Game state: the card areas and the parts of `G.GAME`, each its own type.
//! The game's logic lives in the modules that port it.

use std::ops::{Index, IndexMut};
use std::slice;

use serde_json::Value;

use crate::actions::{self, Action, ActionError};
pub use crate::areas::{Area, Areas, Hand, Limit, Limits};
use crate::areas::withhold_guessed_pillar;
use crate::belief::HiddenPosterior;
use crate::card::CardMask;
pub use crate::card::HandSort;
use crate::data::{Back, HandType};
use crate::dump::{self, DumpError};
use crate::event::EventQueue;
pub use crate::flow::{Flow, Phase, State};
use crate::inject::{self, Inject};
use crate::joker_belief::{self, JokerBelief, JokerPosterior};
use crate::rng::{Key, PseudoRandom};
pub use crate::round::{
	Blind, BlindScaling, BlindSelect, BlindSlot, BlindStatus, BossesUsed, IdolCard, MailRank,
	PerBlind, Round, SkipTags,
};
pub use crate::run::{
	History, Modifiers, OrbitalChoices, Run, Setup, Stake, StartingParams, Tag, Tags,
};
pub use crate::shop::{BOOSTER_SLOTS, OpenPack, PackSlot, PackState, Shop};
use crate::{joker, run};

/// `G.GAME.hands`: every poker hand's level and play counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandLevels(pub(crate) [HandLevel; HandType::ALL.len()]);

impl HandLevels {
	/// The levels, in [`HandType::ALL`] order.
	pub fn iter(&self) -> slice::Iter<'_, HandLevel> {
		self.0.iter()
	}

	/// The levels to change, in [`HandType::ALL`] order.
	pub fn iter_mut(&mut self) -> slice::IterMut<'_, HandLevel> {
		self.0.iter_mut()
	}

	/// `pseudorandom_element` over the visible hands other than `exclude`,
	/// which the game lists in `pairs(G.GAME.hands)` order.
	pub(crate) fn random_visible(
		&self, rng: &mut PseudoRandom, key: &str, exclude: Option<HandType>,
	) -> HandType {
		let mut visible = [HandType::HighCard; HandType::ALL.len()];
		let mut n = 0;
		for h in HandType::PAIRS_ORDER {
			if self[h].visible && Some(h) != exclude {
				visible[n] = h;
				n += 1;
			}
		}
		visible[rng.element_str(key, n)]
	}

	/// `level_up_hand(card, hand, instant, amount)`: raises `hand` by `amount`
	/// levels with no planet used and no events.
	pub fn level_up(&mut self, hand: HandType, amount: f64) {
		let base = hand.base();
		let level = &mut self[hand];
		level.level = (level.level + amount).max(0.0);
		level.mult = (base.mult + base.level_mult * (level.level - 1.0)).max(1.0);
		level.chips = (base.chips + base.level_chips * (level.level - 1.0)).max(0.0);
	}
}

impl<'table> IntoIterator for &'table HandLevels {
	type IntoIter = slice::Iter<'table, HandLevel>;
	type Item = &'table HandLevel;

	fn into_iter(self) -> slice::Iter<'table, HandLevel> {
		self.iter()
	}
}

impl<'table> IntoIterator for &'table mut HandLevels {
	type IntoIter = slice::IterMut<'table, HandLevel>;
	type Item = &'table mut HandLevel;

	fn into_iter(self) -> slice::IterMut<'table, HandLevel> {
		self.iter_mut()
	}
}

impl Index<HandType> for HandLevels {
	type Output = HandLevel;

	#[inline]
	fn index(&self, hand: HandType) -> &HandLevel {
		&self.0[hand.index()]
	}
}

impl IndexMut<HandType> for HandLevels {
	#[inline]
	fn index_mut(&mut self, hand: HandType) -> &mut HandLevel {
		&mut self.0[hand.index()]
	}
}

/// One poker hand's entry in `G.GAME.hands`: level, base chips and mult,
/// plays in the run and this round, and whether the hand list shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandLevel {
	pub level: f64,
	pub chips: f64,
	pub mult: f64,
	pub played: f64,
	pub played_this_round: f64,
	pub visible: bool,
}

/// The sets of the cards other than playing cards that `create_card` can
/// sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardSet {
	Joker,
	Tarot,
	Planet,
	Spectral,
}

impl CardSet {
	pub(crate) fn name(self) -> &'static str {
		match self {
			CardSet::Joker => "Joker",
			CardSet::Tarot => "Tarot",
			CardSet::Planet => "Planet",
			CardSet::Spectral => "Spectral",
		}
	}
}

/// A run.
#[derive(Debug)]
pub struct Game {
	pub rng: PseudoRandom,
	/// `G.E_MANAGER`'s queue and the timers it runs on.
	pub(crate) events: EventQueue,
	pub setup: Setup,
	pub flow: Flow,
	pub areas: Areas,
	pub run: Run,
	pub history: History,
	pub round: Round,
	pub blind_select: BlindSelect,
	/// The active blind (`G.GAME.blind`).
	pub blind: Blind,
	pub shop: Shop,
	pub pack: PackState,
	/// `G.GAME.hands`.
	pub hands: HandLevels,
	pub tags: Tags,
	/// What the player's actions showed of the face-down jokers: no part of
	/// the game's own state, nor of its dump.
	pub(crate) joker_belief: JokerBelief,
	/// Diagnostic-only last physical blind-clear count and public prefix quality.
	pub(crate) last_blind_clear: Option<(u32, bool)>,
}

impl Game {
	/// Starts a new seeded run (fully unlocked profile, no challenge):
	/// `seed` of at most [`MAX_SEED_LEN`](crate::MAX_SEED_LEN) bytes.
	///
	/// # Panics
	///
	/// Panics if `seed` is longer than that.
	#[must_use]
	pub fn new_run(seed: &str, back: Back, stake: Stake) -> Game {
		run::new_run(seed, back, stake)
	}

	/// The game in a state dump of the real game or the oracle (see
	/// [`crate::dump`]), taken at a decision point.
	///
	/// # Errors
	///
	/// Returns the first part of the dump the simulator cannot take.
	pub fn from_dump(dump: &Value) -> Result<Game, DumpError> {
		dump::read(dump)
	}

	/// The state dump the game would give in this state, a decision point
	/// (see [`crate::dump`]), with the per-frame derived joker values
	/// refreshed, as the game refreshes them every frame.
	#[must_use]
	pub fn to_dump(&self) -> Value {
		dump::write(self)
	}

	/// Checks an action without applying it.
	///
	/// # Errors
	///
	/// Returns why `a` is not legal now.
	pub fn check(&self, a: Action) -> Result<(), ActionError> {
		actions::check(self, a)
	}

	/// Applies an action and runs the game until the next decision point.
	///
	/// # Errors
	///
	/// Returns why `a` is not legal now; the game is then unchanged.
	pub fn step(&mut self, a: Action) -> Result<(), ActionError> {
		actions::step(self, a)
	}

	/// [`Game::step`] for an action the player really takes, not one tried on
	/// a copy: the game goes on exactly the same, and while jokers lie face
	/// down, what the action shows of their order is remembered (see
	/// [`joker_belief`]). [`Game::step`] forgets it, but for rearranging.
	///
	/// # Errors
	///
	/// Returns why `a` is not legal now; the game is then unchanged.
	pub fn step_observed(&mut self, a: Action) -> Result<(), ActionError> {
		joker_belief::step_observed(self, a)
	}

	/// Which joker the player can expect in each joker slot, from visible
	/// state and what the actions of [`Game::step_observed`] showed.
	#[must_use]
	pub fn joker_posterior(&self) -> JokerPosterior {
		joker_belief::posterior(self)
	}

	/// The legal actions at the current decision point, in a stable order:
	/// card subsets for play / discard / consumable targets are enumerated
	/// exhaustively; reordering (`MoveJoker`, `MoveHand`, `SortHand`) is
	/// legal (see [`Game::check`]) but not enumerated.
	pub fn legal_actions(&self, out: &mut Vec<Action>) {
		actions::legal_actions(self, out);
	}

	/// Whether the run has ended: lost (including [`Game::is_stuck`]), or won
	/// (round evaluation of the final boss) unless `endless`. After a win
	/// further actions stay possible; stopping is the caller's decision.
	#[must_use]
	pub fn is_terminal(&self) -> bool {
		self.flow.phase == Phase::GameOver
			|| (self.run_won() && self.flow.state == State::RoundEval && !self.setup.endless)
			|| self.is_stuck()
	}

	/// The real game's softlock: no legal action left. Only an Arcana or
	/// Spectral pack with an empty hand gets here (e.g. Immolate with hand
	/// size 5): `can_skip_booster` needs hand cards and nothing redraws.
	/// The run cannot continue, so it counts as lost.
	#[must_use]
	pub fn is_stuck(&self) -> bool {
		self.flow.phase == Phase::Pack
			&& self.areas.hand.cards.is_empty()
			&& self.check(Action::SkipPack).is_err()
			&& {
				let mut v = Vec::new();
				self.legal_actions(&mut v);
				v.is_empty()
			}
	}

	/// Applies a scenario injection (see [`crate::inject`]).
	pub fn inject(&mut self, i: Inject) {
		inject::inject(self, i);
	}

	/// Recomputes the joker values the game's `Card:update` refreshes every
	/// frame (Steel / Stone tallies, Stencil, Swashbuckler, Temperance, ...).
	/// Observers call it before reading a state.
	pub fn update_derived(&mut self) {
		joker::update_derived(&mut self.areas, self.run.skips);
	}

	/// A copy of the areas with the values [`Game::update_derived`]
	/// refreshes brought up to date, for observers that only read.
	pub(crate) fn derived_areas(&self) -> Areas {
		let mut areas = self.areas.clone();
		joker::update_derived(&mut areas, self.run.skips);
		areas
	}

	/// Drops target-text, copy and concealed-slot observation history to the
	/// evidence available in a standalone game dump. Actual gameplay is unchanged.
	/// Use only when comparing or importing snapshots without action history.
	pub fn reset_public_target_history(&mut self) {
		self.areas.copy_history = Default::default();
		self.areas.hypothetical_sort_error = false;
		self.areas.hypothetical_approx_rng_used = false;
		self.areas.hypothetical_approx_ui_sort_used = false;
		for c in self.areas.playing_cards_mut() {
			// A standalone dump includes the game's physical base, not whether
			// the player ever witnessed a Stone card's underlying front.
			c.front_shown = false;
			c.hidden_marks = crate::card::HiddenSlotMarks::default();
			c.hypothetical_ui_key = None;
			c.hypothetical_origin_valid = false;
			c.hypothetical_unwitnessed_ui = false;
			c.hypothetical_birth_order = None;
			c.hypothetical_rng_order = None;
		}
        for offer in self.areas.shop_jokers.iter_mut().chain(&mut self.areas.pack_cards) {
            if let crate::card::AnyCard::Playing(c)=offer {
                c.front_shown=false;
                c.hidden_marks=crate::card::HiddenSlotMarks::default();
                c.hypothetical_ui_key=None;
                c.hypothetical_origin_valid=false;
                c.hypothetical_unwitnessed_ui=false;
                c.hypothetical_birth_order=None;
                c.hypothetical_rng_order=None;
            }
        }
		let record = crate::belief::history::Record::imported(&mut self.areas);
		self.areas.record = Some(std::sync::Arc::new(record));
		self.round.init_loaded_targets(&self.areas);
		self.round.observe_targets(&self.areas, self.shop.open, self.pack.open.is_some());
	}

	/// Replaces everything a player cannot know with a fresh sample, keeping
	/// the visible state: every future random outcome (shops, packs, bosses,
	/// tags, chance effects), the draw order of the deck, the identities of
	/// face-down hand cards (drawn again from the unseen cards, given what is
	/// public of their places: see [`belief`](crate::belief)), the order of
	/// face-down jokers and, where the player cannot tell, which ones they are
	/// (given what the player's actions showed of them: see [`joker_belief`]),
	/// and the ante's voucher if no shop has shown it yet.
	/// Cards are put in a canonical order (visible content, then id) before
	/// each shuffle, so the result depends on the visible state and `seed`
	/// only, not on the hidden arrangement it replaces.
	/// For determinized search and for restarting from snapshots.
	pub fn resample_hidden(&mut self, seed: &str) -> Result<(), crate::belief::HiddenWorldError> {
		if self.areas.hypothetical_sort_error {
			return Err(crate::belief::HiddenWorldError::UnsupportedTransitionTie);
		}
		let old_rng = self.rng.clone();
		let old_knowledge = self.round.target_knowledge;
		// Target text must be remembered before visible slots can be redealt.
        self.round.observe_targets(&self.areas, self.shop.open, self.pack.open.is_some());
		if let Err(error) = run::resample(
			&mut self.areas,
			&self.run,
			&self.history,
			&mut self.shop,
			&mut self.rng,
			seed,
		) {
			self.rng = old_rng;
			self.round.target_knowledge = old_knowledge;
			return Err(error);
		}
		// The flag is about the world, which is new.
		self.areas.hypothetical_sort_error = false;
		self.areas.hypothetical_approx_rng_used = false;
		self.areas.hypothetical_approx_ui_sort_used = false;
        self.round.resample_targets(&mut self.rng);
		let pillar = self.blind.active(crate::data::BlindKind::Pillar).then_some(self.run.round);
		let public_seed = self.rng.hashed_seed().to_bits();
		crate::areas::resample_copy_history(&mut self.areas, pillar, public_seed);
		withhold_guessed_pillar(&mut self.areas, &self.blind);
		if self.joker_belief.deals(&self.areas.jokers) {
			let at = self.rng.random(&Key::new_with("resample_joker_row"));
			self.joker_belief
				.deal(&mut self.areas.jokers, &mut self.history, at);
		}
		Ok(())
	}

	/// A sampled trajectory depends on something public evidence does not
	/// identify (a sorting tie, a creation order, or a guessed play mark The
	/// Pillar read). Never treat such a continuation as a valid terminal outcome.
	#[must_use]
	pub fn hypothetical_sort_error(&self) -> bool {
		self.areas.hypothetical_sort_error
	}

    /// A sampled trajectory used a public-world order rather than certified
    /// hidden creation chronology. Diagnostic, not actual seed replay.
    /// The historical aggregate remains the OR of both reasons.
    pub fn hypothetical_rng_order_approximate(&self) -> bool {
        let (uniform, ui_sort) = self.hypothetical_rng_order_reasons();
        uniform || ui_sort
    }

    /// Sticky quality flags since determinization: (uniform RNG used a
    /// stable public label, uncertified nominal UI sorting tie). A uniform
    /// operation's marginal exchangeability alone does not certify the joint
    /// trajectory or counterfactual delta. Neither flag clears an unsupported
    /// public-evidence error. Diagnostic metadata, not actor input.
    pub fn hypothetical_rng_order_reasons(&self) -> (bool, bool) {
        (self.areas.hypothetical_approx_rng_used, self.areas.hypothetical_approx_ui_sort_used)
    }


	/// What the player can know of the face-down hand cards, the cards
	/// discarded unseen and the next card drawn: probabilities counted exactly
	/// under a bounded public-information appearance model. Original-suit and
	/// creation-order ties may be exchangeable rather than reconstructed.
	/// [`Game::resample_hidden`] deals worlds from this approximate public law,
	/// never from privileged knowledge of the hidden card in the source game.
	#[must_use]
	pub fn hidden_posterior(&self) -> HiddenPosterior {
		HiddenPosterior::of(&self.areas)
	}

	/// How many orders seen between cards that show the same the law of the
	/// unseen cards leaves out, where an effect had changed what one of them
	/// shows. Above 0 the law is wider there than what was seen. This count
	/// does not measure all uncertainty introduced by exchangeable identity ties.
	pub fn hidden_law_quality(&self) -> Result<u32, crate::belief::HiddenWorldError> {
		crate::belief::history::dropped_orders(&self.areas)
	}

	/// Score `Play(mask)` would make, computed on `self`, which is left
	/// mid-hand and must be discarded (call it on a clone).
	///
	/// # Errors
	///
	/// Returns why the play is not legal now.
	///
	/// # Panics
	///
	/// Panics if the event queue stalls before the hand is scored (a simulator bug).
	pub fn preview_play(&mut self, mask: CardMask) -> Result<f64, ActionError> {
		actions::preview_play(self, mask)
	}

	/// Like [`Game::preview_play`], but the hand's own effects are applied
	/// to `self` as well (money, created and destroyed cards, the played
	/// cards discarded), before anything is drawn or the round ends.
	///
	/// # Errors
	///
	/// Returns why the play is not legal now.
	///
	/// # Panics
	///
	/// Panics if the event queue stalls before the hand is played out (a simulator bug).
	pub fn preview_hand(&mut self, mask: CardMask) -> Result<f64, ActionError> {
		actions::preview_hand(self, mask)
	}

	/// Makes this game a copy of `source` that draws from a copy of `rng`,
	/// in the buffers it has: what a search makes for each candidate in place
	/// of a fresh clone. `records` as in [`Areas::copy_from`].
	fn copy_from(&mut self, source: &Game, rng: &PseudoRandom, records: bool) {
		let Game {
			rng: own_rng,
			events,
			setup,
			flow,
			areas,
			run,
			history,
			round,
			blind_select,
			blind,
			shop,
			pack,
			hands,
			tags,
			joker_belief,
			last_blind_clear,
		} = self;
		own_rng.clone_from(rng);
		events.clone_from(&source.events);
		areas.copy_from(&source.areas, records);
		tags.clone_from(&source.tags);
		joker_belief.clone_from(&source.joker_belief);
		*last_blind_clear = source.last_blind_clear;
		*setup = source.setup;
		*run = source.run;
		*flow = source.flow;
		*history = source.history;
		*round = source.round;
		*blind_select = source.blind_select;
		*blind = source.blind;
		*shop = source.shop;
		*pack = source.pack;
		*hands = source.hands;
	}

	/// Turns timeline recording on or off (a no-op without `trace-keys`).
	pub fn set_tracing(&mut self, on: bool) {
		self.rng.trace.set_enabled(on);
	}

	/// Starts logging the completed events of each action (see
	/// [`Game::event_log`]).
	#[cfg(feature = "trace-keys")]
	pub fn enable_event_log(&mut self) {
		self.rng.trace.enable_event_log();
	}

	/// Completed events of the current action (`trace-keys` builds).
	#[cfg(feature = "trace-keys")]
	#[must_use]
	pub fn event_log(&self) -> &[String] {
		self.rng.trace.event_log()
	}

	/// The current action's timeline (empty without `trace-keys`).
	#[must_use]
	pub fn timeline(&self) -> &[String] {
		self.rng.trace.entries()
	}

	/// Whether the run was won (the final boss was beaten). Unlike `won`,
	/// false when the run ended on the final boss.
	#[must_use]
	pub fn run_won(&self) -> bool {
		self.run.win_notified
	}
}

// Written out, like the `Clone` of the parts with buffers, so that
// `clone_from` reuses the buffers: a search refreshes one copy per candidate.
impl Clone for Game {
	fn clone(&self) -> Game {
		Game {
			rng: self.rng.clone(),
			events: self.events.clone(),
			areas: self.areas.clone(),
			tags: self.tags.clone(),
			joker_belief: self.joker_belief.clone(),
			..*self
		}
	}

	fn clone_from(&mut self, source: &Game) {
		self.copy_from(source, &source.rng, true);
	}
}

/// A game to try actions on: each try gets a copy of the real game, built in
/// the buffers of the copy before it.
#[derive(Debug, Default)]
pub struct Scratch(Option<Game>);

impl Scratch {
	/// A copy of `source` that draws from a copy of `rng`, made in the
	/// buffers of the previous copy.
	pub fn copy(&mut self, source: &Game, rng: &PseudoRandom) -> &mut Game {
		self.fill(source, rng, true)
	}

	/// Like [`copy`](Self::copy), for previews and tried-out actions, which
	/// run the rules alone: what the player has learned of the cards, which no
	/// rule reads, is left out.
	pub(crate) fn trial(&mut self, source: &Game, rng: &PseudoRandom) -> &mut Game {
		self.fill(source, rng, false)
	}

	fn fill(&mut self, source: &Game, rng: &PseudoRandom, records: bool) -> &mut Game {
		if let Some(ref mut copy) = self.0 {
			copy.copy_from(source, rng, records);
			copy
		} else {
			let mut first = source.clone();
			first.rng.clone_from(rng);
			self.0.insert(first)
		}
	}
}

#[cfg(test)]
#[test]
fn standalone_import_forgets_witnessed_stone_front_not_the_physical_card() {
	use crate::{card::Consumable, data::{Enhancement, Tarot}};
	let mut g = Game::new_run("IMPORT-STONE", Back::Red, Stake::White);
	g.step_observed(Action::SelectBlind).unwrap();
	g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Tower), edition: None });
	g.step_observed(Action::UseConsumable { index: 0, targets: CardMask::first(1) }).unwrap();
	let before = g.areas.hand.cards[0];
	assert!(before.is_stone() && before.front_shown && !before.core.face_down);
	let phys = (before.core.id, before.rank, before.suit, before.orig_suit, before.enhancement);
	let witnessed = |g: &Game| g.areas.record.as_ref().unwrap().stone_front_witness(g.areas.hand.cards[0].public_occ);
	assert_eq!(witnessed(&g), Some((before.suit,before.rank)));
	let dump = g.to_dump();
	let imported = Game::from_dump(&dump).unwrap();
	let mut forgotten = g.clone();
	forgotten.reset_public_target_history();
	for snapshot in [&imported,&forgotten] {
		let c = &snapshot.areas.hand.cards[0];
		assert_eq!((c.core.id,c.rank,c.suit,c.orig_suit,c.enhancement), phys);
		assert_eq!(c.enhancement, Enhancement::Stone);
		assert!(!c.front_shown);
		assert_eq!(witnessed(snapshot), None);
		assert_eq!(crate::canon::from_sim(snapshot), crate::canon::from_sim(&g));
	}
	assert_eq!(witnessed(&g), Some((before.suit,before.rank)), "the followed source retains its witnessed front");
}
