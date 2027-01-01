//! The environment: a game, and the episode and the rewards around it.

use std::sync::Arc;

use super::action_ids::{
	ACT_REDEEM, ACT_REORDER_HAND, ACT_REORDER_JOKERS,
	MAX_HAND_PICKS, MAX_HAND_REORDER_PICKS, MAX_REORDER_PICKS, N_ACTIONS, SEL_VERB_DISCARD, SEL_VERB_PICK, SEL_VERB_USE_CONS,
	decode_non_select_action, hand_verb_target, sel_verb_index, simple_action, verb_card,
};
use super::bal_config::{BalConfig, ConfigError};
use super::bal_step_info::BalStepInfo;
use super::hand_eval::{CoreCtx, MAX_HAND, Picks, core_ctx};
use super::legal::{Legal, SelSpec};
use super::obs::{DeckRows, MAX_VOUCH, write_hand_ctx, write_obs, write_obs_selection};
use super::order_mask::order_may_matter;
use super::rewards::{Rewards, Tally, lose_partial, pay_chips, win_reward};
use super::script::{Header, Recorder, StartPoint, Step, skip_refused};
use crate::actions::Action;
use crate::card::{CardMask, HandSort, Kind, PlayingCard};
use crate::data::{Back, Tarot};
use crate::game::{Game, Phase, State};
use crate::{SEED_CHARS, Stake, num};

fn seed_from_index(i: u64) -> String {
	let mut x = i
		.wrapping_mul(0x9e37_79b9_7f4a_7c15)
		.wrapping_add(0x632b_e59b_d9b4_e019);
	let mut s = String::with_capacity(8);
	for _ in 0..8 {
		x ^= x >> 29;
		x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
		s.push(char::from(SEED_CHARS[num::pick(x >> 32, SEED_CHARS.len())]));
	}
	s
}

/// One environment: a game, and the rewards and the episode around it.
#[derive(Clone, Debug)]
pub struct BalEnv {
	voucher_offset: usize,
	cfg: BalConfig,
	g: Game,
	steps: i32,
	endless: bool,
	/// The jokers were reordered since the last other action: one reorder
	/// per decision.
	jokers_reordered: bool,
	/// The independent one-hand-order gate since the last other game decision.
	hand_reordered: bool,
	start: Option<Start>,
	episode_start: Option<i32>,
	core_cache: Option<CoreCtx>,
	/// The legal actions of the game as it is (all 0 once the episode is
	/// over).
	legal: [u8; N_ACTIONS],
	deck_rows: DeckRows,
	rewards: Rewards,
	recorder: Recorder,
}

/// Where resets start, see [`BalEnv::set_start`].
#[derive(Clone, Debug)]
struct Start {
	point: Arc<StartPoint>,
	reseed: bool,
}

/// A selection: its verb, and its cards in pick order after the forced ones.
#[derive(Clone, Copy)]
struct Selection<'a> {
	verb: usize,
	order: &'a [usize],
}

/// A step's action, as [`BalEnv::step_select`] checked it.
#[derive(Clone, Copy)]
enum Move<'a> {
	/// The action or its cards are not allowed.
	Illegal,
	/// An action that takes no cards.
	Plain(Option<Action>),
	/// [`ACT_REORDER_JOKERS`] with the jokers to move to the front.
	ReorderJokers(&'a [usize]),
	/// Full hand permutation, including held and locked cards.
	ReorderHand(&'a [usize]),
	/// A selection verb with its cards.
	Select(Selection<'a>),
}

impl BalEnv {
	/// Whether this environment can represent every public row of a start or live game.
	pub fn capacity_overflow(&self, g: &Game) -> bool {
		super::legal::capacity_overflow(g, self.cfg.voucher_paging)
	}

	/// Original public indices for this view. Closed shops never expose pending offers.
	pub fn voucher_indices(&self) -> std::ops::Range<usize> {
		let end = if self.g.shop.open { self.g.areas.shop_vouchers.len() } else { 0 };
		self.voucher_offset..end.min(self.voucher_offset + MAX_VOUCH)
	}

	/// One empty page for a closed or empty shop. None for unsupported occupancy.
	pub fn voucher_pages(&self) -> Option<Vec<Vec<usize>>> {
		if !self.cfg.voucher_paging || self.capacity_overflow(&self.g) {
			return None;
		}
		let n = if self.g.shop.open { self.g.areas.shop_vouchers.len() } else { 0 };
		Some((0..n.max(1)).step_by(MAX_VOUCH)
			.map(|i| (i..n.min(i + MAX_VOUCH)).collect()).collect())
	}

	/// Detached actor snapshots retain the entire game for preview calculations.
	pub fn voucher_views(&self) -> Option<Vec<Self>> {
		Some(self.voucher_pages()?.into_iter().map(|page| {
			let mut view = self.clone();
			view.voucher_offset = page.first().copied().unwrap_or(0);
			view.legal = view.legality().mask();
			view
		}).collect())
	}

	/// -1 preserves ordinary action decoding. A mapped redemption must match
	/// the page slot and pass the live game's check, independent of page zero.
	pub fn step_mapped(&mut self, action: i32, cards: &[i32], index: i32) -> BalStepInfo {
		if index == -1 {
			return self.step_select(action, cards);
		}
		if let Ok(i) = u8::try_from(index)
			&& self.cfg.voucher_paging && cards.is_empty()
			&& usize::try_from(action) == Ok(ACT_REDEEM + usize::from(i) % MAX_VOUCH)
			&& self.g.shop.open && self.g.flow.state == State::Shop
			&& !self.capacity_overflow(&self.g) && !self.g.hypothetical_sort_error()
			&& !self.legality().is_env_terminal()
			&& self.g.check(Action::RedeemVoucher(i)).is_ok()
		{
			return self.finish_step(Move::Plain(Some(Action::RedeemVoucher(i))));
		}
		self.finish_step(Move::Illegal)
	}

	/// The actual observation and ordering flags, for clean actor provenance.
	#[must_use]
	pub fn actor_public_config(&self) -> (bool, bool) {
		(self.cfg.hide_face_down, self.cfg.reorder_mask)
	}

	/// An environment with the options `cfg`. Its game is a placeholder
	/// until the first [`reset`](Self::reset).
	///
	/// # Errors
	///
	/// Returns the first option, in [`ConfigError`]'s order, that would
	/// break the episode or its rewards.
	pub fn try_new(cfg: BalConfig) -> Result<BalEnv, ConfigError> {
		cfg.check()?;
		let mut g = Game::new_run("11111111", cfg.back, cfg.stake);
		g.set_tracing(false);
		g.setup.endless = cfg.endless();
		let recorder = Recorder::new(cfg.record);
		let mut env = BalEnv {
			voucher_offset: 0,
			cfg,
			g,
			steps: 0,
			endless: false,
			jokers_reordered: false,
			hand_reordered: false,
			start: None,
			episode_start: None,
			core_cache: None,
			legal: [0; N_ACTIONS],
			deck_rows: DeckRows::default(),
			rewards: Rewards::new(),
			recorder,
		};
		env.refresh_core();
		env.legal = env.legality().mask();
		Ok(env)
	}

	/// [`reset`](Self::reset) with the seed that `RLBalatro` derives from
	/// `seed_index`: eight seed characters.
	pub fn reset_index(&mut self, seed_index: u64) -> Result<(), crate::belief::HiddenWorldError> {
		self.reset(&seed_from_index(seed_index))
	}

	/// Starts an episode: a new run of the configured deck and stake with
	/// the seed `seed`, or a copy of the start point's game (see
	/// [`set_start`](Self::set_start)). The environment then takes the steps
	/// that need no decision.
	///
	/// # Panics
	///
	/// Panics if the game takes `seed` and it is longer than
	/// [`MAX_SEED_LEN`](crate::MAX_SEED_LEN) bytes.
	pub fn reset(&mut self, seed: &str) -> Result<(), crate::belief::HiddenWorldError> {
		if let Some(start) = &self.start {
			if start.reseed {
				let mut game = start.point.game.clone();
				// Research build: also redeal what the player cannot see
				// (draw pile, face-down cards), so a start inside a round
				// does not keep the recorded draws.
				// resample_hidden preserves a shop voucher only if shown.
				game.resample_hidden(seed)?;
				self.g = game;
			} else { self.g.clone_from(&start.point.game); }
			self.episode_start = start.point.id;
		} else {
			self.g = Game::new_run(seed, self.cfg.back, self.cfg.stake);
			self.episode_start = None;
		}
		self.g.set_tracing(false);
		self.g.setup.endless = self.cfg.endless();
		self.steps = 0;
		self.endless = self.start.is_some() && self.g.run_won() && self.cfg.endless();
		self.jokers_reordered = self.start.as_ref().is_some_and(|start| start.point.reorder_locked);
		self.hand_reordered = self.start.as_ref().is_some_and(|start| start.point.hand_reorder_locked);
		self.rewards.start(&self.g.areas);
		if let Some(start) = &self.start {
			self.recorder.start_from(&start.point.script);
			if start.reseed {
				self.recorder.push(Step::Redeal(seed));
			}
		} else {
			self.recorder.start_run(&Header {
				seed,
				back: self.cfg.back,
				stake: self.cfg.stake,
			});
		}
		let mut unused = BalStepInfo::default();
		self.auto_advance(&mut unused);
		self.show_forced_cards();
		self.rewards.start_deck(&self.g);
		self.refresh_core();
		self.legal = self.legality().mask();
		Ok(())
	}

	fn refresh_core(&mut self) {
		self.core_cache = core_ctx(&self.g, self.cfg.hide_face_down);
	}

	fn legality(&self) -> Legal<'_> {
		Legal {
			vouchers: self.voucher_indices(),
			g: &self.g,
			core: self.core_cache.as_ref(),
			cfg: &self.cfg,
			jokers_reordered: self.jokers_reordered,
			hand_reordered: self.hand_reordered,
		}
	}

	/// The deck and the stake of the new runs that later resets start.
	pub fn set_deck(&mut self, back: Back, stake: Stake) {
		self.cfg.back = back;
		self.cfg.stake = stake;
	}

	/// The deck's card entropy now, and its lowest at a round start this
	/// episode (see [`BalConfig::reward_deckfix`]).
	#[must_use]
	pub fn deck_entropy(&self) -> (f64, f64) {
		self.rewards.deck_entropy(&self.g)
	}

	/// Makes later resets start from a copy of `start`'s game, which keeps
	/// its own deck and stake; `None` goes back to new runs.
	///
	/// With `reseed`, a reset then restarts the game's random streams from
	/// its seed. Nothing already dealt is dealt again: a start point inside
	/// a round keeps its hand and the order of its draw pile, so the cards
	/// drawn until the round ends are the recorded ones under every seed.
	/// Without `reseed`, the episode replays the recorded run's randomness.
	pub fn set_start(&mut self, start: Option<Arc<StartPoint>>, reseed: bool) {
		self.start = start.map(|point| Start { point, reseed });
	}

	/// The [`StartPoint::id`] of the point the episode started from; `None`
	/// for a new run.
	#[must_use]
	pub fn episode_start(&self) -> Option<i32> {
		self.episode_start
	}

	/// The script of the episode so far if [`BalConfig::record`] is set, and
	/// the empty string otherwise: [`load_starts`](super::load_starts) replays it to this game.
	#[must_use]
	pub fn script(&self) -> &str {
		self.recorder.as_str()
	}

	/// Diagnostic estimate of whether Joker order can change the next action;
	/// never removes an otherwise legal order.
	#[must_use]
	pub fn reorder_may_matter(&self) -> bool {
		order_may_matter(&self.g)
	}

    /// The actual native gates, independent of proposal availability.
    #[must_use]
    pub fn order_available(&self) -> (bool,bool) {
        (self.legal[ACT_REORDER_JOKERS]!=0,self.legal[ACT_REORDER_HAND]!=0)
    }

	/// The game being played.
	#[must_use]
	pub fn game(&self) -> &Game {
		&self.g
	}

    /// Optional public diagnostic, never a step or actor-observation feature.
    /// The exact ordered selection, including any mandatory card, must pass
    /// the same native prefix and stop checks as the real actor action.
    #[must_use]
    pub fn public_ordered_play(&self, action: i32, order: &[usize]) -> crate::obs::OrderedPlayPreview {
        use crate::obs::OrderedPlayPreview::{Hidden, Unavailable};
        let Ok(a) = usize::try_from(action) else { return Unavailable; };
        let Some(v) = sel_verb_index(a) else { return Unavailable; };
        if a >= N_ACTIONS || hand_verb_target(v).is_none() {
            return Unavailable;
        }
        if crate::obs::hidden_scoring_state(&self.g.areas) {
            return Hidden;
        }
        if self.legal[a] == 0 || order.len() > MAX_HAND_PICKS {
            return Unavailable;
        }
        let Some(spec) = self.legality().select_spec(v, &self.legal) else { return Unavailable; };
        let mut prefix = 0u32;
        for (k, &slot) in order.iter().enumerate() {
            if slot >= MAX_HAND || (self.pick_rule(v, &spec, prefix, k).cards >> slot) & 1 == 0 {
                return Unavailable;
            }
            prefix |= 1u32 << slot;
        }
        if !self.pick_rule(v, &spec, prefix, order.len()).can_stop {
            return Unavailable;
        }
        crate::obs::ordered_play_preview(&self.g, order)
    }

	/// The rule that [`step_select`](Self::step_select) checks every pick
	/// of selection verb `v` with.
	///
	/// `spec` is the verb's row of the selection specs (see
	/// [`write_all_obs`](Self::write_all_obs)), `prefix` is the bit set of
	/// the forced cards and the cards picked so far, and `npicks` is the
	/// number of cards picked so far.
	#[must_use]
	pub fn pick_rule(&self, v: usize, spec: &SelSpec, prefix: u32, npicks: usize) -> Picks {
		if let Some(ht) = hand_verb_target(v) {
			let forced = self.core_cache.as_ref().map_or(0, |core| core.forced);
			let mut picks = self.legality().hand_picks(ht, prefix | forced);
			// All mandatory cards count toward the hand even before their ordered pick.
			picks.cards |= forced & !prefix;
			picks.can_stop &= forced & !prefix == 0;
			return picks;
		}
		let forced_death = if v >= SEL_VERB_USE_CONS && v < SEL_VERB_PICK + super::obs::MAX_PACK && verb_card(&self.g.areas, v).is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death)) {
			self.g.areas.hand.cards.iter().take(MAX_HAND).enumerate().fold(0u32, |bits, (i, c)| bits | if c.forced.is_locked() { 1 << i } else { 0 })
		} else { 0 };
		let missing = forced_death & !prefix;
		let remaining = spec.hi.saturating_sub(npicks);
		let required = missing.count_ones() as usize;
		Picks {
			cards: if remaining == 0 || required > remaining {
				0
			} else if required == remaining {
				missing
			} else {
				spec.eligible & !prefix
			},
			can_stop: npicks >= spec.lo && missing == 0,
		}
	}

	/// Writes what a policy reads of the game:
	///
	/// - `obs_out`: the observation, [`OBS_SIZE`](super::OBS_SIZE) floats in the groups of
	///   [`OBS_GROUPS`](super::OBS_GROUPS);
	/// - `sel_out`: the selection observation, [`SEL_F`](super::SEL_F) floats;
	/// - `mask_out`: for each of the [`N_ACTIONS`] actions, 1 if it is legal
	///   and 0 if not (all 0 once the episode is over);
	/// - `specs_out`: three ints for each of the [`N_SEL_VERBS`](super::N_SEL_VERBS) selection
	///   verbs (see [`sel_verb_index`]): the fewest and the most cards to
	///   pick, and the bit set of the cards that can be picked first (hand
	///   positions, or joker positions for [`ACT_REORDER_JOKERS`]). The most
	///   is `-1` for a verb that is not legal or takes no cards. Forced
	///   cards are always part of a selection and are not picked;
	/// - `hctx_out`: the hand context, [`HS_CTX`](super::HS_CTX) ints.
	///
	/// # Panics
	///
	/// Panics if a slice is shorter than that.
	pub fn write_all_obs(
		&mut self, obs_out: &mut [f32], sel_out: &mut [f32], mask_out: &mut [u8],
		specs_out: &mut [i32], hctx_out: &mut [i32],
	) {
		let vouchers = self.voucher_indices();
		write_obs(
			&mut self.g,
			self.cfg.hide_face_down,
			self.rewards.best_score(&self.cfg),
			vouchers,
			&mut self.deck_rows,
			obs_out,
		);
		write_obs_selection(&self.g.blind, &self.g.round, sel_out);
		mask_out[..N_ACTIONS].copy_from_slice(&self.legal);
		self.legality().sel_specs(&self.legal, specs_out);
		write_hand_ctx(self.core_cache.as_ref(), hctx_out);
		// Locked highlights are observable even when no declared-hand core exists
		// (e.g. a targeted consumable in a pack). Never reveal hidden pips.
		if self.core_cache.is_none() {
			for (i, card) in self.g.areas.hand.cards.iter().take(MAX_HAND).enumerate() {
				if card.forced.is_locked() { hctx_out[i] |= super::HCTX_FORCED; }
			}
		}
	}

	fn exec_action(&mut self, act: Action) -> bool {
		let forced = act == Action::SkipPack && self.cfg.disable_softlocks && skip_refused(&self.g);
		let step = if forced {
			Step::ForcedSkip
		} else {
			Step::Act(act)
		};
		let ok = self.rewards.apply(&mut self.g, act, step);
		if ok {
			self.recorder.push(step);
			self.refresh_core();
		}
		ok
	}

	fn auto_advance(&mut self, info: &mut BalStepInfo) {
		for _ in 0..64 {
			if self.legality().is_env_terminal() || self.capacity_overflow(&self.g) || self.g.hypothetical_sort_error() {
				return;
			}
			if self.g.run_won() && self.g.flow.state == State::RoundEval && !self.endless {
				return;
			}
			// END_SHOP is not forced if a later page has an affordable offer.
			if self.cfg.voucher_paging && self.g.flow.state == State::Shop
				&& (MAX_VOUCH..self.g.areas.shop_vouchers.len())
					.any(|i| self.g.check(Action::RedeemVoucher(num::byte(i))).is_ok())
			{
				return;
			}
			let m = self.legality().live_mask();
			// Only the sole legal non-selection action is automatic. In particular
			// sales before cash-out can change the next shop's eligible items.
			let next_act = {
				let mut only = None;
				let mut n = 0usize;
				for (a, &ok) in m.iter().enumerate() {
					if ok != 0 {
						only = Some(a);
						n += 1;
					}
				}
				if n == 1
					&& let Some(a) = only
					&& sel_verb_index(a).is_none()
				{
					simple_action(a)
				} else {
					None
				}
			};
			let Some(act) = next_act else {
				return;
			};
			let prev_state = self.g.flow.state;
			if !self.exec_action(act) {
				info.illegal = true;
				return;
			}
			self.jokers_reordered = false;
			self.hand_reordered = false;
			if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
				self.rewards
					.blind_beaten(&self.cfg, &self.g.run, self.endless, info);
			}
		}
	}

	/// Takes `action` and then the steps that need no decision.
	///
	/// A selection verb (see [`sel_verb_index`]) takes `cards`: hand
	/// positions in pick order, or joker positions for
	/// [`ACT_REORDER_JOKERS`], each allowed by
	/// [`pick_rule`](Self::pick_rule) after the ones before it. The forced
	/// cards are always included and are not listed. Any other action
	/// ignores `cards`.
	///
	/// An action that the mask does not allow, or cards that the rule does
	/// not allow, change nothing but the step count: the step is `illegal`.
	/// After a step that ends the episode, call [`reset`](Self::reset).
	pub fn step_select(&mut self, action: i32, cards: &[i32]) -> BalStepInfo {
		let Some(a) = usize::try_from(action)
			.ok()
			.filter(|&a| a < N_ACTIONS && self.legal[a] != 0)
		else {
			return self.finish_step(Move::Illegal);
		};
		let Some((v, spec)) = sel_verb_index(a)
			.and_then(|v| self.legality().select_spec(v, &self.legal).map(|spec| (v, spec)))
		else {
			// A local slot alone is ambiguous when there are multiple pages.
			if !cards.is_empty() || ((ACT_REDEEM..ACT_REDEEM + MAX_VOUCH).contains(&a)
				&& self.g.areas.shop_vouchers.len() > MAX_VOUCH)
			{
				return self.finish_step(Move::Illegal);
			}
			return self.finish_step(Move::Plain(decode_non_select_action(a)));
		};
		let mut order = [0usize; MAX_HAND];
		let mut len = 0;
		let ordered_death = v >= SEL_VERB_USE_CONS && v < SEL_VERB_PICK + super::obs::MAX_PACK
			&& verb_card(&self.g.areas, v).is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death));
		if a != ACT_REORDER_JOKERS && a != ACT_REORDER_HAND && hand_verb_target(v).is_none() && !ordered_death {
			for (i, pc) in self.g.areas.hand.cards.iter().take(MAX_HAND).enumerate() {
				if pc.forced.is_locked() {
					order[len] = i;
					len += 1;
				}
			}
		}
		let forced: CardMask = order[..len].iter().copied().collect();
		let mut prefix = forced.bits();
		let width = match a { ACT_REORDER_JOKERS => MAX_REORDER_PICKS, ACT_REORDER_HAND => MAX_HAND_REORDER_PICKS, _ => MAX_HAND_PICKS };
		let mut ok = cards.len() <= width;
		for (k, &c_i32) in cards.iter().enumerate() {
			if !ok {
				break;
			}
			let picks = self.pick_rule(v, &spec, prefix, k);
			if let Ok(c) = usize::try_from(c_i32)
				&& c < MAX_HAND
				&& ((picks.cards >> c) & 1) != 0
			{
				order[len] = c;
				len += 1;
				prefix |= 1u32 << c;
			} else {
				ok = false;
			}
		}
		if ok {
			ok &= self.pick_rule(v, &spec, prefix, cards.len()).can_stop;
		}
		if !ok {
			return self.finish_step(Move::Illegal);
		}
		let order = &order[..len];
		let mv = if a == ACT_REORDER_JOKERS {
			Move::ReorderJokers(order)
		} else if a == ACT_REORDER_HAND {
			Move::ReorderHand(order)
		} else {
			Move::Select(Selection { verb: v, order })
		};
		self.finish_step(mv)
	}

	/// Takes a sort the game was asked about, or a move between two cards the
	/// environment has just found, which the game always allows.
	fn reorder(&mut self, act: Action) {
		assert!(
			self.exec_action(act),
			"the game refused {act:?} of cards it holds"
		);
	}

	/// Research build: sorts the hand by the other order, sorts it back, and
	/// moves every card to where it lay, so that the hidden-card belief (see
	/// [`belief`](crate::belief)) knows where the face-down cards lie both
	/// ways. Returns whether it did: it does nothing without a face-down hand
	/// card, where the game allows no sort, or while every hand card's place
	/// in both orders is still known.
	///
	/// These are the sorts and drags any player can make, taken as recorded
	/// actions. They draw no random number and are no step: the step count,
	/// the rewards, the joker reorder of this decision and everything
	/// [`write_all_obs`](Self::write_all_obs) writes stay as they are. Only
	/// the caller decides to look; no step does it by itself.
	pub fn acquire_sort_evidence(&mut self) -> bool {
		let hand = &self.g.areas.hand;
		let last = hand.order;
		let known = |c: &PlayingCard| c.sort_places.iter().all(Option::is_some);
		if !hand.cards.iter().any(|c| c.core.face_down)
			|| hand.cards.iter().all(known)
			|| self.g.check(Action::SortHand(last)).is_err()
		{
			return false;
		}
		let other = match last {
			HandSort::Rank => HandSort::Suit,
			HandSort::Suit => HandSort::Rank,
		};
		let first = hand.sort_permutation(other);
		self.reorder(Action::SortHand(other));
		// Last, so that cards drawn later still sort in as they would have.
		let mut slots = self.g.areas.hand.sort_permutation(last).into_iter()
			.map(|i| first[i]).collect::<Vec<_>>();
		self.reorder(Action::SortHand(last));
		for to in 0..slots.len() {
			let from = to + slots[to..].iter().position(|&slot| slot == to)
				.expect("sorting is a permutation of the observed slots");
			if from != to {
				self.reorder(Action::MoveHand {
					from: num::byte(from),
					to: num::byte(to),
				});
				slots[to..=from].rotate_right(1);
			}
		}
		true
	}

	/// Moves the forced cards past the first [`MAX_HAND`] hand cards to the
	/// front of the hand. Every selection must hold the forced cards, and
	/// the observation and the pick rules only cover those first cards.
	fn show_forced_cards(&mut self) {
		if self.g.flow.phase != Phase::Round {
			return;
		}
		let unseen = |hand: &[PlayingCard]| {
			let mut past = hand.iter().skip(MAX_HAND);
			Some(MAX_HAND + past.position(|card| card.forced.is_locked())?)
		};
		while let Some(from) = unseen(&self.g.areas.hand.cards) {
			self.reorder(Action::MoveHand {
				from: num::byte(from),
				to: 0,
			});
		}
	}

    fn hs_order_play(&mut self, order: &[usize]) -> CardMask {
        let (moves,n,mask)=super::ordered_play_plan(self.g.areas.hand.cards.len(),order)
            .expect("checked actor selection");
        for &(from,to) in &moves[..n] {self.reorder(Action::MoveHand{from,to});}
        mask
    }

    fn reorder_jokers(&mut self, order: &[usize]) {
        for (from,to) in super::ordered_front_moves(order) {self.reorder(Action::MoveJoker{from,to});}
    }

    fn reorder_hand(&mut self, order: &[usize]) {
        for (from,to) in super::ordered_front_moves(order) {self.reorder(Action::MoveHand{from,to});}
    }

	fn apply_death_reorder(&mut self, order: &[usize]) -> CardMask {
		if order.len() == 2 && order[0] < order[1] {
			let (src, dst) = (order[0], order[1]);
			for k in (src..dst).rev() {
				self.reorder(Action::MoveHand {
					from: num::byte(k),
					to: num::byte(k + 1),
				});
			}
			let mut mask = CardMask::EMPTY;
			mask.insert(src);
			mask.insert(src + 1);
			mask
		} else {
			order.iter().copied().collect()
		}
	}

	/// Counts a step and takes its move.
	fn finish_step(&mut self, mv: Move<'_>) -> BalStepInfo {
		let clears_before = self.g.run.blinds_cleared;
		let mut info = BalStepInfo::default();
		let before = self.rewards.tally();
		self.steps += 1;
		info.reward -= self.cfg.step_cost;
		match mv {
			Move::Illegal => info.illegal = true,
			Move::Plain(act) => self.step_valid_action(act, None, &mut info),
			Move::ReorderJokers(order) => {
				self.jokers_reordered = true;
				info.reorder_unneeded = !order_may_matter(&self.g);
				info.reward -= self.cfg.toggle_cost;
				if order.iter().copied().eq(0..order.len()) {
					// No move_joker line exists for an identity permutation; preserve the gate.
					self.recorder.push(Step::ReorderIdentity);
				}
				self.reorder_jokers(order);
				self.auto_advance(&mut info);
			}
			Move::ReorderHand(order) => {
				self.hand_reordered = true;
				info.reward -= self.cfg.toggle_cost;
				self.reorder_hand(order);
				// Explicit gate distinguishes this action from sort/drag evidence and PLAY moves.
				self.recorder.push(Step::ReorderHandGate);
			}
			Move::Select(selection) => {
				self.step_valid_action(None, Some(selection), &mut info);
			}
		}
		self.show_forced_cards();
		self.finalize_step_info(before, &mut info);
		let clears_after = self.g.run.blinds_cleared;
		let delta = clears_after.saturating_sub(clears_before);
		// `Run::blinds_cleared` also counts skipped blinds. A marker from
		// `end_round` after the step's initial progress identifies a physical
		// clear; auto-advance can only take non-selection actions.
		info.blind_clear_prefix_count = i32::from(self.g.last_blind_clear
			.is_some_and(|(count, _)| clears_before < count && count <= clears_after));
		info.blind_clear_prefix_exact = delta == 1 && !info.illegal
			&& self.g.last_blind_clear == Some((clears_after, true));
		info
	}

	fn step_valid_action(
		&mut self, plain: Option<Action>, selection: Option<Selection<'_>>, info: &mut BalStepInfo,
	) {
		let prev_state = self.g.flow.state;
		let prev_chips = self.g.round.chips;
		let hands0 = self.g.run.hands_played;
		let mut is_hand_play = false;

		let sim_act = if let Some(Selection { verb: v, order }) = selection {
			if let Some(ht) = hand_verb_target(v) {
				is_hand_play = true;
				let mask = self.hs_order_play(order);
				if self.g.flow.state == State::SelectingHand {
					info.record_play(&self.g.areas, mask, ht);
				}
				Some(Action::Play(mask))
			} else if v == SEL_VERB_DISCARD {
				Some(Action::Discard(order.iter().copied().collect()))
			} else {
				let is_death = verb_card(&self.g.areas, v)
					.is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death));
				let targets = if is_death {
					self.apply_death_reorder(order)
				} else {
					order.iter().copied().collect()
				};
				Some(if v < SEL_VERB_PICK {
					Action::UseConsumable {
						index: num::byte(v - SEL_VERB_USE_CONS),
						targets,
					}
				} else {
					Action::PickPackCard {
						index: num::byte(v - SEL_VERB_PICK),
						targets,
					}
				})
			}
		} else {
			plain
		};

		if sim_act.is_some_and(|act| self.exec_action(act)) {
			self.jokers_reordered = false;
			self.hand_reordered = false;
		} else {
			info.illegal = true;
		}

		if (self.g.run.hands_played - hands0).abs() > f64::EPSILON {
			let hand = self.g.history.last_hand_played;
			info.hand_played = Some(hand.expect("the game names a played hand"));
			info.hand_score = self.g.run.last_hand_score.floor();
			self.rewards.hand_scored(&self.cfg, info);
		}
		if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
			self.rewards
				.blind_beaten(&self.cfg, &self.g.run, self.endless, info);
		}
		if is_hand_play {
			pay_chips(&self.cfg, &self.g.round, &self.g.blind, prev_chips, info);
		}
		self.auto_advance(info);
	}

	fn finalize_step_info(&mut self, before: Tally, info: &mut BalStepInfo) {
		if self.cfg.endless()
			&& !self.g.hypothetical_sort_error()
			&& !self.endless
			&& self.g.run_won()
			&& self.g.flow.state == State::RoundEval
		{
			self.endless = true;
			self.rewards
				.endless_started(&self.cfg, self.g.round.chips, info);
			self.recorder.push(Step::Endless);
			self.auto_advance(info);
		}

		let terminal = self.legality().is_env_terminal();
		let overflow = self.capacity_overflow(&self.g);
		let unsupported = self.g.hypothetical_sort_error();
		info.actor_hand_count = num::id(self.g.areas.hand.cards.len());
		info.actor_joker_count = num::id(self.g.areas.jokers.len());
		info.capacity_overflow = overflow;
		info.unsupported_public_evidence = unsupported;
		let (uniform, ui_sort) = self.g.hypothetical_rng_order_reasons();
		info.approximate_uniform_rng_order = uniform;
		info.approximate_ui_sort_order = ui_sort;
		info.approximate_rng_order = uniform || ui_sort;
		self.legal = if terminal || overflow || unsupported {
			[0; N_ACTIONS]
		} else {
			self.legality().live_mask()
		};
		if overflow || unsupported {
			// Explicit unsupported representation, not a game loss or victory.
			info.truncated = true;
		} else if self.endless && (terminal || self.g.run.ante > self.cfg.endless_ante) {
			info.terminated = true;
			info.won = true;
			let beat = self.g.flow.state != State::GameOver && !terminal;
			self.rewards
				.endless_over(&self.cfg, &self.g.round, &self.g.blind, beat, info);
		} else if terminal {
			info.terminated = true;
			let won = self.g.run_won() && self.g.flow.state != State::GameOver;
			info.won = won;
			info.score = self.g.round.chips;
			if won {
				info.reward += win_reward(&self.cfg, self.g.round.chips);
			} else {
				info.reward += self.cfg.reward_lose;
				if self.cfg.reward_lose_partial && self.g.blind.chips > 0.0 {
					info.reward += lose_partial(&self.cfg, &self.g.round, &self.g.blind);
				}
			}
		} else if self.legality().dead_end(&self.legal) {
			info.terminated = true;
			info.dead_end = true;
			info.score = self.g.round.chips;
			info.reward += self.cfg.reward_lose;
		} else if self.steps >= self.cfg.max_steps {
			info.truncated = true;
		}

		self.rewards.end_step(&self.cfg, &self.g, before, info);
		info.ante = self.g.run.ante;
		info.round = self.g.run.round;
		#[expect(
			clippy::cast_possible_truncation,
			reason = "the game's money is a whole number of dollars; a balance beyond an i32 saturates"
		)]
		let dollars = self.g.run.dollars as i32;
		info.dollars = dollars;
		info.steps = self.steps;
	}
}


#[cfg(test)]
mod public_evidence_gate_tests {
    use super::super::ACT_PLAY;
    use super::*;

    #[test]
    fn exact_blind_clear_prefix_does_not_certify_later_approximation() {
        // Red's standard public birth roster is exact. Checkered's repeated
        // appearances have genuinely uncertain creation order and exercise
        // the original post-clear shuffle approximation path.
        for back in [Back::Red, Back::Checkered] {
            let mut env = BalEnv::try_new(BalConfig { back, ..BalConfig::default() }).expect("config");
            env.reset("PREFIX").expect("actual root");
            let first = env.step_select(2, &[]);
            assert!(!first.illegal && env.g.flow.state == State::SelectingHand);
            env.g.resample_hidden("PREFIXWORLD").expect("public world");
            assert!(!env.g.hypothetical_rng_order_approximate());
            env.g.blind.chips = 1.0;
            env.refresh_core();
            let mut contaminated = env.g.clone();
            contaminated.areas.hypothetical_approx_ui_sort_used = true;
            let clear = env.step_select(i32::try_from(ACT_PLAY).unwrap(), &[0]);
            assert!(!clear.illegal && clear.blind_clear_prefix_count == 1);
            assert!(clear.blind_clear_prefix_exact);
            let ambiguous = back == Back::Checkered;
            assert_eq!(clear.approximate_uniform_rng_order, ambiguous, "{back:?}");
            assert_eq!(clear.approximate_rng_order, ambiguous, "{back:?}");
            let stale = env.step_select(-1, &[]);
            assert!(stale.illegal && stale.blind_clear_prefix_count == 0 && !stale.blind_clear_prefix_exact);
            env.g = contaminated;
            env.refresh_core();
            env.legal = env.legality().mask();
            let uncertain = env.step_select(i32::try_from(ACT_PLAY).unwrap(), &[0]);
            assert!(!uncertain.illegal && uncertain.blind_clear_prefix_count == 1);
            assert!(uncertain.approximate_rng_order && uncertain.approximate_ui_sort_order);
            assert!(!uncertain.blind_clear_prefix_exact);
        }
    }

    #[test]
    fn skipped_blind_is_not_a_physical_clear_prefix() {
        let mut env = BalEnv::try_new(BalConfig::default()).expect("config");
        env.reset("PREFIXSKIP").expect("actual root");
        let skip = env.step_select(i32::try_from(crate::balatro::ACT_SKIP_BLIND).unwrap(), &[]);
        assert!(!skip.illegal && env.g.run.skips == 1.0);
        assert_eq!(skip.blind_clear_prefix_count, 0);
        assert!(!skip.blind_clear_prefix_exact);
    }

    #[test]
    fn clear_prefix_records_mr_bones_not_an_ordinary_nonclear_or_loss() {
        use crate::data::Joker;
        use crate::inject::Inject;
        let mut env = BalEnv::try_new(BalConfig::default()).expect("config");
        env.reset("PREFIXSAVE").expect("actual root");
        assert!(!env.step_select(2, &[]).illegal);
        env.g.blind.chips = 1000.0;
        env.g.round.chips = 250.0;
        env.g.round.hands_left = 2.0;
        env.refresh_core();
        let mut last_hand = env.g.clone();
        let play = i32::try_from(ACT_PLAY).expect("play action index");
        let nonclear = env.step_select(play, &[0]);
        assert!(!nonclear.illegal && !nonclear.terminated);
        assert!(nonclear.blind_clear_prefix_count == 0 && !nonclear.blind_clear_prefix_exact);
        last_hand.round.hands_left = 1.0;
        env.g = last_hand.clone();
        env.refresh_core();
        env.legal = env.legality().mask();
        let loss = env.step_select(play, &[0]);
        assert!(!loss.illegal && loss.terminated && !loss.won);
        assert!(loss.blind_clear_prefix_count == 0 && !loss.blind_clear_prefix_exact);
        env.g = last_hand;
        env.g.inject(Inject::joker(Joker::MrBones));
        env.refresh_core();
        env.legal = env.legality().mask();
        let saved = env.step_select(play, &[0]);
        assert!(!saved.illegal && !saved.terminated);
        assert!(saved.blind_clear_prefix_count == 1 && saved.blind_clear_prefix_exact);
    }

    #[test]
    fn unsupported_hypothetical_sort_cannot_be_a_terminal_label() {
        let mut env = BalEnv::try_new(BalConfig::default()).expect("config");
        env.reset("SORTGATE").expect("actual root");
        assert!(!env.game().hypothetical_sort_error());
        // Emulate an unsupported tie encountered during the final physical
        // draw: the terminal game state must not bypass public grading.
        env.g.areas.hypothetical_sort_error = true;
        env.g.flow.state = State::GameOver;
        let mut info = BalStepInfo::default();
        env.finalize_step_info(env.rewards.tally(), &mut info);
        assert!(info.unsupported_public_evidence && info.truncated);
        assert!(!info.terminated && !info.won && !info.capacity_overflow);
        assert_eq!(env.legal, [0; N_ACTIONS]);
        assert!(env.g.resample_hidden("SORTNEXT").is_err());
    }
}
