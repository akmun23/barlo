//! The native environment (`sim::balatro`) against the game it wraps: what
//! it lets a policy declare is what the game scores, what it hides stays
//! hidden, and what it reports is the game's state.

use std::mem;
use std::sync::Arc;

use sim::balatro::{
	ACT_DISCARD, ACT_PLAY, ACT_PLAY_HAND, ACT_REROLL_BOSS, ACT_SELL_JOKER, ACT_SELECT_BLIND, BalConfig, BalEnv, HCTX_FORCED, HS_CTX,
	N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, SPEC_WIDTH, SelSpec, StartPoint,
	deck_metrics, sel_verb_index,
};
use sim::data::{Back, BlindKind, Enhancement, HandType, Joker, Rank, Seal, Suit, TagKind, Voucher};
use sim::hand_eval::{self, EvalFlags};
use sim::inject::Inject;
use sim::rng::Xorshift;
use sim::{Action, Forced, Game, Kind, PlayingCard, Stake, num};

/// An environment whose episode starts in `game`.
fn env_at(game: Game, cfg: BalConfig) -> BalEnv {
	let mut env = BalEnv::try_new(cfg).expect("the tests' options are valid");
	let start = StartPoint {
		game,
		script: String::new(),
		id: Some(0),
		reorder_locked: false,
		hand_reorder_locked: false,
	};
	env.set_start(Some(Arc::new(start)), false);
	env.reset("START").expect("feasible test world");
	env
}

/// Everything an environment shows a policy.
#[derive(PartialEq)]
struct Seen {
	obs: Vec<f32>,
	sel: [f32; SEL_F],
	mask: [u8; N_ACTIONS],
	specs: [i32; N_SEL_VERBS * SPEC_WIDTH],
	hctx: [i32; HS_CTX],
}

fn see(env: &mut BalEnv) -> Seen {
	let mut seen = Seen {
		obs: vec![0.0; OBS_SIZE],
		sel: [0.0; SEL_F],
		mask: [0; N_ACTIONS],
		specs: [0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: [0; HS_CTX],
	};
	env.write_all_obs(
		&mut seen.obs,
		&mut seen.sel,
		&mut seen.mask,
		&mut seen.specs,
		&mut seen.hctx,
	);
	seen
}

fn shown(game: &Game, hide_face_down: bool) -> Seen {
	let cfg = BalConfig {
		hide_face_down,
		..BalConfig::default()
	};
	see(&mut env_at(game.clone(), cfg))
}

/// A new run of the seed, at the start of its first round.
fn first_round(seed: &str) -> Game {
	let mut game = Game::new_run(seed, Back::Red, Stake::White);
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	game
}

/// A game in its first round, holding `jokers` and exactly the hand `cards`.
fn round_with(jokers: &[Joker], cards: &[(Rank, Suit)]) -> Game {
	let mut game = Game::new_run("COREENV", Back::Red, Stake::White);
	for &joker in jokers {
		game.inject(Inject::joker(joker));
	}
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	let hand = &mut game.areas.hand.cards;
	hand.truncate(cards.len());
	assert_eq!(hand.len(), cards.len(), "the hand is dealt enough cards");
	for (card, &(rank, suit)) in hand.iter_mut().zip(cards) {
		(card.rank, card.suit) = (rank, suit);
	}
	// The staged cards are not the ones the public history tells of.
	game.reset_public_target_history();
	game
}

const STRAIGHT_FLUSH: usize = HandType::StraightFlush.index();

/// A straight and a flush that Four Fingers finds in five cards without one
/// suit holding the straight.
const SPLIT_STRAIGHT_FLUSHES: [[(Rank, Suit); 5]; 2] = [
	[
		(Rank::Two, Suit::Hearts),
		(Rank::Three, Suit::Hearts),
		(Rank::Four, Suit::Hearts),
		(Rank::Five, Suit::Clubs),
		(Rank::King, Suit::Hearts),
	],
	[
		(Rank::Two, Suit::Hearts),
		(Rank::Three, Suit::Hearts),
		(Rank::Four, Suit::Hearts),
		(Rank::Seven, Suit::Hearts),
		(Rank::Five, Suit::Clubs),
	],
];

#[test]
fn a_straight_flush_four_fingers_makes_across_suits_can_be_declared_and_scores() {
	let declare = ACT_PLAY_HAND + STRAIGHT_FLUSH;
	for cards in SPLIT_STRAIGHT_FLUSHES {
		let mut env = env_at(
			round_with(&[Joker::FourFingers], &cards),
			BalConfig::default(),
		);
		assert_eq!(see(&mut env).mask[declare], 1, "{cards:?} can be declared");
		let info = env.step_select(num::id(declare), &[0, 1, 2, 3, 4]);
		assert!(!info.illegal, "{cards:?} can be picked");
		assert_eq!(
			(info.hand_played, info.hs_declared),
			(Some(HandType::StraightFlush), Some(STRAIGHT_FLUSH)),
			"{cards:?} is scored as declared"
		);

		let mut plain = env_at(round_with(&[], &cards), BalConfig::default());
		assert_eq!(see(&mut plain).mask[declare], 0, "not without Four Fingers");
	}
}

/// A hand of eight cards of few suits and ranks, so that straights and
/// flushes are common.
fn crowded_hand(rng: &mut Xorshift) -> Vec<(Rank, Suit)> {
	(0..8)
		.map(|_| {
			let suit = if rng.chance(0.7) {
				Suit::Hearts
			} else {
				Suit::Clubs
			};
			(Rank::ALL[rng.below(8)], suit)
		})
		.collect()
}

#[test]
fn the_picks_of_a_declared_straight_flush_are_the_ones_the_scorer_completes() {
	let verb = sel_verb_index(ACT_PLAY_HAND + STRAIGHT_FLUSH).expect("a selection verb");
	let rng = &mut Xorshift::new(0x5eed);
	let (mut stops, mut narrowed) = (0, 0);
	for round in 0..240 {
		let flags = EvalFlags {
			four_fingers: round % 4 != 0,
			shortcut: round % 3 == 0,
			smeared: false,
		};
		let mut jokers = Vec::new();
		if flags.four_fingers {
			jokers.push(Joker::FourFingers);
		}
		if flags.shortcut {
			jokers.push(Joker::Shortcut);
		}
		let cards = crowded_hand(rng);
		let env = env_at(round_with(&jokers, &cards), BalConfig::default());
		let hand = &env.game().areas.hand.cards;
		let selections: Vec<u32> = (0..1u32 << hand.len())
			.filter(|set| set.count_ones() <= 5)
			.collect();
		let scores = |set: u32| {
			let picked: Vec<&PlayingCard> = (0..hand.len())
				.filter(|i| set >> i & 1 != 0)
				.map(|i| &hand[i])
				.collect();
			hand_eval::evaluate(&picked, flags).has(HandType::StraightFlush)
		};
		let complete: Vec<u32> = selections.iter().copied().filter(|&s| scores(s)).collect();
		for &picked in &selections {
			let reaches = |card: usize| {
				let with = picked | 1 << card;
				with != picked && complete.iter().any(|&set| set & with == with)
			};
			let expected: u32 = (0..hand.len())
				.filter(|&card| reaches(card))
				.map(|card| 1 << card)
				.sum();
			let any_five = SelSpec {
				lo: 1,
				hi: 5,
				eligible: 0,
			};
			let rule = env.pick_rule(verb, &any_five, picked, 0);
			let (allowed, stop) = (rule.cards, rule.can_stop);
			let what = format!("{cards:?} with {flags:?} after picking {picked:#b}");
			assert_eq!(allowed, expected, "the next cards of {what}");
			assert_eq!(stop, complete.contains(&picked), "stopping in {what}");
			stops += u32::from(stop);
			narrowed += u32::from(allowed != 0 && allowed.count_ones() + picked.count_ones() < 8);
		}
	}
	assert!(
		stops > 100 && narrowed > 100,
		"{stops} stop states and {narrowed} narrowed states, need over 100 each"
	);
}

#[test]
fn hiding_face_down_cards_shows_the_same_whichever_unseen_card_is_in_the_hand() {
	let mut game = first_round("HIDDEN");
	let dealt = &mut game.areas.hand.cards[2];
	(dealt.core.face_down, dealt.wheel_flipped) = (true, true);
	let (rank, suit) = (dealt.rank, dealt.suit);
	let twin = &mut game.areas.deck[0];
	(twin.rank, twin.suit, twin.seal) = (rank, suit, Some(Seal::Red));

	let mut swapped = game.clone();
	let areas = &mut swapped.areas;
	let (in_hand, in_deck) = (&mut areas.hand.cards[2], &mut areas.deck[0]);
	mem::swap(in_hand, in_deck);
	mem::swap(&mut in_hand.core.face_down, &mut in_deck.core.face_down);
	mem::swap(&mut in_hand.wheel_flipped, &mut in_deck.wheel_flipped);

	assert!(
		shown(&game, false) != shown(&swapped, false),
		"the two games show different cards"
	);
	assert!(
		shown(&game, true) == shown(&swapped, true),
		"with face-down cards hidden they show the same"
	);
}

/// Where the observation's rows of the hand cards start, how many they are
/// and how long each is.
fn hand_rows() -> (usize, usize, usize) {
	let start = group_offset("hand");
	let hand = OBS_GROUPS
		.iter()
		.find(|group| group.name == "hand")
		.expect("the observation has hand rows");
	(start, hand.rows, hand.columns)
}

#[test]
fn public_stone_rows_hide_original_pips_and_keep_their_actual_chip_bonus() {
	for jokers in [&[][..], &[Joker::Vampire][..]] {
		let mut a = round_with(jokers, &[(Rank::Two, Suit::Hearts), (Rank::King, Suit::Clubs)]);
		a.areas.hand.cards[0].enhancement = Enhancement::Stone;
		a.areas.hand.cards[0].perma_bonus = 7.0;
		a.areas.deck[0].enhancement = Enhancement::Stone;
		let mut b = a.clone();
		for c in [&mut b.areas.hand.cards[0], &mut b.areas.deck[0]] {
			(c.rank, c.suit, c.orig_suit) = (Rank::Ace, Suit::Diamonds, Suit::Diamonds);
		}
		let (start, _, columns) = hand_rows();
		let public = shown(&a, true);
		assert!(public == shown(&b, true), "public flat rows reveal original Stone pips");
		assert!(shown(&a, false) != shown(&b, false), "open inspection still has actual pips");
		assert_eq!(&public.obs[start+2..start+4], &[0.0, 0.0]);
		assert_eq!(public.obs[start+16], 57.0);
		assert_eq!(public.obs[start+columns+2], f32::from(Rank::King.id()));
		assert_eq!(public.mask[ACT_PLAY], 1, "generic play stays legal");
	}
}

/// A round whose one joker is `joker`, face down, with hand cards that every
/// joker that marks cards marks, and the same game with a plain Joker there.
fn face_down_joker_and_plain(joker: Joker) -> (Game, Game) {
	let mut game = round_with(&[joker], &[(Rank::Two, Suit::Hearts); 3]);
	let round = game.round;
	let hand = &mut game.areas.hand.cards;
	(hand[0].rank, hand[0].suit) = (round.idol_card.rank, round.idol_card.suit);
	(hand[1].rank, hand[1].suit) = (round.mail_rank.rank, round.ancient_suit);
	hand[2].suit = round.castle_suit;
	game.areas.jokers[0].core.face_down = true;
	let mut plain = game.clone();
	plain.areas.jokers[0].kind = Kind::Joker(Joker::Joker);
	(game, plain)
}

#[test]
fn hiding_face_down_cards_shows_the_same_whichever_joker_lies_face_down() {
	let (start, rows, columns) = hand_rows();
	let hand = start..start + rows * columns;
	for joker in [Joker::Idol, Joker::Mail, Joker::Ancient, Joker::Castle] {
		let (game, plain) = face_down_joker_and_plain(joker);
		assert!(
			shown(&game, false).obs[hand.clone()] != shown(&plain, false).obs[hand.clone()],
			"{joker:?} shows on the hand cards"
		);
		assert!(
			shown(&game, true) == shown(&plain, true),
			"a face-down {joker:?} shows nothing"
		);
	}
}

#[test]
fn a_face_down_joker_the_deck_view_counts_with_shows_unless_it_is_debuffed() {
	let (start, rows, columns) = hand_rows();
	let hand = start..start + rows * columns;
	for joker in [Joker::Smeared, Joker::Pareidolia] {
		let (mut game, mut plain) = face_down_joker_and_plain(joker);
		assert!(
			shown(&game, true).obs[hand.clone()] != shown(&plain, true).obs[hand.clone()],
			"a face-down {joker:?} shows on the hand cards"
		);
		game.areas.jokers[0].core.debuff = true;
		plain.areas.jokers[0].core.debuff = true;
		assert!(
			shown(&game, true) == shown(&plain, true),
			"a debuffed face-down {joker:?} shows nothing"
		);
	}
}

#[test]
fn smeared_declarations_use_only_public_witnesses() {
	use sim::game::{BlindSlot, BlindStatus};
	use sim::joker_belief::public_joker_active;

	let make = |joker| {
		let mut g = Game::new_run("SMEAR-BOUNDARY", Back::Red, Stake::Gold);
		g.run.ante = 8;
		g.blind_select.boss = BlindKind::FinalAcorn;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.blind_select.states[BlindSlot::Small] = BlindStatus::Skipped;
		g.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
		for c in &mut g.areas.deck {
			c.enhancement = Enhancement::Wild;
		}
		g.inject(Inject::joker(joker));
		g.step_observed(Action::SelectBlind).unwrap();
		assert!(g.areas.jokers[0].core.face_down);
		assert_eq!(g.areas.jokers[0].core.sell_cost, 3.0);
		g
	};
	let (mut smeared, mut golden) = (make(Joker::Smeared), make(Joker::Golden));
	// Legal Acorn transition: Wild cards count all four suits either way.
	assert_eq!(shown(&smeared, true).hctx, shown(&golden, true).hctx);
	assert_eq!(shown(&smeared, true).mask, shown(&golden, true).mask);
	// Synthetic diagnostic only, not a naturally reachable stock Acorn
	// state: debuffed Wilds use printed suits for flushes, but their public
	// scoring-suit flags are zero and cannot establish Smeared.
	for g in [&mut smeared, &mut golden] {
		for c in g.areas.hand.cards.iter_mut().chain(&mut g.areas.deck) {
			c.core.debuff = true;
		}
		*g = Game::from_dump(&g.to_dump()).unwrap();
		assert_eq!(public_joker_active(g, Joker::Smeared), None);
	}
	let (a, b) = (shown(&smeared, true), shown(&golden, true));
	assert_eq!(a.obs, b.obs);
	assert_eq!(a.sel, b.sel);
	assert_eq!(a.hctx, b.hctx);
	assert_eq!(a.mask, b.mask);
	assert_eq!(a.specs, b.specs);
	assert_eq!(a.mask[ACT_PLAY], 1, "generic play remains legal");
	assert_ne!(shown(&smeared, false).hctx, shown(&golden, false).hctx);
	// A shown Joker is known even with no deck-view scoring witness.
	smeared.areas.jokers[0].core.face_down = false;
	assert_eq!(public_joker_active(&smeared, Joker::Smeared), Some(true));
	assert_eq!(shown(&smeared, true).hctx, shown(&smeared, false).hctx);
	smeared.areas.jokers[0].core.debuff = true;
	assert_eq!(public_joker_active(&smeared, Joker::Smeared), Some(false));
	assert_eq!(shown(&smeared, true).hctx, b.hctx);
}

#[test]
fn a_visible_debuffed_face_or_suit_joker_does_not_change_card_features() {
	let (start, rows, columns) = hand_rows();
	let hand = start..start + rows * columns;
	for joker in [Joker::Smeared, Joker::Pareidolia] {
		let mut game = round_with(&[joker], &[(Rank::Two, Suit::Hearts); 3]);
		let plain = round_with(&[], &[(Rank::Two, Suit::Hearts); 3]);
		for hide in [true, false] {
			assert_ne!(
				shown(&game, hide).obs[hand.clone()],
				shown(&plain, hide).obs[hand.clone()],
				"an active {joker:?} changes card features"
			);
		}
		game.areas.jokers[0].core.debuff = true;
		for hide in [true, false] {
			assert_eq!(
				shown(&game, hide).obs[hand.clone()],
				shown(&plain, hide).obs[hand.clone()],
				"a visible but debuffed {joker:?} cannot change card features"
			);
		}
	}
}

#[test]
fn overflow_is_explicit_censor_not_game_loss() {
    let mut game = first_round("FORCED");
    let areas = &mut game.areas;
    areas.hand.cards.extend(areas.deck.drain(..20));
    let mut env = env_at(game, BalConfig::default());
    assert!(see(&mut env).mask.iter().all(|&m| m == 0));
    let info = env.step_select(num::id(ACT_PLAY), &[0]);
    assert!(info.capacity_overflow && info.truncated && !info.terminated && !info.won);
    assert!(info.actor_hand_count > 24);
    let mut game = first_round("JOKER-OVERFLOW");
    for _ in 0..21 { game.inject(Inject::Joker { joker: Joker::Joker, edition: Some(sim::data::Edition::Negative), eternal: false }); }
    let mut env = env_at(game, BalConfig::default());
    assert!(see(&mut env).mask.iter().all(|&m| m == 0));
    let info = env.step_select(num::id(ACT_PLAY), &[0]);
    assert!(info.capacity_overflow && info.truncated && !info.terminated && !info.won);
    assert_eq!(info.actor_joker_count, 21);
}

#[test]
fn bell_discards_still_implicitly_include_the_forced_card() {
    let mut game = first_round("BELL");
    game.blind.kind = Some(BlindKind::FinalBell);
    game.round.discards_left = 4.0;
    game.areas.hand.cards[3].forced = Forced::Locked { place: 0 };
    let mut env = env_at(game, BalConfig::default());
    let seen = see(&mut env);
    let v = sel_verb_index(ACT_DISCARD).expect("discard selection");
    assert_eq!(seen.specs[v * SPEC_WIDTH + 2] & (1 << 3), 0);
    assert_ne!(seen.hctx[3] & HCTX_FORCED, 0);
    assert!(!env.step_select(num::id(ACT_DISCARD), &[0]).illegal);
}

#[test]
fn a_round_that_starts_without_discards_is_not_a_dead_end() {
	let mut game = Game::new_run("NODISCARD", Back::Red, Stake::White);
	game.inject(Inject::Joker {
		joker: Joker::Burglar,
		edition: None,
		eternal: true,
	});
	let mut env = env_at(game, BalConfig::default());
	let info = env.step_select(num::id(ACT_SELECT_BLIND), &[]);
	assert_eq!(env.game().round.discards_left, 0.0, "Burglar took them");
	assert_eq!(
		(info.illegal, info.terminated, info.dead_end),
		(false, false, false)
	);
	assert_eq!(see(&mut env).mask[ACT_PLAY], 1, "a hand can be played");
}

#[test]
fn a_step_reports_debt_as_negative_dollars() {
	let mut game = first_round("DEBT");
	game.run.dollars = -3.0;
	let mut env = env_at(game, BalConfig::default());
	let info = env.step_select(num::id(ACT_DISCARD), &[0]);
	assert_eq!((info.illegal, info.dollars), (false, -3));
}

/// The offset of the observation group `name`.
fn group_offset(name: &str) -> usize {
	OBS_GROUPS
		.iter()
		.take_while(|group| group.name != name)
		.map(|group| group.rows * group.columns)
		.sum()
}

/// The last hand's score over the blind's chips that the round context
/// shows, for a game whose last hand scored `score`.
fn blind_share_seen(score: f64) -> (f32, f64) {
	let mut game = first_round("SHARE");
	game.history.last_hand_played = Some(HandType::Pair);
	game.run.last_hand_score = score;
	let chips = game.blind.chips;
	let mut env = env_at(game, BalConfig::default());
	(see(&mut env).obs[group_offset("round_ctx") + 3], chips)
}

#[test]
fn a_huge_last_hand_shows_a_finite_log_share_of_the_blind() {
	let (seen, chips) = blind_share_seen(1e300);
	assert!(seen.is_finite(), "{seen}");
	let want = num::feat(1e300_f64.ln() - chips.ln());
	assert!((seen - want).abs() < 1e-3, "{seen} vs {want}");
}

#[test]
fn an_infinite_last_hand_shows_finite_round_features() {
	let (seen, chips) = blind_share_seen(f64::INFINITY);
	let want = num::feat(f64::MAX.ln() - chips.ln());
	assert!((seen - want).abs() < 1e-3, "{seen} vs {want}");
	let mut game = first_round("SHARE");
	game.history.last_hand_played = Some(HandType::Pair);
	game.run.last_hand_score = f64::INFINITY;
	game.run.last_hand_chips = f64::INFINITY;
	game.run.last_hand_mult = f64::NAN;
	let mut env = env_at(game, BalConfig::default());
	let off = group_offset("round_ctx");
	let obs = see(&mut env).obs;
	assert!(
		obs[off..off + 4].iter().all(|x| x.is_finite()),
		"{:?}",
		&obs[off..off + 4]
	);
	assert_eq!(obs[off + 2], 0.0);
}

#[test]
fn a_hand_below_the_blind_shows_a_negative_log_share() {
	let (seen, chips) = blind_share_seen(10.0);
	assert!(seen < 0.0, "{seen}");
	let want = 11.0_f64.ln() - chips.ln();
	assert!((f64::from(seen) - want).abs() < 1e-5, "{seen} vs {want}");
}

#[test]
fn a_standard_deck_has_full_entropy_and_unreachable_cards_past_its_turns() {
	let game = first_round("DECKFIX");
	let m = deck_metrics(&game);
	assert!(
		(m.rank_entropy - 13f64.log2()).abs() < 1e-12,
		"rank entropy {}",
		m.rank_entropy
	);
	assert!(
		(m.suit_entropy - 2.0).abs() < 1e-12,
		"suit entropy {}",
		m.suit_entropy
	);
	assert!(
		(m.idol_entropy - 52f64.log2()).abs() < 1e-12,
		"idol entropy {}",
		m.idol_entropy
	);
	// Red at White stake: 8 cards in hand, 4 hands and 4 discards
	assert_eq!((m.cards, m.unreachable), (52, 52.0 - 8.0 - 5.0 * 7.0));
}

#[test]
fn ten_copies_of_one_card_have_no_entropy() {
	let mut game = Game::new_run("DECKFIX", Back::Red, Stake::White);
	let deck = &mut game.areas.deck;
	deck.truncate(10);
	for card in deck.iter_mut() {
		(card.rank, card.suit) = (Rank::Ace, Suit::Hearts);
	}
	let m = deck_metrics(&game);
	assert_eq!(
		(m.rank_entropy, m.suit_entropy, m.idol_entropy),
		(0.0, 0.0, 0.0)
	);
}

#[test]
fn a_round_start_reports_the_deck_and_pays_nothing_for_the_start_deck() {
	let mut game = Game::new_run("DECKFIX", Back::Red, Stake::White);
	for card in game.areas.deck.iter_mut().take(20) {
		(card.rank, card.suit) = (Rank::Ace, Suit::Hearts);
	}
	let cfg = BalConfig {
		reward_deckfix: 1.0,
		..BalConfig::default()
	};
	let mut env = env_at(game, cfg);
	let (now, low) = env.deck_entropy();
	assert!(now < 52f64.log2() && now == low, "{now} {low}");
	let info = env.step_select(num::id(ACT_SELECT_BLIND), &[]);
	assert_eq!((info.deck_drop, info.reward), (0.0, 0.0));
	let m = deck_metrics(env.game());
	let at_start = info.deck_metrics.expect("the blind's round starts");
	assert_eq!(at_start.idol_entropy, m.idol_entropy);
	assert_eq!(at_start.unreachable, m.unreachable);
	assert_eq!(at_start.cards, 52);
	let info = env.step_select(num::id(ACT_DISCARD), &[0]);
	assert!(
		info.deck_metrics.is_none(),
		"only the round's first step is its start"
	);
}

#[test]
fn options_that_break_the_episode_or_its_rewards_are_refused() {
	let refused = |cfg: BalConfig| BalEnv::try_new(cfg).unwrap_err().to_string();
	let money = |money_per_reward| BalConfig {
		reward_money: true,
		money_per_reward,
		..BalConfig::default()
	};
	let deckfix = |reward_deckfix| BalConfig {
		reward_deckfix,
		..BalConfig::default()
	};
	assert_eq!(
		refused(BalConfig {
			max_steps: 0,
			..BalConfig::default()
		}),
		"max_steps must be positive, got 0"
	);
	for x in [0.0, -15.0, f32::NAN, f32::INFINITY] {
		assert!(refused(money(x)).starts_with("reward_money needs"), "{x}");
	}
	assert_eq!(
		refused(BalConfig {
			reward_best_score: true,
			..money(15.0)
		}),
		"reward_best_score and reward_money are exclusive"
	);
	for x in [-1.0, f32::NAN, f32::INFINITY] {
		assert!(
			refused(deckfix(x)).starts_with("reward_deckfix must"),
			"{x}"
		);
	}
}


#[test]
fn preboss_sale_can_fund_directors_cut_before_selecting() {
	let mut g = Game::new_run("SELLBOSS", Back::Red, Stake::White);
	g.blind_select.skip_tags.small = Some(TagKind::Economy);
	g.blind_select.skip_tags.big = Some(TagKind::Economy);
	g.step(Action::SkipBlind).unwrap();
	g.step(Action::SkipBlind).unwrap();
	g.inject(Inject::Voucher(Voucher::DirectorsCut));
	g.inject(Inject::joker(Joker::Joker));
	g.run.dollars = 9.0;
	assert!(g.check(Action::RerollBoss).is_err());
	assert!(g.check(Action::SellJoker(0)).is_ok());
	let mut env = env_at(g, BalConfig::default());
	let m = see(&mut env).mask;
	assert_eq!((m[ACT_SELECT_BLIND], m[ACT_SELL_JOKER], m[ACT_REROLL_BOSS]), (1, 1, 0));
	assert!(!env.step_select(num::id(ACT_SELL_JOKER), &[]).illegal);
	assert_eq!(see(&mut env).mask[ACT_REROLL_BOSS], 1);
	assert!(!env.step_select(num::id(ACT_REROLL_BOSS), &[]).illegal);
	assert!(env.game().blind_select.boss_rerolled);
}

#[test]
fn psychic_short_play_matador_and_midround_luchador_remain_legal() {
	let mut g = first_round("PSYCHICSALE");
	g.inject(Inject::joker(Joker::Matador));
	g.inject(Inject::joker(Joker::Luchador));
	g.blind.kind = Some(BlindKind::Psychic);
	g.blind.chips = 1_000_000.0;
	let cash = g.run.dollars;
	let mut env = env_at(g, BalConfig::default());
	assert_eq!(see(&mut env).mask[ACT_PLAY], 1);
	assert_eq!(see(&mut env).hctx[28], 1);
	assert!(!env.step_select(num::id(ACT_PLAY), &[0]).illegal);
	assert_eq!(env.game().run.dollars, cash + 8.0);
	assert_eq!(env.game().round.chips, 0.0);
	assert_eq!(see(&mut env).mask[ACT_SELL_JOKER + 1], 1);
	assert!(!env.step_select(num::id(ACT_SELL_JOKER + 1), &[]).illegal);
	assert!(env.game().blind.disabled);
	assert!(!env.step_select(num::id(ACT_PLAY), &[0]).illegal);
	assert!(env.game().round.chips > 0.0);
}

#[test]
fn voucher_rollback_keeps_boss_and_changes_only_ante_budget() {
	let mut g = Game::new_run("ROLLBACK", Back::Red, Stake::White);
	g.run.ante = 4;
	let boss = g.blind_select.boss;
	let hands = g.round.base_hands;
	let discards = g.round.base_discards;
	g.inject(Inject::Voucher(Voucher::Hieroglyph));
	assert_eq!((g.run.ante, g.round.base_hands, g.round.base_discards), (3, hands - 1.0, discards));
	g.inject(Inject::Voucher(Voucher::Petroglyph));
	assert_eq!((g.run.ante, g.round.base_hands, g.round.base_discards), (2, hands - 1.0, discards - 1.0));
	assert_eq!(g.blind_select.boss, boss);
}

#[test]
fn double_investment_tag_pays_twice_after_boss() {
	let mut g = Game::new_run("DOUBLETAG", Back::Red, Stake::White);
	g.blind_select.skip_tags.small = Some(TagKind::Double);
	g.blind_select.skip_tags.big = Some(TagKind::Investment);
	g.step(Action::SkipBlind).unwrap();
	g.step(Action::SkipBlind).unwrap();
	assert_eq!(g.tags.held.iter().filter(|t| t.kind == TagKind::Investment && !t.triggered).count(), 2);
	g.step(Action::SelectBlind).unwrap();
	g.run.dollars = 0.0;
	g.round.chips = g.blind.chips;
	let boss_reward = g.blind.dollars;
	let mut control = g.clone();
	control.tags.held.clear();
	let play = Action::Play(sim::CardMask::first(5));
	control.step(play).unwrap();
	g.step(play).unwrap();
	assert_eq!(control.round.cash_out, boss_reward + control.round.hands_left);
	assert_eq!(g.round.cash_out - control.round.cash_out, 50.0);
}

#[test]
fn green_deck_rent_and_interest_follow_visible_round_budget() {
	for (back, green) in [(Back::Green, true), (Back::Red, false)] {
		let mut g = Game::new_run("GREENRENT", back, Stake::Gold);
		g.inject(Inject::joker(Joker::Joker));
		g.areas.jokers[0].ability.rental = true;
		g.step(Action::SelectBlind).unwrap();
		g.run.dollars = 20.0;
		g.round.chips = g.blind.chips;
		g.step(Action::Play(sim::CardMask::first(1))).unwrap();
		assert_eq!(g.run.dollars, 17.0);
		let payout = g.blind.dollars + if green {
			2.0 * g.round.hands_left + g.round.discards_left
		} else { g.round.hands_left + 3.0 };
		assert_eq!(g.round.cash_out, payout);
		g.step(Action::CashOut).unwrap();
		assert_eq!(g.run.dollars, 17.0 + payout);
	}
}


#[test]
fn full_row_orders_reach_the_exact_requested_permutation_and_independent_gates() {
    use sim::balatro::{ACT_REORDER_HAND, ACT_REORDER_JOKERS, MAX_HAND_REORDER_PICKS, MAX_REORDER_PICKS};
    use sim::data::Edition;
    for n in [6, 7, 8, MAX_REORDER_PICKS] {
        let mut game = first_round("LONG-ORDER");
        game.inject(Inject::joker(Joker::Cavendish));
        for _ in 1..n { game.inject(Inject::Joker { joker: Joker::Joker, edition: Some(Edition::Negative), eternal: false }); }
        let ids: Vec<_> = game.areas.jokers.iter().map(|j| j.core.id).collect();
        let order: Vec<i32> = (0..n).rev().map(num::id).collect();
        let mut env = env_at(game.clone(), BalConfig::default());
        let v = sel_verb_index(ACT_REORDER_JOKERS).unwrap();
        let seen = see(&mut env);
        assert_eq!(&seen.specs[v*SPEC_WIDTH..v*SPEC_WIDTH+3], &[num::id(n),num::id(n),(1i32<<n)-1]);
        assert!(env.step_select(num::id(ACT_REORDER_JOKERS), &order[..n-1]).illegal);
        let mut duplicate=order.clone();duplicate[0]=duplicate[1];
        assert!(env.step_select(num::id(ACT_REORDER_JOKERS), &duplicate).illegal);
        assert!(!env.step_select(num::id(ACT_REORDER_JOKERS), &order).illegal);
        assert_eq!(env.game().areas.jokers.iter().map(|j| j.core.id).collect::<Vec<_>>(),ids.into_iter().rev().collect::<Vec<_>>());
        assert_eq!(see(&mut env).mask[ACT_REORDER_JOKERS],0);
    }
    let mut game=first_round("HELD-FULL");
    game.inject(Inject::joker(Joker::Joker));game.inject(Inject::joker(Joker::Jolly));
    let n=MAX_HAND_REORDER_PICKS-game.areas.hand.cards.len();
    game.areas.hand.cards.extend(game.areas.deck.drain(..n));
    game.areas.hand.cards[3].forced=Forced::Locked{place:0};
    let ids:Vec<_>=game.areas.hand.cards.iter().map(|c|c.core.id).collect();
    let mut env=env_at(game,BalConfig{record:true,..BalConfig::default()});
    let order:Vec<i32>=(0..MAX_HAND_REORDER_PICKS).rev().map(num::id).collect();
    assert!(!env.step_select(num::id(ACT_REORDER_HAND),&order).illegal);
    assert_eq!(env.game().areas.hand.cards.iter().map(|c|c.core.id).collect::<Vec<_>>(),ids.into_iter().rev().collect::<Vec<_>>());
    let seen=see(&mut env);
    assert_eq!((seen.mask[ACT_REORDER_HAND],seen.mask[ACT_REORDER_JOKERS]),(0,1));
    assert!(!env.step_select(num::id(ACT_REORDER_JOKERS),&[0,1]).illegal);
    let seen=see(&mut env);
    assert_eq!((seen.mask[ACT_REORDER_HAND],seen.mask[ACT_REORDER_JOKERS]),(0,0));
    assert!(env.script().contains("dbg_reorder_hand") && env.script().contains("dbg_reorder_identity"));
    assert!(env.step_select(num::id(ACT_REORDER_HAND),&order).illegal);
}

#[test]
fn forced_ordered_play_and_death_reach_both_legal_directions() {
    use sim::balatro::ACT_USE_CONS;
    use sim::data::Tarot;
    use sim::inject::Consumable;
    let cards=[(Rank::Queen,Suit::Spades);3];
    let mut game=round_with(&[Joker::Photograph,Joker::HangingChad],&cards);
    game.blind.kind=Some(BlindKind::FinalBell);
    game.areas.hand.cards[0].enhancement=Enhancement::Mult;
    game.areas.hand.cards[1].enhancement=Enhancement::Glass;
    game.areas.hand.cards[2].forced=Forced::Locked{place:0};
    let mut gained=Vec::new();
    for order in [[2,0,1],[0,2,1],[1,0,2]] {
        let mut env=env_at(game.clone(),BalConfig::default());
        assert!(env.step_select(num::id(ACT_PLAY),&[0,1]).illegal);
        let info=env.step_select(num::id(ACT_PLAY),&order);
        assert!(!info.illegal);
        gained.push(info.hand_score);
    }
    assert!(gained[1]>gained[0] && gained[2]>gained[0]);
    game.inject(Inject::Consumable{card:Consumable::Tarot(Tarot::Death),edition:None});
    for (source,target) in [(0usize,2usize),(2,0)] {
        let mut env=env_at(game.clone(),BalConfig::default());
        let id=game.areas.hand.cards[target].core.id;
        let card=&game.areas.hand.cards[source];
        assert!(env.step_select(num::id(ACT_USE_CONS),&[0,1]).illegal);
        assert!(!env.step_select(num::id(ACT_USE_CONS),&[num::id(source),num::id(target)]).illegal);
        let copied=env.game().areas.hand.cards.iter().find(|c|c.core.id==id).unwrap();
        assert_eq!((copied.rank,copied.suit,copied.enhancement,copied.seal,copied.core.edition),(card.rank,card.suit,card.enhancement,card.seal,card.core.edition));
    }
}

#[test]
fn held_full_order_changes_score_and_matches_direct_native_moves() {
    use sim::balatro::ACT_REORDER_HAND;
    let mut game=round_with(&[Joker::RaisedFist],&[(Rank::Ace,Suit::Spades),(Rank::Nine,Suit::Spades),(Rank::Two,Suit::Spades)]);
    game.areas.hand.cards[0].enhancement=Enhancement::Steel;
    let mut base=env_at(game.clone(),BalConfig::default());
    let before=base.step_select(num::id(ACT_PLAY),&[2]).hand_score;
    let mut env=env_at(game.clone(),BalConfig::default());
    assert!(!env.step_select(num::id(ACT_REORDER_HAND),&[1,0,2]).illegal);
    let info=env.step_select(num::id(ACT_PLAY),&[2]);
    assert!(!info.illegal&&info.hand_score>before);
    game.step(Action::MoveHand{from:1,to:0}).unwrap();
    game.step(Action::Play([2usize].into_iter().collect())).unwrap();
    assert_eq!(info.hand_score,game.round.chips);
}


#[test]
fn full_public_order_proposals_score_held_and_long_copy_orders_without_masking() {
    use sim::balatro::{ACT_REORDER_HAND, ACT_REORDER_JOKERS, MAX_PICKS};
    use sim::data::Edition;
    use sim::obs::order_proposals;
    let mut held=round_with(&[Joker::RaisedFist],&[(Rank::Ace,Suit::Spades),(Rank::Nine,Suit::Spades),(Rank::Two,Suit::Spades)]);
    held.areas.hand.cards[0].enhancement=Enhancement::Steel;
    held.blind.chips=1000.0;
    let m=[2usize].into_iter().collect();
    let rows=order_proposals(&held,&[m],false,true);
    assert!(rows.iter().any(|r|r.selector==num::id(sel_verb_index(ACT_REORDER_HAND).unwrap())&&r.features[0]>0.0));
    for r in &rows {assert_eq!(r.picks.len(),MAX_PICKS);assert!(r.picks[3..].iter().all(|&p|p==-1));}
    let mut long=round_with(&[Joker::Blueprint,Joker::Brainstorm,Joker::Photograph,Joker::HangingChad,Joker::Cavendish],&[(Rank::Queen,Suit::Spades),(Rank::Queen,Suit::Hearts),(Rank::Two,Suit::Spades)]);
    for _ in 0..3{long.inject(Inject::Joker{joker:Joker::Joker,edition:Some(Edition::Negative),eternal:false});}
    long.blind.chips=1e7;
    let m=[0usize,1].into_iter().collect();
    let rows=order_proposals(&long,&[m],true,false);
    assert!(!rows.is_empty()&&rows.len()<=6);
    for r in &rows {
        assert_eq!(r.selector,num::id(sel_verb_index(ACT_REORDER_JOKERS).unwrap()));
        let mut p=r.picks[..8].to_vec();p.sort_unstable();assert_eq!(p,(0..8).collect::<Vec<_>>());
        assert!(r.picks[8..].iter().all(|&p|p==-1));
        let mut env=env_at(long.clone(),BalConfig::default());
        assert!(!env.step_select(num::id(ACT_REORDER_JOKERS),&r.picks[..8]).illegal);
    }
    let mut other=long.clone();other.resample_hidden("PUBLIC-ORDER-OTHER").expect("feasible test world");
    assert_eq!(rows,order_proposals(&other,&[m],true,false));
    other.areas.hand.cards[0].core.face_down=true;
    assert!(order_proposals(&other,&[m],true,false).is_empty());
    assert!(!order_proposals(&long,&[m],true,false).is_empty());
}

#[test]
fn round_eval_preserves_sale_use_and_cashout_choices() {
    use sim::balatro::{ACT_CASH_OUT,ACT_SELL_JOKER,ACT_USE_CONS};
    use sim::data::Planet;
    use sim::inject::Consumable;
    let mut game=round_with(&[Joker::RingMaster,Joker::Joker],&[(Rank::Ace,Suit::Spades)]);
    game.inject(Inject::Consumable{card:Consumable::Planet(Planet::Pluto),edition:None});
    game.round.chips=game.blind.chips;
    game.step(Action::Play([0usize].into_iter().collect())).unwrap();
    assert_eq!(game.flow.state,sim::State::RoundEval);
    let payout=game.round.cash_out;
    let mut env=env_at(game,BalConfig::default());
    let obs=see(&mut env);
    assert_eq!((obs.mask[ACT_CASH_OUT],obs.mask[ACT_SELL_JOKER],obs.mask[ACT_USE_CONS]),(1,1,1));
    assert!(!env.step_select(num::id(ACT_SELL_JOKER),&[]).illegal);
    assert_eq!(env.game().flow.state,sim::State::RoundEval);
    assert_eq!(env.game().round.cash_out,payout);
    assert!(!env.game().areas.has_joker(Joker::RingMaster));
    let level=env.game().hands[HandType::HighCard].level;
    assert!(!env.step_select(num::id(ACT_USE_CONS),&[]).illegal);
    assert_eq!(env.game().hands[HandType::HighCard].level,level+1.0);
    assert!(!env.step_select(num::id(ACT_CASH_OUT),&[]).illegal);
    assert_eq!(env.game().flow.state,sim::State::Shop);
}

#[test]
fn exact_actor_capacity_covers_every_public_zone() {
    use sim::balatro::{ACTOR_ZONE_LIMITS, actor_capacity_overflow, actor_zone_counts};
    use sim::game::{OpenPack, Tag};
    use sim::{AnyCard, Card, PackKind, State};
    let normal = first_round("CAPACITY");
    let paged = BalEnv::try_new(BalConfig { voucher_paging: true, ..BalConfig::default() }).unwrap();
    assert!(!actor_capacity_overflow(&normal));
    let card = Card::new(1000, Kind::Joker(Joker::Joker));
    let any = AnyCard::from(card);
    for (i, (_, limit)) in ACTOR_ZONE_LIMITS.into_iter().enumerate() {
        let mut game = normal.clone();
        match i {
            0 => game.areas.hand.cards.resize(limit + 1, normal.areas.hand.cards[0]),
            1 => game.areas.jokers.resize(limit + 1, card),
            2 => game.areas.consumables.resize(limit + 1, card),
            3 => { game.areas.shop_jokers.resize(limit + 1, any); assert!(!actor_capacity_overflow(&game)); game.shop.open = true; },
            4 => { game.areas.shop_vouchers.resize(limit + 1, card); assert!(!actor_capacity_overflow(&game)); game.shop.open = true; },
            5 => { game.areas.shop_boosters.resize(limit + 1, card); assert!(!actor_capacity_overflow(&game)); game.shop.open = true; },
            6 => { game.areas.pack_cards.resize(limit + 1, any); assert!(!actor_capacity_overflow(&game)); game.pack.open = Some(OpenPack {kind: PackKind::Arcana, interrupted: State::Shop}); },
            7 => { game.areas.deck.resize(limit, normal.areas.deck[0]); game.areas.hand.cards[0].core.face_down = true; },
            8 => game.tags.held.resize(limit + 1, Tag {kind: TagKind::Economy, triggered: false, orbital_hand: None, id: 1}),
            _ => unreachable!(),
        }
        assert_eq!(actor_zone_counts(&game)[i], limit + 1);
        assert_eq!(paged.capacity_overflow(&game), i != 4);
        assert!(actor_capacity_overflow(&game), "{}", ACTOR_ZONE_LIMITS[i].0);
    }
}

fn voucher_shop(n: usize) -> Game {
	let mut g = first_round("PAGES");
	g.round.chips = g.blind.chips;
	g.step(Action::Play([0usize].into_iter().collect())).unwrap();
	g.step(Action::CashOut).unwrap();
	g.run.dollars = 50.0;
	let mut offer = g.areas.shop_vouchers[0];
	offer.kind = Kind::Voucher(Voucher::Grabber);
	g.areas.shop_vouchers = (0..n).map(|i| {
		let mut c = offer;
		c.core.id = 1000 + u32::try_from(i).unwrap();
		c.core.cost = f64::from(num::id(i + 1));
		c
	}).collect();
	g
}

#[test]
fn voucher_pages_cover_every_public_index_and_preserve_single_page() {
	use sim::balatro::ACT_REDEEM;
	let cfg = BalConfig { voucher_paging: true, record: true, ..BalConfig::default() };
	for n in [0, 1, 2, 3, 4, 5, 6, 8, 9, 16, 17, 33, 256] {
		let g = voucher_shop(n);
		let mut live = env_at(g.clone(), cfg.clone());
		let indices = live.voucher_pages().unwrap();
		assert_eq!(indices.len(), n.div_ceil(4).max(1));
		assert!(indices.iter().flatten().copied().eq(0..n));
		let mut views = live.voucher_views().unwrap();
		assert!(see(&mut views[0]) == see(&mut live));
		if n <= 4 {
			let mut strict = env_at(g.clone(), BalConfig { record: true, ..BalConfig::default() });
			assert!(see(&mut strict) == see(&mut live));
			if n > 0 {
				let a = num::id(ACT_REDEEM + n - 1);
				assert!(!strict.step_select(a, &[]).illegal);
				assert!(!live.step_mapped(a, &[], num::id(n - 1)).illegal);
				assert_eq!(strict.script(), live.script());
				assert!(see(&mut strict) == see(&mut live));
			}
		}
		for (page, view) in indices.iter().zip(&mut views) {
			let mut reference = g.clone();
			reference.areas.shop_vouchers = page.iter().map(|&i| g.areas.shop_vouchers[i]).collect();
			assert!(see(view) == shown(&reference, cfg.hide_face_down));
			assert_eq!(view.game().areas.shop_vouchers.len(), n);
		}
	}
	let mut closed = first_round("CLOSED");
	closed.areas.shop_vouchers = voucher_shop(17).areas.shop_vouchers;
	let env = env_at(closed, cfg.clone());
	assert_eq!(env.voucher_pages().unwrap(), vec![Vec::<usize>::new()]);
	assert!(env_at(voucher_shop(257), cfg).voucher_pages().is_none());
}

#[test]
fn voucher_redemption_checks_the_actual_offer_and_reindexes_duplicates() {
	use sim::balatro::ACT_REDEEM;
	let mut g = voucher_shop(17);
	g.run.dollars = 0.0;
	g.areas.shop_vouchers[16].core.cost = 0.0;
	g.areas.shop_vouchers[5].core.cost = 0.0;
	let cfg = BalConfig { voucher_paging: true, record: true, ..BalConfig::default() };
	let mut live = env_at(g, cfg);
	let a = num::id(ACT_REDEEM);
	let mut pages = live.voucher_views().unwrap();
	assert_eq!(see(&mut pages[0]).mask[ACT_REDEEM], 0);
	assert_eq!(see(&mut pages[4]).mask[ACT_REDEEM], 1);
	for (action, index, picks) in [(a, 4, &[][..]), (a, 5, &[]), (a+1, 17, &[]), (a, 256, &[]), (a, 16, &[1])] {
		assert!(live.step_mapped(action, picks, index).illegal);
		assert_eq!(live.script(), "");
		assert_eq!(live.game().areas.shop_vouchers.len(), 17);
	}
	assert!(live.step_select(a + 1, &[]).illegal);
	let info = live.step_mapped(a + 1, &[], 5);
	assert!(!info.illegal && !info.truncated && !info.capacity_overflow);
	assert_eq!(live.script(), "redeem 5\n");
	assert_eq!(live.voucher_pages().unwrap()[3], [12, 13, 14, 15]);
	assert_eq!(live.game().areas.shop_vouchers[5].core.cost, 7.0);
	assert!(!live.step_mapped(a + 3, &[], 15).illegal);
	assert!(live.script().starts_with("redeem 5\nredeem 15\n"));
}
