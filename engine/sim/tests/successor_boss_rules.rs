//! Native choices from a shared public board. No preview or hidden draw sets the oracle.

use std::sync::Arc;

use sim::balatro::{ACT_PLAY, ACT_SELECT_BLIND, ACT_SELL_JOKER, BalConfig, BalEnv, StartPoint};
use sim::data::{Back, BlindKind, Joker, Rank, Suit};
use sim::game::{BlindSlot, BlindStatus};
use sim::inject::Inject;
use sim::{Action, Game, Phase, Stake, num};

fn before_boss(ante: i32, boss: BlindKind, jokers: &[Joker]) -> Game {
	let mut g = Game::new_run("BOSSRULE", Back::Red, Stake::White);
	g.run.ante = ante;
	g.blind_select.boss = boss;
	g.blind_select.on_deck = Some(BlindSlot::Boss);
	g.blind_select.states[BlindSlot::Small] = BlindStatus::Skipped;
	g.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
	for &joker in jokers {
		g.inject(Inject::joker(joker));
	}
	g
}

fn showdown(boss: BlindKind, jokers: &[Joker], rank: Rank) -> Game {
	let mut g = before_boss(8, boss, jokers);
	g.step(Action::SelectBlind).unwrap();
	assert_eq!(g.blind.kind, Some(boss));
	for (card, suit) in g
		.areas
		.hand
		.cards
		.iter_mut()
		.zip([Suit::Hearts, Suit::Diamonds])
	{
		card.rank = rank;
		card.suit = suit;
	}
	g
}

fn branch(root: &Game) -> BalEnv {
	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	let start = StartPoint {
		game: root.clone(),
		script: String::new(),
		id: Some(0),
		reorder_locked: false,
		hand_reorder_locked: false,
	};
	env.set_start(Some(Arc::new(start)), false);
	env.reset("BOSSRULE").unwrap();
	env
}

fn step(env: &mut BalEnv, action: usize, picks: &[i32]) -> f64 {
	let info = env.step_select(num::id(action), picks);
	assert!(
		!info.illegal
			&& !info.truncated
			&& !info.capacity_overflow
			&& !info.unsupported_public_evidence,
		"action {action} with {picks:?}: {info:?}"
	);
	info.hand_score
}

#[test]
fn verdant_leaf_selling_golden_restores_ace_chips() {
	let root = showdown(BlindKind::FinalLeaf, &[Joker::Golden], Rank::Ace);
	assert!(!root.blind.disabled);
	assert!(root.areas.hand.cards.iter().all(|c| c.core.debuff));
	let mut kept = branch(&root);
	assert_eq!(step(&mut kept, ACT_PLAY, &[0]), 5.0);
	assert!(!kept.game().blind.disabled);

	let mut sold = branch(&root);
	step(&mut sold, ACT_SELL_JOKER, &[]);
	assert!(sold.game().areas.jokers.is_empty());
	assert!(sold.game().blind.disabled);
	assert!(sold.game().areas.hand.cards.iter().all(|c| !c.core.debuff));
	assert_eq!(step(&mut sold, ACT_PLAY, &[0]), 5.0 + 11.0);
}

#[test]
fn crimson_heart_alternates_and_reverses_the_scoring_suit() {
	let root = showdown(
		BlindKind::FinalHeart,
		&[Joker::LustyJoker, Joker::GreedyJoker],
		Rank::Ten,
	);
	// Each ten matches the Joker in the same slot. Read the visible debuff, not the RNG.
	let disabled = |g: &Game| {
		let [hearts, diamonds] = &g.areas.jokers[..] else {
			panic!("expected two Jokers")
		};
		assert_ne!(hearts.core.debuff, diamonds.core.debuff);
		usize::from(diamonds.core.debuff)
	};
	let first = disabled(&root);
	for slot in [0, 1] {
		let mut env = branch(&root);
		let score = (5.0 + 10.0) * if slot == first { 1.0 } else { 1.0 + 3.0 };
		assert_eq!(step(&mut env, ACT_PLAY, &[num::id(slot)]), score);
		assert_eq!(disabled(env.game()), 1 - first);

		// The other ten now gets the same multiplier as the first one did.
		let other = root.areas.hand.cards[1 - slot].core.id;
		let pos = env
			.game()
			.areas
			.hand
			.cards
			.iter()
			.position(|c| c.core.id == other)
			.unwrap();
		assert_eq!(step(&mut env, ACT_PLAY, &[num::id(pos)]), score);
		assert_eq!(disabled(env.game()), first);
	}
}

#[test]
fn crimson_heart_can_repeat_its_only_target() {
	let root = showdown(BlindKind::FinalHeart, &[Joker::LustyJoker], Rank::Ten);
	assert!(root.areas.jokers[0].core.debuff);
	let mut env = branch(&root);
	assert_eq!(step(&mut env, ACT_PLAY, &[0]), 15.0);
	assert!(env.game().areas.jokers[0].core.debuff);
}

#[test]
fn violet_vessel_pair_clears_but_single_only_beats_an_ordinary_boss() {
	let jokers = [
		Joker::Blueprint,
		Joker::Blueprint,
		Joker::Triboulet,
		Joker::Photograph,
		Joker::HangingChad,
	];
	let mut root = showdown(BlindKind::FinalVessel, &jokers, Rank::King);
	root.round.hands_left = 1.0;
	let base = 50_000.0; // White stake, ante eight.
	assert_eq!(root.blind.chips, 6.0 * base);

	// Chad scores the first King three times. Each trigger doubles Mult four
	// times (Triboulet, two copies and Photograph). Only the first face gets Photo.
	let mut single = branch(&root);
	let high = step(&mut single, ACT_PLAY, &[0]);
	assert_eq!(high, (5.0 + 3.0 * 10.0) * 2_f64.powi(12));
	assert!(2.0 * base < high && high < 6.0 * base);
	assert_eq!(single.game().flow.phase, Phase::GameOver);
	assert_eq!(single.game().run.blinds_cleared, root.run.blinds_cleared);

	let mut pair = branch(&root);
	let total = step(&mut pair, ACT_PLAY, &[0, 1]);
	assert_eq!(total, (10.0 + 4.0 * 10.0) * 2.0 * 2_f64.powi(15));
	assert!(total >= 6.0 * base);
	assert_eq!(pair.game().flow.phase, Phase::RoundEval);
	assert_eq!(pair.game().run.blinds_cleared, root.run.blinds_cleared + 1);
}

#[test]
fn chicot_must_be_kept_through_wall_selection() {
	// Golden keeps selection a choice after the sale (no automatic advance).
	let root = before_boss(2, BlindKind::Wall, &[Joker::Chicot, Joker::Golden]);
	let mut kept = branch(&root);
	step(&mut kept, ACT_SELECT_BLIND, &[]);
	assert_eq!(kept.game().blind.kind, Some(BlindKind::Wall));
	assert!(kept.game().blind.disabled);
	assert_eq!(kept.game().blind.chips, 2.0 * 800.0);

	let mut sold = branch(&root);
	step(&mut sold, ACT_SELL_JOKER, &[]);
	step(&mut sold, ACT_SELECT_BLIND, &[]);
	assert_eq!(sold.game().blind.kind, Some(BlindKind::Wall));
	assert!(!sold.game().blind.disabled);
	assert_eq!(sold.game().blind.chips, 4.0 * 800.0);
}
