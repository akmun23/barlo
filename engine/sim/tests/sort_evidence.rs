//! [`BalEnv::acquire_sort_evidence`]: looking at a hand in both sort orders
//! tells more of its face-down cards and changes nothing else.

use std::sync::Arc;

use sim::balatro::{
	ACT_DISCARD, ACT_PLAY, BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F,
	SPEC_WIDTH, SelSpec, StartPoint, sel_verb_index,
};
use sim::data::{Back, BlindKind, Rank};
use sim::game::HandSort;
use sim::rng::{Xorshift, splitmix64};
use sim::{Action, Forced, Game, PlayingCard, Stake, canon, num};

fn env_at(game: Game) -> BalEnv {
	let mut env = BalEnv::try_new(BalConfig {
		hide_face_down: true,
		record: true,
		..BalConfig::default()
	})
	.expect("the options are valid");
	let start = StartPoint {
		game,
		script: String::new(),
		id: None,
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

/// The hand without the evidence of its sorts.
fn hand(game: &Game) -> Vec<PlayingCard> {
	let cards = game.areas.hand.cards.iter();
	cards
		.map(|c| {
			let mut copied = *c;
			copied.sort_places = [None; 2];
			copied
		})
		.collect()
}

fn first_round(seed: &str) -> Game {
	let mut game = Game::new_run(seed, Back::Red, Stake::White);
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	game
}

/// How many bits the true face-down cards would surprise the player by, card
/// for card.
fn surprise(game: &Game) -> f64 {
	let hidden = game.hidden_posterior().hand;
	let bits = hidden.iter().map(|(at, probs)| {
		let card = &game.areas.hand.cards[*at];
		let p = probs[card.suit.index() * Rank::ALL.len() + card.rank.index()];
		assert!(p > 0.0, "the true card was called impossible");
		-p.log2()
	});
	bits.sum()
}

/// A random play or discard the environment allows.
fn choose(env: &BalEnv, seen: &Seen, rng: &mut Xorshift) -> (i32, Vec<i32>) {
	let discard = seen.mask[ACT_DISCARD] != 0 && rng.chance(0.7);
	let action = if discard { ACT_DISCARD } else { ACT_PLAY };
	let verb = sel_verb_index(action).expect("a selection verb");
	let spec = |i: usize| seen.specs[verb * SPEC_WIDTH + i];
	let spec = SelSpec {
		lo: usize::try_from(spec(0)).expect("not negative"),
		hi: usize::try_from(spec(1)).expect("the verb is legal"),
		eligible: spec(2).cast_unsigned(),
	};
	let mut chosen = 0u32;
	// Discard keeps implicit locked picks; ordered PLAY must explicitly
	// choose the locked card in the desired scoring position.
	if discard {
		for (i, card) in env.game().areas.hand.cards.iter().enumerate() {
			chosen |= u32::from(card.forced.is_locked()) << i;
		}
	}
	let mut picked = Vec::new();
	loop {
		let rule = env.pick_rule(verb, &spec, chosen, picked.len());
		if rule.cards == 0 || (rule.can_stop && rng.chance(0.25)) {
			return (num::id(action), picked);
		}
		let choices: Vec<i32> = (0..32).filter(|i| rule.cards >> i & 1 != 0).collect();
		let card = choices[rng.below(choices.len())];
		chosen |= 1 << card;
		picked.push(card);
	}
}

/// Two copies of a game, one of which looks at both sorts before every
/// decision, stay one game: its cards and their order, resources, random
/// streams, observations and step results, whatever is drawn or discarded
/// face down.
#[test]
fn looking_at_both_sorts_never_changes_the_game() {
	let mut looks = 0;
	let (mut one_sort, mut two_sorts) = (0.0, 0.0);
	let kinds = [
		BlindKind::Mark,
		BlindKind::Wheel,
		BlindKind::Fish,
		BlindKind::FinalBell,
	];
	for (k, kind) in kinds.into_iter().enumerate() {
		for i in 0..16 {
			let mut game = first_round(&format!("SORT{i}"));
			if i % 2 == 1 {
				game.step(Action::SortHand(HandSort::Suit))
					.expect("a hand can be sorted");
			}
			if i % 3 == 0 {
				game.step(Action::MoveHand { from: 0, to: 5 })
					.expect("a card can be moved");
			}
			game.blind.kind = Some(kind);
			game.blind.chips = 1e12;
			game.round.hands_left = 6.0;
			game.round.discards_left = 6.0;
			// Some lie face down from the start: The Bell hides none itself.
			for card in game.areas.hand.cards.iter_mut().skip(i % 3).step_by(3) {
				card.core.face_down = true;
			}
			let (mut looking, mut plain) = (env_at(game.clone()), env_at(game));
			let seed = u64::try_from(100 * k + i).expect("small");
			let mut rng = Xorshift::new(splitmix64(seed));
			let what = format!("{kind:?}, game {i}");
			loop {
				let before = surprise(looking.game());
				if looking.acquire_sort_evidence() {
					looks += 1;
					one_sort += before;
					two_sorts += surprise(looking.game());
				}
				assert_eq!(hand(looking.game()), hand(plain.game()), "{what}");
				assert_eq!(
					canon::from_sim(looking.game()),
					canon::from_sim(plain.game()),
					"{what}"
				);
				let seen = see(&mut plain);
				assert!(see(&mut looking) == seen, "{what}: the observation");
				let (action, cards) = choose(&plain, &seen, &mut rng);
				let info = plain.step_select(action, &cards);
				assert!(!info.illegal, "{what}");
				assert_eq!(looking.step_select(action, &cards), info, "{what}");
				if info.terminated || info.truncated {
					break;
				}
			}
		}
	}
	assert!(looks > 100, "{looks} looks");
	assert!(
		two_sorts < 0.95 * one_sort,
		"{one_sort} bits before the looks, {two_sorts} after"
	);
}

/// A dragged hand with a held card and two cards of one id comes back card
/// for card, by sorts and moves alone, and only once.
#[test]
fn a_hand_in_any_order_is_put_back() {
	let mut game = first_round("ORDER");
	for (from, to) in [(7, 0), (2, 5)] {
		game.step(Action::MoveHand { from, to })
			.expect("a card can be moved");
	}
	let cards = &mut game.areas.hand.cards;
	cards[2].forced = Forced::Locked { place: 0 };
	cards[5].forced = Forced::Flagged;
	let id = cards[0].core.id;
	cards[3].core.id = id;
	for i in [1, 3, 5] {
		cards[i].core.face_down = true;
	}
	let mut env = env_at(game);
	let (before, seen) = (env.game().clone(), see(&mut env));

	assert!(env.acquire_sort_evidence());
	assert_eq!(hand(env.game()), hand(&before));
	assert_eq!(canon::from_sim(env.game()), canon::from_sim(&before));
	assert!(see(&mut env) == seen, "the observation");
	let known = |c: &PlayingCard| c.sort_places.iter().all(Option::is_some);
	assert!(env.game().areas.hand.cards.iter().all(known));

	let script = env.script().to_string();
	let lines: Vec<&str> = script.lines().collect();
	assert_eq!(lines[..2], ["sort_suit", "sort_rank"]);
	assert!(lines.len() > 2, "the drags are made again");
	assert!(lines[2..].iter().all(|line| line.starts_with("move_hand ")));

	assert!(!env.acquire_sort_evidence(), "nothing is left to learn");
	assert_eq!(env.script(), script);
}

#[test]
fn there_is_no_look_without_a_hidden_hand_card() {
	let mut shown = env_at(first_round("SHOWN"));
	let before = shown.game().clone();
	assert!(!shown.acquire_sort_evidence());
	assert_eq!(shown.script(), "");
	assert_eq!(shown.game().areas, before.areas);
}
