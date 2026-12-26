//! What the player can know of the jokers Amber Acorn turns face down
//! (`sim::joker_belief`), and what the previews make of it. The true order is
//! read only to judge a prediction, or to build a game that looks the same.

use std::collections::HashMap;
use std::sync::Arc;

use sim::balatro::{
	ACT_PLAY, ACT_SELL_JOKER, ACT_USE_CONS, BalConfig, BalEnv, HS_CTX, MAX_HAND, N_ACTIONS,
	N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH, StartPoint,
};
use sim::card::CardCore;
use sim::data::{Back, BlindKind, Edition, Enhancement, Joker, Rank, Spectral, Tarot};
use sim::game::{BlindSlot, BlindStatus};
use sim::inject::{Consumable, Inject};
use sim::joker_belief::{JokerSource, Unmodelled, public_joker_active, public_joker_memory};
use sim::rng::Xorshift;
use sim::{Action, Card, CardMask, Game, Phase, Stake, canon, num, obs};

/// Jokers whose hands draw no random number.
const SURE: [Joker; 16] = [
	Joker::Joker,
	Joker::Cavendish,
	Joker::Blueprint,
	Joker::Brainstorm,
	Joker::Abstract,
	Joker::Photograph,
	Joker::Scholar,
	Joker::Baron,
	Joker::RideTheBus,
	Joker::GreenJoker,
	Joker::Acrobat,
	Joker::Half,
	Joker::Duo,
	Joker::CardSharp,
	Joker::Blackboard,
	Joker::IceCream,
];

fn eternal(joker: Joker) -> Inject {
	Inject::Joker {
		joker,
		edition: None,
		eternal: true,
	}
}

fn plain(jokers: &[Joker]) -> Vec<Inject> {
	jokers.iter().map(|&j| Inject::joker(j)).collect()
}

/// A run that is about to select Amber Acorn with `jokers`.
fn before_acorn(seed: &str, jokers: &[Inject]) -> Game {
	let mut g = Game::new_run(seed, Back::Red, Stake::White);
	g.run.ante = 8;
	g.blind_select.boss = BlindKind::FinalAcorn;
	g.blind_select.on_deck = Some(BlindSlot::Boss);
	g.blind_select.states[BlindSlot::Small] = BlindStatus::Skipped;
	g.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
	g.areas.limits.jokers.limit = num::float(jokers.len().max(5));
	for &joker in jokers {
		g.inject(joker);
	}
	g
}

/// The round against Amber Acorn, with more chips to score than any hand has.
fn acorn(seed: &str, jokers: &[Inject]) -> Game {
	let mut g = before_acorn(seed, jokers);
	g.step_observed(Action::SelectBlind)
		.expect("the boss can be selected");
	assert_eq!(g.flow.phase, Phase::Round);
	assert!(g.areas.jokers.iter().all(|c| c.core.face_down));
	g.blind.chips = 1e15;
	g
}

fn some_play(g: &Game, rng: &mut Xorshift) -> Action {
	let held = g.areas.hand.cards.len();
	let mut mask = CardMask::EMPTY;
	let n = (1 + rng.below(5)).min(held);
	while mask.len() < n {
		mask.insert(rng.below(held));
	}
	Action::Play(mask)
}

fn some_jokers(from: &[Joker], n: usize, rng: &mut Xorshift) -> Vec<Joker> {
	let mut left = from.to_vec();
	(0..n).map(|_| left.swap_remove(rng.below(left.len()))).collect()
}

/// The probability the posterior gives `joker` in `slot`.
fn chance(g: &Game, slot: usize, joker: Joker) -> f64 {
	let slots = g.joker_posterior().slots;
	let found = slots[slot].iter().find(|&&(j, _)| j == joker);
	found.map_or(0.0, |&(_, p)| p)
}

fn true_joker(g: &Game, slot: usize) -> Joker {
	g.areas.jokers[slot].joker().expect("a joker")
}

/// The probabilities given to the true jokers.
fn on_truth(g: &Game) -> Vec<f64> {
	(0..g.areas.jokers.len())
		.map(|i| chance(g, i, true_joker(g, i)))
		.collect()
}

fn orders<T: Copy>(items: &[T]) -> Vec<Vec<T>> {
	if items.is_empty() {
		return vec![Vec::new()];
	}
	let mut out = Vec::new();
	for i in 0..items.len() {
		let mut rest = items.to_vec();
		let first = rest.remove(i);
		for mut order in orders(&rest) {
			order.insert(0, first);
			out.push(order);
		}
	}
	out
}

/// `g` with its true jokers in every order.
fn every_order(g: &Game) -> Vec<Game> {
	let games = orders(&g.areas.jokers).into_iter().map(|row| {
		let mut w = g.clone();
		w.areas.jokers = row;
		w
	});
	games.collect()
}

/// Largest difference between the posterior and the shares of the jokers in
/// `alive`.
fn worst_difference(g: &Game, alive: &[Game]) -> f64 {
	let mut worst: f64 = 0.0;
	for slot in 0..g.areas.jokers.len() {
		for i in 0..g.areas.jokers.len() {
			let joker = true_joker(g, i);
			let with = alive.iter().filter(|w| true_joker(w, slot) == joker);
			let share = num::float(with.count()) / num::float(alive.len());
			worst = worst.max((chance(g, slot, joker) - share).abs());
		}
	}
	worst
}

/// The cards without their ids, in an order of their own.
fn contents(jokers: &[Card]) -> Vec<String> {
	let mut out: Vec<String> = jokers
		.iter()
		.map(|c| {
			let core = CardCore { id: 0, ..c.core };
			format!("{:?}", Card { core, ..*c })
		})
		.collect();
	out.sort();
	out
}

#[test]
fn an_observed_step_plays_the_same_game() {
	let mut rng = Xorshift::new(1);
	for t in 0..12 {
		let mut a = if t < 4 {
			Game::new_run(&format!("SAME{t}"), Back::Red, Stake::White)
		} else {
			before_acorn(
				&format!("SAME{t}"),
				&plain(&some_jokers(&SURE, 4, &mut rng)),
			)
		};
		let mut b = a.clone();
		for _ in 0..25 {
			if a.is_terminal() {
				break;
			}
			let mut legal = Vec::new();
			a.legal_actions(&mut legal);
			let action = legal[rng.below(legal.len())];
			a.step(action).expect("a legal action");
			b.step_observed(action).expect("a legal action");
			assert_eq!(canon::from_sim(&a), canon::from_sim(&b), "{action}");
			assert_eq!(a.run.last_hand_score, b.run.last_hand_score);
			if a.areas.jokers.iter().all(|c| !c.core.face_down) {
				assert_eq!(b.joker_posterior().source, JokerSource::Shown);
				assert_eq!(obs::top_plays(&a, 4), obs::top_plays(&b, 4));
			}
		}
	}
}

#[test]
fn before_any_evidence_the_prior_and_its_previews_stay() {
	let g = acorn("PRIOR", &[
		Inject::joker(Joker::Joker),
		eternal(Joker::Half),
		Inject::joker(Joker::Cavendish),
		eternal(Joker::Banner),
		Inject::joker(Joker::Joker),
	]);
	let posterior = g.joker_posterior();
	assert_eq!(posterior.source, JokerSource::Prior);
	for (card, slot) in g.areas.jokers.iter().zip(&posterior.slots) {
		let want = if card.ability.eternal() {
			vec![(Joker::Half, 0.5), (Joker::Banner, 0.5)]
		} else {
			vec![(Joker::Joker, 2.0 / 3.0), (Joker::Cavendish, 1.0 / 3.0)]
		};
		assert_eq!(slot.len(), want.len());
		for (joker, p) in want {
			let got = slot.iter().find(|&&(j, _)| j == joker).expect("possible").1;
			assert!((got - p).abs() < 1e-12, "{joker:?}: {got}");
		}
	}
	// A loaded state has no history, and is previewed just the same.
	let loaded = Game::from_dump(&g.to_dump()).expect("the dump reads back");
	assert_eq!(
		loaded.joker_posterior().source,
		JokerSource::Fallback(Unmodelled::Unobserved)
	);
	assert_eq!(obs::top_plays(&g, 8), obs::top_plays(&loaded, 8));
}

/// Without chance the posterior is the share of the orders that, played
/// through the whole round, show the same scores and money.
#[test]
fn sure_jokers_are_told_apart_exactly() {
	let mut rng = Xorshift::new(2);
	let mut told = 0;
	for t in 0..25 {
		let mut g = acorn(&format!("SURE{t}"), &plain(&some_jokers(&SURE, 5, &mut rng)));
		let mut alive = every_order(&g);
		for _ in 0..3 {
			let action = some_play(&g, &mut rng);
			g.step_observed(action).expect("a legal play");
			alive.retain_mut(|w| {
				w.step(action).expect("a legal play");
				w.round.chips == g.round.chips && w.run.dollars == g.run.dollars
			});
			assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
			let worst = worst_difference(&g, &alive);
			assert!(worst < 1e-9, "round {t}: {worst} with {} orders", alive.len());
		}
		told += usize::from(alive.len() < 120);
	}
	assert!(told > 10, "only {told} rounds told orders apart");
}

/// A chance joker against the posterior worked out by hand: 0 to 23 mult
/// added before or after the mult is tripled.
#[test]
fn misprint_matches_the_formula() {
	let mut open = 0;
	for t in 0..40 {
		let mut g = acorn(&format!("MIS{t}"), &plain(&[Joker::Misprint, Joker::Cavendish]));
		let rank = g.areas.hand.cards[0].rank.index();
		let chips = 5.0 + if rank == 12 { 11.0 } else { num::float((rank + 2).min(10)) };
		g.step_observed(Action::Play(CardMask::first(1)))
			.expect("a legal play");
		let seen = g.round.chips;
		let ways = |score: fn(f64) -> f64| {
			let hits = (0..24).filter(|&m| chips * score(num::float(m)) == seen);
			num::float(hits.count())
		};
		let (first, last) = (ways(|m| (1.0 + m) * 3.0), ways(|m| 3.0 + m));
		assert!(first + last > 0.0, "{seen} from {chips} chips");
		let want = first / (first + last);
		let got = chance(&g, 0, Joker::Misprint);
		assert!((got - want).abs() < 0.16, "round {t}: {got}, not {want}");
		open += u32::from(want > 0.0 && want < 1.0);
	}
	assert!(open > 3, "both orders explained only {open} hands");
}

/// Two games the player cannot tell apart, whatever the true order, draw
/// pile and random streams are, are believed and previewed the same. And one
/// action that shows the same in both teaches the same.
#[test]
fn hidden_truth_never_enters() {
	let mut rng = Xorshift::new(3);
	let (mut same_sight, mut other_order) = (0, 0);
	for t in 0..30 {
		let mut jokers = plain(&some_jokers(&SURE, 4, &mut rng));
		jokers.push(eternal(Joker::Triboulet));
		let mut g = acorn(&format!("LEAK{t}"), &jokers);
		for hand in 0..3 {
			let mut w = g.clone();
			w.resample_hidden(&format!("OTHER{hand}")).expect("feasible test world");
			let ids = |g: &Game| -> Vec<u32> { g.areas.jokers.iter().map(|c| c.core.id).collect() };
			other_order += usize::from(ids(&g) != ids(&w));
			assert_eq!(g.joker_posterior(), w.joker_posterior());
			assert_eq!(obs::top_plays(&g, 8), obs::top_plays(&w, 8));
			let action = some_play(&g, &mut rng);
			g.step_observed(action).expect("a legal play");
			w.step_observed(action).expect("a legal play");
			if g.round.chips == w.round.chips && g.run.dollars == w.run.dollars {
				assert_eq!(g.joker_posterior(), w.joker_posterior());
				same_sight += 1;
			}
		}
	}
	assert!(
		same_sight > 20 && other_order > 20,
		"{same_sight} alike, {other_order} in another order"
	);
}

#[test]
fn moves_sales_and_eternals_are_followed() {
	let mut rng = Xorshift::new(4);
	for t in 0..20 {
		let mut g = acorn(&format!("SELL{t}"), &[
			Inject::joker(Joker::Joker),
			Inject::joker(Joker::Cavendish),
			eternal(Joker::Blueprint),
			Inject::joker(Joker::Half),
			eternal(Joker::Acrobat),
		]);
		g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
		let before = on_truth(&g);
		for (from, to) in [(0, 3), (4, 1)] {
			g.step_observed(Action::MoveJoker { from, to })
				.expect("jokers can be moved");
		}
		let mut sorted = [before, on_truth(&g)];
		for row in &mut sorted {
			row.sort_by(f64::total_cmp);
		}
		assert_eq!(sorted[0], sorted[1], "a move only carries the belief along");
		// A search on a copy keeps it through moves too.
		let mut copy = g.clone();
		copy.step(Action::MoveJoker { from: 0, to: 2 })
			.expect("jokers can be moved");
		assert_eq!(copy.joker_posterior().source, JokerSource::Evidence);

		let slot = (0..5)
			.find(|&i| !g.areas.jokers[i].ability.eternal())
			.expect("three can be sold");
		g.step_observed(Action::SellJoker(num::byte(slot)))
			.expect("the joker can be sold");
		assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
		g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
		let posterior = g.joker_posterior();
		assert_eq!((posterior.source, posterior.slots.len()), (JokerSource::Evidence, 4));
		assert!(on_truth(&g).iter().all(|&p| p > 0.0), "the truth was ruled out");
		for (card, slot) in g.areas.jokers.iter().zip(&posterior.slots) {
			assert!((slot.iter().map(|&(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-9);
			for &(joker, _) in slot {
				let kept = matches!(joker, Joker::Blueprint | Joker::Acrobat);
				assert_eq!(kept, card.ability.eternal(), "{joker:?}");
			}
		}
	}
}

/// A joker made during the round lies face up: its slot is known.
#[test]
fn a_shown_joker_keeps_its_slot() {
	let mut g = acorn("JUDGE", &plain(&[Joker::Joker, Joker::Cavendish, Joker::Half]));
	g.inject(Inject::Consumable {
		card: Consumable::Tarot(Tarot::Judgement),
		edition: None,
	});
	g.step_observed(Action::UseConsumable {
		index: 0,
		targets: CardMask::EMPTY,
	})
	.expect("there is room for a joker");
	assert_eq!(g.areas.jokers.len(), 4);
	assert!(!g.areas.jokers[3].core.face_down);
	assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
	assert!((chance(&g, 3, true_joker(&g, 3)) - 1.0).abs() < 1e-9);
	for i in 0..16 {
		let scenarios = obs::Scenarios::new(&g, 16).expect("feasible test world");
		assert_eq!(scenarios.view(i).areas.jokers[3], g.areas.jokers[3]);
	}
}

/// What cannot be followed falls back to the prior, says why, and is
/// previewed as a game without any history.
#[test]
fn unmodelled_histories_fall_back_to_the_prior() {
	let mut rng = Xorshift::new(5);
	let base = {
		let mut g = acorn("FALL", &plain(&[Joker::Joker, Joker::Cavendish, Joker::Half]));
		g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
		assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
		g
	};
	let fallen = |g: &Game, why: Unmodelled| {
		let posterior = g.joker_posterior();
		assert_eq!(posterior.source, JokerSource::Fallback(why));
		for slot in &posterior.slots {
			assert!((slot.iter().map(|&(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-9);
		}
		let loaded = Game::from_dump(&g.to_dump()).expect("the dump reads back");
		assert_eq!(obs::top_plays(g, 8), obs::top_plays(&loaded, 8), "{why:?}");
	};

	let mut stepped = base.clone();
	stepped.step(some_play(&base, &mut rng)).expect("a legal play");
	fallen(&stepped, Unmodelled::Unobserved);

	let mut g = base.clone();
	g.inject(Inject::joker(Joker::Banner));
	assert_eq!(
		g.joker_posterior().source,
		JokerSource::Fallback(Unmodelled::Changed)
	);
	g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
	assert_eq!(
		g.joker_posterior().source,
		JokerSource::Fallback(Unmodelled::Changed)
	);
}

/// The cards that pick a joker at random.
const PICKERS: [Consumable; 4] = [
	Consumable::Spectral(Spectral::Hex),
	Consumable::Spectral(Spectral::Ectoplasm),
	Consumable::Spectral(Spectral::Ankh),
	Consumable::Tarot(Tarot::WheelOfFortune),
];

const USE: Action = Action::UseConsumable {
	index: 0,
	targets: CardMask::EMPTY,
};

fn give(g: &mut Game, card: Consumable) {
	g.inject(Inject::Consumable {
		card,
		edition: None,
	});
}

fn true_jokers(g: &Game) -> Vec<Joker> {
	(0..g.areas.jokers.len()).map(|i| true_joker(g, i)).collect()
}

/// All that an action which led from `before` to `after` showed of the jokers
/// and what they give: where each came from, the ones face up, which can be
/// sold.
fn shown(before: &Game, after: &Game) -> String {
	let jokers = after.areas.jokers.iter().map(|c| {
		let from = before
			.areas
			.jokers
			.iter()
			.position(|b| b.core.id == c.core.id);
		let face = (!c.core.face_down).then_some(c);
		format!("{from:?} {} {face:?}", c.ability.eternal())
	});
	format!(
		"{:?} {:?} {:?} {} {} {}",
		jokers.collect::<Vec<_>>(),
		after.areas.limits,
		after.areas.hand.limit,
		after.run.dollars,
		after.round.hands_left,
		after.round.discards_left
	)
}

/// The game with its hidden part replaced, which must not depend on it.
fn redealt(g: &Game) -> Game {
	let mut w = g.clone();
	w.resample_hidden("SAME").expect("feasible test world");
	w
}

/// Whatever the hidden order and whichever joker is picked, what looks the
/// same is believed, previewed and dealt again the same. An eternal joker and
/// one that lies face up are among them.
#[test]
fn random_picks_are_believed_alike_in_every_hidden_world() {
	let mut rng = Xorshift::new(9);
	for card in PICKERS {
		let (mut alike, mut other) = (0, 0);
		for t in 0..4 {
			let mut jokers = plain(&some_jokers(&SURE, 3, &mut rng));
			jokers.push(eternal(Joker::Triboulet));
			let mut base = acorn(&format!("PICK{t}"), &jokers);
			// Room for a shown joker and an Ankh's copy.
			base.areas.limits.jokers.limit = 6.0;
			give(&mut base, Consumable::Tarot(Tarot::Judgement));
			base.step_observed(USE).expect("there is room for a joker");
			if base.areas.jokers.iter().all(|c| !c.core.face_down) {
				continue; // Chicot
			}
			base.step_observed(some_play(&base, &mut rng))
				.expect("a legal play");
			give(&mut base, card);
			assert_eq!(base.joker_posterior().source, JokerSource::Evidence);

			let mut groups: Vec<(String, Game)> = Vec::new();
			for k in 0..30 {
				let mut w = base.clone();
				w.resample_hidden(&format!("WORLD{k}")).expect("feasible test world");
				let before = w.clone();
				w.step_observed(USE).expect("the card can be used");
				if w.areas.jokers.iter().all(|c| !c.core.face_down) {
					continue; // a copied Chicot
				}
				let posterior = w.joker_posterior();
				assert_eq!(posterior.source, JokerSource::Evidence, "{card:?}");
				for (i, (c, slot)) in w.areas.jokers.iter().zip(&posterior.slots).enumerate() {
					let sum: f64 = slot.iter().map(|&(_, p)| p).sum();
					assert!((sum - 1.0).abs() < 1e-9);
					assert!(chance(&w, i, true_joker(&w, i)) > 0.0, "the truth was ruled out");
					if c.ability.eternal() || !c.core.face_down {
						assert_eq!(slot.len(), 1, "{card:?}: {slot:?}");
					}
				}
				let sight = shown(&before, &w);
				match groups.iter().find(|(seen, _)| *seen == sight) {
					Some((_, first)) => {
						assert_eq!(first.joker_posterior(), posterior, "{card:?}");
						assert_eq!(obs::top_plays(first, 8), obs::top_plays(&w, 8), "{card:?}");
						assert_eq!(
							canon::from_sim(&redealt(first)),
							canon::from_sim(&redealt(&w)),
							"{card:?}"
						);
						alike += 1;
						other += usize::from(true_jokers(first) != true_jokers(&w));
					}
					None => groups.push((sight, w)),
				}
			}
		}
		// An Ankh's copy tells which joker is left.
		let hides = card != Consumable::Spectral(Spectral::Ankh);
		assert!(
			alike > 10 && (!hides || other > 5),
			"{card:?}: {alike} alike, {other} with other jokers"
		);
	}
}

/// Each joker is picked equally often, so a Hex leaves in a slot what lay
/// there with the same probabilities, and an edition that does not show tells
/// nothing. An Ankh shows a copy of what it left.
#[test]
fn random_picks_are_weighed_by_their_chances() {
	let mut rng = Xorshift::new(10);
	for t in 0..6 {
		let jokers = [Joker::Joker, Joker::Cavendish, Joker::Half, Joker::Abstract];
		let mut base = acorn(&format!("CHANCE{t}"), &plain(&jokers));
		base.step_observed(some_play(&base, &mut rng))
			.expect("a legal play");
		for card in PICKERS {
			let mut g = base.clone();
			give(&mut g, card);
			g.step_observed(USE).expect("the card can be used");
			assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
			if card == Consumable::Spectral(Spectral::Ankh) {
				assert_eq!(g.areas.jokers.len(), 2);
				assert!(!g.areas.jokers[1].core.face_down);
				assert!((chance(&g, 0, true_joker(&g, 1)) - 1.0).abs() < 1e-9);
				continue;
			}
			let left = if card == Consumable::Spectral(Spectral::Hex) { 1 } else { 4 };
			assert_eq!(g.areas.jokers.len(), left);
			for (i, c) in g.areas.jokers.iter().enumerate() {
				let same = |b: &Card| b.core.id == c.core.id;
				let from = base.areas.jokers.iter().position(same).expect("it was there");
				for joker in jokers {
					let (got, want) = (chance(&g, i, joker), chance(&base, from, joker));
					assert!((got - want).abs() < 0.05, "{card:?} {joker:?}: {got}, not {want}");
				}
			}
		}
		// A second pick offers other jokers to different rows.
		let mut g = base.clone();
		for card in [PICKERS[3], PICKERS[1], PICKERS[0]] {
			give(&mut g, card);
			g.step_observed(USE).expect("the card can be used");
			assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
			assert!(on_truth(&g).iter().all(|&p| p > 0.0), "the truth was ruled out");
		}
	}
}

/// A sold Invisible Joker leaves a copy that lies face up, and is gone from
/// the slots that do not.
#[test]
fn a_sold_invisible_joker_is_followed() {
	let mut copies = 0;
	for t in 0..24 {
		let jokers = [Joker::Invisible, Joker::Joker, Joker::Cavendish, Joker::Half];
		let mut g = before_acorn(&format!("INVIS{t}"), &plain(&jokers));
		g.areas.jokers[0].ability.invis_rounds = 2.0;
		g.step_observed(Action::SelectBlind)
			.expect("the boss can be selected");
		g.blind.chips = 1e15;
		let sold = true_joker(&g, 0);
		g.step_observed(Action::SellJoker(0))
			.expect("the joker can be sold");
		assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
		assert!(on_truth(&g).iter().all(|&p| p > 0.0), "the truth was ruled out");
		if sold == Joker::Invisible {
			copies += 1;
			assert_eq!(g.areas.jokers.len(), 4);
			assert!(!g.areas.jokers[3].core.face_down);
			assert!((0..3).all(|i| chance(&g, i, Joker::Invisible) == 0.0));
		} else {
			assert_eq!(g.areas.jokers.len(), 3);
			let left: f64 = (0..3).map(|i| chance(&g, i, Joker::Invisible)).sum();
			assert!((left - 1.0).abs() < 1e-9, "no copy was made: {left}");
		}
	}
	assert!(copies > 0, "no Invisible Joker was sold");
}

/// Where the jokers are no longer followed and only some of them are left, the
/// fallback holds every one that may be: the survivor of a Hex does not show,
/// whether the game was followed until then or loaded in the round.
#[test]
fn an_unknown_inventory_does_not_show_in_the_fallback() {
	let jokers = [Joker::Joker, Joker::Cavendish, Joker::Half, Joker::Abstract];
	let mut followed = acorn("POOL", &plain(&jokers));
	followed
		.step_observed(Action::Play(CardMask::first(2)))
		.expect("a legal play");
	give(&mut followed, Consumable::Spectral(Spectral::Hex));
	let loaded = Game::from_dump(&followed.to_dump()).expect("the dump reads back");
	for (base, why) in [
		(followed, Unmodelled::Changed),
		(loaded, Unmodelled::Unobserved),
	] {
		let mut first: Option<Game> = None;
		let mut survivors = Vec::new();
		for k in 0..30 {
			let mut g = base.clone();
			g.resample_hidden(&format!("POOL{k}")).expect("feasible test world");
			g.step_observed(USE).expect("the card can be used");
			// By no action: the game is not followed any further.
			g.inject(Inject::joker(Joker::Banner));
			let survivor = true_joker(&g, 0);
			if !survivors.contains(&survivor) {
				survivors.push(survivor);
			}

			let posterior = g.joker_posterior();
			assert_eq!(posterior.source, JokerSource::Fallback(why));
			assert_eq!(posterior.slots[1], vec![(Joker::Banner, 1.0)]);
			assert_eq!(posterior.slots[0].len(), jokers.len());
			assert!(posterior.slots[0].iter().all(|&(_, p)| (p - 0.25).abs() < 1e-12));
			let scenarios = obs::Scenarios::new(&g, 64).expect("feasible test world");
			for joker in jokers {
				let holds = |i| true_joker(scenarios.view(i), 0) == joker;
				assert!((0..64).any(holds), "{joker:?} is never previewed");
			}
			let first = first.get_or_insert_with(|| g.clone());
			assert_eq!(first.joker_posterior(), posterior);
			assert_eq!(obs::top_plays(first, 8), obs::top_plays(&g, 8));
			assert_eq!(
				canon::from_sim(&redealt(first)),
				canon::from_sim(&redealt(&g))
			);
			g.step_observed(Action::Play(CardMask::first(1)))
				.expect("a legal play");
			let later = g.joker_posterior();
			assert_eq!(later.source, JokerSource::Fallback(why));
			assert_eq!(later.slots, posterior.slots, "it stays so for the round");
		}
		assert!(survivors.len() > 1, "only {survivors:?} was left");
	}
}

/// Too many orders to list: the drawn ones agree with playing all 5040.
#[test]
fn drawn_orders_agree_with_every_order() {
	let jokers = [
		Joker::Joker,
		Joker::Cavendish,
		Joker::Half,
		Joker::Banner,
		Joker::Abstract,
		Joker::GreenJoker,
		Joker::Scholar,
	];
	for t in 0..3 {
		let mut g = acorn(&format!("MANY{t}"), &plain(&jokers));
		let mut alive = every_order(&g);
		let action = Action::Play(CardMask::first(1));
		g.step_observed(action).expect("a legal play");
		alive.retain_mut(|w| {
			w.step(action).expect("a legal play");
			w.round.chips == g.round.chips
		});
		let worst = worst_difference(&g, &alive);
		assert!(worst < 0.2, "{worst} with {} orders", alive.len());
	}
}

/// The believed jokers have grown as the true ones did: by hands played, and
/// by the Glass cards the player saw break.
#[test]
fn candidates_keep_the_state_their_jokers_grew_to() {
	let mut rng = Xorshift::new(6);
	for t in 0..8 {
		let jokers = [Joker::GreenJoker, Joker::IceCream, Joker::RideTheBus, Joker::Cavendish];
		let mut g = acorn(&format!("GROW{t}"), &plain(&jokers));
		for _ in 0..3 {
			g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
			g.update_derived();
			for k in 0..5 {
				let mut w = g.clone();
				w.resample_hidden(&format!("W{k}")).expect("feasible test world");
				w.update_derived();
				assert_eq!(contents(&w.areas.jokers), contents(&g.areas.jokers));
			}
		}
	}
	let (mut right, mut n, mut broke) = (0, 0, 0);
	for t in 0..12 {
		let mut g = acorn(&format!("GLASS{t}"), &plain(&[
			Joker::Glass,
			Joker::Joker,
			Joker::Splash,
		]));
		for card in g.areas.hand.cards.iter_mut().take(3) {
			card.enhancement = Enhancement::Glass;
		}
		let cards = g.areas.playing_card_count();
		g.step_observed(Action::Play(CardMask::first(3)))
			.expect("a legal play");
		broke += cards - g.areas.playing_card_count();
		g.update_derived();
		for k in 0..20 {
			let mut w = g.clone();
			w.resample_hidden(&format!("G{k}")).expect("feasible test world");
			w.update_derived();
			right += usize::from(contents(&w.areas.jokers) == contents(&g.areas.jokers));
			n += 1;
		}
	}
	assert!(broke > 0, "no Glass card broke");
	assert!(right * 20 >= n * 19, "{right} of {n} worlds");
}

/// The preview scenarios hold each joker in each slot as often as the
/// posterior says, and never an order the evidence rules out.
#[test]
fn scenarios_are_drawn_from_the_posterior() {
	let mut rng = Xorshift::new(7);
	for t in 0..6 {
		let mut g = acorn(&format!("VIEW{t}"), &plain(&some_jokers(&SURE, 5, &mut rng)));
		g.step_observed(some_play(&g, &mut rng)).expect("a legal play");
		let n = 512;
		let scenarios = obs::Scenarios::new(&g, n).expect("feasible test world");
		for (slot, want) in g.joker_posterior().slots.iter().enumerate() {
			for i in 0..5 {
				let joker = true_joker(&g, i);
				let p = want.iter().find(|&&(j, _)| j == joker).map_or(0.0, |w| w.1);
				let with = (0..n).filter(|&k| true_joker(scenarios.view(k), slot) == joker);
				let share = num::float(with.count()) / num::float(n);
				assert!((share - p).abs() < 0.1, "{joker:?} in {slot}: {share}, not {p}");
				assert!(p > 0.0 || share == 0.0, "{joker:?} in {slot} was ruled out");
			}
		}
	}
}

/// The evidence is worth having: the true jokers surprise less, and the
/// preview scenarios score the next hand closer to the truth.
#[test]
fn evidence_beats_the_prior() {
	const SAMPLES: usize = 24;
	let mut rng = Xorshift::new(8);
	let mut sums = [[0.0; 2]; 2];
	let mut n = 0.0;
	let score = |g: &Game, action: Action| {
		let scenarios = obs::Scenarios::new(g, SAMPLES).expect("feasible test world");
		let scores = (0..SAMPLES).map(|i| {
			let mut w = scenarios.view(i).clone();
			w.step(action).expect("a legal play");
			w.run.last_hand_score
		});
		scores.sum::<f64>() / num::float(SAMPLES)
	};
	let surprise = |g: &Game| -> f64 {
		let probs = on_truth(g);
		assert!(probs.iter().all(|&p| p > 0.0), "the truth was ruled out");
		-probs.iter().map(|p| p.ln()).sum::<f64>() / num::float(probs.len())
	};
	let mut hard = SURE.to_vec();
	hard.extend([Joker::Misprint, Joker::Bloodstone]);
	for t in 0..40 {
		let mut g = acorn(&format!("GAIN{t}"), &plain(&some_jokers(&hard, 5, &mut rng)));
		for hand in 0..3 {
			let action = some_play(&g, &mut rng);
			if hand > 0 {
				let blank = Game::from_dump(&g.to_dump()).expect("the dump reads back");
				let mut truth = g.clone();
				truth.step(action).expect("a legal play");
				let truth = truth.run.last_hand_score.ln_1p();
				for (sum, game) in sums.iter_mut().zip([&g, &blank]) {
					sum[0] += surprise(game);
					sum[1] += (score(game, action).ln_1p() - truth).abs();
				}
				n += 1.0;
			}
			g.step_observed(action).expect("a legal play");
		}
	}
	let [seen, prior] = sums.map(|s| s.map(|x| x / n));
	println!("NLL per slot, log score error: evidence {seen:?}, prior {prior:?}");
	assert!(seen[0] < prior[0] && seen[1] < prior[1], "{seen:?} {prior:?}");
}

/// The environment follows its own actions, the selection of the blind it
/// makes by itself included, and does so the same every time.
#[test]
fn the_environment_follows_its_actions() {
	let start = Arc::new(StartPoint {
		game: before_acorn("ENV", &[
			Inject::joker(Joker::Joker),
			Inject::joker(Joker::Cavendish),
			Inject::Joker {
				joker: Joker::Half,
				edition: Some(Edition::Foil),
				eternal: false,
			},
		]),
		script: String::new(),
		id: None,
		reorder_locked: false,
		hand_reorder_locked: false,
	});
	let run = || {
		let mut env = BalEnv::try_new(BalConfig {
			hide_face_down: true,
			record: true,
			..BalConfig::default()
		})
		.expect("the options are valid");
		env.set_start(Some(Arc::clone(&start)), false);
		env.reset("START").expect("feasible test world");
		assert_eq!(env.game().joker_posterior().source, JokerSource::Shown);
		// A boss select must remain explicit when there are legal Joker sales or reorders.
		assert!(!env.step_select(num::id(sim::balatro::ACT_SELECT_BLIND), &[]).illegal);
		assert_eq!(env.game().joker_posterior().source, JokerSource::Prior);
		assert!(!env.step_select(num::id(ACT_PLAY), &[0, 1]).illegal);
		(
			env.game().joker_posterior(),
			obs::top_plays_limited(env.game(), 16, 12),
			env.script().to_string(),
		)
	};
	let first = run();
	assert_eq!(first.0.source, JokerSource::Evidence);
	assert_eq!(first, run());
}

/// The steps a vectorized environment takes: worlds that look the same offer a
/// policy the same arrays, and a Hex keeps it so whichever joker it leaves. An
/// eternal joker's slot is never offered for sale, any other always.
#[test]
fn the_environment_hides_what_a_random_pick_left() {
	// They all add mult, so that no play tells their order.
	let mut game = acorn("ENVHEX", &[
		Inject::joker(Joker::Joker),
		Inject::joker(Joker::Abstract),
		Inject::joker(Joker::Half),
		eternal(Joker::Triboulet),
	]);
	game.step_observed(Action::Play(CardMask::first(2)))
		.expect("a legal play");
	give(&mut game, Consumable::Spectral(Spectral::Hex));
	let start = Arc::new(StartPoint {
		game,
		script: String::new(),
		id: None,
		reorder_locked: false,
		hand_reorder_locked: false,
	});
	let mut env = BalEnv::try_new(BalConfig {
		hide_face_down: true,
		..BalConfig::default()
	})
	.expect("the options are valid");
	env.set_start(Some(start), true);
	let arrays = |env: &mut BalEnv| {
		let mut obs = vec![0.0f32; OBS_SIZE];
		let mut sel = vec![0.0f32; SEL_F];
		let mut mask = vec![0u8; N_ACTIONS];
		let mut specs = vec![0i32; N_SEL_VERBS * SPEC_WIDTH];
		let mut hctx = vec![0i32; HS_CTX];
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
		(obs, sel, mask, specs, hctx)
	};

	let mut offered = None;
	let mut groups = HashMap::new();
	let mut other = 0;
	for k in 0..40 {
		env.reset(&format!("ENV{k}")).expect("feasible test world");
		let before = env.game().clone();
		let now = arrays(&mut env);
		for (i, c) in before.areas.jokers.iter().enumerate() {
			assert_eq!(now.2[ACT_SELL_JOKER + i] == 0, c.ability.eternal());
		}
		assert!(*offered.get_or_insert_with(|| now.clone()) == now, "world {k} looks different");

		assert!(!env.step_select(num::id(ACT_USE_CONS), &[]).illegal);
		let now = arrays(&mut env);
		let g = env.game();
		let posterior = g.joker_posterior();
		assert_eq!(posterior.source, JokerSource::Evidence);
		let policy = (now, posterior, obs::top_plays_limited(g, 64, MAX_HAND));
		let truth = true_jokers(g);
		let first = groups
			.entry(shown(&before, g))
			.or_insert_with(|| (policy.clone(), truth.clone()));
		assert!(first.0 == policy, "world {k} shows what the Hex left");
		other += usize::from(first.1 != truth);
	}
	assert!(other > 5, "only {other} worlds had other jokers");
}

#[test]
fn winning_the_round_shows_the_jokers() {
	let mut g = acorn("SHOWN", &plain(&[Joker::Joker, Joker::Cavendish]));
	g.blind.chips = 1.0;
	g.step_observed(Action::Play(CardMask::first(5)))
		.expect("a legal play");
	assert_ne!(g.flow.phase, Phase::Round);
	assert_eq!(g.joker_posterior().source, JokerSource::Shown);
	assert_eq!(on_truth(&g), vec![1.0; 2]);
}


#[test]
fn acorn_witnessed_deck_view_conditions_ambiguous_sales() {
	for (effect, other) in [
		(Joker::Pareidolia, Joker::RingMaster),
		(Joker::Smeared, Joker::Golden),
	] {
		let g = acorn("SALE1", &[
			Inject::joker(effect),
			Inject::joker(other),
			eternal(Joker::ScaryFace),
		]);
		for slot in 0..g.areas.jokers.len() {
			if g.areas.jokers[slot].ability.eternal() {
				continue;
			}
			let action = Action::SellJoker(num::byte(slot));
			let mut q = g.clone();
			let mut physical = q.clone();
			physical.step(action).expect("a legal sale");
			q.step_observed(action).expect("a legal observed sale");
			assert_eq!(canon::from_sim(&physical), canon::from_sim(&q));
			let active = q.areas.has_joker(effect);
			let remaining = q
				.areas
				.jokers
				.iter()
				.position(|c| !c.ability.eternal())
				.expect("one sellable remains");
			assert_eq!(q.joker_posterior().source, JokerSource::Evidence);
			assert_eq!(
				chance(&q, remaining, effect),
				if active { 1.0 } else { 0.0 }
			);
			assert_eq!(public_joker_active(&q, effect), Some(active));
			let memory = public_joker_memory(&q);
			assert_eq!(memory[0], 1.0);
			assert_eq!(memory[effect.index() + 1], f32::from(active));
			assert_eq!(memory[other.index() + 1], f32::from(!active));
			assert_eq!(memory[Joker::ScaryFace.index() + 1], 1.0);
			for k in 0..12 {
				let mut w = q.clone();
				w.resample_hidden(&format!("WORLD{k}")).expect("feasible test world");
				assert_eq!(w.areas.has_joker(effect), active);
				assert_eq!(public_joker_memory(&w), memory);
				assert_eq!(obs::top_plays(&q, 8), obs::top_plays(&w, 8));
			}
		}
	}
}

#[test]
fn no_deck_view_witness_cannot_reveal_a_hidden_effect() {
	for (effect, other) in [
		(Joker::Pareidolia, Joker::RingMaster),
		(Joker::Smeared, Joker::Golden),
	] {
		let mut g = before_acorn("NOCLUE", &plain(&[effect, other]));
		for c in &mut g.areas.deck {
			if effect == Joker::Pareidolia {
				c.rank = Rank::Jack;
			} else {
				c.enhancement = Enhancement::Wild;
			}
		}
		// The staged deck is not the one the public history tells of.
		g.reset_public_target_history();
		g.step_observed(Action::SelectBlind)
			.expect("select the boss");
		g.blind.chips = 1e15;
		g.step_observed(Action::SellJoker(0))
			.expect("either sale is legal");
		assert_eq!(g.joker_posterior().source, JokerSource::Evidence);
		assert!((chance(&g, 0, effect) - 0.5).abs() < 1e-12);
		assert_eq!(public_joker_active(&g, effect), None);
		assert_eq!(public_joker_memory(&g)[effect.index() + 1], 0.5);
		let loaded = Game::from_dump(&g.to_dump()).expect("the dump reads back");
		assert_eq!(public_joker_active(&loaded, effect), None);
	}
}

#[test]
fn acorn_memory_keeps_known_inventory_without_revealing_hidden_order() {
	let a = acorn("KNOWN1", &plain(&[Joker::Golden]));
	let b = acorn("KNOWN1", &plain(&[Joker::RingMaster]));
	assert_eq!(public_joker_memory(&a)[Joker::Golden.index() + 1], 1.0);
	assert_eq!(public_joker_memory(&b)[Joker::Golden.index() + 1], 0.0);
	assert_ne!(public_joker_memory(&a), public_joker_memory(&b));
	let g = acorn(
		"ORDER1",
		&plain(&[Joker::Golden, Joker::RingMaster, Joker::Blueprint]),
	);
	let expected = public_joker_memory(&g);
	assert_eq!(expected[0], 1.0);
	for k in 0..8 {
		let mut w = g.clone();
		w.resample_hidden(&format!("ORD{k}")).expect("feasible test world");
		assert_eq!(public_joker_memory(&w), expected);
	}
	let loaded = Game::from_dump(&g.to_dump()).expect("the dump reads back");
	assert_eq!(
		public_joker_memory(&loaded),
		[0.0; sim::joker_belief::PUBLIC_JOKER_MEMORY_COLUMNS]
	);
}
