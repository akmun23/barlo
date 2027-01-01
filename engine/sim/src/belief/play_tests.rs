//! The law in play: worlds of natural games and of recorded tapes.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::coverage::lies;
use super::history::use_kind;
use super::public_face;
use crate::actions::Action;
use crate::balatro::{
	BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH, ScriptError,
	StartPoint, load_starts, observation_bits,
};
use crate::card::{CardFace, Consumable, PlayingCard};
use crate::data::{Back, BlindKind, Enhancement, Joker, Spectral, Tarot};
use crate::game::{Game, Phase};
use crate::inject::Inject;
use crate::obs::{ObsBuf, encode};
use crate::rng::{Xorshift, splitmix64};
use crate::{Stake, dump};

/// The slowest call of a kind, and where it was.
#[derive(Default)]
struct Slowest(Duration, String);

impl Slowest {
	fn time<T>(&mut self, what: impl FnOnce() -> String, call: impl FnOnce() -> T) -> T {
		let start = Instant::now();
		let out = call();
		if start.elapsed() > self.0 {
			(self.0, self.1) = (start.elapsed(), what());
		}
		out
	}
}

/// Everything an environment shows a policy, after asserting that looking at
/// both sorts changes none of it.
fn look_changes_nothing(point: StartPoint) {
	let see = |env: &mut BalEnv| {
		let mut obs = vec![0.0; OBS_SIZE];
		let mut sel = [0.0; SEL_F];
		let mut mask = [0; N_ACTIONS];
		let mut specs = [0; N_SEL_VERBS * SPEC_WIDTH];
		let mut hctx = [0; HS_CTX];
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
		let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
		(bits(&obs), bits(&sel), mask, specs, hctx)
	};
	let order = |env: &BalEnv| {
		let cards = env.game().areas.hand.cards.iter();
		cards.map(|c| (c.core.id, CardFace::of(c))).collect::<Vec<_>>()
	};
	let mut env = BalEnv::try_new(BalConfig {
		hide_face_down: true,
		record: true,
		..BalConfig::default()
	})
	.expect("the options are valid");
	env.set_start(Some(Arc::new(point)), false);
	env.reset("START").expect("a start with a feasible world");
	let (cards, seen) = (order(&env), see(&mut env));
	env.acquire_sort_evidence();
	assert_eq!(order(&env), cards, "looking moved a card");
	assert!(see(&mut env) == seen, "looking changed the observation");
}

/// Every position of the tapes in `$TAPES` has a world, and can be looked at
/// in both sort orders.
#[test]
#[ignore = "needs recorded tapes in $TAPES"]
fn real_tapes_census() {
	let text = std::fs::read_to_string(std::env::var("TAPES").expect("TAPES")).expect("readable");
	let tapes = text
		.split("### ")
		.skip(1)
		.map(|t| t.split_once('\n').expect("a header line"))
		.collect::<Vec<_>>();
	let out = std::sync::Mutex::new(Vec::new());
	let next = AtomicUsize::new(0);
	std::thread::scope(|scope| {
		for _ in 0..5 {
			scope.spawn(|| {
				loop {
					let n = next.fetch_add(1, Ordering::Relaxed);
					let Some(&(status, tape)) = tapes.get(n) else {
						break;
					};
					let result = std::panic::catch_unwind(|| census(n, tape));
					let result = result.unwrap_or_else(|_| "bad=1 PANIC".into());
					let header = tape.lines().next().unwrap_or("").to_owned();
					out.lock().expect("no poison").push((n, status, header, result));
				}
			});
		}
	});
	let mut out = out.into_inner().expect("no poison");
	out.sort();
	for (n, status, header, result) in &out {
		println!("TAPE {n} {status} {header} | {result}");
	}
	assert!(out.iter().all(|x| x.3.contains("bad=0 ")), "tapes with refusals or panics");
}

fn census(n: usize, tape: &str) -> String {
	let total = tape.lines().count() - 1;
	// A tape that stops replaying is still censused up to there.
	let (starts, note) = match load_starts(tape, &(0..total).collect::<Vec<_>>()) {
		Ok(s) => (s, String::new()),
		Err(ScriptError::Illegal { line, .. } | ScriptError::Over { line }) => {
			let s = load_starts(tape, &(0..line).collect::<Vec<_>>());
			let s = s.expect("replays up to where it stops");
			(s, format!(" REPLAY stops at line {line}"))
		}
		Err(e) => return format!("bad=1 REPLAY {e:?}"),
	};
	let (mut bad, mut first, mut guessed) = (0, None, 0);
	let dropped = super::solver::DROPPED.load(std::sync::atomic::Ordering::Relaxed);
	let mut why = BTreeMap::<String, usize>::new();
	let (mut deal, mut marginals) = (Slowest::default(), Slowest::default());
	for (k, point) in starts.iter().enumerate() {
		guessed += usize::from(point.game.hypothetical_sort_error());
		let posterior = marginals.time(|| k.to_string(), || point.game.hidden_posterior());
		let mut world = point.game.clone();
		let dealt = deal.time(|| k.to_string(), || world.resample_hidden(&format!("R{n}-{k}")));
		let problem = match dealt {
			Err(e) => Some(format!("{e:?}")),
			Ok(()) if !posterior.available => Some("no marginals".into()),
			Ok(()) => None,
		};
		if let Some(problem) = problem {
			bad += 1;
			first.get_or_insert(k);
			*why.entry(problem).or_default() += 1;
			continue;
		}
		look_changes_nothing(point.clone());
		let mut redealt = point.clone();
		redealt.game = world;
		look_changes_nothing(redealt);
	}
	let dropped = super::solver::DROPPED.load(std::sync::atomic::Ordering::Relaxed) - dropped;
	format!(
		"states={} bad={bad} first={first:?} guessed={guessed} dropped_orders={dropped} {why:?} slowest_deal={:?}@{} \
		 slowest_marginals={:?}@{}{note}",
		starts.len(),
		deal.0,
		deal.1,
		marginals.0,
		marginals.1
	)
}

#[test]
fn natural_play_always_has_worlds_that_keep_the_seen_order() {
	natural_play_stress(false);
}

#[test]
fn natural_play_fixed_literal_policy_has_worlds_that_keep_the_seen_order() {
	natural_play_stress(true);
}

// Keep the original shared-RNG adversarial stress exactly as before.
// The second panel uses an independently keyed action choice for each
// sampled world, so sample acceptance cannot perturb later literal
// actions, boss choices, or public consumable injections.
fn natural_play_stress(independent: bool) {
	let panel = if independent { "NATURAL_STABLE" } else { "NATURAL" };
	let makers = [
		Consumable::Tarot(Tarot::Tower),
		Consumable::Tarot(Tarot::Death),
		Consumable::Tarot(Tarot::Strength),
		Consumable::Tarot(Tarot::Star),
		Consumable::Tarot(Tarot::World),
		Consumable::Tarot(Tarot::Magician),
		Consumable::Spectral(Spectral::Cryptid),
		Consumable::Spectral(Spectral::Sigil),
		Consumable::Spectral(Spectral::Ouija),
		Consumable::Spectral(Spectral::Familiar),
		Consumable::Spectral(Spectral::Incantation),
	];
	let bosses = [BlindKind::House, BlindKind::Fish, BlindKind::Mark, BlindKind::Wheel];
	let backs = Back::simulated().collect::<Vec<_>>();
	let (mut states, mut ties, mut stones, mut down, mut gated) = (0, 0, 0, 0, 0);
	let mut failures = BTreeMap::<String, (usize, String)>::new();
	let mut per_run = BTreeMap::<(usize, String), (usize, usize)>::new();
	let mut slowest = Slowest::default();
	// `STRESS_GAMES=first:count` plays other games of the same kind.
	let (first, count) = match std::env::var("STRESS_GAMES") {
		Ok(range) => {
			let (first, count) = range.split_once(':').expect("first:count");
			(first.parse().expect("a game"), count.parse().expect("a count"))
		}
		Err(_) => (0, backs.len() * 8),
	};
	for n in first..first + count {
		let back = backs[n % backs.len()];
		let mut g = Game::new_run(&format!("LOOKALIKE{n}"), back, crate::Stake::White);
		let mut rng = Xorshift::new(n as u64 + 1);
		if n % 2 == 0 {
			g.inject(Inject::joker(crate::data::Joker::Marble));
		}
		let mut acts = Vec::new();
		let mut public_tape = Vec::<String>::new();
		let mut effect_on_concealed = false;
		for step in 0..240 {
			if g.is_terminal() {
				break;
			}
			if g.flow.phase == Phase::BlindSelect && n % 3 != 0 {
				let chosen = rng.below(4);
				g.blind_select.boss = bosses[chosen];
				public_tape.push(format!("B {chosen}"));
			}
			if g.flow.phase != Phase::Round {
				effect_on_concealed = false;
			}
			if g.flow.phase == Phase::Round {
				// Rounds long enough to reach every kind of hand.
				if g.round.hands_left <= 2.0 {
					g.blind.chips = g.blind.chips.min(20.0);
					public_tape.push("C".into());
				}
				if g.areas.consumables.len() < 2 && rng.below(3) == 0 {
					let idx = rng.below(makers.len());
					g.inject(Inject::Consumable {
						card: makers[idx],
						edition: None,
					});
					public_tape.push(format!("I {idx}"));
				}
			}
			let shown = |g: &Game| {
				let cards = g.areas.hand.cards.iter();
				cards
					.map(|c| (!c.core.face_down).then(|| CardFace::of(c)))
					.collect::<Vec<_>>()
			};
			let mut resorted = g.clone();
			resorted.areas.hand.sort();
			// A hand the player moved cards in is not in sorted order.
			let order = g.areas.hand.order.index();
			let in_order = shown(&resorted) == shown(&g)
				&& g.areas.hand.cards.iter().all(|c| c.sort_places[order].is_some());
			let hand = &g.areas.hand.cards;
			let alike = (0..hand.len()).any(|i| {
				(0..i).any(|j| {
					!hand[i].core.face_down
						&& !hand[j].core.face_down
						&& public_face(&hand[i]) == public_face(&hand[j])
				})
			});
			states += 1;
			ties += usize::from(alike);
			down += usize::from(hand.iter().any(|c| c.core.face_down));
			stones += usize::from(hand.iter().filter(|c| c.is_stone()).count() > 1);
			for k in 0..2 {
				let mut w = g.clone();
				let mut fail = |why: String, action: Option<Action>| {
					per_run.entry((n, why.clone())).or_insert((step, 0)).1 += 1;
					let e = failures.entry(why.clone()).or_insert_with(|| {
						eprintln!(
							"FIRST {panel} {why} {back:?} {n}/{step}/{k} action={action:?} public_tape={}",
							public_tape.join(";")
						);
						(0, format!("{back:?} {n}/{step}"))
					});
					e.0 += 1;
				};
				let dealt = slowest.time(
					|| format!("{n}/{step}/{k}"),
					|| w.resample_hidden(&format!("W{n}-{step}-{k}")),
				);
				if let Err(e) = dealt {
					gated += usize::from(effect_on_concealed);
					let concealed = hand.iter().any(|c| c.core.face_down);
					fail(format!("{e:?} down={concealed}"), None);
					continue;
				}
				if shown(&w) != shown(&g) {
					fail("the visible hand changed".into(), None);
				}
				let cards = w.areas.hand.cards.iter().chain(&w.areas.discard);
				let mut unseen = cards.filter(|c| c.core.face_down && c.hidden_marks.history_known);
				if unseen.any(|c| !c.hidden_marks.unsupported && !c.hidden_marks.matches(c)) {
					fail("a world goes against a slot mark".into(), None);
				}
				// Cards that show the same may sort either way.
				if in_order {
					w.areas.hand.sort();
					if lies(&w) != lies(&g) {
						fail("the world sorts the seen hand otherwise".into(), None);
					}
				}
				acts.clear();
				w.legal_actions(&mut acts);
				let a = if independent {
					// Domain-separated and keyed by the exact literal
					// run/root/world ordinal, not by success history.
					let key = 0x4e41_5455_5241_4c53u64
						^ ((n as u64) << 32)
						^ ((step as u64) << 1)
						^ k as u64;
					let mut sample_rng = Xorshift::new(splitmix64(key));
					acts[sample_rng.below(acts.len())]
				} else {
					acts[rng.below(acts.len())]
				};
				w.step_observed(a).expect("a legal action of a world steps");
				// A dealt world is not dealt from again here: ask its record.
				if let Some(e @ crate::belief::HiddenWorldError::Inconsistent(_)) = crate::belief::history::broken(&w.areas) {
					fail(format!("{e:?} after {a:?}"), Some(a));
				}
				if w.hypothetical_sort_error() {
					fail(format!("unsupported after {a:?}"), Some(a));
				}
			}
			acts.clear();
			g.legal_actions(&mut acts);
			// Use what makes look-alikes when it can be used.
			let uses = acts
				.iter()
				.copied()
				.filter(|a| use_kind(&g, *a).is_some())
				.collect::<Vec<_>>();
			let a = if !uses.is_empty() && rng.below(2) == 0 {
				uses[rng.below(uses.len())]
			} else {
				acts[rng.below(acts.len())]
			};
			let mut unseen = g.areas.hand.cards.iter().chain(&g.areas.discard);
			effect_on_concealed |= use_kind(&g, a).is_some()
				&& unseen.any(|c| c.core.face_down || c.wheel_flipped);
			public_tape.push(format!("A {a}"));
			g.step_observed(a).expect("a legal action steps");
		}
	}
	println!(
		"{panel}: {states} states, {ties} with look-alikes, {stones} with two Stones, {down} with \
		 concealed cards, {gated} of the worlds withheld were after an effect on a concealed hand, \
		 {} counts with an order of equal cards left out, slowest world {:?} at {}",
		super::solver::DROPPED.load(std::sync::atomic::Ordering::Relaxed),
		slowest.0, slowest.1
	);
	for ((n, why), (first, count)) in &per_run {
		println!("RUN {n} {:?} first_step={first} count={count} {why}", backs[n % backs.len()]);
	}
	assert!(failures.is_empty(), "{failures:#?}");
	assert!(
		states > 5000 && ties > 1500 && stones > 150 && down > 300,
		"{states} states, {ties} ties, {stones} stones, {down} concealed"
	);
}

/// Everything shown of `g`: both observations and the posterior.
fn view(g: &Game) -> (ObsBuf, Vec<u32>, String) {
	let mut tokens = ObsBuf::new();
	encode(g, &mut tokens.as_mut());
	(
		tokens,
		observation_bits(g),
		format!("{:?}", g.hidden_posterior()),
	)
}

/// A redraw of `g` changes nothing shown, records the table it dealt, does not
/// depend on the cards it replaces, and play goes on from it.
fn redraws_soundly(g: &Game, rng: &mut Xorshift, at: &str) {
	let redraw = |g: &mut Game, key: &str| {
		g.resample_hidden(key)
			.unwrap_or_else(|e| panic!("{at}: redraw {key}: {e:?}"));
		let record = g.areas.record.as_ref().expect("a redraw keeps the record");
		assert!(
			record.names_table(&g.areas),
			"{at}: the record names other cards than {key} dealt"
		);
	};
	let seen = view(g);
	let mut once = g.clone();
	redraw(&mut once, "K");
	assert!(view(&once) == seen, "{at}: a redraw changed what is shown");
	let world = dump::write(&once);
	for other in ["A", "B"] {
		let mut twice = g.clone();
		redraw(&mut twice, other);
		assert!(
			view(&twice) == seen,
			"{at}: redraw {other} changed what is shown"
		);
		redraw(&mut twice, "K");
		assert!(
			dump::write(&twice) == world,
			"{at}: the world depends on the cards that {other} dealt"
		);
		assert_eq!(
			twice.areas.record, once.areas.record,
			"{at}: the record depends on {other}"
		);
	}
	let mut acts = Vec::new();
	for step in 0..12 {
		if once.is_terminal() {
			break;
		}
		acts.clear();
		once.legal_actions(&mut acts);
		let a = acts[rng.below(acts.len())];
		once.step_observed(a)
			.expect("a legal action of a world steps");
		if once.hypothetical_sort_error() {
			break;
		}
		let posterior = once.hidden_posterior();
		assert!(
			posterior.available,
			"{at}: {step} steps on, at {a:?}: {posterior:?}"
		);
		redraw(&mut once.clone(), "NEXT");
	}
}

/// Puts a face-down boss next and, in a round, shortens it and now and then
/// hands out what makes look-alikes, Stones and Glass cards and what destroys.
fn stir(g: &mut Game, rng: &mut Xorshift) {
	use Consumable::{Spectral as S, Tarot as T};
	let makers = [
		T(Tarot::Death),
		T(Tarot::Tower),
		T(Tarot::Justice),
		T(Tarot::HangedMan),
		T(Tarot::Strength),
		T(Tarot::Star),
		S(Spectral::Cryptid),
		S(Spectral::Immolate),
		S(Spectral::Familiar),
		S(Spectral::Grim),
		S(Spectral::Incantation),
	];
	let bosses = [
		BlindKind::House,
		BlindKind::Fish,
		BlindKind::Mark,
		BlindKind::Wheel,
	];
	if g.flow.phase == Phase::BlindSelect {
		g.blind_select.boss = bosses[rng.below(bosses.len())];
	}
	if g.flow.phase == Phase::Round {
		if g.round.hands_left <= 2.0 {
			g.blind.chips = g.blind.chips.min(20.0);
		}
		if g.areas.consumables.len() < 2 && rng.below(2) == 0 {
			let card = makers[rng.below(makers.len())];
			g.inject(Inject::Consumable {
				card,
				edition: None,
			});
		}
	}
}

/// Random play, stirred, on decks that begin with look-alikes.
/// `REDRAW_GAMES=first:count` plays other games of the same kind and
/// `REDRAW_SEED` other seeds.
#[test]
fn a_redraw_depends_on_no_card_it_replaces() {
	let jokers = [
		Joker::Marble,
		Joker::Dna,
		Joker::Trading,
		Joker::Certificate,
	];
	let backs = [Back::Erratic, Back::Checkered, Back::Red];
	let games = std::env::var("REDRAW_GAMES").ok();
	let (first, count) = games.as_ref().map_or((5, 7), |range| {
		let (first, count) = range.split_once(':').expect("first:count");
		(
			first.parse().expect("a game"),
			count.parse().expect("a count"),
		)
	});
	let prefix = std::env::var("REDRAW_SEED").unwrap_or_else(|_| "REDRAW".into());
	let (mut states, mut concealed, mut stones, mut glass) = (0, 0, 0, 0);
	let mut acts = Vec::new();
	for n in first..first + count {
		let back = backs[n % backs.len()];
		let mut g = Game::new_run(&format!("{prefix}{n}"), back, Stake::White);
		let mut rng = Xorshift::new(n as u64 + 1);
		g.inject(Inject::joker(jokers[n / backs.len() % jokers.len()]));
		for step in 0..120 {
			if g.is_terminal() {
				break;
			}
			stir(&mut g, &mut rng);
			if step % 8 == 3 && g.areas.record.is_some() && g.hidden_posterior().available {
				states += 1;
				let hand = &g.areas.hand.cards;
				concealed += usize::from(hand.iter().any(|c| c.core.face_down));
				stones += usize::from(g.areas.playing_cards().any(PlayingCard::is_stone));
				glass += usize::from(
					g.areas
						.playing_cards()
						.any(|c| c.enhancement == Enhancement::Glass),
				);
				redraws_soundly(&g, &mut rng, &format!("{back:?} {prefix}{n} step {step}"));
			}
			acts.clear();
			g.legal_actions(&mut acts);
			let uses = acts
				.iter()
				.copied()
				.filter(|a| use_kind(&g, *a).is_some())
				.collect::<Vec<_>>();
			let a = if !uses.is_empty() && rng.below(2) == 0 {
				uses[rng.below(uses.len())]
			} else {
				acts[rng.below(acts.len())]
			};
			g.step_observed(a).expect("a legal action steps");
			if g.hypothetical_sort_error() {
				break;
			}
		}
	}
	println!("{states} states, {concealed} concealed, {stones} with Stones, {glass} with Glass");
	// The default games reach every kind of card.
	assert!(
		games.is_some() || (states >= count * 3 && concealed > 0 && stones > 0 && glass > 0),
		"too little was tried"
	);
}
