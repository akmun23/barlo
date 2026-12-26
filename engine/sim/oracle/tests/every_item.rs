//! Every joker, consumable, voucher, tag, boss blind and booster pack at work
//! in the real game. Runs with strong poker hands get what has not been seen
//! yet put into play, and the simulator is compared with the game after every
//! command. An item counts only for steps in which it could act: hands played
//! with the joker held or against the boss, a consumable used, a tag taken, a
//! pack opened, commands after a voucher. It needs the game's `lua51.dll` and
//! scripts: `cargo test -p oracle --test every_item -- --include-ignored`.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use oracle::command::{Command, Start};
use oracle::policy::{CLI_SEED_MIX, Policy};
use oracle::{Oracle, canon};
use sim::actions::Action;
use sim::card::Kind;
use sim::data::{
	ALL_BLINDS, ALL_BOOSTERS, ALL_JOKERS, ALL_PLANETS, ALL_SPECTRALS, ALL_TAGS, ALL_TAROTS,
	ALL_VOUCHERS, Back, Joker, TagKind,
};
use sim::game::{Game, Phase};
use sim::inject::{Consumable, Inject};
use sim::{Stake, num};

const THREADS: usize = 8;
const STEPS: usize = 500;
/// Runs after which the sweep gives up on finding the rest.
const MOST_RUNS: u64 = 1500;

/// Steps in which each item was at work.
type Seen = Mutex<HashMap<&'static str, usize>>;

fn wanted() -> Vec<(&'static str, usize)> {
	let mut all: Vec<(&'static str, usize)> = Vec::new();
	all.extend(ALL_JOKERS.iter().map(|x| (x.key(), 20)));
	all.extend(ALL_TAROTS.iter().map(|x| (x.key(), 5)));
	all.extend(ALL_PLANETS.iter().map(|x| (x.key(), 5)));
	all.extend(ALL_SPECTRALS.iter().map(|x| (x.key(), 5)));
	all.extend(ALL_VOUCHERS.iter().map(|x| (x.key(), 30)));
	all.extend(ALL_BOOSTERS.iter().map(|x| (x.key(), 2)));
	all.extend(ALL_TAGS.iter().map(|x| (x.key(), 3)));
	all.extend(ALL_BLINDS.iter().map(|x| (x.key(), 5)));
	all
}

fn missing(seen: &Seen) -> Vec<&'static str> {
	let seen = seen.lock().expect("no thread panicked");
	wanted()
		.into_iter()
		.filter(|(key, n)| seen.get(key).copied().unwrap_or(0) < *n)
		.map(|(key, _)| key)
		.collect()
}

fn count(seen: &Seen, key: &'static str) {
	*seen.lock().expect("no thread panicked").entry(key).or_default() += 1;
}

fn consumable(g: &Game, i: u8) -> Option<&'static str> {
	Some(g.areas.consumables.get(usize::from(i))?.kind.key())
}

fn offered_tag(g: &Game) -> Option<TagKind> {
	g.blind_select.skip_tags.of(g.blind_select.on_deck?)
}

/// Puts something not seen yet into play, if the run has a place for it.
fn steer(g: &Game, left: &[&'static str], turn: usize) -> Option<Command> {
	let lacks = |key: &str| left.contains(&key);
	let mut legal = Vec::new();
	g.legal_actions(&mut legal);
	let act = |a: Action| legal.contains(&a).then_some(Command::Act(a));
	match g.flow.phase {
		Phase::BlindSelect => {
			if offered_tag(g).is_some_and(|t| lacks(t.key())) {
				return act(Action::SkipBlind);
			}
			let jokers: Vec<Joker> = ALL_JOKERS.into_iter().filter(|j| lacks(j.key())).collect();
			let held = |j: Joker| g.areas.jokers.iter().any(|c| c.kind == Kind::Joker(j));
			let next = (!jokers.is_empty())
				.then(|| jokers[turn % jokers.len()])
				.filter(|&j| !held(j));
			if let Some(joker) = next {
				if g.areas.joker_room() {
					return Some(Command::Inject(Inject::Joker {
						joker,
						edition: None,
						eternal: false,
					}));
				}
				let old = g.areas.jokers.iter().position(|c| !lacks(c.kind.key()));
				if let Some(i) = old {
					return act(Action::SellJoker(num::byte(i)));
				}
			}
			None
		}
		Phase::Round if g.areas.consumable_room() && g.round.hands_played == 0.0 => {
			let cards: Vec<Consumable> = ALL_TAROTS
				.into_iter()
				.map(Consumable::Tarot)
				.chain(ALL_PLANETS.into_iter().map(Consumable::Planet))
				.chain(ALL_SPECTRALS.into_iter().map(Consumable::Spectral))
				.filter(|&c| lacks(Kind::from(c).key()))
				.collect();
			(!cards.is_empty()).then(|| {
				Command::Inject(Inject::Consumable {
					card: cards[turn % cards.len()],
					edition: None,
				})
			})
		}
		Phase::Shop => {
			// The second voucher of a pair is only sold after the first.
			let first = ALL_VOUCHERS.into_iter().filter(|v| lacks(v.key())).find_map(|v| v.def().requires);
			if let Some(v) = first.filter(|&v| !g.history.used_vouchers.contains(v)) {
				return Some(Command::Inject(Inject::Voucher(v)));
			}
			let voucher = g.areas.shop_vouchers.iter().position(|c| lacks(c.kind.key()));
			let pack = g.areas.shop_boosters.iter().position(|c| lacks(c.kind.key()));
			if (voucher.is_some() || pack.is_some()) && g.run.dollars < 30.0 {
				return Some(Command::Inject(Inject::Dollars(50.0)));
			}
			voucher
				.and_then(|i| act(Action::RedeemVoucher(num::byte(i))))
				.or_else(|| pack.and_then(|i| act(Action::OpenBooster(num::byte(i)))))
		}
		_ => None,
	}
}

/// What `command` puts to work in `g`, before it is applied.
fn working(g: &Game, command: &Command) -> Vec<&'static str> {
	let mut keys: Vec<&'static str> =
		ALL_VOUCHERS.iter().filter(|&&v| g.history.used_vouchers.contains(v)).map(|v| v.key()).collect();
	match *command {
		Command::Act(Action::Play(_)) => {
			keys.extend(g.areas.jokers.iter().filter(|c| !c.core.debuff).map(|c| c.kind.key()));
			keys.extend(g.blind.kind.filter(|_| !g.blind.disabled).map(|b| b.key()));
		}
		Command::Act(Action::SkipBlind) => keys.extend(offered_tag(g).map(|t| t.key())),
		Command::Act(Action::UseConsumable { index, .. }) => keys.extend(consumable(g, index)),
		Command::Act(Action::OpenBooster(i)) => {
			keys.extend(g.areas.shop_boosters.get(usize::from(i)).map(|c| c.kind.key()));
		}
		_ => {}
	}
	keys
}

fn run(o: &mut Oracle, n: u64, seen: &Seen) -> usize {
	let seed = format!("V{n:07}");
	let backs: Vec<Back> = Back::simulated().collect();
	let start = Start {
		seed: &seed,
		back: num::pick_of(&backs, n),
		stake: num::pick_of(&Stake::ALL, n / 3),
	};
	o.command(&start.to_lua()).expect("the run starts");
	// Strong enough to live through most antes, small enough that what a
	// joker or boss adds still shows in the score.
	let ante = 1 + n % 8;
	let power = 20 * 6u64.pow(u32::try_from(ante).expect("a small ante"));
	o.exec(&format!(
		"G.GAME.round_resets.ante = {ante}
		for _, h in pairs(G.GAME.hands) do h.chips, h.mult = {power}, 50 end"
	))
	.expect("the run gets strong hands");
	let mut j = o.command_json("H.state()").expect("the harness dumps");
	let mut g = Game::from_dump(&j).unwrap_or_else(|e| panic!("{seed}: {e}"));
	let mut policy = Policy::new(n.wrapping_mul(CLI_SEED_MIX), 0.0);
	let mut history: Vec<String> = Vec::new();
	for step in 0..STEPS {
		let d = canon::diff(&canon::from_sim(&g), &canon::from_lua(&j));
		assert!(
			d.is_empty(),
			"{start} from ante {ante}, step {step}: {}\nafter {:?}\njokers {:?}, blind {:?}",
			d.iter().take(12).map(ToString::to_string).collect::<Vec<_>>().join("; "),
			&history[history.len().saturating_sub(12)..],
			g.areas.jokers.iter().map(|c| c.kind.key()).collect::<Vec<_>>(),
			g.blind.kind,
		);
		let left = missing(seen);
		if left.is_empty() {
			return step;
		}
		let steered = if step % 2 == 0 { steer(&g, &left, usize::try_from(n).expect("a run number") * 7 + step) } else { None };
		let command = if let Some(command) = steered {
			for key in working(&g, &command) {
				count(seen, key);
			}
			command.apply(&mut g).unwrap_or_else(|e| panic!("{seed}: {command:?} refused: {e}"));
			command
		} else {
			let before = g.clone();
			let Some(command) = policy.advance(&mut g).unwrap_or_else(|e| panic!("{seed}: {e}")) else {
				return step;
			};
			for key in working(&before, &command) {
				count(seen, key);
			}
			command
		};
		history.push(command.to_string());
		j = o.command_json(&command.to_lua()).unwrap_or_else(|e| {
			panic!("{start}: {e}\nafter {:?}", &history[history.len().saturating_sub(12)..])
		});
	}
	STEPS
}

#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn every_item_works_as_in_the_game() {
	let (seen, next, steps) = (Seen::default(), AtomicU64::new(0), AtomicU64::new(0));
	let failures: Vec<String> = thread::scope(|s| {
		let workers: Vec<_> = (0..THREADS)
			.map(|_| {
				s.spawn(|| {
					let mut o = Oracle::require();
					while !missing(&seen).is_empty() {
						let n = next.fetch_add(1, Ordering::Relaxed);
						if n >= MOST_RUNS {
							break;
						}
						steps.fetch_add(run(&mut o, n, &seen) as u64, Ordering::Relaxed);
						if n % 40 == 39 {
							println!("{} runs, still to see: {:?}", n + 1, missing(&seen));
						}
					}
				})
			})
			.collect();
		workers
			.into_iter()
			.filter_map(|w| w.join().err())
			.map(|e| e.downcast_ref::<String>().cloned().unwrap_or_else(|| "a panic".into()))
			.collect()
	});
	println!("{} runs, {} commands", next.load(Ordering::Relaxed), steps.load(Ordering::Relaxed));
	assert!(failures.is_empty(), "{}", failures.join("\n\n"));
	assert!(missing(&seen).is_empty(), "never at work: {:?}", missing(&seen));
}
