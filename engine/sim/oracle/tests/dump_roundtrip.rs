//! A state dump written by the simulator (`Game::to_dump`) reads back as the
//! same game (`Game::from_dump`), and reads as the game's own dump would
//! (`canon::from_lua`), at every decision point of seeded games over every
//! deck and stake. No game needed: `dumpcheck` checks the reader against the
//! real game's dumps.

use oracle::canon;
use oracle::dumpcheck::{forget_public_history, part_diffs};
use oracle::fingerprint::obs_fingerprint;
use oracle::policy::Policy;
use serde_json::{Map, Value};
use sim::actions::Action;
use sim::data::Back;
use sim::game::Game;
use sim::{CardMask, Forced, Stake, json, num, obs};

const GAMES: u64 = 60;
const STEPS: usize = 250;

fn check(g: &mut Game, n: u64, step: usize) {
	let written = g.to_dump();
	let mut odd = Vec::new();
	numbers_unlike_the_games(&written, "", &mut odd);
	assert!(
		odd.is_empty(),
		"game {n} step {step}: the game writes these numbers as the other kind: {odd:?}"
	);
	let text = written.to_string();
	let dump: Value = serde_json::from_str(&text).expect("a written dump parses");
	let d = canon::diff(&canon::from_sim(g), &canon::from_lua(&dump));
	assert!(
		d.is_empty(),
		"game {n} step {step}: the dump reads as {d:?}"
	);
	let mut back = Game::from_dump(&dump).unwrap_or_else(|e| panic!("game {n} step {step}: {e}"));
	back.flow.rearranges = g.flow.rearranges;
	let parts = part_diffs(&back, g);
	assert!(parts.is_empty(), "game {n} step {step}: {parts:?}");
	let mut snapshot = g.clone();
	forget_public_history(&mut snapshot);
	assert_eq!(
		obs_fingerprint(&mut back),
		obs_fingerprint(&mut snapshot),
		"game {n} step {step}: the observation differs"
	);
}

/// A game in its first round whose first hand card Cerulean Bell holds and
/// whose second is a copy with the flag.
fn round_with_a_held_card_and_a_copy() -> Game {
	let mut g = Game::new_run("BELLDUMP", Back::Red, Stake::White);
	g.step(Action::SelectBlind)
		.expect("the first blind can be played");
	let hand = &mut g.areas.hand.cards;
	(hand[0].forced, hand[1].forced) = (Forced::Locked { place: 0 }, Forced::Flagged);
	g
}

/// The `i`-th hand card of `dump`.
fn hand_card(dump: &mut Value, i: usize) -> &mut Map<String, Value> {
	let Value::Object(game) = dump else {
		panic!("the dump is an object");
	};
	let Some(Value::Array(hand)) = game.get_mut("hand") else {
		panic!("the dump has a hand");
	};
	let Value::Object(card) = &mut hand[i] else {
		panic!("a card is an object");
	};
	card
}

#[test]
fn a_dump_keeps_which_cards_with_the_forced_flag_are_highlighted() {
	check(&mut round_with_a_held_card_and_a_copy(), 0, 0);
}

#[test]
fn a_dump_keeps_the_order_the_held_cards_were_highlighted_in() {
	let mut g = round_with_a_held_card_and_a_copy();
	let hand = &mut g.areas.hand.cards;
	(hand[0].forced, hand[1].forced) = (Forced::Locked { place: 1 }, Forced::Locked { place: 0 });
	check(&mut g, 0, 0);
}

#[test]
fn a_highlighted_card_without_the_forced_flag_is_not_held() {
	let mut g = round_with_a_held_card_and_a_copy();
	for c in &mut g.areas.hand.cards {
		c.sort_places = [None; 2]; // a dump does not say how the hand was sorted
	}
	let mut dump = g.to_dump();
	hand_card(&mut dump, 2).insert("highlighted".into(), Value::from(2));
	let back = Game::from_dump(&dump).expect("the dump reads");
	assert_eq!(back.areas.hand.cards, g.areas.hand.cards);
}

#[test]
fn a_dump_of_a_mod_that_does_not_write_the_highlights_is_refused() {
	// Before version 0.3.0 the mod wrote no highlight, and 0.3.0 wrote it
	// without the card's place in the list.
	for old in [None, Some(true)] {
		let mut dump = round_with_a_held_card_and_a_copy().to_dump();
		let card = hand_card(&mut dump, 0);
		match old {
			None => card.remove("highlighted"),
			Some(highlighted) => card.insert("highlighted".into(), Value::Bool(highlighted)),
		};
		let refused = Game::from_dump(&dump).expect_err("no highlight place for a card");
		assert!(refused.to_string().contains("update the mod"), "{refused}");
		let forced = &canon::from_lua(&dump)["hand.0.forced"];
		assert_eq!(
			forced, "?",
			"the canonical state does not guess, with {old:?}"
		);
	}
}

#[test]
fn a_written_dump_reads_back_as_the_same_game() {
	let backs: Vec<Back> = Back::simulated().collect();
	for n in 0..GAMES {
		let back = num::pick_of(&backs, n);
		let stake = num::pick_of(&Stake::ALL, n / 3);
		let mut g = Game::new_run(&format!("DUMP{n:04}"), back, stake);
		let mut policy = Policy::for_game(n, 0.1);
		check(&mut g, n, 0);
		for step in 1..=STEPS {
			if policy
				.advance(&mut g)
				.unwrap_or_else(|e| panic!("game {n}: {e}"))
				.is_none()
			{
				break;
			}
			check(&mut g, n, step);
		}
	}
}

/// The tables the dump copies whole from the game, where a key may be
/// absent (the game's nil): the RNG streams, the bosses seen, the
/// consumables used, the blinds' tags and a card's ability table.
const GAME_TABLES: [&str; 5] = [
	"rng.",
	"bosses_used.",
	"consumeable_usage_total.",
	"blind_tags.",
	".ability.",
];

/// The paths of the numbers in `j` whose JSON kind (integer or float) is not
/// the one the game's `%.17g` gives them (see `json::number`): JSON values
/// compare numbers by kind, so such a dump never equals the game's.
fn numbers_unlike_the_games(j: &Value, path: &str, out: &mut Vec<String>) {
	match j {
		Value::Number(x) => {
			if json::number(x.as_f64()) != *j {
				out.push(path.to_string());
			}
		}
		Value::Array(items) => {
			for (i, v) in items.iter().enumerate() {
				numbers_unlike_the_games(v, &format!("{path}.{i}"), out);
			}
		}
		Value::Object(fields) => {
			for (k, v) in fields {
				numbers_unlike_the_games(v, &format!("{path}.{k}"), out);
			}
		}
		_ => {}
	}
}

/// Every key path of `j` (a list's first element, as index 0).
fn key_paths(j: &Value, prefix: &[String], out: &mut Vec<Vec<String>>) {
	let at = |k: &str| [prefix, &[k.to_string()]].concat();
	match j {
		Value::Object(fields) => {
			for (k, v) in fields {
				out.push(at(k));
				key_paths(v, &at(k), out);
			}
		}
		Value::Array(items) => {
			if let Some(v) = items.first() {
				key_paths(v, &at("0"), out);
			}
		}
		_ => {}
	}
}

/// `dump` without the key at `path`.
fn without(dump: &Value, path: &[String]) -> Value {
	let mut out = dump.clone();
	let (key, parent) = path.split_last().expect("a key");
	let mut at = &mut out;
	for seg in parent {
		at = match at {
			Value::Object(fields) => fields.get_mut(seg).expect("a key of the dump"),
			Value::Array(items) => &mut items[seg.parse::<usize>().expect("an index")],
			_ => panic!("{path:?}: no {seg}"),
		};
	}
	let Value::Object(fields) = at else {
		panic!("{path:?}: not in an object");
	};
	fields.remove(key);
	out
}

/// The keys of `g`'s dump whose absence the importer reads as another game
/// (rather than refusing the dump or not reading the key); and how many it
/// tried.
fn read_without_a_key(g: &mut Game) -> (Vec<String>, usize) {
	let dump = g.to_dump();
	let whole = Game::from_dump(&dump).expect("a written dump reads back");
	let mut paths = Vec::new();
	key_paths(&dump, &[], &mut paths);
	paths.retain(|p| {
		let shown = format!("{}.", p.join("."));
		!GAME_TABLES.iter().any(|t| shown.contains(t))
	});
	let changed = paths
		.iter()
		.filter(|p| {
			Game::from_dump(&without(&dump, p)).is_ok_and(|mut other| {
				other.flow.rearranges = whole.flow.rearranges;
				!part_diffs(&other, &whole).is_empty()
			})
		})
		.map(|p| p.join("."))
		.collect();
	(changed, paths.len())
}

#[test]
fn a_dump_without_a_key_the_simulator_reads_is_refused() {
	let backs: Vec<Back> = Back::simulated().collect();
	let mut tried = 0;
	for n in 0..8 {
		let back = num::pick_of(&backs, n);
		let stake = num::pick_of(&Stake::ALL, n);
		let mut g = Game::new_run(&format!("KEYS{n:04}"), back, stake);
		let mut policy = Policy::for_game(n, 0.1);
		for step in 0..STEPS {
			if step % 10 == 0 {
				let (changed, n_paths) = read_without_a_key(&mut g);
				assert!(
					changed.is_empty(),
					"game {n} step {step}: keys a dump can be without, read as another game: {changed:?}"
				);
				tried += n_paths;
			}
			if policy
				.advance(&mut g)
				.unwrap_or_else(|e| panic!("game {n}: {e}"))
				.is_none()
			{
				break;
			}
		}
	}
	assert!(tried > 10_000, "{tried} keys");
}

/// The simulator's diagnostic dump can retain four known public scores,
/// but does not restore the full earlier observation history. The external
/// game may omit them and remains a valid physical (history-unknown) state.
#[test]
fn native_last_hand_result_roundtrips_and_external_missing_is_explicitly_unknown() {
	let mut g = Game::new_run("H28D9", Back::Red, Stake::Gold);
	g.step(Action::SelectBlind).expect("first blind");
	g.step(Action::Play(CardMask::first(1))).expect("first hand");
	let values = |g: &Game| [
		g.run.last_hand_score, g.run.last_hand_chips,
		g.run.last_hand_mult, g.run.last_hand_blind,
	];
	let keys = ["last_hand_score", "last_hand_chips", "last_hand_mult", "last_hand_blind"];
	assert!(values(&g).iter().all(|&x| x > 0.0));
	let mut raw = g.to_dump();
	for (key, value) in keys.into_iter().zip(values(&g)) {
		assert_eq!(raw[key], json::number(value));
	}
	let back = Game::from_dump(&raw).expect("native diagnostic roundtrip");
	assert_eq!(values(&back), values(&g));
	// A raw import is never a certificate of full preceding public history.
	assert!(back.history.raw_history_unknown);
	let mut live_obs = obs::ObsBuf::new_v2();
	let mut imported_obs = obs::ObsBuf::new_v2();
	obs::encode(&g, &mut live_obs.as_mut());
	obs::encode(&back, &mut imported_obs.as_mut());
	assert_eq!(&live_obs.glob_f[obs::GLOB_FLOAT..], &imported_obs.glob_f[obs::GLOB_FLOAT..]);

	let native_canon = canon::from_lua(&raw);
	for key in keys {
		raw.as_object_mut().expect("dump object").remove(key);
	}
	let external = Game::from_dump(&raw).expect("external dump without score history");
	assert!(external.history.raw_history_unknown);
	assert_eq!(values(&external), [0.0; 4]);
	assert_eq!(canon::from_lua(&raw), native_canon);
	assert_eq!(canon::from_sim(&external), canon::from_sim(&g));
	obs::encode(&external, &mut imported_obs.as_mut());
	assert_eq!(&imported_obs.glob_f[obs::GLOB_FLOAT..], &[0.0; 4]);

	// A provided malformed value is not absence and must not silently zero.
	raw["last_hand_score"] = Value::Bool(true);
	assert!(Game::from_dump(&raw).is_err());
}
