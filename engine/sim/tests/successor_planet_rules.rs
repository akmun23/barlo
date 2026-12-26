//! Live Celestial pack choices with hand-calculated level-one stats and gains.

use HandType::*;
use Planet::*;
use sim::data::{Back, HandType, PackKind, Planet, Spectral, TagKind};
use sim::{Action, CardLike, CardMask, Game, Kind, Stake};

// Planet, hand, starting chips and mult, chips and mult gained per level.
const RULES: [(Planet, HandType, f64, f64, f64, f64); 12] = [
	(Pluto, HighCard, 5.0, 1.0, 10.0, 1.0),
	(Mercury, Pair, 10.0, 2.0, 15.0, 1.0),
	(Uranus, TwoPair, 20.0, 2.0, 20.0, 1.0),
	(Venus, ThreeOfAKind, 30.0, 3.0, 20.0, 2.0),
	(Saturn, Straight, 30.0, 4.0, 30.0, 3.0),
	(Jupiter, Flush, 35.0, 4.0, 15.0, 2.0),
	(Earth, FullHouse, 40.0, 4.0, 25.0, 2.0),
	(Mars, FourOfAKind, 60.0, 7.0, 30.0, 3.0),
	(Neptune, StraightFlush, 100.0, 8.0, 40.0, 4.0),
	(PlanetX, FiveOfAKind, 120.0, 12.0, 35.0, 3.0),
	(Ceres, FlushHouse, 140.0, 14.0, 40.0, 4.0),
	(Eris, FlushFive, 160.0, 16.0, 50.0, 3.0),
];

fn check_pick(kind: Kind, target: Option<HandType>) {
	let mut game = Game::new_run("PLANETS", Back::Red, Stake::White);
	game.run.ante = 2; // Meteor only enters the legal tag pool from Ante 2.
	// A secret hand must have been played for its Planet to enter the pool.
	if let Some(hand @ (FiveOfAKind | FlushHouse | FlushFive)) = target {
		game.hands[hand].played = 1.0;
		game.hands[hand].visible = true;
	}
	game.blind_select.skip_tags.small = Some(TagKind::Meteor);
	game.check(Action::SkipBlind)
		.expect("legal visible Meteor tag");
	game.step(Action::SkipBlind).expect("open Meteor pack");
	assert_eq!(game.pack.open.unwrap().kind, PackKind::Celestial);
	assert_eq!(game.pack.choices, Some(2));
	assert_eq!(game.areas.pack_cards.len(), 5);

	// Stage a legally possible offered center (including rare Black Hole)
	// without duplicating an existing offer. Preserve the actual Mega pack's
	// two-pick budget and use native actions for both sibling paths.
	let cards = &mut game.areas.pack_cards;
	if let Some(i) = cards.iter().position(|c| c.as_card().unwrap().kind == kind) {
		cards.swap(0, i);
	} else {
		cards[0].as_card_mut().unwrap().kind = kind;
	}

	let mut skipped = game.clone();
	skipped.step(Action::SkipPack).expect("skip Celestial pack");
	assert_eq!(skipped.hands, game.hands, "skipping {kind:?}");
	let pick = Action::PickPackCard {
		index: 0,
		targets: CardMask::EMPTY,
	};
	game.check(pick)
		.expect("legal offered center, no hand targets");
	game.step(pick).expect("pick slot zero without targets");
	assert_eq!(game.pack.choices, Some(1));
	assert!(game.pack.open.is_some());
	game.step(Action::SkipPack)
		.expect("skip remaining second choice");
	assert!(game.pack.open.is_none() && skipped.pack.open.is_none());

	for (_, hand, chips, mult, dc, dm) in RULES {
		let before = skipped.hands[hand];
		let after = game.hands[hand];
		if target.is_none() && matches!(hand, FiveOfAKind | FlushHouse | FlushFive) {
			assert!(!before.visible, "{hand:?} should start hidden");
		}
		assert_eq!(
			(before.level, before.chips, before.mult),
			(1.0, chips, mult)
		);
		if target.is_none() || target == Some(hand) {
			assert_eq!(
				(after.level, after.chips, after.mult),
				(2.0, chips + dc, mult + dm),
				"{kind:?} should upgrade {hand:?}"
			);
		} else {
			assert_eq!(after, before, "{kind:?} should leave {hand:?} unchanged");
		}
	}
}

#[test]
fn each_planet_upgrades_only_its_matching_hand() {
	for (planet, hand, ..) in RULES {
		check_pick(Kind::Planet(planet), Some(hand));
	}
}

#[test]
fn black_hole_upgrades_all_twelve_hands_including_hidden_hands() {
	check_pick(Kind::Spectral(Spectral::BlackHole), None);
}
