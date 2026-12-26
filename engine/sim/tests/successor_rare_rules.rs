//! Synthetic public preconditions. Each contrast steps native actions from one board.

use sim::data::{
	Back, Edition, HandType, Joker, PackKind, Planet, Rank, Rarity, Spectral, TagKind, Tarot,
};
use sim::inject::{Consumable, Inject};
use sim::{Action, CardLike, CardMask, Game, Kind, Stake};

fn small_blind(joker: Joker) -> Game {
	let mut g = Game::new_run("RARERULE", Back::Red, Stake::White);
	g.inject(Inject::joker(joker));
	g.step(Action::SelectBlind).unwrap();
	g
}

fn branch(root: &Game, action: Action) -> Game {
	let mut g = root.clone();
	g.check(action).expect("legal sibling action");
	g.step(action).unwrap();
	g
}

#[test]
fn caino_gains_only_for_destroying_a_face() {
	let mut root = small_blind(Joker::Caino);
	root.inject(Inject::Consumable {
		card: Consumable::Tarot(Tarot::HangedMan),
		edition: None,
	});
	root.areas.hand.cards[0].rank = Rank::Jack;
	root.areas.hand.cards[1].rank = Rank::Ten;
	let ids = [0usize, 1].map(|i| root.areas.hand.cards[i].core.id);
	assert_eq!(root.areas.jokers[0].ability.caino_xmult, 1.0);
	for (slot, expected) in [(0usize, 2.0), (1, 1.0)] {
		let g = branch(&root, Action::UseConsumable {
			index: 0,
			targets: [slot].into_iter().collect(),
		});
		assert!(g.areas.consumables.is_empty());
		let present = |id| g.areas.hand.cards.iter().any(|c| c.core.id == id);
		assert!(!present(ids[slot]) && present(ids[1 - slot]));
		assert_eq!(g.areas.jokers[0].ability.caino_xmult, expected);
	}
}

#[test]
fn triboulet_doubles_scoring_king_or_queen_but_not_jack() {
	for rank in [Rank::King, Rank::Queen] {
		let mut root = small_blind(Joker::Triboulet);
		root.areas.hand.cards[0].rank = rank;
		root.areas.hand.cards[1].rank = Rank::Jack;
		// Level-one High Card, plus ten chips for any of the three ranks.
		let royal = branch(&root, Action::Play(CardMask::from_bits(1)));
		let jack = branch(&root, Action::Play(CardMask::from_bits(2)));
		assert_eq!(royal.round.chips, (5.0 + 10.0) * 2.0, "{rank:?}");
		assert_eq!(jack.round.chips, 5.0 + 10.0);
	}
}

#[test]
fn yorick_counts_cards_and_resets_on_the_twenty_third() {
	let mut root = small_blind(Joker::Yorick);
	// Stage 21 prior discarded cards, before the first gain.
	root.areas.jokers[0].ability.yorick_discards = 2.0;
	assert_eq!(root.areas.jokers[0].ability.x_mult, 1.0);
	for (count, expected) in [(1, (1.0, 1.0)), (2, (23.0, 2.0))] {
		let g = branch(&root, Action::Discard(CardMask::first(count)));
		let ab = &g.areas.jokers[0].ability;
		assert_eq!((ab.yorick_discards, ab.x_mult), expected);
	}
}

#[test]
fn perkeo_copies_only_a_planet_still_held_at_shop_exit() {
	let mut root = small_blind(Joker::Perkeo);
	root.blind.chips = 1.0; // Synthetic target to reach a real shop.
	root.step(Action::Play(CardMask::first(1))).unwrap();
	root.step(Action::CashOut).unwrap();
	root.inject(Inject::Consumable {
		card: Consumable::Planet(Planet::Pluto),
		edition: None,
	});
	let original = root.areas.consumables[0].core.id;
	let held = branch(&root, Action::EndShop);
	let [planet, copy] = &held.areas.consumables[..] else {
		panic!("expected original and copy")
	};
	assert_eq!(planet.core.id, original);
	assert_ne!(copy.core.id, original);
	assert_eq!(planet.kind, Kind::Planet(Planet::Pluto));
	assert_eq!(copy.kind, planet.kind);
	assert_eq!(
		(planet.core.edition, copy.core.edition),
		(None, Some(Edition::Negative))
	);
	assert_eq!(held.hands[HandType::HighCard].level, 1.0);

	let mut used = branch(&root, Action::UseConsumable {
		index: 0,
		targets: CardMask::EMPTY,
	});
	used.step(Action::EndShop).unwrap();
	assert!(used.areas.consumables.is_empty());
	assert_eq!(used.hands[HandType::HighCard].level, 2.0);
}

#[test]
fn soul_pick_adds_one_legendary_while_skip_adds_none() {
	let mut root = Game::new_run("RARERULE", Back::Red, Stake::White);
	root.run.ante = 2; // First legal Ethereal tag.
	root.blind_select.skip_tags.small = Some(TagKind::Ethereal);
	root.step(Action::SkipBlind).unwrap();
	assert_eq!(root.pack.open.unwrap().kind, PackKind::Spectral);
	assert_eq!(root.pack.choices, Some(1));
	assert!(root.areas.jokers.is_empty());

	// Stage the visible Soul offer only, preserving the pack and avoiding duplicates.
	let cards = &mut root.areas.pack_cards;
	let soul = Kind::Spectral(Spectral::Soul);
	if let Some(i) = cards.iter().position(|c| c.as_card().unwrap().kind == soul) {
		cards.swap(0, i);
	} else {
		cards[0].as_card_mut().unwrap().kind = soul;
	}
	let skipped = branch(&root, Action::SkipPack);
	let picked = branch(&root, Action::PickPackCard {
		index: 0,
		targets: CardMask::EMPTY,
	});
	assert!(skipped.pack.open.is_none() && picked.pack.open.is_none());
	assert!(skipped.areas.jokers.is_empty());
	let [card] = &picked.areas.jokers[..] else {
		panic!("expected one Joker")
	};
	let Kind::Joker(joker) = card.kind else {
		panic!("expected a Joker")
	};
	assert_eq!(joker.rarity(), Rarity::Legendary);
}

#[test]
fn invisible_sale_duplicates_only_after_two_rounds() {
	let mut root = small_blind(Joker::Invisible);
	root.inject(Inject::joker(Joker::Joker));
	root.areas.jokers[0].ability.invis_rounds = 2.0;
	let original = root.areas.jokers[1].core.id;
	let retained = branch(&root, Action::Play(CardMask::first(1)));
	assert_eq!(retained.areas.jokers[0].kind, Kind::Joker(Joker::Invisible));
	assert_eq!(retained.areas.jokers[1].core.id, original);
	let sold = branch(&root, Action::SellJoker(0));
	assert_eq!(sold.areas.jokers.len(), 2);
	assert!(
		sold.areas
			.jokers
			.iter()
			.all(|c| c.kind == Kind::Joker(Joker::Joker))
	);
	assert_eq!(sold.areas.jokers[0].core.id, original);
	assert_ne!(sold.areas.jokers[1].core.id, original);
	root.areas.jokers[0].ability.invis_rounds = 1.0;
	let early = branch(&root, Action::SellJoker(0));
	assert_eq!(early.areas.jokers.len(), 1);
	assert_eq!(early.areas.jokers[0].core.id, original);
}
