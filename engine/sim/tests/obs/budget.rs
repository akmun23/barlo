use sim::data::Back;
use sim::game::Game;
use sim::obs::budget_preview;
use sim::{Action, Stake};

#[test]
fn actual_hand_budget_and_skip_are_visible() {
	let black = Game::new_run("CAPBUDGET", Back::Black, Stake::Gold);
	let red = Game::new_run("CAPBUDGET", Back::Red, Stake::Gold);
	let b = budget_preview(&black, &[], 12);
	let r = budget_preview(&red, &[], 12);
	assert_eq!(b[0], 1.0);
	assert_eq!(r[0], 1.0);
	assert_eq!(b[6], 3.0);
	assert_eq!(r[6], 4.0);
	assert!(b[1] >= 0.0 && b[1] <= 1.0);
	assert!(b[2] >= 0.0 && b[2] <= b[1]);
	let skip = budget_preview(&black, &[Action::SkipBlind], 12);
	assert_eq!(skip[0], 1.0);
	assert_eq!(skip[6], 3.0);
	assert!(skip[1] >= 0.0 && skip[1] <= 1.0);
}

#[test]
fn independent_hidden_order_cannot_change_budget_preview() {
	let a = Game::new_run("CAPPUBLIC", Back::Black, Stake::Gold);
	let mut b = a.clone();
	b.resample_hidden("different hidden world").expect("feasible test world");
	assert_eq!(budget_preview(&a, &[], 8), budget_preview(&b, &[], 8));
	let invalid = budget_preview(&a, &[Action::SellJoker(200)], 8);
	assert_eq!(invalid[0], 0.0);
}

#[test]
fn public_tag_context_distinguishes_orbital_target_and_triggered_state() {
	use sim::data::{ALL_TAGS, HandType, TagKind};
	use sim::game::{BlindSlot, OrbitalChoices, PerBlind, Tag};
	use sim::obs::public_tag_context;
	let mut a = Game::new_run("CAPTAGS", Back::Red, Stake::Gold);
	a.blind_select.skip_tags.small = Some(TagKind::Orbital);
	let mut hands = PerBlind::all(None);
	hands[BlindSlot::Small] = Some(HandType::Pair);
	a.tags.orbital_choices = vec![OrbitalChoices {
		ante: a.run.ante,
		hands,
	}];
	a.tags.held.push(Tag {
		kind: TagKind::Double,
		triggered: false,
		orbital_hand: None,
		id: 1,
	});
	let x = public_tag_context(&a);
	assert_eq!(x[HandType::Pair.index()], 1.0);
	assert_eq!(x[2 * HandType::ALL.len() + TagKind::Double.index()], 1.0);
	let mut b = a.clone();
	b.tags.orbital_choices[0].hands[BlindSlot::Small] = Some(HandType::Flush);
	b.tags.held[0].triggered = true;
	let y = public_tag_context(&b);
	assert_eq!(y[HandType::Flush.index()], 1.0);
	assert_eq!(y[HandType::Pair.index()], 0.0);
	assert_eq!(
		y[2 * HandType::ALL.len() + ALL_TAGS.len() + TagKind::Double.index()],
		1.0
	);
	b.resample_hidden("independent hidden state").expect("feasible test world");
	assert_eq!(y, public_tag_context(&b));
	// A non-Orbital offered tag must not reveal a precomputed hidden choice.
	b.blind_select.skip_tags.small = Some(TagKind::Economy);
	assert_eq!(
		public_tag_context(&b)[..HandType::ALL.len()],
		[0.0; HandType::ALL.len()]
	);
}


#[test]
fn public_history_context_is_exact_and_independent_of_hidden_redeal() {
	use sim::data::{ALL_PLANETS, BlindKind, Planet};
	use sim::obs::{PUBLIC_HISTORY_CONTEXT_V1_COLUMNS, public_history_context_v1};
	let a = Game::new_run("PUBHISTORY", Back::Red, Stake::Gold);
	let mut b = a.clone();
	b.run.unused_discards = 15.0;
	b.run.ecto_minus = 3.0;
	b.history.planets_used.insert(Planet::Venus);
	b.blind_select.bosses_used[BlindKind::Hook] += 1;
	let x = public_history_context_v1(&a);
	let y = public_history_context_v1(&b);
	assert_eq!(y.len(), PUBLIC_HISTORY_CONTEXT_V1_COLUMNS);
	assert_eq!((y[0], y[1]), (15.0, 3.0));
	assert_eq!(y[2 + Planet::Venus.index()], 1.0);
	assert_eq!(y[2 + ALL_PLANETS.len() + BlindKind::Hook.index()],
		x[2 + ALL_PLANETS.len() + BlindKind::Hook.index()] + 1.0);
	assert_eq!(x.iter().zip(&y).filter(|(p, q)| p != q).count(), 4);
	b.resample_hidden("independent public history").expect("feasible test world");
	assert_eq!(public_history_context_v1(&b), y);
}


#[test]
fn observed_duplicate_history_uses_public_subsets_not_secret_distinct_count() {
	use sim::data::{Joker, Rank, Suit, Tarot};
	use sim::inject::{Consumable, Inject};
	use sim::obs::public_copy_context_v1;
	use sim::CardMask;
	let mut g = Game::new_run("DUPPLAY4", Back::Red, Stake::Gold);
	for _ in 0..4 {
		g.inject(Inject::Joker { joker: Joker::Cavendish, edition: None, eternal: false });
	}
	g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Death), edition: None });
	g.step_observed(Action::SelectBlind).unwrap();
	g.step_observed(Action::UseConsumable { index: 0, targets: [0usize, 1].into_iter().collect::<CardMask>() }).unwrap();
	g.step_observed(Action::Play([0usize].into_iter().collect::<CardMask>())).unwrap();
	for a in [Action::CashOut, Action::EndShop, Action::SelectBlind] { g.step_observed(a).unwrap(); }
	let face = |c: &sim::card::PlayingCard| c.rank == Rank::Ten && c.suit == Suit::Hearts;
	let hi = g.areas.hand.cards.iter().position(face).unwrap();
	let di = g.areas.deck.iter().position(face).unwrap();
	let public = public_copy_context_v1(&g);
	assert_eq!((public[hi], public[24 + hi], public[48], public[49]), (0.5, 1.0, 1.0, 1.0));

	let mut alternative = g.clone();
	// Same public history, alternative physical assignment after the shuffle.
	alternative.areas.hand.cards[hi].played_this_ante = false;
	alternative.areas.deck[di].played_this_ante = true;
	assert_eq!(public_copy_context_v1(&alternative), public);
	let mut varied = [false; 2];
	for i in 0..24 {
		let seed = format!("PUBLIC-COPY-{i}");
		let (mut a, mut b) = (g.clone(), alternative.clone());
		a.resample_hidden(&seed).expect("feasible test world");
		b.resample_hidden(&seed).expect("feasible test world");
		let pa = a.areas.hand.cards[hi].played_this_ante;
		assert_eq!(pa, b.areas.hand.cards[hi].played_this_ante);
		varied[usize::from(pa)] = true;
		assert_eq!(public_copy_context_v1(&a), public_copy_context_v1(&b));
	}
	assert_eq!(varied, [true, true]);
	assert!(g.areas.hand.cards[hi].played_this_ante);

	// Play the visible duplicate in the second round. The public union
	// of two 1-of-2 subsets has expectation 1.5, not a secretly known 1 or 2.
	g.step_observed(Action::Play([hi].into_iter().collect::<CardMask>())).unwrap();
	assert_eq!(public_copy_context_v1(&g)[48], 1.5);
	let mut hidden_count = g.clone();
	for c in hidden_count.areas.hand.cards.iter_mut().chain(&mut hidden_count.areas.deck)
		.chain(&mut hidden_count.areas.discard) {
		if face(c) { c.played_this_ante = true; }
	}
	assert_eq!(public_copy_context_v1(&g), public_copy_context_v1(&hidden_count));
	for i in 0..16 {
		let seed = format!("PUBLIC-COPY-UNION-{i}");
		let (mut a, mut b) = (g.clone(), hidden_count.clone());
		a.resample_hidden(&seed).expect("feasible test world");
		b.resample_hidden(&seed).expect("feasible test world");
		let marks = |g: &Game| g.areas.hand.cards.iter().chain(&g.areas.deck)
			.chain(&g.areas.discard).filter(|c| face(c) && c.played_this_ante).count();
		assert_eq!(marks(&a), marks(&b));
	}
}

/// A sum in deck order would round differently for each hidden order.
#[test]
fn played_card_expectation_ignores_the_order_of_the_deck() {
	use sim::obs::public_copy_context_v1;
	use sim::data::Joker;
	use sim::inject::Inject;
	// Erratic decks hold three and more copies of a card, so thirds and fifths.
	let mut g = Game::new_run("ROUNDING", Back::Erratic, Stake::White);
	for _ in 0..5 {
		g.inject(Inject::Joker { joker: Joker::Cavendish, edition: None, eternal: false });
	}
	for _ in 0..2 {
		g.step_observed(Action::SelectBlind).unwrap();
		while g.flow.phase == sim::game::Phase::Round {
			g.step_observed(Action::Play((0usize..5).collect::<sim::CardMask>())).unwrap();
		}
		g.step_observed(Action::CashOut).unwrap();
		g.step_observed(Action::EndShop).unwrap();
	}
	g.step_observed(Action::SelectBlind).unwrap();
	let public = public_copy_context_v1(&g);
	assert!(public[48] > 0.0);
	for i in 0..200 {
		let mut h = g.clone();
		h.resample_hidden(&format!("ORDER-{i}")).expect("feasible test world");
		assert_eq!(public_copy_context_v1(&h), public);
	}
}
