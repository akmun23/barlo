//! Coverage of the hidden-card law: every event the engine has, against every
//! kind of hidden state, each reached by real play. A cell fails if a world
//! cannot be dealt after it (or after any step of its script), if the dealt
//! world shows another hand, or if it is marked as guessed.
//!
//! The events come from the engine's own tables and the [`Action`] match below
//! has no wildcard, so a new action does not compile until it is placed here.

use std::collections::{BTreeMap, BTreeSet};

use crate::actions::Action;
use crate::card::{CardFace, CardMask, Consumable, HandSort, Kind};
use crate::data::{
	ALL_BLINDS, ALL_BOOSTERS, ALL_JOKERS, ALL_PLANETS, ALL_SPECTRALS, ALL_TAGS, ALL_TAROTS,
	ALL_VOUCHERS, Back, BlindKind, Edition, Enhancement, Joker, Rank, Seal, Spectral, Suit, Tarot,
};
use crate::game::{Game, Phase};
use crate::inject::Inject;

/// The index of an action's variant. No wildcard: see the module.
fn variant(a: &Action) -> usize {
	match a {
		Action::SelectBlind => 0,
		Action::SkipBlind => 1,
		Action::RerollBoss => 2,
		Action::Play(_) => 3,
		Action::Discard(_) => 4,
		Action::UseConsumable { .. } => 5,
		Action::SellJoker(_) => 6,
		Action::SellConsumable(_) => 7,
		Action::MoveJoker { .. } => 8,
		Action::MoveHand { .. } => 9,
		Action::SortHand(_) => 10,
		Action::BuyShopCard(_) => 11,
		Action::BuyAndUse { .. } => 12,
		Action::RedeemVoucher(_) => 13,
		Action::OpenBooster(_) => 14,
		Action::Reroll => 15,
		Action::EndShop => 16,
		Action::CashOut => 17,
		Action::PickPackCard { .. } => 18,
		Action::SkipPack => 19,
	}
}
const VARIANTS: usize = 20;

/// An event's name without the target it was aimed at.
fn base(event: &str) -> String {
	event.split(", ").next().unwrap_or("").to_owned()
}

#[derive(Default)]
struct Matrix {
	/// (category, event, hidden state) -> `None` if it held, else the first failure.
	cells: BTreeMap<(&'static str, String, &'static str), Option<String>>,
	not_possible: usize,
	/// (category, event) with an illegal cell, to name those never run.
	skipped: BTreeSet<(&'static str, String)>,
	actions: BTreeSet<usize>,
}

fn shown(g: &Game) -> Vec<Option<CardFace>> {
	g.areas
		.hand
		.cards
		.iter()
		.map(|c| (!c.core.face_down).then(|| CardFace::of(c)))
		.collect()
}

/// The hand as a sort lies it: cards that show the same may lie either way.
pub(super) fn lies(g: &Game) -> Vec<Option<u64>> {
	let order = g.areas.hand.order;
	(g.areas.hand.cards.iter())
		.map(|c| (!c.core.face_down).then(|| c.shown_sort_key(order).to_bits()))
		.collect()
}

/// Why no trustworthy world follows from `g`, if none does.
fn refusal(g: &Game) -> Option<String> {
	if g.hypothetical_sort_error() {
		return Some("the game itself is marked as guessed".into());
	}
	let mut resorted = g.clone();
	resorted.areas.hand.sort();
	let in_order = shown(&resorted) == shown(g)
		&& g.areas
			.hand
			.cards
			.iter()
			.all(|c| c.sort_places[g.areas.hand.order.index()].is_some());
	for k in 0..3 {
		let mut w = g.clone();
		if let Err(e) = w.resample_hidden(&format!("COVER{k}")) {
			return Some(format!("{e:?}"));
		}
		if shown(&w) != shown(g) {
			return Some("the visible hand changed".into());
		}
		// Cards that show the same may sort either way.
		if in_order {
			w.areas.hand.sort();
			if lies(&w) != lies(g) {
				return Some("the world sorts the seen hand otherwise".into());
			}
		}
		if w.hypothetical_sort_error() {
			return Some("the world is marked as guessed".into());
		}
	}
	None
}

/// One event's run on a copy of a fixture.
struct Run {
	g: Game,
	steps: Vec<Action>,
	failure: Option<String>,
}

impl Run {
	fn step(&mut self, m: &mut Matrix, a: Action) -> bool {
		if self.g.is_terminal() || self.g.check(a).is_err() {
			return false;
		}
		m.actions.insert(variant(&a));
		self.g.step_observed(a).expect("a checked action steps");
		self.steps.push(a);
		if self.failure.is_none() {
			self.failure = refusal(&self.g).map(|why| format!("{why} after {a}"));
		}
		true
	}
}

fn mask(cards: impl IntoIterator<Item = usize>) -> CardMask {
	let mut m = CardMask::default();
	for i in cards {
		m.insert(i);
	}
	m
}

/// Hand places that are face down (`true`) or show (`false`).
fn places(g: &Game, down: bool) -> Vec<usize> {
	(0..g.areas.hand.cards.len())
		.filter(|&i| g.areas.hand.cards[i].core.face_down == down)
		.collect()
}

fn take(g: &Game, down: bool, n: usize) -> CardMask {
	mask(places(g, down).into_iter().take(n))
}

fn legal(g: &Game) -> Vec<Action> {
	let mut out = Vec::new();
	g.legal_actions(&mut out);
	out
}

/// Keeps the round going for as long as the script needs.
fn lengthen(g: &mut Game) {
	g.round.hands_left = g.round.hands_left.max(4.0);
	g.round.discards_left = g.round.discards_left.max(4.0);
	g.blind.chips = g.blind.chips.max(1e12);
}

fn start(seed: &str, back: Back) -> Game {
	Game::new_run(seed, back, crate::Stake::White)
}

fn select(g: &mut Game, boss: Option<BlindKind>) {
	if let Some(boss) = boss {
		g.blind_select.boss = boss;
		while g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss) {
			g.step_observed(Action::SkipBlind).expect("skip");
			close_packs(g);
		}
	}
	g.step_observed(Action::SelectBlind).expect("select");
	lengthen(g);
}

fn close_packs(g: &mut Game) {
	while g.pack.open.is_some() {
		g.step_observed(Action::SkipPack).expect("skip pack");
	}
}

fn act(g: &mut Game, a: Action) {
	g.step_observed(a).expect("a fixture's action steps");
}

/// Ends the round won and leaves the game in the shop.
fn win(r: &mut Run, m: &mut Matrix) {
	if r.g.flow.phase == Phase::Round {
		r.g.blind.chips = 1.0;
		let a = legal(&r.g)
			.into_iter()
			.find(|a| matches!(a, Action::Play(_)));
		if let Some(a) = a {
			r.step(m, a);
		}
	}
	r.step(m, Action::CashOut);
}

/// The kinds of hidden state inside a round, each from real play.
fn round_fixtures() -> Vec<(&'static str, Game)> {
	let house = |g: &mut Game| select(g, Some(BlindKind::House));
	let discard_down = |g: &mut Game| {
		let m = take(g, true, 3);
		act(g, Action::Discard(m));
	};
	let both = |g: &mut Game| {
		act(g, Action::SortHand(HandSort::Suit));
		act(g, Action::SortHand(HandSort::Rank));
	};
	let mut out = Vec::new();

	let mut g = start("COVER-A", Back::Red);
	house(&mut g);
	out.push(("all face down", g));

	let mut g = start("COVER-B", Back::Red);
	house(&mut g);
	discard_down(&mut g);
	out.push(("one order, unseen discards", g.clone()));
	both(&mut g);
	out.push(("both orders, unseen discards", g));

	for (name, boss) in [
		("fish", BlindKind::Fish),
		("mark", BlindKind::Mark),
		("wheel", BlindKind::Wheel),
	] {
		let mut g = start("COVER-C", Back::Red);
		select(&mut g, Some(boss));
		for _ in 0..2 {
			let m = mask(0..2);
			act(&mut g, Action::Play(m));
		}
		out.push((name, g));
	}

	let mut g = start("COVER-D", Back::Erratic);
	house(&mut g);
	discard_down(&mut g);
	both(&mut g);
	out.push(("duplicate faces", g));

	// Played cards keep their mark for the rest of the ante.
	let mut g = start("COVER-E", Back::Red);
	select(&mut g, None);
	for _ in 0..2 {
		act(&mut g, Action::Play(mask(0..5)));
	}
	g.blind.chips = 1.0;
	act(&mut g, Action::Play(mask(0..5)));
	act(&mut g, Action::CashOut);
	act(&mut g, Action::EndShop);
	house(&mut g);
	discard_down(&mut g);
	both(&mut g);
	out.push(("played marks", g));

	let mut g = start("COVER-F", Back::Red);
	for i in 0..16 {
		g.inject(Inject::Card {
			suit: Suit::ALL[i % 4],
			rank: Rank::ALL[i % 13],
			enhancement: Enhancement::Stone,
			edition: None,
			seal: None,
		});
	}
	house(&mut g);
	discard_down(&mut g);
	both(&mut g);
	out.push(("stone cards", g));

	let mut g = start("COVER-G", Back::Red);
	for i in 0..32 {
		g.inject(Inject::Card {
			suit: Suit::ALL[i % 4],
			rank: Rank::ALL[i % 13],
			enhancement: Enhancement::ALL
				.into_iter()
				.filter(|&e| e != Enhancement::Stone)
				.nth(i % 8)
				.expect("eight enhancements besides Stone"),
			edition: (i % 2 == 0).then(|| Edition::ALL[i % 4]),
			seal: Some(Seal::ALL[i % 4]),
		});
	}
	house(&mut g);
	discard_down(&mut g);
	both(&mut g);
	out.push(("seals, editions, enhancements", g));

	// A visible card copied, then dealt again face down.
	let mut g = start("COVER-H", Back::Red);
	select(&mut g, None);
	g.inject(Inject::Consumable {
		card: Consumable::Spectral(Spectral::Cryptid),
		edition: None,
	});
	act(&mut g, Action::UseConsumable {
		index: 0,
		targets: mask([0]),
	});
	g.blind.chips = 1.0;
	act(&mut g, Action::Play(mask(1..6)));
	act(&mut g, Action::CashOut);
	act(&mut g, Action::EndShop);
	house(&mut g);
	discard_down(&mut g);
	out.push(("copies", g));

	let mut g = start("COVER-I", Back::Red);
	house(&mut g);
	discard_down(&mut g);
	g.inject(Inject::Consumable {
		card: Consumable::Tarot(Tarot::Strength),
		edition: None,
	});
	let targets = take(&g, true, 1);
	act(&mut g, Action::UseConsumable { index: 0, targets });
	out.push(("transformed while face down", g));
	out
}

/// The kinds of hidden history carried out of a round, in the shop.
fn shop_fixtures() -> Vec<(&'static str, Game)> {
	let mut m = Matrix::default();
	round_fixtures()
		.into_iter()
		.filter(|(name, _)| {
			[
				"both orders, unseen discards",
				"duplicate faces",
				"stone cards",
				"transformed while face down",
			]
			.contains(name)
		})
		.map(|(name, g)| {
			let mut r = Run {
				g,
				steps: Vec::new(),
				failure: None,
			};
			win(&mut r, &mut m);
			assert_eq!(r.g.flow.phase, Phase::Shop, "{name}");
			r.g.run.dollars = 1000.0;
			(name, r.g)
		})
		.collect()
}

fn record(
	m: &mut Matrix, category: &'static str, event: String, state: &'static str, fixture: &Game,
	script: impl FnOnce(&mut Run, &mut Matrix) -> bool,
) {
	let before = refusal(fixture);
	let mut r = Run {
		g: fixture.clone(),
		steps: Vec::new(),
		failure: None,
	};
	let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| script(&mut r, m)));
	let cell = match outcome {
		Err(_) => Some(format!(
			"PANIC after {:?}",
			r.steps.iter().map(ToString::to_string).collect::<Vec<_>>()
		)),
		Ok(false) => {
			m.not_possible += 1;
			m.skipped.insert((category, base(&event)));
			return;
		}
		Ok(true) => before
			.map(|why| format!("refused before the event: {why}"))
			.or(r.failure),
	};
	m.cells.insert((category, event, state), cell);
}

fn consumables() -> Vec<Consumable> {
	ALL_TAROTS
		.into_iter()
		.map(Consumable::Tarot)
		.chain(ALL_PLANETS.into_iter().map(Consumable::Planet))
		.chain(ALL_SPECTRALS.into_iter().map(Consumable::Spectral))
		.collect()
}

fn in_round(m: &mut Matrix) {
	for (state, fixture) in &round_fixtures() {
		// Actions on their own, with no change to a card for most.
		let plain: [(&str, fn(&Game) -> Option<Action>); 10] = [
			("play face down", |g| Some(Action::Play(take(g, true, 2)))),
			("play shown", |g| Some(Action::Play(take(g, false, 2)))),
			("discard face down", |g| {
				Some(Action::Discard(take(g, true, 2)))
			}),
			("discard shown", |g| {
				Some(Action::Discard(take(g, false, 2)))
			}),
			("move hand", |_| Some(Action::MoveHand { from: 0, to: 7 })),
			("sort rank", |_| Some(Action::SortHand(HandSort::Rank))),
			("sort suit", |_| Some(Action::SortHand(HandSort::Suit))),
			("move joker", |_| Some(Action::MoveJoker { from: 0, to: 1 })),
			("sell joker", |_| Some(Action::SellJoker(0))),
			("sell consumable", |_| Some(Action::SellConsumable(0))),
		];
		for (name, action) in plain {
			record(m, "action", name.into(), state, fixture, |r, m| {
				for joker in [Joker::Joker, Joker::GreedyJoker] {
					r.g.inject(Inject::joker(joker));
				}
				r.g.inject(Inject::Consumable {
					card: Consumable::Tarot(Tarot::Fool),
					edition: None,
				});
				action(&r.g).is_some_and(|a| r.step(m, a))
			});
		}
		for card in consumables() {
			for (aim, down) in [
				("face-down target", Some(true)),
				("shown target", Some(false)),
				("no target", None),
			] {
				record(
					m,
					"consumable",
					format!("{card:?}, {aim}"),
					state,
					fixture,
					|r, m| {
						r.g.inject(Inject::joker(Joker::Joker));
						r.g.areas.consumables.clear();
						r.g.inject(Inject::Consumable {
							card,
							edition: None,
						});
						let wanted = legal(&r.g).into_iter().find(|a| {
							let Action::UseConsumable { index: 0, targets } = *a else {
								return false;
							};
							match down {
								None => targets.is_empty(),
								Some(down) => {
									!targets.is_empty()
										&& targets
											.indices()
											.all(|i| r.g.areas.hand.cards[i].core.face_down == down)
								}
							}
						});
						let Some(a) = wanted else { return false };
						r.step(m, a);
						true
					},
				);
			}
		}
		for joker in ALL_JOKERS {
			record(m, "joker", format!("{joker:?}"), state, fixture, |r, m| {
				r.g.inject(Inject::joker(joker));
				joker_script(r, m);
				true
			});
		}
	}
}

/// What makes a joker act: the next blind, a discard, a play, the end of the
/// round, a shop with a sale, and the round after.
fn joker_script(r: &mut Run, m: &mut Matrix) {
	lengthen(&mut r.g);
	let down = places(&r.g, true);
	let shown = places(&r.g, false);
	let mixed = mask(
		down.iter()
			.copied()
			.take(1)
			.chain(shown.iter().copied().take(1)),
	);
	r.step(m, Action::Discard(mixed));
	lengthen(&mut r.g);
	r.step(m, Action::Play(mask(0..5)));
	lengthen(&mut r.g);
	r.step(m, Action::Play(mask(0..1)));
	win(r, m);
	r.step(m, Action::Reroll);
	r.step(m, Action::SellJoker(0));
	r.step(m, Action::EndShop);
	r.step(m, Action::SelectBlind);
	close(r, m);
	lengthen(&mut r.g);
	r.step(m, Action::Discard(mask(0..5)));
	r.step(m, Action::Play(mask(0..1)));
	win(r, m);
	r.step(m, Action::EndShop);
	// A face-down first discard and first hand of one card each.
	to_boss(r, m, BlindKind::House);
	lengthen(&mut r.g);
	r.step(m, Action::Discard(mask(0..1)));
	r.step(m, Action::Play(mask(0..1)));
	r.step(m, Action::Discard(mask(0..5)));
	r.step(m, Action::Play(mask(0..5)));
}

/// Skips on to the ante's boss, made `boss`, and selects it.
fn to_boss(r: &mut Run, m: &mut Matrix, boss: BlindKind) -> bool {
	r.g.blind_select.boss = boss;
	while r.g.flow.phase == Phase::BlindSelect
		&& r.g.blind_select.on_deck != Some(crate::round::BlindSlot::Boss)
	{
		if !r.step(m, Action::SkipBlind) {
			break;
		}
		close(r, m);
	}
	let selected = r.step(m, Action::SelectBlind);
	close(r, m);
	selected
}

/// Takes the first card of an open pack that can be taken, then closes it.
fn close(r: &mut Run, m: &mut Matrix) {
	for _ in 0..8 {
		if r.g.pack.open.is_none() {
			return;
		}
		let pick = legal(&r.g)
			.into_iter()
			.filter(|a| matches!(a, Action::PickPackCard { .. }))
			.max_by_key(|a| match *a {
				Action::PickPackCard { targets, .. } => targets.len(),
				_ => 0,
			});
		if !pick.is_some_and(|a| r.step(m, a)) {
			r.step(m, Action::SkipPack);
		}
	}
}

/// The next round after the event, so that a carried history is dealt again.
fn next_rounds(r: &mut Run, m: &mut Matrix) {
	r.step(m, Action::EndShop);
	for boss in [BlindKind::House, BlindKind::Mark] {
		to_boss(r, m, boss);
		lengthen(&mut r.g);
		r.step(m, Action::Discard(take(&r.g, true, 3)));
		r.step(m, Action::SortHand(HandSort::Suit));
		r.step(m, Action::Play(take(&r.g, true, 2)));
		win(r, m);
		r.step(m, Action::EndShop);
	}
}

fn offer(g: &mut Game, kind: Kind) -> bool {
	let card = crate::flow::make_card(g, kind);
	match kind {
		Kind::Booster(_) => {
			g.areas.shop_boosters.clear();
			g.areas.shop_boosters.push(card);
		}
		Kind::Voucher(_) => {
			g.areas.shop_vouchers.clear();
			g.areas.shop_vouchers.push(card);
		}
		_ => return false,
	}
	true
}

fn between_rounds(m: &mut Matrix) {
	for (state, fixture) in &shop_fixtures() {
		for booster in ALL_BOOSTERS {
			record(m, "pack", format!("{booster:?}"), state, fixture, |r, m| {
				offer(&mut r.g, Kind::Booster(booster));
				if !r.step(m, Action::OpenBooster(0)) {
					return false;
				}
				close(r, m);
				next_rounds(r, m);
				true
			});
		}
		for voucher in ALL_VOUCHERS {
			record(
				m,
				"voucher",
				format!("{voucher:?}"),
				state,
				fixture,
				|r, m| {
					offer(&mut r.g, Kind::Voucher(voucher));
					if !r.step(m, Action::RedeemVoucher(0)) {
						return false;
					}
					next_rounds(r, m);
					true
				},
			);
		}
		for tag in ALL_TAGS {
			record(m, "tag", format!("{tag:?}"), state, fixture, |r, m| {
				r.step(m, Action::EndShop);
				r.g.blind_select.skip_tags.small = Some(tag);
				r.g.blind_select.skip_tags.big = Some(tag);
				if !r.step(m, Action::SkipBlind) {
					return false;
				}
				close(r, m);
				r.step(m, Action::SelectBlind);
				close(r, m);
				win(r, m);
				next_rounds(r, m);
				true
			});
		}
		for blind in ALL_BLINDS.into_iter().filter(|b| b.is_boss()) {
			record(m, "boss", format!("{blind:?}"), state, fixture, |r, m| {
				r.step(m, Action::EndShop);
				if !to_boss(r, m, blind) {
					return false;
				}
				lengthen(&mut r.g);
				for _ in 0..3 {
					let Some(a) = legal(&r.g)
						.into_iter()
						.find(|a| matches!(a, Action::Discard(x) if x.len() == 3))
					else {
						break;
					};
					r.step(m, a);
					lengthen(&mut r.g);
					let Some(a) = legal(&r.g)
						.into_iter()
						.find(|a| matches!(a, Action::Play(x) if x.len() == 5))
					else {
						break;
					};
					r.step(m, a);
					lengthen(&mut r.g);
				}
				win(r, m);
				next_rounds(r, m);
				true
			});
		}
		record(
			m,
			"action",
			"buy, buy and use, reroll, reroll boss".into(),
			state,
			fixture,
			|r, m| {
				r.g.inject(Inject::Voucher(crate::data::Voucher::Retcon));
				r.step(m, Action::Reroll);
				let buy = legal(&r.g)
					.into_iter()
					.find(|a| matches!(a, Action::BuyShopCard(_)));
				if let Some(a) = buy {
					r.step(m, a);
				}
				for _ in 0..4 {
					r.step(m, Action::Reroll);
					let use_now = legal(&r.g)
						.into_iter()
						.find(|a| matches!(a, Action::BuyAndUse { .. }));
					if let Some(a) = use_now {
						r.step(m, a);
						break;
					}
				}
				r.step(m, Action::EndShop);
				r.step(m, Action::RerollBoss);
				r.step(m, Action::SelectBlind);
				true
			},
		);
	}
}

#[test]
fn every_event_on_every_hidden_state_has_a_world() {
	let mut m = Matrix::default();
	in_round(&mut m);
	between_rounds(&mut m);
	let mut totals = BTreeMap::<(&str, &str), (usize, usize)>::new();
	let mut failures = BTreeMap::<String, Vec<String>>::new();
	for ((category, event, state), failure) in &m.cells {
		let t = totals.entry((category, state)).or_default();
		t.0 += 1;
		if let Some(why) = failure {
			t.1 += 1;
			let why = why.split(" after ").next().unwrap_or(why);
			failures
				.entry(why.to_owned())
				.or_default()
				.push(format!("{category}: {event} [{state}]"));
			println!(
				"CELL {category} | {event} | {state} | {}",
				failure.as_deref().unwrap_or("")
			);
		}
	}
	println!("MATRIX category | hidden state | cells | failed");
	for ((category, state), (n, bad)) in &totals {
		println!("MATRIX {category} | {state} | {n} | {bad}");
	}
	let failed: usize = totals.values().map(|t| t.1).sum();
	println!(
		"MATRIX total {} cells, {failed} failed, {} not possible, {} counts with an order of equal cards left out",
		m.cells.len(),
		m.not_possible,
		super::solver::DROPPED.load(std::sync::atomic::Ordering::Relaxed)
	);
	for (why, cells) in &failures {
		println!("WHY {} {why}", cells.len());
	}
	let missing: Vec<_> = (0..VARIANTS).filter(|i| !m.actions.contains(i)).collect();
	println!("ACTIONS not exercised (variant indices): {missing:?}");
	assert!(
		missing.is_empty(),
		"action variants never stepped: {missing:?}"
	);
	let ran: BTreeSet<_> = m.cells.keys().map(|(c, e, _)| (*c, base(e))).collect();
	let never: Vec<_> = m.skipped.difference(&ran).collect();
	println!("NEVER run in any hidden state: {never:?}");
	assert_eq!(failed, 0, "cells without a trustworthy world");
	assert!(never.is_empty(), "events no fixture could run: {never:?}");
}

/// A blind that hides cards, disabled by Chicot as it is set or by selling
/// Luchador at several points of the round: every card turns up, so the world
/// is the game itself but for the order of the deck, then and in the rounds
/// after.
#[test]
fn a_disabled_hiding_blind_leaves_nothing_unseen() {
	let faces = |g: &Game| {
		let mut deck: Vec<CardFace> = g.areas.deck.iter().map(CardFace::of).collect();
		deck.sort_unstable();
		(
			deck,
			g.areas
				.hand
				.cards
				.iter()
				.map(CardFace::of)
				.collect::<Vec<_>>(),
		)
	};
	let mut checked = 0;
	let mut unseen_before = 0;
	let bosses = [
		BlindKind::House,
		BlindKind::Wheel,
		BlindKind::Mark,
		BlindKind::Fish,
	];
	for (boss, seed) in bosses.into_iter().flat_map(|b| (0..6).map(move |s| (b, s))) {
		// 0: Chicot; 1: sold at once; 2: after hidden cards are thrown away;
		// 3: after an effect on a hidden card.
		for how in 0..4 {
			let mut g = start(&format!("DISABLE{seed}"), Back::Red);
			let joker = if how == 0 {
				Joker::Chicot
			} else {
				Joker::Luchador
			};
			g.inject(Inject::joker(joker));
			select(&mut g, Some(boss));
			if how >= 2 {
				for _ in 0..2 {
					let down = places(&g, true);
					let m = if down.is_empty() {
						mask(0..2)
					} else {
						take(&g, true, 2.min(down.len()))
					};
					let a = if g.blind.kind == Some(BlindKind::Fish) {
						Action::Play(m)
					} else {
						Action::Discard(m)
					};
					act(&mut g, a);
				}
			}
			if how == 3 && !places(&g, true).is_empty() {
				g.inject(Inject::Consumable {
					card: Consumable::Tarot(Tarot::Strength),
					edition: None,
				});
				let targets = take(&g, true, 1);
				act(&mut g, Action::UseConsumable { index: 0, targets });
			}
			unseen_before +=
				places(&g, true).len() + g.areas.discard.iter().filter(|c| c.wheel_flipped).count();
			if how > 0 {
				act(&mut g, Action::SellJoker(0));
			}
			assert!(g.blind.disabled, "{boss:?} {how}");
			for round in 0..3 {
				if g.flow.phase == Phase::Round {
					assert!(
						g.areas.hand.cards.iter().all(|c| !c.core.face_down),
						"{boss:?} {how} {seed}"
					);
					assert!(
						g.areas.playing_cards().all(|c| !c.wheel_flipped),
						"{boss:?} {how} {seed}"
					);
				}
				let posterior = g.hidden_posterior();
				assert!(
					posterior.available
						&& posterior.hand.is_empty()
						&& posterior.discard.is_empty(),
					"{boss:?} {how} {seed}"
				);
				for k in 0..4 {
					let mut w = g.clone();
					w.resample_hidden(&format!("D{k}"))
						.unwrap_or_else(|e| panic!("{boss:?} {how} {seed} round {round}: {e:?}"));
					assert_eq!(faces(&w), faces(&g), "{boss:?} {how} {seed} round {round}");
					assert!(!w.areas.hypothetical_sort_error, "{boss:?} {how} {seed}");
					checked += 1;
				}
				if g.flow.phase != Phase::Round {
					break;
				}
				g.blind.chips = 1.0;
				act(&mut g, Action::Play(mask(0..1)));
				if g.flow.phase == Phase::Round {
					continue;
				}
				act(&mut g, Action::CashOut);
				act(&mut g, Action::EndShop);
				close_packs(&mut g);
				act(&mut g, Action::SelectBlind);
				lengthen(&mut g);
			}
		}
	}
	assert!(
		checked > 500 && unseen_before > 50,
		"{checked} worlds, {unseen_before} unseen cards"
	);
}
