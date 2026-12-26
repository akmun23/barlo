//! What a build can score over a round (`obs::capacity`) and the rounds the previews play.

use sim::card::Sticker;
use sim::data::{Back, BlindKind, Edition, Joker, Rank, Suit, Voucher};
use sim::game::{Game, Phase};
use sim::inject::Inject;
use sim::{Action, Card, Kind, Stake, num, obs};

use crate::{first_shop, first_shops, hand_of, item_preview, pluto_for_sale};

/// A shop whose deck is one hand of 8 cards (a Pair of Queens is its best
/// play), so every sampled hand is the same, with `jokers` owned.
fn one_hand_shop(jokers: &[(Joker, Option<Edition>)]) -> Game {
	let mut g = Game::new_run("ONEHAND", Back::Red, Stake::White);
	g.run.dollars = 50.0;
	g.areas.deck.clear();
	g.areas.deck.extend(hand_of(&[
		(Rank::Queen, Suit::Spades),
		(Rank::Queen, Suit::Hearts),
		(Rank::Ace, Suit::Diamonds),
		(Rank::King, Suit::Clubs),
		(Rank::Eight, Suit::Clubs),
		(Rank::Six, Suit::Spades),
		(Rank::Four, Suit::Hearts),
		(Rank::Two, Suit::Diamonds),
	]));
	for &(joker, edition) in jokers {
		g.inject(Inject::Joker {
			joker,
			edition,
			eternal: false,
		});
	}
	// Last: an injection sets the phase back to the run's state.
	g.flow.phase = Phase::Shop;
	g
}

/// What the hand of [`one_hand_shop`] scores with `jokers` and no boss.
fn unhindered(jokers: &[(Joker, Option<Edition>)]) -> f64 {
	obs::capacity(&one_hand_shop(jokers), BlindKind::Small, &[1]).mean
}

/// Panics unless `got` is `want` up to rounding.
fn assert_close(got: f64, want: f64, what: &str) {
	assert!(
		(got - want).abs() <= 1e-9 * want.abs().max(1.0),
		"{what}: {got}, want {want}"
	);
}

#[test]
fn capacity_orders_jokers_and_counts_grabber() {
	// At a shop: a x3 joker adds more than a +4 mult joker, which adds
	// something; Grabber adds a hand and nothing else.
	let g = first_shop("CAP", 0);
	let seeds = [1u64, 2, 3, 4];
	let boss = g.blind_select.boss;
	let base = obs::capacity(&g, boss, &seeds);
	assert!(base.mean > 0.0, "no score: {base:?}");
	assert_eq!(base.hands, 4.0, "{base:?}");
	assert!(base.chips > 0.0, "no target: {base:?}");
	assert!(base.ratio() > 0.0, "no ratio: {base:?}");
	let mut plus = g.clone();
	plus.inject(Inject::joker(Joker::Joker));
	let mut times = g.clone();
	times.inject(Inject::joker(Joker::Cavendish));
	let (cp, ct) = (
		obs::capacity(&plus, boss, &seeds),
		obs::capacity(&times, boss, &seeds),
	);
	assert!(
		ct.mean > cp.mean && cp.mean > base.mean,
		"{base:?} {cp:?} {ct:?}"
	);
	let mut grab = g;
	grab.inject(Inject::Voucher(Voucher::Grabber));
	let cg = obs::capacity(&grab, boss, &seeds);
	assert_eq!(cg.hands, 5.0);
	assert_eq!(cg.mean, base.mean, "the same hands are dealt");
}

#[test]
fn grabber_preview_is_its_extra_hand() {
	// As a shop item, Grabber's gain is its extra hand (same hands dealt).
	let mut shop = first_shop("CAP", 0);
	let mut grabber = Card::new(1 << 30, Kind::Voucher(Voucher::Grabber));
	grabber.core.cost = 10.0;
	shop.areas.shop_vouchers.push(grabber);
	let (p, _) = item_preview(
		&shop,
		obs::ItemZone::ShopVoucher,
		shop.areas.shop_vouchers.len() - 1,
	);
	assert!(
		(p.gain - (5.0f32 / 4.0).ln()).abs() < 0.01,
		"Grabber's preview {p:?}"
	);
}

#[test]
fn psychic_rounds_preview_a_scoring_play() {
	// The Psychic: only five-card plays score, and they are previewed.
	let g = first_shop("CAP", 0);
	for s in 0..8 {
		let v = obs::virtual_round(g.clone(), BlindKind::Psychic, s);
		assert!(
			obs::best_play(&v) > 0.0,
			"no scoring play previewed against The Psychic (seed {s})"
		);
	}
}

#[test]
fn virtual_round_starts_a_fresh_round() {
	let g = first_shop("CAP", 0);
	let boss = g.blind_select.boss;
	let v = obs::virtual_round(g.clone(), boss, 7);
	assert_eq!(v.flow.phase, Phase::Round);
	assert_eq!(
		v.areas.hand.cards.len(),
		num::trunc(g.areas.hand.limit.limit)
	);
	assert_eq!(v.blind.kind, Some(boss));
	assert!(
		v.areas.hand.cards.iter().all(|c| !c.core.face_down),
		"a face-down card in the dealt hand"
	);
	assert_eq!(v.areas.play.len(), 0, "cards left in play");
	assert_eq!(v.areas.discard.len(), 0, "cards left in the discard pile");
	assert_eq!(
		v.areas.deck.len() + v.areas.hand.cards.len(),
		g.areas.playing_card_count()
	);
}

#[test]
fn preview_hands_differ_between_games() {
	use std::collections::{HashMap, HashSet};

	// Two games at the same ante and round, with the same cards and the same boss, must not preview on the same
	// sampled hands (their histories differ): otherwise an item's preview is the same wrong number in every game.
	let mut by_boss: HashMap<BlindKind, HashSet<u64>> = HashMap::new();
	let shops = first_shops("DV", 0).take(64);
	for mut g in shops {
		g.inject(Inject::joker(Joker::Jolly));
		let mut cache = Vec::new();
		let preview = obs::build_preview(&g, &mut cache).expect("a shop has a build preview");
		by_boss
			.entry(g.blind_select.boss)
			.or_default()
			.insert(preview.cap_boss.mean.to_bits());
	}
	// The Pillar debuffs the cards a game has played, so its capacities differ anyway.
	let most = by_boss
		.iter()
		.filter(|(boss, _)| **boss != BlindKind::Pillar)
		.map(|(_, means)| means.len())
		.max()
		.unwrap();
	assert!(
		most >= 4,
		"at most {most} different capacities among the games facing the same boss"
	);
}

#[test]
fn previews_start_the_round_as_burglar_and_chicot_do() {
	// Burglar trades the discards for three hands when the blind is selected, and Chicot disables the boss: the
	// previewed round must start like the real one.
	let mut burglar = first_shop("BG", 0);
	burglar.inject(Inject::joker(Joker::Burglar));
	let preview = obs::virtual_round(burglar.clone(), BlindKind::Big, 3);
	let mut real = burglar.clone();
	real.step(Action::EndShop).unwrap();
	real.step(Action::SelectBlind).unwrap();
	assert_eq!(
		(preview.round.hands_left, preview.round.discards_left),
		(real.round.hands_left, real.round.discards_left)
	);
	assert_eq!(
		(preview.round.hands_left, preview.round.discards_left),
		(7.0, 0.0)
	);
	assert_eq!(obs::capacity(&burglar, BlindKind::Big, &[1, 2]).hands, 7.0);
	// A copy joker next to Burglar repeats it: ten hands, in the preview whatever the current order.
	let mut copied = first_shop("BG", 0);
	for j in [Joker::Blueprint, Joker::Burglar] {
		copied.inject(Inject::joker(j));
	}
	let mut real = copied.clone();
	real.step(Action::EndShop).unwrap();
	real.step(Action::SelectBlind).unwrap();
	assert_eq!(real.round.hands_left, 10.0);
	copied.areas.jokers.reverse();
	assert_eq!(
		obs::virtual_round(copied, BlindKind::Big, 3)
			.round
			.hands_left,
		10.0
	);
	let mut chicot = first_shop("BG", 0);
	let wall = obs::virtual_round(chicot.clone(), BlindKind::Wall, 3)
		.blind
		.chips;
	chicot.inject(Inject::joker(Joker::Chicot));
	let preview = obs::virtual_round(chicot.clone(), BlindKind::Wall, 3);
	assert!(
		preview.blind.disabled && preview.blind.chips == wall / 2.0,
		"The Wall with Chicot: {} chips (without: {wall})",
		preview.blind.chips
	);
	assert!(
		!obs::virtual_round(chicot.clone(), BlindKind::Big, 3)
			.blind
			.disabled
	);
	// As a shop item against The Wall, Chicot's gain counts the halved target.
	let mut shop = first_shop("BG", 0);
	shop.blind_select.boss = BlindKind::Wall;
	shop.run.dollars = 50.0;
	shop.areas.shop_jokers.clear();
	shop.areas.shop_jokers.push(
		chicot
			.areas
			.jokers
			.pop()
			.expect("Chicot was injected last")
			.into(),
	);
	let (p, _) = item_preview(&shop, obs::ItemZone::ShopCard, 0);
	assert!(
		(p.gain - 2f32.ln()).abs() < 0.02,
		"Chicot's preview against The Wall {p:?}"
	);
}

#[test]
fn capacity_against_the_eye_and_the_mouth_is_a_whole_round() {
	// The Eye scores no hand type twice and The Mouth only the first hand's type, so the round is worth less than
	// its hands' best plays added up; one hand alone is worth the same.
	let (mut eye_less, mut mouth_less) = (0, 0);
	for s in 0..12u64 {
		let mut g = first_shop("EM", s * 7);
		g.inject(Inject::joker(Joker::Jolly));
		let seeds = [s + 1, s + 2, s + 3, s + 4];
		let free = obs::capacity(&g, BlindKind::Small, &seeds).mean;
		for (boss, less) in [
			(BlindKind::Eye, &mut eye_less),
			(BlindKind::Mouth, &mut mouth_less),
		] {
			let c = obs::capacity(&g, boss, &seeds);
			assert!(
				c.mean <= free + 1e-9,
				"{boss:?}: {} above the unrestricted {free}",
				c.mean
			);
			*less += usize::from(c.mean < free * 0.98);
			// Four hands, four sampled hands: one whole round, which clears exactly when its capacity covers the target.
			assert_eq!(
				c.p_clear,
				f64::from(u8::from(c.ratio() >= 1.0)),
				"{boss:?}: clear fraction {} at ratio {}",
				c.p_clear,
				c.ratio()
			);
			// A longer round (Burglar: seven hands) keeps using up hand types past the four sampled hands.
			let mut long = g.clone();
			long.inject(Inject::joker(Joker::Burglar));
			let (l, f) = (
				obs::capacity(&long, boss, &seeds),
				obs::capacity(&long, BlindKind::Small, &seeds),
			);
			assert!(
				l.hands == 7.0
					&& l.mean <= f.mean + 1e-9
					&& (boss != BlindKind::Eye || l.mean <= c.mean + 1e-9),
				"{boss:?}: seven hands {l:?} vs four {c:?}"
			);
			assert_eq!(
				obs::capacity(&g, boss, &seeds[..1]).mean,
				obs::capacity(&g, BlindKind::Small, &seeds[..1]).mean,
				"{boss:?}: one hand"
			);
			// A round of one hand has nothing to restrict, however many hands are sampled.
			let mut one = g.clone();
			one.round.base_hands = 1.0;
			assert_eq!(
				obs::capacity(&one, boss, &seeds).mean,
				obs::capacity(&one, BlindKind::Small, &seeds).mean,
				"{boss:?}: rounds of one hand"
			);
		}
	}
	assert!(
		eye_less >= 9 && mouth_less >= 6,
		"the restriction costs something in only {eye_less} (Eye) and {mouth_less} (Mouth) of 12 builds"
	);
}

#[test]
fn item_capacity_against_the_eye_is_on_the_rounds_scale() {
	// An item's capacity columns are on the round's scale: against The Eye its ratio is lower than with the boss
	// disabled (Chicot owned, which scores nothing itself) by what the rule costs the build.
	let mut scale = 0;
	for s in 0..12u64 {
		let shop = first_shop("EM", s * 7);
		let item = |chicot: bool| {
			let mut g = shop.clone();
			g.blind_select.boss = BlindKind::Eye;
			g.run.dollars = 50.0;
			g.inject(Inject::joker(Joker::Jolly));
			if chicot {
				g.inject(Inject::joker(Joker::Chicot));
			}
			g.areas.shop_jokers.clear();
			g.areas.shop_jokers.push(pluto_for_sale(3.0));
			let (item, capacity) = item_preview(&g, obs::ItemZone::ShopCard, 0);
			(f64::from(item.ratio), capacity.mean)
		};
		let ((r_eye, m_eye), (r_free, m_free)) =
			(item(/* chicot= */ false), item(/* chicot= */ true));
		// Only ratios below the feature's cap show the scale.
		if r_free < obs::PREVIEW_RATIO_MAX - 0.1 && m_eye < m_free * 0.98 {
			assert!(
				(r_eye / r_free - m_eye / m_free).abs() < 0.01,
				"item ratio {r_eye} vs {r_free} with the boss disabled; the build's capacity {m_eye} vs {m_free}"
			);
			scale += 1;
		}
	}
	assert!(
		scale >= 5,
		"only {scale} builds where The Eye costs something"
	);
}

#[test]
fn future_capacity_ages_round_limited_jokers_only_for_unplayed_rounds() {
	use sim::game::{BlindSlot, BlindStatus};

	use crate::best_round_play;

	let mut shop = first_shop("AGE", 0);
	shop.blind_select.boss = BlindKind::Hook;
	for j in [Joker::Joker, Joker::Popcorn, Joker::TurtleBean] {
		shop.inject(Inject::joker(j));
	}
	shop.areas.jokers[0].ability.sticker = Some(Sticker::Perishable { tally: 1.0 });
	shop.areas.jokers[1].ability.mult = 8.0;
	let find = |g: &Game, j| {
		g.areas
			.jokers
			.iter()
			.find(|c| c.kind == Kind::Joker(j))
			.copied()
	};
	let next = obs::virtual_round(shop.clone(), BlindKind::Big, 17);
	assert_eq!(
		find(&next, Joker::Popcorn)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.mult,
		8.0
	);
	assert_eq!(
		find(&next, Joker::TurtleBean)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.extra,
		5.0
	);
	assert!(
		!find(&next, Joker::Joker)
			.expect("fixture has the expected legal action or owned joker")
			.core
			.debuff
	);

	// A real clear of the intervening blind ages all three, even though
	// its hands and score are not part of the virtual boss preview.
	let mut real = shop.clone();
	real.step(Action::EndShop)
		.expect("fixture has the expected legal action or owned joker");
	real.step(Action::SelectBlind)
		.expect("fixture has the expected legal action or owned joker");
	real.blind.chips = 1.0;
	real.step(best_round_play(&real).expect("a real round has a play"))
		.expect("fixture has the expected legal action or owned joker");
	real.step(Action::CashOut)
		.expect("fixture has the expected legal action or owned joker");
	real.step(Action::EndShop)
		.expect("fixture has the expected legal action or owned joker");
	real.step(Action::SelectBlind)
		.expect("fixture has the expected legal action or owned joker");
	let boss = obs::virtual_round(shop.clone(), BlindKind::Hook, 17);
	for j in [Joker::Joker, Joker::Popcorn, Joker::TurtleBean] {
		let a = find(&boss, j).expect("fixture has the expected legal action or owned joker");
		let b = find(&real, j).expect("fixture has the expected legal action or owned joker");
		assert_eq!(a.core.debuff, b.core.debuff);
		assert_eq!(a.ability.perish_tally(), b.ability.perish_tally());
		assert_eq!(a.ability.mult, b.ability.mult);
		assert_eq!(a.ability.extra, b.ability.extra);
	}
	assert_eq!(boss.areas.hand.limit.limit, real.areas.hand.limit.limit);
	assert!(
		find(&boss, Joker::Joker)
			.expect("fixture has the expected legal action or owned joker")
			.core
			.debuff
	);
	assert_eq!(
		find(&boss, Joker::Popcorn)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.mult,
		4.0
	);
	assert_eq!(
		find(&boss, Joker::TurtleBean)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.extra,
		4.0
	);

	// Expired Popcorn is removed, whereas a skipped blind does not age it.
	shop.areas.jokers[1].ability.mult = 4.0;
	let boss = obs::virtual_round(shop.clone(), BlindKind::Hook, 17);
	assert!(find(&boss, Joker::Popcorn).is_none());
	let mut expires = shop.clone();
	expires.areas.jokers[2].ability.extra = 1.0;
	expires.areas.hand.limit.change(-4.0);
	let boss = obs::virtual_round(expires, BlindKind::Hook, 17);
	assert!(find(&boss, Joker::TurtleBean).is_none());
	assert_eq!(
		boss.areas.hand.limit.limit,
		shop.areas.hand.limit.limit - 5.0
	);
	shop.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
	let boss = obs::virtual_round(shop, BlindKind::Hook, 17);
	assert_eq!(
		find(&boss, Joker::Popcorn)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.mult,
		4.0
	);
	assert_eq!(
		find(&boss, Joker::TurtleBean)
			.expect("fixture has the expected legal action or owned joker")
			.ability
			.extra,
		5.0
	);
	assert!(
		!find(&boss, Joker::Joker)
			.expect("fixture has the expected legal action or owned joker")
			.core
			.debuff
	);
}

#[test]
fn leaf_capacity_accounts_for_a_legal_joker_sale() {
	let mut g = first_shop("LEAF", 0);
	g.inject(Inject::joker(Joker::Golden));
	let leaf = obs::virtual_round(g.clone(), BlindKind::FinalLeaf, 17);
	assert!(
		leaf.blind.disabled,
		"selling the non-scoring joker lifts Leaf"
	);
	assert!(leaf.areas.jokers.is_empty());
	assert!(leaf.areas.hand.cards.iter().all(|c| !c.core.debuff));
	assert!(obs::best_play(&leaf) > 0.0);

	g.areas.jokers[0].ability.sticker = Some(Sticker::Eternal);
	let leaf = obs::virtual_round(g, BlindKind::FinalLeaf, 17);
	assert!(!leaf.blind.disabled, "Eternal cannot legally be sold");
	assert_eq!(leaf.areas.jokers.len(), 1);
	assert!(leaf.areas.hand.cards.iter().all(|c| c.core.debuff));
}

#[test]
fn heart_item_gain_averages_every_disable_target() {
	// The Crimson Heart disables one joker at random. Golden Joker scores nothing itself, so owning it can only draw
	// the Heart away from a joker that does: its gain is that of the means over every target, never a loss.
	let (joker, cavendish, golden) = (
		(Joker::Joker, None),
		(Joker::Cavendish, None),
		(Joker::Golden, None),
	);
	let mut g = one_hand_shop(&[joker, cavendish]);
	g.blind_select.boss = BlindKind::FinalHeart;
	g.areas.shop_jokers.clear();
	g.areas
		.shop_jokers
		.push(Card::new(1 << 30, Kind::Joker(Joker::Golden)).into());

	let without = (unhindered(&[joker]) + unhindered(&[cavendish])) / 2.0;
	let with = (unhindered(&[joker, golden])
		+ unhindered(&[cavendish, golden])
		+ unhindered(&[joker, cavendish]))
		/ 3.0;
	assert!(with > without, "the test needs Golden Joker to help");
	let gain = |after: f64, hands: f64| {
		num::feat(((hands * after + 1.0) / (hands * without + 1.0)).ln())
	};

	let (bought, base) = item_preview(&g, obs::ItemZone::ShopCard, 0);
	assert_close(base.mean, without, "the build's capacity");
	assert!(
		bought.gain > 0.0 && (bought.gain - gain(with, base.hands)).abs() < 1e-4,
		"Golden Joker's preview {bought:?}, want gain {}",
		gain(with, base.hands)
	);
	// Selling one of the two leaves a joker that is always disabled.
	let (sold, base) = item_preview(&g, obs::ItemZone::Joker, 0);
	let want = gain(unhindered(&[]), base.hands);
	assert!(
		(sold.gain - want).abs() < 1e-4,
		"a sale's preview {sold:?}, want gain {want}"
	);
}

#[test]
fn heart_worlds_disable_each_eligible_joker_once() {
	let mut g = one_hand_shop(&[
		(Joker::Joker, None),
		(Joker::Cavendish, None),
		(Joker::Stuntman, None),
	]);
	// A perished joker stays debuffed and is no target.
	g.areas.jokers[0].ability.sticker = Some(Sticker::Perishable { tally: 0.0 });
	g.areas.jokers[0].core.debuff = true;
	let worlds = obs::virtual_worlds(g.clone(), BlindKind::FinalHeart, 5);
	let mut spared: Vec<Kind> = worlds
		.iter()
		.map(|w| {
			let active: Vec<Kind> = w
				.areas
				.jokers
				.iter()
				.filter(|c| !c.core.debuff)
				.map(|c| c.kind)
				.collect();
			assert_eq!(active.len(), 1, "the Heart disables one more joker");
			// Stuntman's two cards come back when it is the one disabled.
			let held = if active[0] == Kind::Joker(Joker::Stuntman) {
				6
			} else {
				8
			};
			assert_eq!(w.areas.hand.cards.len(), held);
			active[0]
		})
		.collect();
	spared.sort_by_key(|k| *k == Kind::Joker(Joker::Stuntman));
	assert_eq!(spared, [
		Kind::Joker(Joker::Cavendish),
		Kind::Joker(Joker::Stuntman)
	]);
	assert_eq!(
		obs::virtual_worlds(g, BlindKind::Hook, 5).len(),
		1,
		"a boss without a random target has one world"
	);
}

#[test]
fn leaf_sale_does_not_foresee_what_invisible_joker_copies() {
	// Selling the ready Invisible Joker copies one of the others at random: the +4 Mult joker, the only copy that
	// scores more than keeping the Polychrome Invisible Joker, in one case of four. The better sale on average is a
	// Golden Joker, whatever the seed.
	let (golden, joker) = ((Joker::Golden, None), (Joker::Joker, None));
	let invisible = (Joker::Invisible, Some(Edition::Polychrome));
	let mut g = one_hand_shop(&[invisible, golden, golden, golden, joker]);
	g.areas.jokers[0].ability.invis_rounds = 2.0;
	let sell_golden = unhindered(&[invisible, golden, golden, joker]);
	let (lucky, unlucky) = (
		unhindered(&[golden, golden, golden, joker, joker]),
		unhindered(&[golden, golden, golden, joker, golden]),
	);
	assert!(
		lucky > sell_golden && sell_golden > (lucky + 3.0 * unlucky) / 4.0,
		"the test needs a tempting copy: {lucky}, {unlucky}, {sell_golden}"
	);
	for seed in 0..32 {
		let c = obs::capacity(&g, BlindKind::FinalLeaf, &[seed]);
		assert_close(c.mean, sell_golden, &format!("seed {seed}"));
	}
}

#[test]
fn leaf_sale_of_invisible_joker_is_worth_its_average_copy() {
	// Here selling the Invisible Joker is best on average: the capacity is the mean over its copies.
	let (golden, cavendish) = ((Joker::Golden, None), (Joker::Cavendish, None));
	let mut g = one_hand_shop(&[(Joker::Invisible, None), golden, cavendish]);
	g.areas.jokers[0].ability.invis_rounds = 2.0;
	let want = (unhindered(&[golden, golden, cavendish])
		+ unhindered(&[golden, cavendish, cavendish]))
		/ 2.0;
	for seed in 0..8 {
		let worlds = obs::virtual_worlds(g.clone(), BlindKind::FinalLeaf, seed);
		assert_eq!(worlds.len(), 2, "one world per copy");
		for w in &worlds {
			assert!(w.blind.disabled);
			assert_eq!(w.areas.jokers.len(), 3, "one joker sold, one copied");
			assert!(
				w.areas
					.jokers
					.iter()
					.all(|c| c.kind != Kind::Joker(Joker::Invisible))
			);
		}
		let c = obs::capacity(&g, BlindKind::FinalLeaf, &[seed]);
		assert_close(c.mean, want, &format!("seed {seed}"));
	}
}

#[test]
fn leaf_sale_does_not_foresee_scoring_luck() {
	// Misprint's 0 to 23 Mult beats a steady +1.5 on average, so it is kept also in the worlds where it then rolls less.
	let misprint = Kind::Joker(Joker::Misprint);
	let mut g = one_hand_shop(&[(Joker::Misprint, None), (Joker::Flash, None)]);
	g.areas.jokers[1].ability.mult = 1.5;
	let mut steady = g.clone();
	steady.areas.jokers.remove(0);
	let steady = obs::capacity(&steady, BlindKind::Small, &[1]).mean;
	let mut unlucky = 0;
	for seed in 0..64 {
		let v = obs::virtual_round(g.clone(), BlindKind::FinalLeaf, seed);
		let kept: Vec<Kind> = v.areas.jokers.iter().map(|c| c.kind).collect();
		assert_eq!(kept, [misprint], "seed {seed}");
		unlucky += usize::from(obs::best_play(&v) < steady);
	}
	assert!(unlucky > 0, "the test needs a seed where Misprint rolls low");
}

#[test]
fn leaf_keeps_every_joker_when_no_legal_sale_pays() {
	// The Polychrome Cavendish is worth more than lifting the debuff from the hand. Golden Joker is the one to sell,
	// unless it is Eternal.
	let (golden, cavendish) = (
		(Joker::Golden, None),
		(Joker::Cavendish, Some(Edition::Polychrome)),
	);
	let mut g = one_hand_shop(&[golden, cavendish]);
	let sold = obs::virtual_round(g.clone(), BlindKind::FinalLeaf, 3);
	assert!(sold.blind.disabled);
	assert_eq!(sold.areas.jokers.len(), 1);
	assert_eq!(sold.areas.jokers[0].kind, Kind::Joker(Joker::Cavendish));
	assert_close(
		obs::best_play(&sold),
		unhindered(&[cavendish]),
		"Golden Joker sold",
	);

	g.areas.jokers[0].ability.sticker = Some(Sticker::Eternal);
	let kept = obs::virtual_round(g, BlindKind::FinalLeaf, 3);
	assert!(!kept.blind.disabled, "no sale pays");
	assert_eq!(kept.areas.jokers.len(), 2);
	assert!(kept.areas.hand.cards.iter().all(|c| c.core.debuff));
	assert!(
		obs::best_play(&kept) > unhindered(&[]),
		"keeping both scores more than selling Cavendish"
	);
}
