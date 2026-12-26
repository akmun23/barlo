use sim::data::{Back, BlindKind, Enhancement, Joker, Rank, Suit};
use sim::game::{Game, Hand, Phase, Scratch};
use sim::inject::Inject;
use sim::rng::PseudoRandom;
use sim::{Action, CardMask, Stake, obs};

use crate::{
	best_candidate, best_legal_play, first_round, hand_of, ops_with, swap_hand_deck, walk,
};

#[test]
fn preview_matches_full_step() {
	let alt = PseudoRandom::new("PREVIEW0");
	let mut scratch = Scratch::default();
	let mut checked = 0;
	for s in 0..6 {
		walk(&format!("PV{s}"), 150, |g| {
			if g.flow.phase != Phase::Round {
				return;
			}
			let mut acts = Vec::new();
			g.legal_actions(&mut acts);
			let play_masks = acts
				.iter()
				.filter_map(|a| match *a {
					Action::Play(m) => Some(m),
					_ => None,
				})
				.take(25);
			for m in play_masks {
				let p = obs::preview_score(&mut scratch, g, m, &alt).unwrap().score;
				let mut c = g.clone();
				c.rng = alt.clone();
				c.step(Action::Play(m)).unwrap();
				assert_eq!(p, c.run.last_hand_score, "mask {:b}", m.bits());
				checked += 1;
			}
		});
	}
	assert!(checked > 100, "only {checked} plays checked");
}

#[test]
fn face_down_jokers_get_candidates_that_ignore_their_hidden_order() {
	let mut g = Game::new_run("ACORN", Back::Red, Stake::White);
	// +mult before or after xmult changes the score, so the order matters.
	for j in [Joker::Joker, Joker::Cavendish, Joker::Misprint] {
		g.inject(Inject::joker(j));
	}
	g.step(Action::SelectBlind).unwrap();
	for c in &mut g.areas.jokers {
		c.core.face_down = true;
	}
	let top = obs::top_plays(&g, 8);
	assert!(
		!top.is_empty(),
		"face-down jokers must not disable the previews"
	);
	let mut r = g.clone();
	r.areas.jokers.reverse();
	assert_eq!(
		top,
		obs::top_plays(&r, 8),
		"candidates reveal the hidden joker order"
	);
}

#[test]
fn stone_previews_never_score_unknown_pips_but_real_vampire_reveals_them() {
	let mut a = first_round("STONE");
	a.areas.hand.cards = hand_of(&[(Rank::Two, Suit::Hearts), (Rank::King, Suit::Clubs)]);
	a.areas.hand.cards[0].enhancement = Enhancement::Stone;
	// The staged hand is not the one the public history tells of.
	a.reset_public_target_history();
	let mut b = a.clone();
	(b.areas.hand.cards[0].rank, b.areas.hand.cards[0].suit) = (Rank::Ace, Suit::Diamonds);
	let mask = CardMask::first(1);
	assert_eq!(a.clone().preview_play(mask).expect("Stone play"), 55.0);
	assert_eq!(b.clone().preview_play(mask).expect("Stone play"), 55.0);
	assert_eq!(obs::top_plays(&a, 8), obs::top_plays(&b, 8));
	assert!(obs::top_plays(&a, 8).iter().any(|c| c.mask == mask));

	for g in [&mut a, &mut b] { g.inject(Inject::joker(Joker::Vampire)); }
	assert_ne!(a.clone().preview_play(mask).expect("Vampire play"), b.clone().preview_play(mask).expect("Vampire play"));
	let mut typed_a = [[0.0; 5]; 12];
	let mut typed_b = [[0.0; 5]; 12];
	let top = obs::top_plays_typed_limited(&a, 8, 24, &mut typed_a);
	assert!(!top.is_empty(), "ordinary non-Stone plays still have guidance");
	assert!(top.iter().all(|c| (c.mask & mask).is_empty()));
	assert_eq!(top, obs::top_plays_typed_limited(&b, 8, 24, &mut typed_b));
	assert_eq!(typed_a, typed_b);

	// True scoring differences remain in the actual game, but the paired
	// hypothetical prior never copies either Stone's actual hidden pips.
	let mut sampled = Vec::new();
	for i in 0..12 {
		let mut x = a.clone();
		let mut y = b.clone();
		let seed = format!("STONE-WORLD-{i}");
		x.resample_hidden(&seed).expect("feasible test world");
		y.resample_hidden(&seed).expect("feasible test world");
		let sx = &x.areas.hand.cards[0];
		let sy = &y.areas.hand.cards[0];
		assert_eq!((sx.rank, sx.suit, sx.orig_suit), (sy.rank, sy.suit, sy.orig_suit));
		sampled.push((sx.rank, sx.suit));
		assert_eq!(x.preview_play(mask).expect("sampled play"), y.preview_play(mask).expect("sampled play"));
	}
	assert!(sampled.iter().any(|v| *v != sampled[0]), "the prior has multiple possible pips");
	assert_eq!(a.areas.hand.cards[0].rank, Rank::Two);
	assert_eq!(b.areas.hand.cards[0].rank, Rank::Ace);
}

#[test]
fn face_down_candidates_do_not_reveal_identity() {
	for seed in ["FDC1", "FDC2", "FDC3", "FDC4"] {
		let mut g = first_round(seed);
		g.areas.hand.cards[0].core.face_down = true;
		g.areas.hand.cards[3].core.face_down = true;
		let a = obs::top_plays(&g, 8);
		assert!(!a.is_empty(), "no candidates with face-down cards ({seed})");
		let k = g.areas.deck.len() / 2;
		swap_hand_deck(&mut g.areas, 0, k);
		g.areas.deck.reverse();
		let b = obs::top_plays(&g, 8);
		assert_eq!(a, b, "candidates reveal a face-down card ({seed})");
	}
}

#[test]
fn candidates_are_consistent() {
	let mut n = 0;
	for s in 0..20 {
		walk(&format!("CD{s}"), 150, |g| {
			let a = obs::top_plays(g, 8);
			let b = obs::top_plays(g, 8);
			assert_eq!(a, b, "candidates must be deterministic");
			for c in &a {
				assert!(c.min <= c.mean + 1e-9 && c.mean <= c.max + 1e-9, "{c:?}");
				assert!(
					(0.0..=1.0).contains(&c.p_clear),
					"clear fraction out of range: {c:?}"
				);
				n += 1;
			}
			for w in a.windows(2) {
				assert!(
					w[0].p_clear >= w[1].p_clear,
					"candidates not sorted by clear fraction: {w:?}"
				);
			}
		});
	}
	assert!(n > 200, "only {n} candidates checked");
}

#[test]
fn candidates_never_crowd_out_other_ops() {
	let g = first_round("ROOM");
	let few = ops_with(&g, obs::OpOptions {
		candidates: 0,
		..Default::default()
	});
	let many = ops_with(&g, obs::OpOptions {
		candidates: obs::MAX_OPS,
		..Default::default()
	});
	assert!(
		many.len() <= obs::MAX_OPS,
		"{} ops, over MAX_OPS",
		many.len()
	);
	let base: Vec<_> = many
		.iter()
		.filter(|o| o.kind != obs::OpKind::PlayTop)
		.copied()
		.collect();
	assert_eq!(base, few, "candidates replaced other ops");
	assert!(many.len() > few.len(), "no candidates");
}

#[test]
fn candidates_ignore_hidden_card_ids() {
	let mut n = 0;
	for s in 0..10 {
		walk(&format!("ID{s}"), 120, |g| {
			if g.flow.phase != Phase::Round {
				return;
			}
			// Misprint makes every score depend on the chance scenarios.
			let mut a = g.clone();
			a.inject(Inject::joker(Joker::Misprint));
			let mut r = a.clone();
			for c in &mut r.areas.hand.cards {
				c.core.id += 100_000;
			}
			let top = obs::top_plays(&a, 8);
			assert!(
				top.iter().all(|c| c.min < c.max),
				"Misprint plays should vary"
			);
			assert_eq!(top, obs::top_plays(&r, 8), "candidates depend on card ids");
			n += 1;
		});
	}
	assert!(n > 20, "only {n} rounds checked");
}

#[test]
fn candidates_keep_plays_that_hold_cards_back() {
	// Baron (copied by Blueprint and Brainstorm) scores every King held in
	// hand: the best play is a lone Ace that holds all three Kings, which the
	// cheap estimate ranks below every play with a King in it.
	let mut g = Game::new_run("HOLD", Back::Red, Stake::White);
	for j in [Joker::Blueprint, Joker::Baron, Joker::Brainstorm] {
		g.inject(Inject::joker(j));
	}
	g.step(Action::SelectBlind).unwrap();
	g.areas.hand.cards = hand_of(&[
		(Rank::King, Suit::Spades),
		(Rank::King, Suit::Hearts),
		(Rank::King, Suit::Clubs),
		(Rank::Ace, Suit::Diamonds),
		(Rank::Eight, Suit::Clubs),
		(Rank::Six, Suit::Spades),
		(Rank::Four, Suit::Hearts),
		(Rank::Two, Suit::Diamonds),
	]);
	let best = best_legal_play(&g, Hand::HIGHLIGHT_LIMIT);
	assert_eq!(best_candidate(&g), best, "scored candidates");
	assert_eq!(obs::best_play(&g), best, "build preview");
}

#[test]
fn candidates_carry_the_kickers_blackboard_and_raised_fist_need() {
	// No pair, three red cards: with Blackboard the best play is the Ace with all three reds (x3: only black cards
	// stay held); with Raised Fist it is the Ace with the four lowest cards (a Jack is then the lowest card held).
	// Neither is a scoring core, and among the Ace's 98 kicker variants both fall outside the simulated budget.
	for j in [Joker::Blackboard, Joker::RaisedFist] {
		let mut g = Game::new_run("KICK", Back::Red, Stake::White);
		g.inject(Inject::joker(j));
		g.step(Action::SelectBlind).unwrap();
		g.areas.hand.cards = hand_of(&[
			(Rank::Ace, Suit::Spades),
			(Rank::King, Suit::Clubs),
			(Rank::Queen, Suit::Spades),
			(Rank::Jack, Suit::Clubs),
			(Rank::Nine, Suit::Spades),
			(Rank::Seven, Suit::Hearts),
			(Rank::Four, Suit::Diamonds),
			(Rank::Two, Suit::Hearts),
		]);
		let best = best_legal_play(&g, Hand::HIGHLIGHT_LIMIT);
		assert!(best > 3.0 * 16.0 - 0.5, "{j:?}: best legal play {best}");
		assert_eq!(best_candidate(&g), best, "{j:?}: scored candidates");
		assert_eq!(obs::best_play(&g), best, "{j:?}: build preview");
	}
}

#[test]
fn candidates_follow_psychic_and_splash() {
	// No pair: every scoring core is a single card. The Psychic scores only
	// five-card plays; Splash scores every played card (kickers included).
	let mut g = first_round("PSYCHIC");
	g.areas.hand.cards = hand_of(&[
		(Rank::Ace, Suit::Spades),
		(Rank::King, Suit::Hearts),
		(Rank::Queen, Suit::Clubs),
		(Rank::Jack, Suit::Diamonds),
		(Rank::Nine, Suit::Spades),
		(Rank::Seven, Suit::Hearts),
		(Rank::Five, Suit::Clubs),
		(Rank::Two, Suit::Diamonds),
	]);
	let mut psychic = g.clone();
	psychic.blind.kind = Some(BlindKind::Psychic);
	assert_eq!(
		best_candidate(&psychic),
		best_legal_play(&psychic, Hand::HIGHLIGHT_LIMIT),
		"The Psychic"
	);
	g.inject(Inject::joker(Joker::Splash));
	let best = best_legal_play(&g, Hand::HIGHLIGHT_LIMIT);
	assert_eq!(best_candidate(&g), best, "Splash candidates");
	assert_eq!(obs::best_play(&g), best, "Splash build preview");
}

/// The lean actor cannot address every position of an unusually large hand.
#[test]
fn computed_candidates_never_include_unaddressable_cards() {
	let mut g = first_round("WIDEHAND");
	let ordinary = obs::top_plays(&g, 16);
	assert_eq!(ordinary, obs::top_plays_limited(&g, 16, sim::balatro::MAX_HAND));
	while g.areas.hand.cards.len() < 32 {
		let card = g.areas.deck.pop().expect("a full deck has enough cards");
		g.areas.hand.cards.push(card);
	}
	let top = obs::top_plays_limited(&g, 16, sim::balatro::MAX_HAND);
	assert!(!top.is_empty());
	assert!(top.iter().all(|c| c.mask.fits(sim::balatro::MAX_HAND) && g.check(Action::Play(c.mask)).is_ok()));
	g.areas.hand.cards[31].forced = sim::Forced::Locked { place: 0 };
	assert!(obs::top_plays_limited(&g, 16, sim::balatro::MAX_HAND).is_empty());
}

/// The player's known, visible slots and sellability classes are constraints,
/// not hidden information to be randomized away when computing candidates.
#[test]
fn joker_preview_preserves_visible_slots_and_sellability() {
	let mut g = Game::new_run("ACORNCLASSES", Back::Red, Stake::White);
	for j in [Joker::Joker, Joker::Jolly, Joker::Misprint, Joker::Banner, Joker::Cavendish] {
		g.inject(Inject::joker(j));
	}
	g.step(Action::SelectBlind).unwrap();
	for (i,c) in g.areas.jokers.iter_mut().enumerate() {
		c.core.face_down = i != 2;
		if i == 0 || i == 3 {
			c.ability.sticker = Some(sim::card::Sticker::Eternal);
		}
	}
	let scenarios = obs::Scenarios::new(&g, 32).expect("feasible test world");
	let mut orders = std::collections::HashSet::new();
	for i in 0..32 {
		let cards = &scenarios.view(i).areas.jokers;
		assert_eq!(cards[2], g.areas.jokers[2]);
		for (original, observed) in g.areas.jokers.iter().zip(cards) {
			assert_eq!(original.core.face_down, observed.core.face_down);
			assert_eq!(original.ability.eternal(), observed.ability.eternal());
		}
		orders.insert(cards.iter().map(|c| c.core.id).collect::<Vec<_>>());
	}
	assert!(orders.len() > 1);
	let top = obs::top_plays(&g, 12);
	let mut equivalent = g.clone();
	equivalent.areas.jokers.swap(0, 3);
	equivalent.areas.jokers.swap(1, 4);
	assert_eq!(top, obs::top_plays(&equivalent, 12));
}

#[test]
fn typed_sidecar_reuses_public_candidates_and_masks_concealed_types() {
    use sim::data::HandType;
    let mut g = first_round("DIRECTTYPES");
    g.areas.hand.cards = hand_of(&[
        (Rank::Two, Suit::Spades), (Rank::Two, Suit::Hearts), (Rank::Two, Suit::Clubs),
        (Rank::Three, Suit::Spades), (Rank::Three, Suit::Hearts),
    ]);
    let mut typed = [[0.0; 5]; 12];
    let top = obs::top_plays_typed_limited(&g, 64, 24, &mut typed);
    assert_eq!(top, obs::top_plays_limited(&g, 64, 24));
    let expected = [HandType::HighCard, HandType::Pair, HandType::TwoPair, HandType::ThreeOfAKind, HandType::FullHouse];
    for h in HandType::ALL {
        let r = typed[h.index()];
        assert_eq!(r[0] == 1.0, expected.contains(&h));
        assert_eq!(r[1], r[0]);
        let mut best = 0.0f32;
        let mut clear = 0.0f32;
        for c in &top {
            let cards: Vec<_> = c.mask.indices().map(|i| &g.areas.hand.cards[i]).collect();
            if sim::hand_eval::evaluate(&cards, g.areas.eval_flags()).top.unwrap().hand == h {
                let need = (g.blind.chips - g.round.chips).max(1.0);
                best = best.max((c.mean.max(0.0)/need).ln_1p().min(20.0) as f32);
                clear = clear.max(c.p_clear as f32);
            }
        }
        assert_eq!(r[2], best);
        assert_eq!(r[4], clear);
    }
    g.areas.hand.cards[0].core.face_down = true;
    assert_eq!(obs::top_plays_typed_limited(&g, 64, 24, &mut typed), obs::top_plays_limited(&g, 64, 24));
    assert_eq!(typed, [[0.0; 5]; 12]);
}

/// The Hook discards two held cards chosen by their creation order, which the
/// player cannot see: a held Steel card must not tell the preview.
#[test]
fn hook_previews_ignore_the_hidden_creation_order() {
	let mut g = Game::new_run("HOOKED", Back::Red, Stake::White);
	g.step(Action::SelectBlind).unwrap();
	g.blind.kind = Some(BlindKind::Hook);
	for c in &mut g.areas.hand.cards[..3] {
		c.enhancement = Enhancement::Steel;
	}
	let mut other = g.clone();
	let n = other.areas.hand.cards.len();
	for i in 0..n / 2 {
		let j = n - 1 - i;
		let ids = (g.areas.hand.cards[i].core.id, g.areas.hand.cards[j].core.id);
		(other.areas.hand.cards[j].core.id, other.areas.hand.cards[i].core.id) = ids;
	}
	let top = obs::top_plays(&g, 8);
	assert!(top.iter().any(|c| c.min < c.max), "no play depends on the discarded cards");
	assert_eq!(top, obs::top_plays(&other, 8));
}
