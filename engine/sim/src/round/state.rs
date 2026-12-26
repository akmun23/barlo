//! The current round (`G.GAME.current_round`, `round_resets` and
//! `round_bonus`).

use crate::areas::Areas;
use crate::card::{CardLike, Kind, PlayingCard};
use crate::data::{HandType, Joker, Rank, Suit};
use crate::rng::{Key, PseudoRandom};
use crate::run::Run;

/// The Idol's card (`G.GAME.current_round.idol_card`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdolCard {
	pub rank: Rank,
	pub suit: Suit,
	/// The card's id, which keeps its last valid value like the game's.
	pub id: Option<Rank>,
}

/// Mail-In Rebate's rank (`G.GAME.current_round.mail_card`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MailRank {
	pub rank: Rank,
	/// The rank's id, which keeps its last valid value like the game's.
	pub id: Option<Rank>,
}

// Public distribution at target draw, plus text observed since that draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TargetKnowledge {
    seen: u8,
    counts: [u32; 52],
    ancient: [f64; 4],
}
impl Default for TargetKnowledge {
    fn default() -> Self {
        Self { seen: 0, counts: [0; 52], ancient: [0.25; 4] }
    }
}
impl TargetKnowledge {
    fn capture(&mut self, cards: &[&PlayingCard]) {
        self.counts.fill(0);
        for c in cards {
            self.counts[c.suit.index() * 13 + c.rank.index()] += 1;
        }
    }
    fn face(&self, x: f64) -> Option<(Suit, Rank)> {
        let total: u32 = self.counts.iter().sum();
        if total == 0 { return None; }
        let mut pick = (x * f64::from(total)).floor();
        for (i, &n) in self.counts.iter().enumerate() {
            if pick < f64::from(n) { return Some((Suit::ALL[i / 13], Rank::ALL[i % 13])); }
            pick -= f64::from(n);
        }
        unreachable!("weighted target draw within public support")
    }
    fn ancient_suit(&self, x: f64) -> Suit {
        let mut pick = x;
        for (i, &p) in self.ancient.iter().enumerate() {
            if pick < p { return Suit::ALL[i]; }
            pick -= p;
        }
        Suit::ALL[self.ancient.iter().rposition(|&p| p > 0.0).expect("valid public support")]
    }
}

/// The current round's counters and the cards its jokers target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round {
	/// The score so far (`G.GAME.chips`).
	pub chips: f64,
	pub hands_left: f64,
	pub discards_left: f64,
	pub hands_played: f64,
	pub discards_used: f64,
	/// The cash-out total (`G.GAME.current_round.dollars`).
	pub cash_out: f64,
	/// The hands a round starts with (`G.GAME.round_resets.hands`).
	pub base_hands: f64,
	/// The discards a round starts with (`G.GAME.round_resets.discards`).
	pub base_discards: f64,
	/// The Juggle Tag's extra hand size for this round
	/// (`G.GAME.round_resets.temp_handsize`).
	pub temp_handsize: Option<f64>,
	/// Hands added to the next round (`G.GAME.round_bonus.next_hands`).
	pub bonus_next_hands: f64,
	/// Discards added to the next round (`G.GAME.round_bonus.discards`).
	pub bonus_discards: f64,
	pub idol_card: IdolCard,
	pub mail_rank: MailRank,
	/// Ancient Joker's suit (`G.GAME.current_round.ancient_card.suit`).
	pub ancient_suit: Suit,
	/// Castle's suit (`G.GAME.current_round.castle_card.suit`).
	pub castle_suit: Suit,
    pub(crate) target_knowledge: TargetKnowledge,
	/// The most played poker hand, which The Ox punishes
	/// (`G.GAME.current_round.most_played_poker_hand`).
	pub most_played_hand: HandType,
	/// Whether a blind is being played (`G.GAME.facing_blind`): set when one
	/// is selected, cleared at the round evaluation.
	pub facing_blind: bool,
	/// Whether the last blind set was a boss (`G.GAME.last_blind.boss`), for
	/// the Anaglyph Deck.
	pub last_blind_boss: bool,
}

impl Round {
	/// The hands and discards a round starts with: `round_resets` plus
	/// `round_bonus`.
	pub(crate) fn reset_hands_and_discards(&mut self) {
		self.discards_left = 0f64.max(self.base_discards + self.bonus_discards);
		self.hands_left = 1f64.max(self.base_hands + self.bonus_next_hands);
	}

	/// Whether the score has beaten a blind of `blind_chips`. The game tests
	/// `G.GAME.chips - G.GAME.blind.chips >= 0`, which an infinite score
	/// against an infinite blind fails (the difference is NaN).
	#[must_use]
	pub(crate) fn beats(&self, blind_chips: f64) -> bool {
		self.chips - blind_chips >= 0.0
	}

    /// Remember a target only when its Joker's text is publicly accessible.
    pub(crate) fn observe_targets(&mut self, areas: &Areas, shop: bool, pack: bool) {
        let mut seen = self.target_knowledge.seen;
        let mut show = |c: &crate::card::Card| {
            if c.core.face_down { return; }
            seen |= match c.kind {
                Kind::Joker(Joker::Idol) => 1,
                Kind::Joker(Joker::Mail) => 2,
                Kind::Joker(Joker::Ancient) => 4,
                Kind::Joker(Joker::Castle) => 8,
                _ => 0,
            };
        };
        for c in &areas.jokers { show(c); }
        if shop { for c in areas.shop_jokers.iter().filter_map(|c| c.as_card()) { show(c); } }
        if pack { for c in areas.pack_cards.iter().filter_map(|c| c.as_card()) { show(c); } }
        self.target_knowledge.seen = seen;
    }

    /// External dumps lack draw history; approximate only from their current public deck.
    pub(crate) fn init_loaded_targets(&mut self, areas: &Areas) {
        self.target_knowledge = TargetKnowledge::default();
        self.target_knowledge.capture(&areas.non_stone_sorted());
    }

    /// Sample only concealed target values, never the actual hidden target fields.
    pub(crate) fn resample_targets(&mut self, rng: &mut PseudoRandom) {
        let knowledge = self.target_knowledge;
        if knowledge.seen & 1 == 0 {
            let (suit, rank) = knowledge.face(rng.random(&Key::new_with("resample_public_idol"))).unwrap_or((Suit::Spades, Rank::Ace));
            self.idol_card = IdolCard { rank, suit, id: Some(rank) };
        }
        if knowledge.seen & 2 == 0 {
            let rank = knowledge.face(rng.random(&Key::new_with("resample_public_mail"))).map_or(Rank::Ace, |(_, rank)| rank);
            self.mail_rank = MailRank { rank, id: Some(rank) };
        }
        if knowledge.seen & 4 == 0 {
            self.ancient_suit = knowledge.ancient_suit(rng.random(&Key::new_with("resample_public_ancient")));
        }
        if knowledge.seen & 8 == 0 {
            self.castle_suit = knowledge.face(rng.random(&Key::new_with("resample_public_castle"))).map_or(Suit::Spades, |(suit, _)| suit);
        }
    }

	/// `reset_idol_card`, `reset_mail_rank`, `reset_ancient_card` and
	/// `reset_castle_card`: new cards for The Idol, Mail-In Rebate, Ancient
	/// Joker and Castle, drawn in that order.
	pub(crate) fn reset_joker_targets(
		&mut self, areas: &mut Areas, run: &Run, rng: &mut PseudoRandom, when: JokerTargets,
	) {
		// At the start of a run the game clears the ancient suit first, so any
		// suit can come; at the end of a round it changes to another one.
		let old_ancient = (when == JokerTargets::RoundEnd).then_some(self.ancient_suit);
        let mut prior = self.target_knowledge.ancient;
        if self.target_knowledge.seen & 4 != 0 {
            prior = [0.0; 4];
            prior[self.ancient_suit.index()] = 1.0;
        }
        self.target_knowledge.seen = 0;
        self.target_knowledge.ancient = if when == JokerTargets::RoundEnd {
            prior.map(|p| (1.0 - p) / 3.0)
        } else { [0.25; 4] };
		areas.require_target_creation_order();
		let cards = areas.non_stone_sorted();
        self.target_knowledge.capture(&cards);
		// Without a card, The Idol and Mail-In Rebate keep their last valid id.
		if let Some(c) = pick_target(&cards, run, rng, "idol") {
			self.idol_card = IdolCard {
				rank: c.rank,
				suit: c.suit,
				id: Some(c.rank),
			};
		} else {
			self.idol_card.rank = Rank::Ace;
			self.idol_card.suit = Suit::Spades;
		}
		if let Some(c) = pick_target(&cards, run, rng, "mail") {
			self.mail_rank = MailRank {
				rank: c.rank,
				id: Some(c.rank),
			};
		} else {
			self.mail_rank.rank = Rank::Ace;
		}
		let mut suits = [Suit::Spades; Suit::ALL.len()];
		let mut n = 0;
		for s in Suit::ALL {
			if Some(s) != old_ancient {
				suits[n] = s;
				n += 1;
			}
		}
		self.ancient_suit = suits[rng.element(&run.key_ante("anc"), n)];
		self.castle_suit = pick_target(&cards, run, rng, "cas").map_or(Suit::Spades, |c| c.suit);
	}
}

/// When [`Round::reset_joker_targets`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JokerTargets {
	RunStart,
	RoundEnd,
}

/// `pseudorandom_element(cards, pseudoseed(key .. ante))` of `cards` in
/// `sort_id` order, or `None` without a draw if there are no cards.
fn pick_target<'cards>(
	cards: &[&'cards PlayingCard], run: &Run, rng: &mut PseudoRandom, key: &str,
) -> Option<&'cards PlayingCard> {
	if cards.is_empty() {
		return None;
	}
	Some(cards[rng.element(&run.key_ante(key), cards.len())])
}

impl Default for Round {
	fn default() -> Round {
		Round {
			chips: 0.0,
			hands_left: 0.0,
			discards_left: 0.0,
			hands_played: 0.0,
			discards_used: 0.0,
			cash_out: 0.0,
			base_hands: 1.0,
			base_discards: 1.0,
			temp_handsize: None,
			bonus_next_hands: 0.0,
			bonus_discards: 0.0,
			idol_card: IdolCard {
				rank: Rank::Ace,
				suit: Suit::Spades,
				id: None,
			},
			mail_rank: MailRank {
				rank: Rank::Ace,
				id: None,
			},
			ancient_suit: Suit::Spades,
			castle_suit: Suit::Spades,
            target_knowledge: TargetKnowledge::default(),
			most_played_hand: HandType::HighCard,
			facing_blind: false,
			last_blind_boss: false,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

    #[test]
    fn public_target_worlds_ignore_unrevealed_actual_values_and_preserve_seen() {
        use crate::{Action, Game, Stake, data::Back, inject::Inject};
        let mut g = Game::new_run("TGTWORLD", Back::Red, Stake::White);
        let mut other = g.clone();
        other.round.idol_card = IdolCard { rank: Rank::Jack, suit: Suit::Clubs, id: Some(Rank::Jack) };
        other.round.mail_rank = MailRank { rank: Rank::Jack, id: Some(Rank::Jack) };
        other.round.ancient_suit = Suit::Clubs;
        other.round.castle_suit = Suit::Diamonds;
        let key = |g: &Game| (g.round.idol_card, g.round.mail_rank, g.round.ancient_suit, g.round.castle_suit);
        let mut varied = false;
        for i in 0..64 {
            let mut a = g.clone(); let mut b = other.clone();
            let seed = format!("TGT{i}");
            a.resample_hidden(&seed).expect("feasible test world"); b.resample_hidden(&seed).expect("feasible test world");
            assert_eq!(key(&a), key(&b));
            varied |= key(&a) != key(&g);
        }
        assert!(varied);
        // A visible target stays known if the player subsequently sells its Joker.
        g.inject(Inject::joker(Joker::Ancient));
        let seen = g.round.ancient_suit;
        g.step(Action::SellJoker(0)).unwrap();
        assert_eq!(g.round.target_knowledge.seen & 4, 4);
        for i in 0..16 {
            let mut a = g.clone(); a.resample_hidden(&format!("SEEN{i}")).expect("feasible test world");
            assert_eq!(a.round.ancient_suit, seen);
        }
        g.round.reset_joker_targets(&mut g.areas, &g.run, &mut g.rng, JokerTargets::RoundEnd);
        assert_eq!(g.round.target_knowledge.seen, 0);
        assert_eq!(g.round.target_knowledge.ancient[seen.index()], 0.0);
        for i in 0..16 {
            let mut a = g.clone(); a.resample_hidden(&format!("NEXT{i}")).expect("feasible test world");
            assert_ne!(a.round.ancient_suit, seen);
        }
    }


	#[test]
	fn an_infinite_score_does_not_beat_an_infinite_blind() {
		let round = Round {
			chips: f64::INFINITY,
			..Round::default()
		};
		assert!(!round.beats(f64::INFINITY));
		assert!(round.beats(f64::MAX));
	}
}
