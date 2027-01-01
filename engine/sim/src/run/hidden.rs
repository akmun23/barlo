//! Determinization: resampling what a player cannot know (used by search,
//! candidate scoring and snapshot restarts).

use super::setup::{History, Run};
use crate::areas::redeal_unseen;
use crate::card::{AnyCard, Card, CardLike, PlayingCard, UNIQUE_ID_SCALE, canon_key};
use crate::game::Areas;
use crate::pools;
use crate::pools::VoucherRoll;
use crate::rng::{Key, PseudoRandom, shuffle};
use crate::shop::Shop;

/// See [`Game::resample_hidden`](crate::Game::resample_hidden).
pub(crate) fn resample(
	areas: &mut Areas, run: &Run, history: &History, shop: &mut Shop, rng: &mut PseudoRandom,
	seed: &str,
) -> Result<(), crate::belief::HiddenWorldError> {
	rng.reseed(seed);
	let order = |c: &PlayingCard| {
		let mut key = canon_key(c);
		key.played_this_ante = false;
		(key, c.core.id)
	};
	// Off the game's streams, which a world without evidence then shares with
	// one that has some.
	let choices = rng.hashed_seed().to_bits();
	redeal_unseen(
		areas,
		order,
		|pool| shuffle(pool, rng.seed_for(&Key::new_with("resample_hand"))),
		choices,
	)?;
	areas.deck.sort_by_key(|c| (order(c).0, c.creation_order()));
    // Existing unowned offers are not part of the owned birth census. Give
    // them distinct public-slot diagnostic keys, never their actual hidden
    // route age. Its distinct public-world label is valid for uniform RNG,
    // not exact hidden chronology or a nominal sort comparator.
	let keys = areas.playing_cards().filter_map(|c| c.hypothetical_ui_key);
	let mut floor = keys.min_by(f64::total_cmp).unwrap_or(0.0);
    for (i, offer) in areas.shop_jokers.iter_mut().chain(&mut areas.pack_cards).enumerate() {
        if let AnyCard::Playing(c)=offer {
            c.orig_suit=c.suit;
            // Made after every owned card, and before any card still to come.
            floor-=UNIQUE_ID_SCALE/1_603_301.0;
            c.hypothetical_ui_key=Some(floor);
            c.hypothetical_origin_valid=false;
            c.hypothetical_birth_order=None;
            c.hypothetical_rng_order=Some((2u64<<32)|i as u64);
        }
    }
	let s = rng.seed_for(&Key::new_with("resample"));
	shuffle(&mut areas.deck, s);
	permute_face_down_jokers(&mut areas.jokers, |down| {
		shuffle(down, rng.seed_for(&Key::new_with("resample_jokers")));
	});
	if !shop.voucher_seen && shop.voucher.is_some() && !shop.open {
		shop.voucher = Some(pools::roll_voucher(
			areas,
			run,
			history,
			rng,
			VoucherRoll::Ante,
		));
	}
	Ok(())
}

/// Shuffles the face-down jokers among their slots (in id order first).
pub(crate) fn permute_face_down_jokers(jokers: &mut [Card], shuffle_down: impl FnOnce(&mut [Card])) {
	let n_down = jokers.iter().filter(|c| c.core.face_down).count();
	if n_down < 2 {
		return;
	}
	let mut down: Vec<Card> = jokers
		.iter()
		.filter(|c| c.core.face_down)
		.copied()
		.collect();
	down.sort_by_key(|c| c.core.id);
	shuffle_down(&mut down);
	// A face-down slot's sell legality is observable even when its Joker
	// identity is not. Shuffle within the two sellability classes, preserving
	// the uniform conditional distribution and the old random stream.
	let mut eternal = down.iter().filter(|c| c.ability.eternal()).copied();
	let mut sellable = down.iter().filter(|c| !c.ability.eternal()).copied();
	for slot in jokers.iter_mut().filter(|c| c.core.face_down) {
		*slot = if slot.ability.eternal() { eternal.next() } else { sellable.next() }
			.expect("each face-down slot retains its sellability class");
	}
}

#[cfg(test)]
mod tests {
	use crate::{Game, Stake, data::Back};

	#[test]
	fn a_refused_world_preserves_the_original_deal() {
		let mut g = Game::new_run("ROLLBACK", Back::Red, Stake::White);
		g.step(crate::Action::SelectBlind).expect("the small blind");
		// A face the public record cannot explain.
		let other = g.areas.deck[1];
		g.areas.deck[0].set_base(other.suit, other.rank);
		let before = g.areas.deck.clone();
		assert_eq!(g.resample_hidden("REFUSED"), Err(crate::belief::HiddenWorldError::Unrecorded));
		assert_eq!(g.areas.deck, before, "a refused world must not reorder the source deck");
	}
}
