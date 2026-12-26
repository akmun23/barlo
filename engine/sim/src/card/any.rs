//! Unified view of playing and non-playing cards ([`AnyCard`] and
//! [`CardLike`]).

use super::item::{Card, CardCore};
use super::playing_card::PlayingCard;

/// A card of either type, in the areas that can hold both: the shop's card
/// row (playing cards with Magic Trick or Illusion) and an open pack
/// (playing cards in a Standard pack).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnyCard {
	Playing(PlayingCard),
	Card(Card),
}

impl From<PlayingCard> for AnyCard {
	fn from(c: PlayingCard) -> AnyCard {
		AnyCard::Playing(c)
	}
}

impl From<Card> for AnyCard {
	fn from(c: Card) -> AnyCard {
		AnyCard::Card(c)
	}
}

/// A card of either type, for the game's functions that work on any card
/// (`Card:set_cost`, `Card:set_edition`, removal by id, ...).
pub trait CardLike {
	fn core(&self) -> &CardCore;

	fn core_mut(&mut self) -> &mut CardCore;

    /// Creation order is distinct from the physical ID used to route events.
    fn creation_order(&self) -> u64 { u64::from(self.core().id) }
    fn creation_order_available(&self) -> bool { true }
    fn creation_order_exact(&self) -> bool { true }

	/// The card, unless it is a playing card.
	fn as_card(&self) -> Option<&Card>;

	fn as_card_mut(&mut self) -> Option<&mut Card>;

	/// Whether it is a playing card (it has no center).
	fn is_playing(&self) -> bool {
		self.as_card().is_none()
	}

	/// Whether it is a tarot, planet or spectral card
	/// (`ability.consumeable`).
	fn is_consumable(&self) -> bool {
		self.as_card().is_some_and(|c| c.kind.is_consumable())
	}
}

impl CardLike for Card {
	fn core(&self) -> &CardCore {
		&self.core
	}

	fn core_mut(&mut self) -> &mut CardCore {
		&mut self.core
	}

	fn as_card(&self) -> Option<&Card> {
		Some(self)
	}

	fn as_card_mut(&mut self) -> Option<&mut Card> {
		Some(self)
	}
}

impl CardLike for PlayingCard {
	fn core(&self) -> &CardCore {
		&self.core
	}

	fn core_mut(&mut self) -> &mut CardCore {
		&mut self.core
	}

    fn creation_order(&self) -> u64 {
        if let Some(order) = self.hypothetical_rng_order { return order; }
        if let Some(key) = self.hypothetical_ui_key {
            // Only used to execute an explicitly unavailable diagnostic path;
            // never recover the actual hidden physical ID as a fallback.
            let bits=key.to_bits();
            let ordered=if bits>>63==0 { bits^(1u64<<63) } else { !bits };
            return (1u64<<63) | ((!ordered)>>1);
        }
        u64::from(self.core.id)
    }
    fn creation_order_available(&self) -> bool {
        self.hypothetical_ui_key.is_none() || self.hypothetical_rng_order.is_some()
    }
    fn creation_order_exact(&self) -> bool {
        self.hypothetical_ui_key.is_none() || self.hypothetical_birth_order.is_some()
            && self.hypothetical_rng_order.is_some_and(|o| !matches!(o>>32,1|2))
    }

	fn as_card(&self) -> Option<&Card> {
		None
	}

	fn as_card_mut(&mut self) -> Option<&mut Card> {
		None
	}
}

impl CardLike for AnyCard {
	fn core(&self) -> &CardCore {
		match self {
			AnyCard::Playing(c) => &c.core,
			AnyCard::Card(c) => &c.core,
		}
	}

	fn core_mut(&mut self) -> &mut CardCore {
		match self {
			AnyCard::Playing(c) => &mut c.core,
			AnyCard::Card(c) => &mut c.core,
		}
	}

    fn creation_order(&self) -> u64 {
        match self { AnyCard::Playing(c) => c.creation_order(), AnyCard::Card(c) => c.creation_order() }
    }
    fn creation_order_available(&self) -> bool {
        match self { AnyCard::Playing(c) => c.creation_order_available(), AnyCard::Card(c) => c.creation_order_available() }
    }
    fn creation_order_exact(&self) -> bool {
        match self { AnyCard::Playing(c) => c.creation_order_exact(), AnyCard::Card(c) => c.creation_order_exact() }
    }

	fn as_card(&self) -> Option<&Card> {
		match self {
			AnyCard::Playing(_) => None,
			AnyCard::Card(c) => Some(c),
		}
	}

	fn as_card_mut(&mut self) -> Option<&mut Card> {
		match self {
			AnyCard::Playing(_) => None,
			AnyCard::Card(c) => Some(c),
		}
	}
}
