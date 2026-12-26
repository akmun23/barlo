//! Publicly constrained original birth identities. This ledger never accesses
//! a physical card's raw id or original suit. Actual world cards keep a
//! separately sampled birth record; the ledger describes what is knowable
//! before sampling, not which record the actual hidden card holds.
use std::collections::BTreeMap;

use crate::card::{CardFace, HandSort};
use crate::data::{Back, Enhancement, Rank, Suit};

pub(crate) type Pips = (Suit, Rank);

/// Initial prototypes are created in native lexicographic (suit, rank) order.
/// The ordinal is unique, even when original pips repeat (Erratic).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub(crate) struct Birth {
	origin: Suit,
	proto_age: u16,
}
impl Birth {
	pub(crate) fn origin(self) -> Suit {
		self.origin
	}

	pub(crate) fn proto_age(self) -> u16 {
		self.proto_age
	}

	/// The common unknown offset in native initial card IDs cancels when
	/// comparing two initial prototypes. Their age span is at most 52.
	pub(crate) fn ui_key(self) -> f64 {
		1.0 - f64::from(self.proto_age) * 50.0 / 1_603_301.0
	}

	fn tie_key(self, sort: HandSort) -> f64 {
		let mult = if sort == HandSort::Suit { 1000.0 } else { 1.0 };
		self.origin.nominal_original() * 0.0001 * mult + self.ui_key() * 0.000001
	}
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OriginError {
	Unknown,
	Ambiguous,
	Inconsistent,
}

/// Only public known pips/appearance and witnessed sort places, or a proposed
/// candidate face in the conditioned hidden solver. Never raw hidden fields.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Occurrence {
	pub appearance: CardFace,
	pub sorted: [Option<u8>; 2],
}

#[derive(Clone, Debug, PartialEq, Hash)]
enum Class {
	Known {
		records: Vec<Birth>,
		/// Public appearance of the higher of two known initial births,
		/// when their displayed appearances differ and a sort witnessed it.
		high: Option<CardFace>,
	},
	Unsupported,
}

/// Exact initial inventory where retained. Unsupported evidence is localized
/// to the affected class, not another suit or all cards in a run.
#[derive(Clone, Debug, Default, PartialEq, Hash)]
pub(crate) struct PublicOriginLedger {
	classes: BTreeMap<Pips, Class>,
}

fn base(f: CardFace) -> bool {
	f.pips.is_some()
		&& f.enhancement == Enhancement::Base
		&& f.edition.is_none()
		&& f.seal.is_none()
		&& f.perma_bonus == 0.0
}

fn valid_pair(pips: Pips, appearances: [CardFace; 2]) -> bool {
	appearances.into_iter().all(|f| f.pips == Some(pips))
}

fn checked_high(records: &[Birth]) -> Result<Birth, OriginError> {
	let [a, b] = records else {
		return Err(OriginError::Unknown);
	};
	let higher = |sort| a.tie_key(sort) > b.tie_key(sort);
	if a == b || higher(HandSort::Rank) != higher(HandSort::Suit) {
		return Err(OriginError::Inconsistent);
	}
	Ok(if higher(HandSort::Rank) { *a } else { *b })
}

impl PublicOriginLedger {
	/// Build only from the known public initial deck view, before any actions.
	/// Checkered's initial originals are reconstructed from the public deck
	/// rule, not read from hidden physical cards.
	pub(crate) fn initial(back: Back, roster: &[CardFace]) -> Result<Self, OriginError> {
		if roster.iter().copied().any(|f| !base(f)) || roster.len() > 52 || roster.is_empty() {
			return Err(OriginError::Inconsistent);
		}
		let mut displayed: Vec<Pips> = roster.iter().filter_map(|f| f.pips).collect();
		displayed.sort_unstable();
		let mut prototypes = if back == Back::Erratic {
			if displayed.len() != 52 {
				return Err(OriginError::Inconsistent);
			}
			displayed.clone()
		} else {
			Suit::ALL
				.into_iter()
				.flat_map(|s| {
					Rank::ALL
						.into_iter()
						.filter(move |r| back != Back::Abandoned || !r.is_face())
						.map(move |r| (s, r))
				})
				.collect()
		};
		prototypes.sort_unstable_by_key(|(s, r)| (s.letter(), r.letter()));
		let present = |s: Suit, r: Rank| {
			let suit = if back == Back::Checkered {
				match s {
					Suit::Clubs => Suit::Spades,
					Suit::Diamonds => Suit::Hearts,
					_ => s,
				}
			} else {
				s
			};
			(suit, r)
		};
		let mut expected: Vec<_> = prototypes.iter().map(|&(s, r)| present(s, r)).collect();
		expected.sort_unstable();
		if expected != displayed {
			return Err(OriginError::Inconsistent);
		}
		let mut classes = BTreeMap::new();
		for (age, (origin, rank)) in prototypes.into_iter().enumerate() {
			let pips = present(origin, rank);
			let birth = Birth {
				origin,
				proto_age: u16::try_from(age).map_err(|_| OriginError::Inconsistent)?,
			};
			let Class::Known { records, .. } =
				classes.entry(pips).or_insert_with(|| Class::Known {
					records: Vec::new(),
					high: None,
				})
			else {
				return Err(OriginError::Inconsistent);
			};
			records.push(birth);
		}
		Ok(Self { classes })
	}

	pub(crate) fn births(&self, face: Pips) -> Result<&[Birth], OriginError> {
		match self.classes.get(&face) {
			Some(Class::Known { records, .. }) => Ok(records),
			Some(Class::Unsupported) | None => Err(OriginError::Unknown),
		}
	}

	pub(crate) fn invalidate(&mut self, face: Pips) {
		self.classes.insert(face, Class::Unsupported);
	}

    /// A known pure modifier can leave the two distinct births intact while
    /// making their appearance-to-birth association ambiguous.
    pub(crate) fn forget_assignment(&mut self, pips:Pips) {
        if let Some(Class::Known { high,.. })=self.classes.get_mut(&pips) { *high=None; }
    }

	/// Called only when a new offered card actually enters owned inventory.
	/// If its birth is not certified by public generation history, lose only
	/// this class's certificate. A Stone displays no pips; never inspect its
	/// concealed original suit or rank.
	pub(crate) fn acquired(&mut self, appearance: CardFace) {
		if let Some(pips) = appearance.pips {
			self.invalidate(pips);
		}
	}

	/// An unambiguous visible pips conversion of a singleton initial birth,
	/// e.g. Sigil H7 -> S7 with an existing S7. The two records stay distinct.
	/// Refuse ambiguous source, unknown destination, or more than two records;
	/// the caller invalidates only touched classes when settling an unsupported
	/// event. No post-hoc assignment based on the real transformed card.
	pub(crate) fn transfer_visible(
		&mut self, before: CardFace, after: CardFace, existing: Option<CardFace>,
	) -> Result<(), OriginError> {
		let from = before.pips.ok_or(OriginError::Unknown)?;
		let to = after.pips.ok_or(OriginError::Unknown)?;
		if from == to {
			return Ok(());
		}
		if (CardFace {
			pips: Some(to),
			..before
		}) != after
		{
			return Err(OriginError::Ambiguous);
		}
		let [birth] = self.births(from)? else {
			return Err(OriginError::Ambiguous);
		};
		let birth = *birth;
		let mut dst = match self.classes.get(&to) {
			None if existing.is_none() => Vec::new(),
			Some(Class::Known { records, .. })
				if records.len() == 1 && existing.is_some_and(|f| f.pips == Some(to)) =>
			{
				records.clone()
			}
			Some(Class::Unsupported) => return Err(OriginError::Unknown),
			_ => return Err(OriginError::Ambiguous),
		};
		if dst.contains(&birth) {
			return Err(OriginError::Inconsistent);
		}
		dst.push(birth);
		let high = if let Some(other) = existing.filter(|&x| x != after) {
			Some(if checked_high(&dst)? == birth {
				after
			} else {
				other
			})
		} else {
			None
		};
		self.classes.remove(&from);
		self.classes.insert(to, Class::Known { records: dst, high });
		Ok(())
	}

	/// Validate settled public owned-deck counts. Partial removal or new
	/// acquisition without an explicit known birth invalidates only that
	/// class; losing every occurrence removes all its former records.
	pub(crate) fn reconcile_counts(&mut self, counts: &BTreeMap<Pips, usize>) {
		self.classes.retain(|pips, class| {
			let n = counts.get(pips).copied().unwrap_or(0);
			if n == 0 {
				return false;
			}
			if let Class::Known { records, .. } = class {
				if records.len() != n {
					*class = Class::Unsupported;
				}
			}
			true
		});
		for (&pips, &n) in counts {
			if n != 0 {
				self.classes.entry(pips).or_insert(Class::Unsupported);
			}
		}
	}

	/// A jointly visible pair in a witnessed sort pins which *appearance*
	/// is the higher native original. Its records are never merged. If the
	/// two appearances coincide, the witness still constrains current slots
	/// through Occurrence::sorted; it cannot identify either by face alone.
	pub(crate) fn observe_sorted_pair(
		&mut self, pips: Pips, ordered: [CardFace; 2], sort: HandSort,
	) -> Result<(), OriginError> {
		if !valid_pair(pips, ordered) {
			return Err(OriginError::Inconsistent);
		}
		let Some(Class::Known { records, high }) = self.classes.get_mut(&pips) else {
			return Err(OriginError::Unknown);
		};
		let h = checked_high(records)?;
		let low = records
			.iter()
			.find(|&&r| r != h)
			.ok_or(OriginError::Inconsistent)?;
		if h.tie_key(sort) <= low.tie_key(sort) {
			return Err(OriginError::Inconsistent);
		}
		if ordered[0] == ordered[1] {
			return if high.is_none() {
				Ok(())
			} else {
				Err(OriginError::Inconsistent)
			};
		}
		if high.is_some_and(|x| x != ordered[0]) {
			return Err(OriginError::Inconsistent);
		}
		*high = Some(ordered[0]);
		Ok(())
	}

	/// Reconcile a settled, pips-preserving one-card modifier. The before/after
	/// pair appearances come from the public owned-deck view. If the player
	/// targeted a particular birth established by a prior joint sort, pass
	/// that public witness; otherwise both mappings remain possible.
	pub(crate) fn modify_pair(
		&mut self, pips: Pips, before: [CardFace; 2], after: [CardFace; 2], witness: Option<Birth>,
	) -> Result<(), OriginError> {
		if !valid_pair(pips, before) || !valid_pair(pips, after) {
			return Err(OriginError::Inconsistent);
		}
		let Some(Class::Known { records, high }) = self.classes.get_mut(&pips) else {
			return Err(OriginError::Unknown);
		};
		let h = checked_high(records)?;
		if witness.is_some_and(|w| !records.contains(&w)) {
			return Err(OriginError::Inconsistent);
		}
		if high.is_some_and(|f| before.iter().filter(|&&b| b == f).count() != 1) {
			return Err(OriginError::Inconsistent);
		}
		let mut removed = before.to_vec();
		let mut added = after.to_vec();
		removed.retain(|f| {
			if let Some(i) = added.iter().position(|g| g == f) {
				added.remove(i);
				false
			} else {
				true
			}
		});
		if removed.is_empty() && added.is_empty() {
			return Ok(());
		}
		let ([old], [new]) = (&removed[..], &added[..]) else {
			if witness.is_none() && after[0] == after[1] {
				*high = None;
				return Ok(());
			}
			return Err(OriginError::Ambiguous);
		};
		let inferred = if before[0] != before[1] {
			high.map(|f| f == *old)
		} else {
			None
		};
		if witness.is_some_and(|w| inferred.is_some_and(|known| known != (w == h))) {
			return Err(OriginError::Inconsistent);
		}
		if after[0] == after[1] {
			*high = None;
			return Ok(());
		}
		let selected_high = witness.map(|w| w == h).or(inferred);
		*high = selected_high.map(|yes| {
			if yes {
				*new
			} else {
				*after.iter().find(|f| **f != *new).expect("distinct")
			}
		});
		Ok(())
	}

	/// One-to-one matching of known births to the two candidate public
	/// occurrences. A true pair stays two distinct records. The output is
	/// the feasible support, not a probability assertion. The caller may
	/// sample two alternatives only with a separately established public
	/// exchangeable birth prior; otherwise report Ambiguous.
	pub(crate) fn pair_support(
		&self, pips: Pips, slots: [Occurrence; 2],
	) -> Result<Vec<[Birth; 2]>, OriginError> {
		let Some(Class::Known { records, high }) = self.classes.get(&pips) else {
			return Err(OriginError::Unknown);
		};
		let [a, b] = records.as_slice() else {
			return Err(OriginError::Ambiguous);
		};
		let h = checked_high(records)?;
		if !valid_pair(pips, slots.map(|s| s.appearance)) {
			return Err(OriginError::Inconsistent);
		}
		let mut out = Vec::new();
		for candidate in [[*a, *b], [*b, *a]] {
			if high.is_some_and(|f| slots[usize::from(candidate[1] == h)].appearance != f) {
				continue;
			}
			let agrees = HandSort::ALL.into_iter().all(|s| {
				let [left, right] = slots.map(|x| x.sorted[s.index()]);
				match (left, right) {
					(Some(l), Some(r)) => {
						l != r && (l < r) == (candidate[0].tie_key(s) > candidate[1].tie_key(s))
					}
					_ => true,
				}
			});
			if agrees {
				out.push(candidate);
			}
		}
		if out.is_empty() {
			Err(OriginError::Inconsistent)
		} else {
			Ok(out)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn card(s: Suit, r: Rank, enhancement: Enhancement) -> CardFace {
		CardFace {
			pips: Some((s, r)),
			enhancement,
			edition: None,
			seal: None,
			perma_bonus: 0.0,
		}
	}
	fn deck(back: Back) -> Vec<CardFace> {
		Suit::ALL
			.into_iter()
			.flat_map(|s| {
				Rank::ALL
					.into_iter()
					.filter(move |r| back != Back::Abandoned || !r.is_face())
					.map(move |r| {
						let suit = if back == Back::Checkered {
							match s {
								Suit::Clubs => Suit::Spades,
								Suit::Diamonds => Suit::Hearts,
								_ => s,
							}
						} else {
							s
						};
						card(suit, r, Enhancement::Base)
					})
			})
			.collect()
	}
	fn slot(appearance: CardFace, sorted: [Option<u8>; 2]) -> Occurrence {
		Occurrence { appearance, sorted }
	}

	#[test]
	fn visible_sigil_preserves_two_distinct_original_births() {
		let mut l = PublicOriginLedger::initial(Back::Abandoned, &deck(Back::Abandoned)).unwrap();
		let source = (Suit::Hearts, Rank::Seven);
		let dst = (Suit::Spades, Rank::Seven);
		let h = l.births(source).unwrap()[0];
		let s = l.births(dst).unwrap()[0];
		assert_ne!(h, s);
		let f = card(dst.0, dst.1, Enhancement::Base);
		l.transfer_visible(card(source.0, source.1, Enhancement::Base), f, Some(f))
			.unwrap();
		assert_eq!(l.births(dst).unwrap(), &[s, h]);
		assert_eq!(
			l.pair_support(dst, [
				slot(f, [Some(0), Some(2)]),
				slot(f, [Some(1), Some(3)])
			])
			.unwrap(),
			vec![[s, h]]
		);
		let support = l
			.pair_support(dst, [slot(f, [None; 2]), slot(f, [None; 2])])
			.unwrap();
		assert_eq!(support, vec![[s, h], [h, s]]);
		// Contradictory historical sorts are impossible, not a fallback.
		assert_eq!(
			l.pair_support(dst, [
				slot(f, [Some(0), Some(3)]),
				slot(f, [Some(1), Some(2)])
			]),
			Err(OriginError::Inconsistent)
		);
	}

	#[test]
	fn empress_then_observed_sort_pins_distinct_heart_jack_lineage() {
		let mut l = PublicOriginLedger::initial(Back::Checkered, &deck(Back::Checkered)).unwrap();
		let pips = (Suit::Hearts, Rank::Jack);
		let base = card(pips.0, pips.1, Enhancement::Base);
		let mult = card(pips.0, pips.1, Enhancement::Mult);
		let before = l.births(pips).unwrap().to_vec();
		l.modify_pair(pips, [base, base], [base, mult], None)
			.unwrap();
		assert_eq!(l.births(pips).unwrap(), before);
		let slots = [slot(base, [None; 2]), slot(mult, [None; 2])];
		assert_eq!(l.pair_support(pips, slots).unwrap().len(), 2);
		l.observe_sorted_pair(pips, [base, mult], HandSort::Rank)
			.unwrap();
		let support = l.pair_support(pips, slots).unwrap();
		assert_eq!(support.len(), 1);
		assert_eq!(support[0][0].origin, Suit::Hearts);
		assert_eq!(support[0][1].origin, Suit::Diamonds);
		assert_eq!(
			l.observe_sorted_pair(pips, [mult, base], HandSort::Suit),
			Err(OriginError::Inconsistent)
		);
		// A later public modifier moves known appearance without altering age.
		let gold = card(pips.0, pips.1, Enhancement::Gold);
		l.modify_pair(pips, [base, mult], [gold, mult], None)
			.unwrap();
		assert_eq!(
			l.pair_support(pips, [slot(gold, [None; 2]), slot(mult, [None; 2])])
				.unwrap(),
			support
		);
	}

	#[test]
	fn hidden_physical_ids_and_original_suits_do_not_enter_public_ledger() {
		use crate::card::PlayingCard;
		let pips = (Suit::Hearts, Rank::Jack);
		let mut a = PlayingCard::new(4, pips.0, pips.1);
		let mut b = PlayingCard::new(91, pips.0, pips.1);
		a.orig_suit = Suit::Diamonds;
		b.orig_suit = Suit::Hearts;
		b.enhancement = Enhancement::Mult;
		let mut ledger =
			PublicOriginLedger::initial(Back::Checkered, &deck(Back::Checkered)).unwrap();
		let before = CardFace::of(&a);
		let after = CardFace::of(&b);
		ledger
			.modify_pair(pips, [before, before], [before, after], None)
			.unwrap();
		ledger
			.observe_sorted_pair(pips, [before, after], HandSort::Suit)
			.unwrap();
		let first = ledger
			.pair_support(pips, [slot(before, [None; 2]), slot(after, [None; 2])])
			.unwrap();
		std::mem::swap(&mut a.core.id, &mut b.core.id);
		std::mem::swap(&mut a.orig_suit, &mut b.orig_suit);
		let second = ledger
			.pair_support(pips, [
				slot(CardFace::of(&a), [None; 2]),
				slot(CardFace::of(&b), [None; 2]),
			])
			.unwrap();
		assert_eq!(first, second);
		assert_ne!(first[0][0].proto_age(), first[0][1].proto_age());
		assert_eq!(first[0][0].origin(), Suit::Hearts);
	}

	#[test]
	fn unowned_offer_is_not_an_acquisition_and_stone_has_no_public_pips() {
		let mut l = PublicOriginLedger::initial(Back::Checkered, &deck(Back::Checkered)).unwrap();
		let pips = (Suit::Spades, Rank::Jack);
		let before = l.clone();
		let offer = card(pips.0, pips.1, Enhancement::Base);
		// Merely generating a public offer must not call acquired.
		assert_eq!(l, before);
		let stone = CardFace {
			pips: None,
			enhancement: Enhancement::Stone,
			..offer
		};
		l.acquired(stone);
		assert_eq!(l, before);
		l.acquired(offer);
		assert_eq!(l.births(pips), Err(OriginError::Unknown));
		assert!(l.births((Suit::Spades, Rank::Ten)).is_ok());
		// Unsupported conversion changes no other certificate.
		let snapshot = l.clone();
		assert_eq!(
			l.transfer_visible(
				card(Suit::Hearts, Rank::Jack, Enhancement::Base),
				card(Suit::Spades, Rank::Ten, Enhancement::Base),
				Some(card(Suit::Spades, Rank::Ten, Enhancement::Base))
			),
			Err(OriginError::Ambiguous)
		);
		assert_eq!(l, snapshot);
	}
}
