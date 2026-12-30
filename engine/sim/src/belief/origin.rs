//! Publicly constrained original birth identities. This ledger never accesses
//! a physical card's raw id or original suit. Actual world cards keep a
//! separately sampled birth record; the ledger describes what is knowable
//! before sampling, not which record the actual hidden card holds.
use std::collections::{BTreeMap, BTreeSet};

use crate::card::{CardFace, HandSort};
use crate::data::{Back, Enhancement, Rank, Suit};

pub(crate) type Pips = (Suit, Rank);
/// An observed slot in a public pips class and its predicted new face.
pub(crate) type VisibleChange = (Pips, usize, CardFace);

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
	// Public generation order, independent of raw sort_id.
	next_witness_age: Option<u16>,
	standard_offers: Vec<Option<(CardFace, Birth)>>,
	shop_offers: Vec<Option<(CardFace, Birth)>>,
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
	// Observed creation chronology supplies relative age, not numeric UI ids.
	// Do not certify mixed original-suit ordering across these later births.
	if (a.proto_age >= 52 || b.proto_age >= 52) && a.origin != b.origin {
		return Err(OriginError::Unknown);
	}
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
		Ok(Self { classes, next_witness_age: Some(52), standard_offers: Vec::new(), shop_offers: Vec::new() })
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

	/// The completed visible Standard pack is generated in public slot order.
	/// Reserve ages even for unowned, hidden, or Stone offers; never recover
	/// their concealed original suit from the native card object.
	pub(crate) fn record_standard_offers(&mut self, offers: impl IntoIterator<Item=Option<CardFace>>) {
		self.standard_offers.clear();
		for appearance in offers {
			let birth = self
				.witness_creation(appearance)
				.zip(appearance)
				.map(|(birth, face)| (face, birth));
			self.standard_offers.push(birth);
		}
	}

	/// A fresh card's displayed pips specify its birth suit only when the
	/// creation itself is visible. Reserve chronology without inspecting the
	/// native identity, including when a generated appearance is unknown.
	pub(crate) fn witness_creation(&mut self, appearance: Option<CardFace>) -> Option<Birth> {
		let age = self.next_witness_age?;
		self.next_witness_age = age.checked_add(1);
		let (origin, _) = appearance?.pips?;
		Some(Birth {
			origin,
			proto_age: age,
		})
	}

	pub(crate) fn clear_standard_offers(&mut self) {
		self.standard_offers.clear();
	}

	/// Public slot continuity is exact only while the generated pack row is
	/// tracked and the selected appearance is still the displayed witness.
	pub(crate) fn take_standard_offer(&mut self, index: usize, len: usize, appearance: Option<CardFace>) -> Option<Birth> {
		if self.standard_offers.len() != len || index >= len {
			self.clear_standard_offers();
			return None;
		}
		let (face, birth) = self.standard_offers.remove(index)?;
		(appearance == Some(face)).then_some(birth)
	}

	/// Shop playing cards have public birth order at generation, even if a
	/// player buys them after opening a pack or creating another card.
	pub(crate) fn push_shop_offer(&mut self, current_len: usize, appearance: Option<CardFace>) {
		if self.shop_offers.len() != current_len {
			// Imported/injected rows lack a generation witness; preserve only
			// the new observed slot, not guessed ages of existing offers.
			self.shop_offers.clear();
			self.shop_offers.resize(current_len, None);
		}
		let birth = self.witness_creation(appearance).zip(appearance)
			.map(|(birth, face)| (face, birth));
		self.shop_offers.push(birth);
	}

	pub(crate) fn clear_shop_offers(&mut self) {
		self.shop_offers.clear();
	}

	/// Remove a slot on every buy/pop (including nonplaying offers) so the
	/// row stays aligned. A mismatched appearance or row is not a witness.
	pub(crate) fn take_shop_offer(&mut self, index: usize, len: usize, appearance: Option<CardFace>) -> Option<Birth> {
		if self.shop_offers.len() != len || index >= len {
			self.clear_shop_offers();
			return None;
		}
		let (face, birth) = self.shop_offers.remove(index)?;
		(appearance == Some(face)).then_some(birth)
	}

	/// Certify an absent class or a previously exact singleton. Distinct
	/// births stay distinct even for equal appearances; the pair solver must
	/// still establish assignment from public evidence. Unknown/multi-copy
	/// classes, mixed original suits and inconsistent inventory stay gated.
	pub(crate) fn acquired_witnessed(
		&mut self, appearance: CardFace, birth: Birth, before: &[CardFace],
	) -> Result<(), OriginError> {
		let pips = appearance.pips.ok_or(OriginError::Unknown)?;
		if birth.origin != pips.0 || birth.proto_age < 52 || before.iter().any(|f| f.pips != Some(pips)) {
			return Err(OriginError::Inconsistent);
		}
		let class = match (self.classes.get(&pips), before) {
			(None, []) => Class::Known { records: vec![birth], high: None },
			(Some(Class::Known { records, .. }), [old]) if records.len() == 1 => {
				let prior = records[0];
				if prior.origin != birth.origin || prior.proto_age == birth.proto_age {
					return Err(OriginError::Unknown);
				}
				if prior.proto_age < birth.proto_age {
					Class::Known { records: vec![prior, birth], high: Some(*old) }
				} else {
					// A delayed shop purchase can predate an already-owned birth.
					Class::Known { records: vec![birth, prior], high: Some(appearance) }
				}
			}
			_ => return Err(OriginError::Unknown),
		};
		self.classes.insert(pips, class);
		Ok(())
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


	/// Preserve physical births through a completely witnessed visible conversion.
	/// The caller constructs every occurrence from the public inventory and
	/// visible hand slots; a raw ID or a concealed target is never a witness.
	/// Check the *whole* settled display census and resolve every affected class
	/// before changing anything. Multiple rank changes may cross into classes
	/// vacated by another selected card, so settle them as one transaction.
	pub(crate) fn transfer_visible_witnessed(
		&mut self, before: &BTreeMap<Pips, Vec<Occurrence>>, changes: &[VisibleChange],
		after: &BTreeMap<Pips, Vec<CardFace>>,
	) -> Result<BTreeSet<Pips>, OriginError> {
		let mut changed = BTreeMap::new();
		let mut affected = BTreeSet::new();
		for &(pips, slot, new) in changes {
			let old = before.get(&pips).and_then(|v| v.get(slot)).ok_or(OriginError::Inconsistent)?.appearance;
			let to = new.pips.ok_or(OriginError::Unknown)?;
			if old.pips != Some(pips) || changed.insert((pips, slot), new).is_some() {
				return Err(OriginError::Inconsistent);
			}
			if old != new {
				affected.extend([pips, to]);
			}
		}
		let mut predicted = BTreeMap::<Pips, Vec<CardFace>>::new();
		for (&pips, slots) in before {
			for (i, slot) in slots.iter().enumerate() {
				if slot.appearance.pips != Some(pips) { return Err(OriginError::Inconsistent); }
				let new = changed.get(&(pips, i)).copied().unwrap_or(slot.appearance);
				predicted.entry(new.pips.ok_or(OriginError::Unknown)?).or_default().push(new);
			}
		}
		for faces in predicted.values_mut() { faces.sort_unstable(); }
		if predicted != *after { return Err(OriginError::Inconsistent); }

		let mut settled = BTreeMap::<Pips, Vec<(Birth, CardFace)>>::new();
		let mut seen = BTreeSet::new();
		for &pips in &affected {
			let slots = before.get(&pips).map(Vec::as_slice).unwrap_or_default();
			let records = match slots {
				[] if !self.classes.contains_key(&pips) => continue,
				[one] => {
					let [birth] = self.births(pips)? else { return Err(OriginError::Ambiguous); };
					if one.appearance.pips != Some(pips) { return Err(OriginError::Inconsistent); }
					vec![*birth]
				}
				[first, second] => {
					let support = self.pair_support(pips, [*first, *second])?;
					let [pair] = support.as_slice() else { return Err(OriginError::Ambiguous); };
					pair.to_vec()
				}
				_ => return Err(OriginError::Ambiguous),
			};
			for (i, (&birth, slot)) in records.iter().zip(slots).enumerate() {
				if !seen.insert(birth) { return Err(OriginError::Inconsistent); }
				let new = changed.get(&(pips, i)).copied().unwrap_or(slot.appearance);
				settled.entry(new.pips.ok_or(OriginError::Unknown)?).or_default().push((birth, new));
			}
		}
		let mut replacement = BTreeMap::new();
		for (pips, entries) in settled {
			if entries.len() > 2 { return Err(OriginError::Ambiguous); }
			let records = entries.iter().map(|(birth, _)| *birth).collect::<Vec<_>>();
			let high = match entries.as_slice() {
				[(a, first), (_, second)] if first != second => match checked_high(&records) {
					Ok(h) => Some(if h == *a { *first } else { *second }),
					// Relative age is still known but a mixed later original-suit
					// UI comparison is not. Keep distinct birth records only.
					Err(OriginError::Unknown) => None,
					Err(e) => return Err(e),
				},
				_ => None,
			};
			replacement.insert(pips, Class::Known { records, high });
		}
		for pips in &affected { self.classes.remove(pips); }
		self.classes.extend(replacement);
		Ok(affected)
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

	#[test]
	fn witnessed_shop_ages_follow_generation_not_purchase_order() {
		let pips = (Suit::Hearts, Rank::Seven);
		let original = card(pips.0, pips.1, Enhancement::Base);
		let earlier = card(pips.0, pips.1, Enhancement::Bonus);
		let later = card(pips.0, pips.1, Enhancement::Steel);
		let roster = Suit::ALL.into_iter().flat_map(|s| Rank::ALL.into_iter().map(move |r| card(s, r, Enhancement::Base))).collect::<Vec<_>>();
		let mut ledger = PublicOriginLedger::initial(Back::Red, &roster).expect("initial roster");
		ledger.push_shop_offer(0, Some(earlier));
		ledger.push_shop_offer(1, None);
		assert_eq!(ledger.take_shop_offer(1, 2, None), None);
		// The initial H7 was publicly destroyed while the shop offer stayed.
		let counts = roster.iter().filter_map(|f| f.pips).filter(|p| *p != pips).map(|p| (p, 1)).collect();
		ledger.reconcile_counts(&counts);
		let newer = ledger.witness_creation(Some(later)).expect("visible later acquisition");
		ledger.acquired_witnessed(later, newer, &[]).expect("absent class, then fresh card");
		let older = ledger.take_shop_offer(0, 1, Some(earlier)).expect("preserved shop offer witness");
		assert!(older.proto_age() < newer.proto_age());
		ledger.acquired_witnessed(earlier, older, &[later]).expect("delayed purchase older than an existing birth");
		let slots = [earlier, later].map(|appearance| Occurrence { appearance, sorted: [None; 2] });
		assert_eq!(ledger.pair_support(pips, slots).expect("known appearance assignment"), vec![[older, newer]]);
		ledger.push_shop_offer(0, Some(earlier));
		assert_eq!(ledger.take_shop_offer(0, 1, Some(original)), None);
		ledger.push_shop_offer(0, Some(earlier));
		assert_eq!(ledger.take_shop_offer(0, 2, Some(earlier)), None);
		ledger.push_shop_offer(1, Some(earlier));
		assert_eq!(ledger.take_shop_offer(0, 2, Some(earlier)), None);
		assert!(ledger.take_shop_offer(0, 1, Some(earlier)).is_some());
	}

	#[test]
	fn witnessed_standard_offer_slots_do_not_merge_births_or_guess_hidden_origin() {
		let suit = Suit::Spades;
		let rank = Rank::Two;
		let old = card(suit, rank, Enhancement::Base);
		let new = card(suit, rank, Enhancement::Bonus);
		let roster = Suit::ALL.into_iter().flat_map(|s| Rank::ALL.into_iter().map(move |r| card(s, r, Enhancement::Base))).collect::<Vec<_>>();
		let mut ledger = PublicOriginLedger::initial(Back::Red, &roster).expect("initial roster");
		ledger.record_standard_offers([Some(new), None, Some(new)]);
		let second = ledger.take_standard_offer(2, 3, Some(new)).expect("visible exact slot");
		let first = ledger.take_standard_offer(0, 2, Some(new)).expect("visible earlier slot");
		assert!(first.proto_age() < second.proto_age());
		assert_eq!(ledger.take_standard_offer(0, 1, None), None);
		ledger
			.acquired_witnessed(new, first, &[old])
			.expect("certified singleton plus exact visible offer");
		let births = ledger.births((suit, rank)).expect("both distinct records");
		assert_eq!(births.len(), 2);
		assert_ne!(births[0], births[1]);
		let slots = [old, new].map(|appearance| Occurrence { appearance, sorted: [None; 2] });
		assert_eq!(ledger.pair_support((suit, rank), slots).expect("witnessed appearances"), vec![[births[0], births[1]]]);
		assert!(ledger.acquired_witnessed(new, second, &[old, new]).is_err());
		ledger.record_standard_offers([Some(new)]);
		assert_eq!(ledger.take_standard_offer(0, 1, Some(old)), None);
		ledger.record_standard_offers([Some(new)]);
		assert_eq!(ledger.take_standard_offer(0, 2, Some(new)), None);
		let mut raw = PublicOriginLedger::default();
		raw.record_standard_offers([Some(new)]);
		assert_eq!(raw.take_standard_offer(0, 1, Some(new)), None);
		let mut identical = PublicOriginLedger::initial(Back::Red, &roster).expect("initial roster");
		identical.record_standard_offers([Some(old)]);
		let birth = identical
			.take_standard_offer(0, 1, Some(old))
			.expect("exact public selected slot");
		identical
			.acquired_witnessed(old, birth, &[old])
			.expect("two known but indistinguishable appearances");
		let tied = [Occurrence {
			appearance: old,
			sorted: [None; 2],
		}; 2];
		assert_eq!(
			identical
				.pair_support((suit, rank), tied)
				.expect("two possible public assignments")
				.len(),
			2
		);
		assert!(
			checked_high(&[
				Birth {
					origin: Suit::Clubs,
					proto_age: 0
				},
				birth
			])
			.is_err()
		);
	}


	fn witnesses(roster: &[CardFace]) -> BTreeMap<Pips, Vec<Occurrence>> {
		let mut out = BTreeMap::<_, Vec<Occurrence>>::new();
		for &appearance in roster {
			if let Some(pips) = appearance.pips { out.entry(pips).or_default().push(Occurrence { appearance, sorted: [None;2] }); }
		}
		out
	}
	fn predicted_faces(before: &BTreeMap<Pips, Vec<Occurrence>>, changes: &[VisibleChange]) -> BTreeMap<Pips, Vec<CardFace>> {
		let mut out = BTreeMap::<_, Vec<CardFace>>::new();
		for (&pips, slots) in before {
			for (i, slot) in slots.iter().enumerate() {
				let face = changes.iter().find(|&&(p,j,_)| p==pips && i==j).map_or(slot.appearance, |&(_,_,f)| f);
				out.entry(face.pips.expect("visible fixture")).or_default().push(face);
			}
		}
		for faces in out.values_mut() { faces.sort_unstable(); }
		out
	}

	#[test]
	fn witnessed_batch_strength_and_death_keep_target_births_without_aliasing() {
		let roster = Suit::ALL.into_iter().flat_map(|s| Rank::ALL.into_iter().map(move |r| card(s,r,Enhancement::Base))).collect::<Vec<_>>();
		let mut ledger = PublicOriginLedger::initial(Back::Red, &roster).expect("initial roster");
		let a = (Suit::Spades,Rank::Two);
		let b = (Suit::Spades,Rank::Three);
		let c = (Suit::Spades,Rank::Four);
		let ages = [a,b,c].map(|p| ledger.births(p).expect("known singleton")[0]);
		let mut before = witnesses(&roster);
		before.get_mut(&a).unwrap()[0].appearance.enhancement = Enhancement::Bonus;
		before.get_mut(&b).unwrap()[0].appearance.enhancement = Enhancement::Steel;
		let changes = [(a,0,CardFace{pips:Some(b),..before[&a][0].appearance}),(b,0,CardFace{pips:Some(c),..before[&b][0].appearance})];
		let after = predicted_faces(&before,&changes);
		assert_eq!(ledger.transfer_visible_witnessed(&before,&changes,&after).unwrap(), BTreeSet::from([a,b,c]));
		assert!(ledger.births(a).is_err());
		assert_eq!(ledger.births(b).unwrap(), &[ages[0]]);
		assert_eq!(ledger.births(c).unwrap().iter().copied().collect::<BTreeSet<_>>(),BTreeSet::from([ages[1],ages[2]]));
		let pairs = [after[&c][0],after[&c][1]].map(|appearance| Occurrence { appearance, sorted: [None;2] });
		assert_eq!(ledger.pair_support(c,pairs).unwrap().len(),1);

		let mut ledger = PublicOriginLedger::initial(Back::Red, &roster).expect("initial roster");
		let target = (Suit::Hearts,Rank::Two);
		let source = (Suit::Spades,Rank::Five);
		let original = [target,source].map(|p|ledger.births(p).unwrap()[0]);
		let mut before = witnesses(&roster);
		before.get_mut(&source).unwrap()[0].appearance.enhancement = Enhancement::Glass;
		let source_face = before[&source][0].appearance;
		let changes = [(target,0,source_face)];
		let after = predicted_faces(&before,&changes);
		let mut contradictory=after.clone(); contradictory.get_mut(&source).unwrap().pop();
		let saved=ledger.clone();
		assert_eq!(ledger.transfer_visible_witnessed(&before,&changes,&contradictory),Err(OriginError::Inconsistent));
		assert_eq!(ledger,saved);
		ledger.transfer_visible_witnessed(&before,&changes,&after).expect("exact observed Death");
		assert!(ledger.births(target).is_err());
		assert_eq!(ledger.births(source).unwrap().iter().copied().collect::<BTreeSet<_>>(),BTreeSet::from(original));
		assert_ne!(original[0].origin(), original[1].origin());
		let identical = [Occurrence { appearance: source_face, sorted: [None;2] };2];
		assert_eq!(ledger.pair_support(source,identical).unwrap().len(),2,"a known birth multiset is not a known assignment");
		let mut unqualified = ledger.clone();
		let next = witnesses(&after.values().flatten().copied().collect::<Vec<_>>());
		let from = (source,0,CardFace { pips:Some(c), ..source_face });
		let next_after=predicted_faces(&next,&[from]);
		assert_eq!(unqualified.transfer_visible_witnessed(&next,&[from],&next_after),Err(OriginError::Ambiguous));
		assert_eq!(unqualified,ledger);
	}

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
