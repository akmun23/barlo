//! Transactional assignment of distinct original births to a sampled public
//! layout. Route IDs belong to the simulator's physical card objects and
//! are deliberately not inputs to this matching operation.
use std::collections::{BTreeMap, BTreeSet};

use super::origin::{Birth, Occurrence, OriginError, Pips, PublicOriginLedger};
use crate::rng::splitmix64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PairPrior {
	/// Only a uniquely witnessed assignment has a justified realization.
	ExactOnly,
	/// The public observer has established a full hidden shuffle of both
	/// births with no distinguishing public history/marks/relations.
	/// Equal displayed pips alone DO NOT establish this prior.
	CertifiedExchangeable,
}

pub(crate) fn resolve_pair(
	ledger: &PublicOriginLedger, pips: Pips, slots: [Occurrence; 2], prior: PairPrior,
	seed_bit: bool,
) -> Result<[Birth; 2], OriginError> {
	let support = ledger.pair_support(pips, slots)?;
	match support.as_slice() {
		[only] => Ok(*only),
		[a, b]
			if prior == PairPrior::CertifiedExchangeable
				&& slots[0].appearance == slots[1].appearance =>
		{
			// Uniform random assignment is licensed only by the separately
			// established symmetry of two DISTINCT latent birth records.
			Ok(if seed_bit { *b } else { *a })
		}
		_ => Err(OriginError::Ambiguous),
	}
}

/// A fresh public shuffle makes identical appearances of distinct known
/// same-origin prototypes exchangeable. Realize the exact permutation prior
/// conditional on every still-witnessed sort edge; never merge records.
fn resolve_same_origin_group(
    births: &[Birth], slots: &[Occurrence], seed:u64,
) -> Result<Vec<Birth>,OriginError> {
    use super::ties::TieGraph;
    use crate::card::HandSort;
    use crate::rng::Xorshift;
    if births.len()<3 || births.len()!=slots.len() {return Err(OriginError::Inconsistent);}
    if births.iter().any(|b|b.origin()!=births[0].origin())
        || slots.iter().any(|s|s.appearance!=slots[0].appearance) {
        return Err(OriginError::Ambiguous);
    }
    let mut ages=births.to_vec();
    ages.sort_unstable_by_key(|b|b.proto_age());
    if ages.windows(2).any(|p|p[0]==p[1]) {return Err(OriginError::Inconsistent);}
    let ids=(1..=slots.len()).map(|i|u16::try_from(i).map_err(|_|OriginError::Inconsistent)).collect::<Result<Vec<_>,_>>()?;
    let mut graph=TieGraph::default();
    for sort in HandSort::ALL {
        let mut witnessed=slots.iter().zip(&ids).filter_map(|(slot,&id)|slot.sorted[sort.index()].map(|place|(place,id))).collect::<Vec<_>>();
        witnessed.sort_unstable();
        if witnessed.windows(2).any(|p|p[0].0==p[1].0) {return Err(OriginError::Inconsistent);}
        graph.chain(&witnessed.into_iter().map(|(_,id)|id).collect::<Vec<_>>());
    }
    let mut rng=Xorshift::new(seed);
    if graph.is_empty() {
        for i in (1..ages.len()).rev() {ages.swap(i,rng.below(i+1));}
        return Ok(ages);
    }
    let (keys,_) = graph.sample_keys(&ids,0,&mut rng).map_err(|_|OriginError::Inconsistent)?;
    let mut order=ids.iter().copied().collect::<Vec<_>>();
    order.sort_by(|x,y|keys[y].total_cmp(&keys[x]));
    let mut out=vec![ages[0];ages.len()];
    for (id,birth) in order.into_iter().zip(ages) {out[usize::from(id)-1]=birth;}
    Ok(out)
}

/// One record per final sampled card slot, in caller layout order. A None
/// entry is explicitly unqualified (including Stone); it must not fall
/// back to a real hidden origin/route ID for consequential sort or RNG.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BirthPlan {
	pub records: Vec<Option<Birth>>,
	pub unsupported: Vec<Pips>,
	pub unknown_slots: Vec<usize>,
}

/// Match the whole sampled layout before touching physical cards. Callers
/// provide only visible/candidate public appearances and jointly witnessed
/// sort places; the exchangeable set is an independent public-history
/// certificate, never inferred from two equal card values here.
///
/// A contradictory known class is a hard error, and nothing was applied.
/// Ambiguous/unknown classes are localized as unqualified slots.
pub(crate) fn match_births(
	ledger: &PublicOriginLedger, layout: &[Occurrence], exchangeable: &BTreeSet<Pips>, seed: u64,
) -> Result<BirthPlan, OriginError> {
	let mut groups: BTreeMap<Pips, Vec<usize>> = BTreeMap::new();
	let mut plan = BirthPlan {
		records: vec![None; layout.len()],
		unsupported: Vec::new(),
		unknown_slots: Vec::new(),
	};
	for (i, slot) in layout.iter().enumerate() {
		if let Some(pips) = slot.appearance.pips {
			groups.entry(pips).or_default().push(i);
		} else {
			plan.unknown_slots.push(i);
		}
	}
	let mut used = BTreeSet::new();
	for (pips, indices) in groups {
		let assigned = match ledger.births(pips) {
			Ok(births) if births.len() != indices.len() => return Err(OriginError::Inconsistent),
			Ok([one]) => Some(vec![*one]),
			Ok([_, _]) => {
				let slots = [layout[indices[0]], layout[indices[1]]];
				let prior = if exchangeable.contains(&pips) {
					PairPrior::CertifiedExchangeable
				} else {
					PairPrior::ExactOnly
				};
				// Class-domain separation avoids depending on raw physical
				// card traversal/order or consuming native gameplay RNG.
				let domain = (u64::from(pips.1.id()) << 8) | pips.0.index() as u64;
				let bit = splitmix64(seed ^ 0x4f5249475f504149 ^ domain) & 1 != 0;
				match resolve_pair(ledger, pips, slots, prior, bit) {
					Ok(pair) => Some(pair.to_vec()),
					Err(OriginError::Ambiguous | OriginError::Unknown) => None,
					Err(e) => return Err(e),
				}
			}
            Ok(births) if exchangeable.contains(&pips) => {
                let slots=indices.iter().map(|&i|layout[i]).collect::<Vec<_>>();
                let domain=(u64::from(pips.1.id())<<8)|pips.0.index() as u64;
                match resolve_same_origin_group(births,&slots,splitmix64(seed ^ 0x4f5249475f4d554c ^ domain)) {
                    Ok(group)=>Some(group),
                    Err(OriginError::Unknown|OriginError::Ambiguous)=>None,
                    Err(e)=>return Err(e),
                }
            }
			Ok(_) | Err(OriginError::Unknown | OriginError::Ambiguous) => None,
			Err(e) => return Err(e),
		};
		if let Some(records) = assigned {
			for (i, birth) in indices.into_iter().zip(records) {
				if !used.insert(birth) {
					return Err(OriginError::Inconsistent);
				}
				plan.records[i] = Some(birth);
			}
		} else {
			plan.unsupported.push(pips);
			plan.unknown_slots.extend(indices);
		}
	}
	plan.unknown_slots.sort_unstable();
	Ok(plan)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::card::{CardFace, HandSort, PlayingCard};
	use crate::data::{Back, Enhancement, Rank, Suit};

	fn f(s: Suit, r: Rank, enhancement: Enhancement) -> CardFace {
		CardFace {
			pips: Some((s, r)),
			enhancement,
			edition: None,
			seal: None,
			perma_bonus: 0.0,
		}
	}
	fn roster(back: Back) -> Vec<CardFace> {
		Suit::ALL
			.into_iter()
			.flat_map(|s| {
				Rank::ALL
					.into_iter()
					.filter(move |r| back != Back::Abandoned || !r.is_face())
					.map(move |r| {
						f(
							if back == Back::Checkered {
								match s {
									Suit::Clubs => Suit::Spades,
									Suit::Diamonds => Suit::Hearts,
									_ => s,
								}
							} else {
								s
							},
							r,
							Enhancement::Base,
						)
					})
			})
			.collect()
	}
	fn occurrence(appearance: CardFace) -> Occurrence {
		Occurrence {
			appearance,
			sorted: [None; 2],
		}
	}

    #[test]
    fn erratic_two_three_four_births_are_distinct_and_sort_conditioned() {
        let pips=(Suit::Spades,Rank::Ace);
        let target=f(pips.0,pips.1,Enhancement::Base);
        for n in 2..=4 {
            let mut cards=roster(Back::Red);
            let mut add=n-1;
            for face in &mut cards {if add>0 && *face!=target {*face=target;add-=1;}}
            let ledger=PublicOriginLedger::initial(Back::Erratic,&cards).unwrap();
            assert_eq!(ledger.births(pips).unwrap().len(),n);
            let mut layout=cards.iter().copied().map(occurrence).collect::<Vec<_>>();
            let slots=cards.iter().enumerate().filter_map(|(i,f)|(*f==target).then_some(i)).collect::<Vec<_>>();
            let certified=BTreeSet::from([pips]);
            let mut assignments=BTreeSet::new();
            for seed in 0..16 {
                let plan=match_births(&ledger,&layout,&certified,seed).unwrap();
                let ages=slots.iter().map(|&i|plan.records[i].unwrap().proto_age()).collect::<Vec<_>>();
                assert_eq!(ages.iter().copied().collect::<BTreeSet<_>>().len(),n);
                assignments.insert(ages);
            }
            assert!(assignments.len()>1);
            // Joint partial sort witness conditions the *distinct* records.
            layout[slots[0]].sorted=[Some(1);2];layout[slots[1]].sorted=[Some(0);2];
            for seed in 0..16 {
                let plan=match_births(&ledger,&layout,&certified,seed).unwrap();
                let a=plan.records[slots[0]].unwrap();let b=plan.records[slots[1]].unwrap();
                assert!(b.proto_age()<a.proto_age());
            }
            layout[slots[0]].sorted=[Some(0),Some(1)];layout[slots[1]].sorted=[Some(1),Some(0)];
            assert_eq!(match_births(&ledger,&layout,&certified,0),Err(OriginError::Inconsistent));
            for slot in &slots {layout[*slot].sorted=[None;2];}
            assert!(match_births(&ledger,&layout,&BTreeSet::new(),0).unwrap().unsupported.contains(&pips));
            if n>2 {
                layout[slots[0]].appearance.enhancement=Enhancement::Mult;
                let plan=match_births(&ledger,&layout,&certified,0).unwrap();
                assert!(plan.unsupported.contains(&pips));
                assert!(slots.iter().all(|&i|plan.records[i].is_none()));
            }
        }
    }

	#[test]
	fn sigmoid_pair_requires_history_prior_or_witnessed_order() {
		let mut ledger =
			PublicOriginLedger::initial(Back::Abandoned, &roster(Back::Abandoned)).unwrap();
		let pips = (Suit::Spades, Rank::Seven);
		let face = f(pips.0, pips.1, Enhancement::Base);
		ledger
			.transfer_visible(
				f(Suit::Hearts, Rank::Seven, Enhancement::Base),
				face,
				Some(face),
			)
			.unwrap();
		let slots = [occurrence(face), occurrence(face)];
		let absent = match_births(&ledger, &slots, &BTreeSet::new(), 1).unwrap();
		assert_eq!(absent.records, vec![None, None]);
		assert_eq!(absent.unsupported, vec![pips]);
		let certified = BTreeSet::from([pips]);
		let mut first = BTreeSet::new();
		for seed in 0..32 {
			let plan = match_births(&ledger, &slots, &certified, seed).unwrap();
			let a = plan.records[0].unwrap();
			let b = plan.records[1].unwrap();
			assert_ne!(a, b);
			first.insert(a);
		}
		assert_eq!(first.len(), 2);
		let sorted = [
			Occurrence {
				sorted: [Some(0), Some(0)],
				..slots[0]
			},
			Occurrence {
				sorted: [Some(1), Some(1)],
				..slots[1]
			},
		];
		let plan = match_births(&ledger, &sorted, &BTreeSet::new(), 1).unwrap();
		assert_eq!(plan.records[0].unwrap().origin(), Suit::Spades);
		assert_eq!(plan.records[1].unwrap().origin(), Suit::Hearts);
	}

	#[test]
	fn mixed_appearances_require_a_legitimate_witness_and_ignore_private_ids() {
		let pips = (Suit::Hearts, Rank::Jack);
		let base = f(pips.0, pips.1, Enhancement::Base);
		let mult = f(pips.0, pips.1, Enhancement::Mult);
		let mut a = PublicOriginLedger::initial(Back::Checkered, &roster(Back::Checkered)).unwrap();
		a.modify_pair(pips, [base, base], [base, mult], None)
			.unwrap();
		let slots = [occurrence(base), occurrence(mult)];
		// Even a caller claiming exchangeability cannot sample mixed appearance.
		let cert = BTreeSet::from([pips]);
		assert_eq!(match_births(&a, &slots, &cert, 3).unwrap().records, vec![
			None, None
		]);
		let mut b = a.clone();
		a.observe_sorted_pair(pips, [base, mult], HandSort::Rank)
			.unwrap();
		b.observe_sorted_pair(pips, [mult, base], HandSort::Rank)
			.unwrap();
		let plan = match_births(&a, &slots, &BTreeSet::new(), 3).unwrap();
		let other = match_births(&b, &slots, &BTreeSet::new(), 3).unwrap();
		assert_ne!(plan, other);
		assert_eq!(plan.records[0].unwrap().origin(), Suit::Hearts);
		assert_eq!(other.records[0].unwrap().origin(), Suit::Diamonds);
		let mut physical_base = PlayingCard::new(1, pips.0, pips.1);
		let mut physical_mult = PlayingCard::new(92, pips.0, pips.1);
		physical_mult.enhancement = Enhancement::Mult;
		physical_base.orig_suit = Suit::Diamonds;
		physical_mult.orig_suit = Suit::Hearts;
		std::mem::swap(&mut physical_base.core.id, &mut physical_mult.core.id);
		std::mem::swap(&mut physical_base.orig_suit, &mut physical_mult.orig_suit);
		let changed = [
			occurrence(CardFace::of(&physical_base)),
			occurrence(CardFace::of(&physical_mult)),
		];
		assert_eq!(
			plan,
			match_births(&a, &changed, &BTreeSet::new(), 3).unwrap()
		);
	}

	#[test]
	fn contradictory_count_fails_before_any_plan_and_unknown_is_explicit() {
		let mut ledger =
			PublicOriginLedger::initial(Back::Checkered, &roster(Back::Checkered)).unwrap();
		let face = f(Suit::Spades, Rank::Jack, Enhancement::Base);
		assert_eq!(
			match_births(&ledger, &[occurrence(face)], &BTreeSet::new(), 1),
			Err(OriginError::Inconsistent)
		);
		ledger.acquired(face);
		let stone = CardFace {
			pips: None,
			enhancement: Enhancement::Stone,
			..face
		};
		let out = match_births(
			&ledger,
			&[occurrence(face), occurrence(stone)],
			&BTreeSet::new(),
			1,
		)
		.unwrap();
		assert_eq!(out.unknown_slots, vec![0, 1]);
		assert_eq!(out.records, vec![None, None]);
	}
}
