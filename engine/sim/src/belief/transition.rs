//! Exact immediate posterior for public whole-hand rank/suit conversions.
//! Work on displayed face multisets only: nonfixed precursor counts follow
//! from the observed before/after deck change, not from hidden identities.
use std::collections::BTreeMap;
use std::sync::Arc;

use super::ties::TieGraph;
use super::*;
use crate::actions::Action;
use crate::areas::Pile;
use crate::card::CardFace;
use crate::data::{Enhancement, Spectral, Tarot};
use crate::game::{Area, Game};

const MAX_TREE_NODES: usize = 32768;
type Counts = BTreeMap<CardFace, usize>;

#[derive(Clone, Copy)]
enum Change {
	Suit(Suit),
	Rank(Rank),
}
impl Change {
	fn of(self, c: CardFace) -> CardFace {
		CardFace {
			pips: c.pips.map(|(s, r)| match self {
				Self::Suit(x) => (x, r),
				Self::Rank(x) => (s, x),
			}),
			..c
		}
	}
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Transition {
	rows: Vec<(Vec<CardFace>, TieGraph, f64)>,
	active: Vec<bool>,
	pool: Counts,
	next_order_id: u16,
}

fn counts(a: &Areas) -> Counts {
	let mut out = Counts::new();
	for c in unseen_pool(a) {
		*out.entry(CardFace::of(c)).or_default() += 1;
	}
	out
}
fn get(p: &Counts, c: &CardFace) -> usize {
	p.get(c).copied().unwrap_or(0)
}
fn changed(p: &Counts, q: &Counts, suit: bool) -> Option<Change> {
	let mut result = None;
	for (&c, &n) in q {
		if n > get(p, &c) {
			let (s, r) = c.pips?;
			let k = if suit {
				Change::Suit(s)
			} else {
				Change::Rank(r)
			};
			if result.is_some_and(|x: Change| x.of(c) != c) {
				return None;
			}
			result = Some(k);
		}
	}
	result
}
fn projected(
	p: &Counts, q: &Counts, x: &[CardFace], change: Change, hand: usize,
) -> Option<Vec<CardFace>> {
	let mut p = p.clone();
	let y = x
		.iter()
		.enumerate()
		.map(|(i, &x)| if i < hand { change.of(x) } else { x })
		.collect::<Vec<_>>();
	for (&a, &b) in x.iter().zip(&y).take(hand) {
		let n = p.get_mut(&a)?;
		*n = n.checked_sub(1)?;
		*p.entry(b).or_default() += 1;
	}
	p.retain(|_, n| *n != 0);
	(p == *q).then_some(y)
}

fn as_card(f: CardFace) -> PlayingCard {
	let (s, r) = f.pips.unwrap_or((Suit::Spades, Rank::Ace));
	let mut c = PlayingCard::new(0, s, r);
	c.enhancement = f.enhancement;
	c.core.edition = f.edition;
	c.seal = f.seal;
	c.perma_bonus = f.perma_bonus;
	c
}

/// The nominal-pips DP has already chosen the hidden slots. For a known
/// two-birth class dealt entirely into two unconstrained sorted hidden
/// slots, it treats their distinct appearances uniformly. The observed
/// sort instead fixes that pair's order. Apply its unique permutation,
/// preserving the entire draw, only when both slot predicates coincide.
/// Marked/relational, partial, contradictory or ambiguous cases stay gated.
pub(crate) fn condition_unmarked_birth_pair_order(
    ledger: &super::origin::PublicOriginLedger, e: &Evidence, pool: &mut [PlayingCard],
) {
	use super::origin::{Occurrence, OriginError};
	if e.places.iter().any(|p| p.marks.constrained()) {
		return;
	}
	let mut groups = BTreeMap::<_, Vec<usize>>::new();
	for (i, c) in pool.iter().take(e.places.len()).enumerate() {
		if let Some(pips) = CardFace::of(c).pips {
			groups.entry(pips).or_default().push(i);
		}
	}
	for (pips, slots) in groups {
		let [i, j] = slots.as_slice() else { continue };
		let (x, y) = (e.places[*i], e.places[*j]);
		if x.known_face_card != y.known_face_card
			|| x.edition != y.edition
			|| !HandSort::ALL
				.into_iter()
				.any(|sort| x.sorted[sort.index()].is_some() && y.sorted[sort.index()].is_some())
		{
			continue;
		}
		let appearances = [CardFace::of(&pool[*i]), CardFace::of(&pool[*j])];
		if appearances[0] == appearances[1] {
			continue;
		}
		let candidate = [
			Occurrence {
				appearance: appearances[0],
				sorted: x.sorted,
			},
			Occurrence {
				appearance: appearances[1],
				sorted: y.sorted,
			},
		];
		if ledger.pair_support(pips, candidate) != Err(OriginError::Inconsistent) {
			continue;
		}
		let reversed = [
			Occurrence {
				appearance: appearances[1],
				sorted: x.sorted,
			},
			Occurrence {
				appearance: appearances[0],
				sorted: y.sorted,
			},
		];
		if ledger
			.pair_support(pips, reversed)
			.is_ok_and(|pairs| pairs.len() == 1)
		{
			pool.swap(*i, *j);
		}
	}
}

/// The public sort likelihood, including the original hidden tie order.
pub(crate) fn order_graph(
	e: &Evidence, row: &[CardFace],
) -> Result<Option<TieGraph>, HiddenWorldError> {
	if e.places.iter().zip(row).any(|(place, appearance)| {
		place.origin_forbidden & (1u64 << face(&as_card(*appearance))) != 0
	}) {
		return Ok(None);
	}
	let hand = e
		.shown
		.iter()
		.copied()
		.chain(e.places.iter().zip(row).map(|(p, f)| Shown {
			sorted: p.sorted,
			face: face(&as_card(*f)),
			order_id: p.marks.order_id,
		}))
		.collect::<Vec<_>>();
	let mut graph = TieGraph::default();
	for sort in HandSort::ALL {
		let order = faces_in_order(sort);
		let mut p = hand
			.iter()
			.copied()
			.filter(|x| x.sorted[sort.index()].is_some())
			.collect::<Vec<_>>();
		p.sort_by_key(|x| x.sorted[sort.index()]);
		if !p.is_sorted_by_key(|x| order.iter().position(|&f| f == x.face)) {
			return Ok(None);
		}
		for group in p.chunk_by(|a, b| a.face == b.face) {
			if group.len() > 1 {
				let f = group[0].face;
				let exact_hidden = e.places.iter().zip(row).any(|(place, appearance)| {
					place.origin_exact & (1u64 << f) != 0
						&& face(&as_card(*appearance)) == f
						&& group.iter().any(|s| s.order_id == place.marks.order_id)
				});
				if exact_hidden || e.origin_visible_pairs & (1u64 << f) != 0 {
					if group.len()!=2 { return Ok(None); }
					continue;
				}
				if e.origin_suits & checkered_class(f) != 0 {
					if group.len() != 2 { return Ok(None); }
					continue;
				}
				// Cards that look the same are exchangeable to the player,
				// whatever their births: each order of k has odds 1/k!.
				let ids = group.iter().map(|x| x.order_id).collect::<Vec<_>>();
				if ids.contains(&0) {
					return Err(HiddenWorldError::UnsupportedTransitionTie);
				}
				graph.chain(&ids);
			}
		}
	}
	if !graph.log_probability()?.is_finite() {
		return Ok(None);
	}
	Ok(Some(graph))
}
fn next_order_id(e: &Evidence) -> Result<u16, HiddenWorldError> {
	e.places
		.iter()
		.map(|p| p.marks.order_id)
		.chain(e.shown.iter().map(|p| p.order_id))
		.max()
		.unwrap_or(0)
		.checked_add(1)
		.ok_or(HiddenWorldError::ComplexMarks)
}

fn fits(p: &Place, f: CardFace) -> bool {
	let c = as_card(f);
	p.marks.matches(&c)
		&& p.origin_forbidden & (1 << face(&c)) == 0
		&& (!p.known_face_card || is_face_card(face(&c)))
		&& p.edition.is_none_or(|x| x == f.edition.is_some())
}

struct Enumerate<'a> {
	e: &'a Evidence,
	p: &'a Counts,
	q: &'a Counts,
	change: Change,
	hand: usize,
	types: Vec<CardFace>,
	remaining: Vec<usize>,
	required: Vec<usize>,
	slots: Vec<usize>,
	sort_index: [usize; FACES],
	row: Vec<CardFace>,
	filled: Vec<bool>,
	out: BTreeMap<(Vec<CardFace>, TieGraph), f64>,
	nodes: usize,
}
impl Enumerate<'_> {
	fn walk(&mut self, at: usize, weight: f64) -> Result<(), HiddenWorldError> {
		self.nodes += 1;
		if self.nodes > MAX_TREE_NODES {
			return Err(HiddenWorldError::ComplexMarks);
		}
		let required = self.required.iter().sum::<usize>();
		if required
			> self.slots[at..]
				.iter()
				.filter(|&&slot| slot < self.hand)
				.count()
		{
			return Ok(());
		}
		if at == self.slots.len() {
			if let Some(graph) = order_graph(self.e, &self.row)?
				&& let Some(y) = projected(self.p, self.q, &self.row, self.change, self.hand)
			{
				let w = weight * graph.log_probability()?.exp();
				if w > 0.0 {
					*self.out.entry((y, graph)).or_default() += w;
				}
			}
			return Ok(());
		}

		let slot = self.slots[at];
		let place = &self.e.places[slot];
		let position = place.sorted[self.e.sort.index()];
		for i in 0..self.types.len() {
			let f = self.types[i];
			if self.remaining[i] == 0 || !fits(place, f) {
				continue;
			}
			let selected = slot < self.hand;
			let mandatory = selected && self.change.of(f) != f;
			if (mandatory && self.required[i] == 0)
				|| (!selected && self.remaining[i] <= self.required[i])
			{
				continue;
			}
			if position.is_some() && at > 0 {
				let prev = self.slots[at - 1];
				if self.e.places[prev].sorted[self.e.sort.index()].is_some()
					&& self.sort_index[face(&as_card(self.row[prev]))]
						> self.sort_index[face(&as_card(f))]
				{
					continue;
				}
			}
			let rel = place.marks.relation;
			if rel != 0
				&& self
					.e
					.places
					.iter()
					.enumerate()
					.any(|(j, p)| self.filled[j] && p.marks.relation == rel && self.row[j] != f)
			{
				continue;
			}
			let w = weight * num::float(self.remaining[i]);
			self.remaining[i] -= 1;
			if mandatory {
				self.required[i] -= 1;
			}
			self.row[slot] = f;
			self.filled[slot] = true;
			self.walk(at + 1, w)?;
			self.filled[slot] = false;
			if mandatory {
				self.required[i] += 1;
			}
			self.remaining[i] += 1;
		}
		Ok(())
	}
}
fn enumerate(
	e: &Evidence, p: &Counts, q: &Counts, change: Change, hand: usize,
) -> Result<Transition, HiddenWorldError> {
	let types = p.keys().copied().collect::<Vec<_>>();
	if types.is_empty() {
		return Err(HiddenWorldError::InfeasibleMarks);
	}
	let remaining = types.iter().map(|c| p[c]).collect::<Vec<_>>();
	let required = types
		.iter()
		.map(|c| {
			if change.of(*c) == *c {
				Ok(0)
			} else {
				p[c].checked_sub(get(q, c))
					.ok_or(HiddenWorldError::InfeasibleMarks)
			}
		})
		.collect::<Result<Vec<_>, _>>()?;
	let mut slots = (0..e.places.len()).collect::<Vec<_>>();
	slots.sort_by_key(|&i| e.places[i].sorted[e.sort.index()]);
	let mut sort_index = [0; FACES];
	for (i, f) in faces_in_order(e.sort).into_iter().enumerate() {
		sort_index[f] = i;
	}
	let mut tree = Enumerate {
		e,
		p,
		q,
		change,
		hand,
		remaining,
		required,
		slots,
		sort_index,
		row: vec![types[0]; e.places.len()],
		filled: vec![false; e.places.len()],
		types,
		out: BTreeMap::new(),
		nodes: 0,
	};
	tree.walk(0, 1.0)?;
	Transition::new(tree.out, q.clone(), next_order_id(e)?)
}
impl Transition {
	fn new(
		rows: BTreeMap<(Vec<CardFace>, TieGraph), f64>, pool: Counts, next_order_id: u16,
	) -> Result<Self, HiddenWorldError> {
		if rows.is_empty() {
			return Err(HiddenWorldError::InfeasibleMarks);
		}
		if !rows.values().sum::<f64>().is_finite() {
			return Err(HiddenWorldError::ComplexMarks);
		}
		let n = rows
			.keys()
			.next()
			.map(|(r, _)| r.len())
			.ok_or(HiddenWorldError::InfeasibleMarks)?;
		Ok(Self {
			rows: rows.into_iter().map(|((r, g), w)| (r, g, w)).collect(),
			active: vec![true; n],
			pool,
			next_order_id,
		})
	}

	fn current(
		&self, e: &Evidence, rows: &[CardFace], old: &TieGraph,
	) -> Result<Option<(Vec<CardFace>, TieGraph, f64)>, HiddenWorldError> {
		let slots = e
			.places
			.iter()
			.map(|p| usize::from(p.marks.transition_slot).checked_sub(1))
			.collect::<Option<Vec<_>>>()
			.ok_or(HiddenWorldError::UnsupportedTransitionHistory)?;
		let mut unique = slots.clone();
		unique.sort_unstable();
		unique.dedup();
		if unique
			!= self
				.active
				.iter()
				.enumerate()
				.filter(|(_, on)| **on)
				.map(|(i, _)| i)
				.collect::<Vec<_>>()
			|| slots.len() != unique.len()
			|| rows.len() != self.active.len()
			|| e.places.iter().any(|p| p.marks.unsupported)
		{
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		let row = slots
			.into_iter()
			.map(|i| rows.get(i).copied())
			.collect::<Option<Vec<_>>>()
			.ok_or(HiddenWorldError::UnsupportedTransitionHistory)?;
		if !e.places.iter().zip(&row).all(|(p, &f)| fits(p, f)) {
			return Ok(None);
		}
		let Some(now) = order_graph(e, &row)? else {
			return Ok(None);
		};
		let mut combined = old.clone();
		combined.union(&now);
		let ratio = if combined == *old {
			1.0
		} else {
			combined.ratio_to(old)?
		};
		if ratio == 0.0 {
			return Ok(None);
		}
		Ok(Some((row, combined, ratio)))
	}

	fn candidates(
		&self, e: &Evidence, pool: &[PlayingCard],
	) -> Result<Vec<(Vec<CardFace>, TieGraph, f64)>, HiddenWorldError> {
		let p = pool.iter().fold(Counts::new(), |mut p, c| {
			*p.entry(CardFace::of(c)).or_default() += 1;
			p
		});
		if p != self.pool {
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		let mut out = Vec::new();
		for (rows, graph, w) in &self.rows {
			if let Some((row, new, ratio)) = self.current(e, rows, graph)? {
				let mut left = p.clone();
				if row.iter().all(|c| {
					left.get_mut(c).is_some_and(|n| {
						if *n > 0 {
							*n -= 1;
							true
						} else {
							false
						}
					})
				}) {
					out.push((row, new, *w * ratio));
				}
			}
		}
		if out.is_empty() {
			return Err(HiddenWorldError::UnsupportedRelation);
		}
		Ok(out)
	}

	pub(crate) fn deal(
		&self, e: &Evidence, pool: &mut [PlayingCard], rng: &mut Xorshift,
	) -> Result<TieGraph, HiddenWorldError> {
		let rows = self.candidates(e, pool)?;
		let total = rows.iter().map(|(_, _, w)| w).sum();
		let (row, graph) = draw(rng, total, rows.into_iter().map(|(r, g, w)| ((r, g), w)));
		let mut used = vec![false; pool.len()];
		let mut dealt = Vec::with_capacity(pool.len());
		for f in row {
			let i = pool
				.iter()
				.enumerate()
				.position(|(i, c)| !used[i] && CardFace::of(c) == f)
				.ok_or(HiddenWorldError::InfeasibleMarks)?;
			used[i] = true;
			dealt.push(pool[i]);
		}
		dealt.extend(
			pool.iter()
				.enumerate()
				.filter(|(i, _)| !used[*i])
				.map(|(_, c)| *c),
		);
		pool.copy_from_slice(&dealt);
		Ok(graph)
	}

	pub(crate) fn marginals(
		&self, e: &Evidence, pool: &[PlayingCard],
	) -> Result<(Vec<FaceProbs>, FaceProbs), HiddenWorldError> {
		let rows = self.candidates(e, pool)?;
		let total: f64 = rows.iter().map(|(_, _, w)| w).sum();
		let mut hand = vec![[0.0; FACES]; e.places.len()];
		let mut next = [0.0; FACES];
		let mut all = [0.0; FACES];
		for c in pool {
			all[face(c)] += 1.0;
		}
		for (row, _, w) in rows {
			let mut left = all;
			for (i, f) in row.into_iter().enumerate() {
				let f = face(&as_card(f));
				hand[i][f] += w / total;
				left[f] -= 1.0;
			}
			if pool.len() > e.places.len() {
				for (x, n) in next.iter_mut().zip(left) {
					*x += n * w / (total * num::float(pool.len() - e.places.len()));
				}
			}
		}
		Ok((hand, next))
	}
}

impl Transition {
	fn condition(&mut self, e: &Evidence, p: &Counts) -> Result<(), HiddenWorldError> {
		if *p != self.pool {
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		let mut out = Vec::new();
		let rows = std::mem::take(&mut self.rows);
		for (row, graph, w) in rows {
			if let Some((_, new, ratio)) = self.current(e, &row, &graph)? {
				out.push((row, new, w * ratio));
			}
		}
		self.rows = out;
		self.normalize()
	}

	fn normalize(&mut self) -> Result<(), HiddenWorldError> {
		let total: f64 = self.rows.iter().map(|(_, _, w)| w).sum();
		if total <= 0.0 || !total.is_finite() {
			return Err(HiddenWorldError::InfeasibleMarks);
		}
		for (_, _, w) in &mut self.rows {
			*w /= total;
		}
		Ok(())
	}

	fn subtract(&mut self, f: CardFace) -> Result<(), HiddenWorldError> {
		let n = self
			.pool
			.get_mut(&f)
			.ok_or(HiddenWorldError::InfeasibleMarks)?;
		*n = n.checked_sub(1).ok_or(HiddenWorldError::InfeasibleMarks)?;
		self.pool.retain(|_, n| *n != 0);
		Ok(())
	}

	fn left(&self, row: &[CardFace]) -> Result<Counts, HiddenWorldError> {
		let mut p = self.pool.clone();
		for (&f, on) in row.iter().zip(&self.active) {
			if *on {
				let n = p.get_mut(&f).ok_or(HiddenWorldError::InfeasibleMarks)?;
				*n = n.checked_sub(1).ok_or(HiddenWorldError::InfeasibleMarks)?;
			}
		}
		Ok(p)
	}

	/// A draw from the unseen deck: known face is a public reveal, None is
	/// a face-down draw. The Mark supplies the public face predicate.
	fn draw_member(
		&mut self, visible: Option<CardFace>, marked: bool,
	) -> Result<u8, HiddenWorldError> {
		let mut rows = Vec::new();
		let mut nodes = 0;
		for (row, graph, w) in &self.rows {
			let p = self.left(row)?;
			let n: usize = p.values().sum();
			if n == 0 {
				return Err(HiddenWorldError::InfeasibleMarks);
			}
			if let Some(f) = visible {
				let count = get(&p, &f);
				if count > 0 {
					rows.push((
						row.clone(),
						graph.clone(),
						w * num::float(count) / num::float(n),
					));
				}
			} else {
				for (f, nf) in p {
					if nf == 0 || marked && !f.pips.is_some_and(|(_, r)| r.is_face()) {
						continue;
					}
					nodes += 1;
					if nodes > MAX_TREE_NODES {
						return Err(HiddenWorldError::ComplexMarks);
					}
					let mut x = row.clone();
					x.push(f);
					rows.push((x, graph.clone(), w * num::float(nf) / num::float(n)));
				}
			}
		}
		self.rows = rows;
		if let Some(f) = visible {
			self.subtract(f)?;
		} else {
			self.active.push(true);
		}
		self.normalize()?;
		if visible.is_some() {
			Ok(0)
		} else {
			u8::try_from(self.active.len()).map_err(|_| HiddenWorldError::ComplexMarks)
		}
	}

	fn retire(&mut self, id: u8, visible: Option<CardFace>) -> Result<(), HiddenWorldError> {
		let i = usize::from(id)
			.checked_sub(1)
			.ok_or(HiddenWorldError::UnsupportedTransitionHistory)?;
		if self.active.get(i) != Some(&true) {
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		self.active[i] = false;
		let placeholder = CardFace::of(&PlayingCard::new(0, Suit::Spades, Rank::Ace));
		let mut out = BTreeMap::new();
		for (row, graph, w) in self.rows.drain(..) {
			if visible.is_none_or(|f| f == row[i]) {
				let mut x = row;
				x[i] = placeholder;
				*out.entry((x, graph)).or_default() += w;
			}
		}
		self.rows = out.into_iter().map(|((r, g), w)| (r, g, w)).collect();
		if let Some(f) = visible {
			self.subtract(f)?;
		}
		self.normalize()
	}

	fn allocate_order_id(&mut self) -> Result<u16, HiddenWorldError> {
		let id = self.next_order_id;
		self.next_order_id = id.checked_add(1).ok_or(HiddenWorldError::ComplexMarks)?;
		Ok(id)
	}

	fn add_known(&mut self, f: CardFace, member: bool) -> Result<u8, HiddenWorldError> {
		*self.pool.entry(f).or_default() += 1;
		if !member {
			return Ok(0);
		}
		for (row, ..) in &mut self.rows {
			row.push(f);
		}
		self.active.push(true);
		u8::try_from(self.active.len()).map_err(|_| HiddenWorldError::ComplexMarks)
	}
}

/// With no concealed card left there is nothing a tracked transition or an
/// anchor of a departed card could say; a tracker that gave up on earlier
/// concealed cards must not outlive them.
pub(crate) fn retire_settled(a: &mut Areas) {
	if !a.hand.cards.iter().any(|c| c.core.face_down) && !a.discard.iter().any(|c| c.wheel_flipped) {
		a.hidden_transition = None;
		a.hidden_sort_anchors.clear();
	}
}

/// The public hand/deck evidence immediately before taking a card from a pile.
/// Conditions existing weighted worlds before any automatic sort replaces it.
pub(crate) fn before_draw(a: &mut Areas) {
	let Some(state) = a.hidden_transition.take() else {
		return;
	};
	let t = match state {
		Ok(t) => t,
		Err(e) => {
			a.hidden_transition = Some(Err(e));
			return;
		}
	};
	let mut t = t;
	let e = Evidence::of(a);
	let p = counts(a);
	a.hidden_transition = Some(Arc::make_mut(&mut t).condition(&e, &p).map(|()| t));
}

/// Carry tracked public membership through an observed move or draw. A raw
/// face is read only when the destination actually reveals that appearance.
pub(crate) fn moved(
	a: &mut Areas, from: Pile, to: Pile, c: &mut PlayingCard, stay: bool, marked: bool,
) {
	let Some(state) = a.hidden_transition.take() else {
		return;
	};
	let t = match state {
		Ok(t) => t,
		Err(e) => {
			a.hidden_transition = Some(Err(e));
			return;
		}
	};
	let mut owner = t;
	let t = Arc::make_mut(&mut owner);
	let id = c.hidden_marks.transition_slot;
	let source_unseen = match from {
		Pile::Deck => true,
		Pile::Hand => c.core.face_down,
		Pile::Discard => c.wheel_flipped,
		Pile::Play => false,
	};
	let dest_unseen = match to {
		Pile::Deck => true,
		Pile::Hand => stay,
		Pile::Discard => c.wheel_flipped,
		Pile::Play => false,
	};
	let result = (|| -> Result<(), HiddenWorldError> {
		if (to == Pile::Play && stay) || (from == Pile::Play && c.core.face_down) {
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		if from == Pile::Deck && to != Pile::Deck {
			let visible = (!dest_unseen).then(|| CardFace::of(c));
			let new = t.draw_member(visible, marked && to == Pile::Hand)?;
			if new != 0 {
				c.hidden_marks = HiddenSlotMarks::fresh();
				c.hidden_marks.transition_slot = new;
			}
			c.hidden_marks.order_id = t.allocate_order_id()?;
			return Ok(());
		}
		if id != 0 {
			if to == Pile::Deck || !dest_unseen {
				t.retire(id, (!dest_unseen).then(|| CardFace::of(c)))?;
			}
			return Ok(());
		}
		if source_unseen && from != Pile::Deck {
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		if !source_unseen && dest_unseen {
			let f = CardFace::of(c);
			let new = t.add_known(f, to != Pile::Deck)?;
			if new != 0 {
				let id = c.hidden_marks.order_id;
				c.hidden_marks = HiddenSlotMarks::from_shown(c);
				c.hidden_marks.transition_slot = new;
				c.hidden_marks.order_id = if id == 0 { t.allocate_order_id()? } else { id };
			}
		}
		Ok(())
	})();
	a.hidden_transition = match result {
		Err(e) => Some(Err(e)),
		Ok(()) if t.active.iter().any(|&on| on) => Some(Ok(owner)),
		Ok(()) => None,
	};
}

#[derive(Clone, Copy)]
struct Single {
	hand_slot: usize,
	hidden_slot: usize,
	old: Place,
	can_noop: bool,
}
pub(crate) struct Capture {
	p: Counts,
	e: Evidence,
	old: Option<Arc<Transition>>,
	suit: bool,
	hand: usize,
	single: Option<Single>,
	next_order_id: u16,
}
fn use_kind(g: &Game, a: Action) -> Option<(Kind, crate::card::CardMask)> {
	let (area, i, targets) = match a {
		Action::UseConsumable { index, targets } => (Area::Consumables, index, targets),
		Action::BuyAndUse { index, targets } => (Area::ShopJokers, index, targets),
		Action::PickPackCard { index, targets } => (Area::PackCards, index, targets),
		_ => return None,
	};
	Some((
		g.areas.card_at(area, usize::from(i)).as_card()?.kind,
		targets,
	))
}
fn single_transform(k: Kind) -> bool {
	matches!(
		k,
		Kind::Tarot(
			Tarot::Magician
				| Tarot::Empress
				| Tarot::Heirophant
				| Tarot::Lovers
				| Tarot::Chariot
				| Tarot::Justice
				| Tarot::Devil
				| Tarot::Tower
				| Tarot::Star
				| Tarot::Moon
				| Tarot::Sun
				| Tarot::World
				| Tarot::Strength
		) | Kind::Spectral(
			Spectral::Talisman
				| Spectral::DejaVu
				| Spectral::Trance
				| Spectral::Medium
				| Spectral::Aura
		)
	)
}
pub(crate) fn before(g: &Game, a: Action) -> Option<Capture> {
	let (k, targets) = use_kind(g, a)?;
	let e = Evidence::of(&g.areas);
	let single = if single_transform(k) && targets.len() == 1 {
		let hand_slot = targets.indices().next()?;
		let card = g.areas.hand.cards.get(hand_slot)?;
		if !card.core.face_down {
			return None;
		}
		let hidden_slot = g.areas.hand.cards[..hand_slot]
			.iter()
			.filter(|x| x.core.face_down)
			.count();
		Some(Single {
			hand_slot,
			hidden_slot,
			old: e.places[hidden_slot],
			can_noop: !matches!(
				k,
				Kind::Tarot(Tarot::Strength) | Kind::Spectral(Spectral::Aura)
			),
		})
	} else {
		None
	};
	let suit = match k {
		Kind::Spectral(Spectral::Sigil) => true,
		Kind::Spectral(Spectral::Ouija) => false,
		_ if single.is_some() => false,
		_ => return None,
	};
	let hand = g
		.areas
		.hand
		.cards
		.iter()
		.filter(|x| x.core.face_down)
		.count();
	if hand == 0 {
		return None;
	}
	Some(Capture {
		p: counts(&g.areas),
		e,
		old: g
			.areas
			.hidden_transition
			.as_ref()
			.and_then(|t| t.as_ref().ok())
			.cloned(),
		suit,
		hand,
		single,
		next_order_id: u16::try_from(g.areas.hand.cards.len() + g.areas.discard.len() + 1).ok()?,
	})
}

/// One targeted hidden appearance can be identified from two public counts
/// without ever inspecting the actual concealed face at that slot.
fn single_delta(p: &Counts, q: &Counts) -> Option<(CardFace, CardFace)> {
	let removed = p
		.iter()
		.filter_map(|(&f, &n)| (n > get(q, &f)).then(|| (f, n - get(q, &f))))
		.collect::<Vec<_>>();
	let added = q
		.iter()
		.filter_map(|(&f, &n)| (n > get(p, &f)).then(|| (f, n - get(p, &f))))
		.collect::<Vec<_>>();
	if let ([(a, 1)], [(b, 1)]) = (&removed[..], &added[..]) {
		Some((*a, *b))
	} else {
		None
	}
}
fn install_transition(g: &mut Game, result: Result<Transition, HiddenWorldError>) {
	let success = result.is_ok();
	g.areas.hidden_transition = Some(result.map(Arc::new));
	for (i, card) in g
		.areas
		.hand
		.cards
		.iter_mut()
		.filter(|x| x.core.face_down)
		.chain(g.areas.discard.iter_mut().filter(|x| x.wheel_flipped))
		.enumerate()
	{
		card.hidden_marks.unsupported = !success;
		card.hidden_marks.transition_slot = u8::try_from(i + 1).unwrap_or(0);
	}
}
fn after_single(g: &mut Game, c: Capture, one: Single) {
	let q = counts(&g.areas);
	let delta = single_delta(&c.p, &q);
	let Some(target) = g
		.areas
		.hand
		.cards
		.get(one.hand_slot)
		.filter(|x| x.core.face_down)
	else {
		if g.areas.hidden_transition.is_some() {
			g.areas.hidden_transition = Some(Err(HiddenWorldError::UnsupportedTransitionHistory));
		}
		return;
	};
	let mut post = target.hidden_marks;
	post.unsupported = false;
	if let Some(old) = &c.old {
		let result = (|| -> Result<Transition, HiddenWorldError> {
			if old.pool != c.p || q != c.p && delta.is_none() || q == c.p && !one.can_noop {
				return Err(HiddenWorldError::UnsupportedTransitionHistory);
			}
			let mut rows = BTreeMap::new();
			for (row, graph, w) in &old.rows {
				if let Some((mut row, new, ratio)) = old.current(&c.e, row, graph)? {
					let f = row[one.hidden_slot];
					if let Some((a, b)) = delta {
						if f != a {
							continue;
						}
						if !post.matches(&as_card(b)) {
							return Err(HiddenWorldError::InfeasibleMarks);
						}
						if b.pips.is_none() || a.pips.is_none() {
							return Err(HiddenWorldError::UnsupportedTransitionStone);
						}
						row[one.hidden_slot] = b;
					} else if !post.matches(&as_card(f)) {
						continue;
					}
					*rows.entry((row, new)).or_default() += *w * ratio;
				}
			}
			Transition::new(rows, q.clone(), old.next_order_id)
		})();
		if let Some((a, b)) = delta {
			let card = &mut g.areas.hand.cards[one.hand_slot];
			if result.is_ok() {
				let id = card.hidden_marks.order_id;
				card.hidden_marks = HiddenSlotMarks::from_shown(&as_card(b));
				card.hidden_marks.order_id = id;
				if a.pips == b.pips {
					card.sort_places = one.old.sorted;
				}
			}
		}
		install_transition(g, result);
		return;
	}
	if g.areas.hidden_transition.is_some() {
		return;
	}
	if let Some((a, b)) = delta {
		if !fits(&one.old, a) || !post.matches(&as_card(b)) {
			g.areas.hand.cards[one.hand_slot].hidden_marks.unsupported = true;
			return;
		}
		let mut known = HiddenSlotMarks::from_shown(&as_card(b));
		known.history_known = one.old.marks.history_known;
		let same_pips = a.pips == b.pips && a.pips.is_some();
		if !same_pips && a.pips.is_some() && b.pips.is_some() {
			crate::belief::remember_sort_anchor(&mut g.areas, one.old.sorted, a);
		}
		known.unsupported = one.old.marks.unsupported || a.pips.is_none() || b.pips.is_none();
		let card = &mut g.areas.hand.cards[one.hand_slot];
		if same_pips {
			card.sort_places = one.old.sorted;
		}
		card.hidden_marks = known;
		if one.old.marks.relation != 0
			&& a.pips.is_some()
			&& !one.old.marks.unsupported
			&& !g.areas.hand.cards.iter().chain(&g.areas.discard).any(|x| {
				x.hidden_marks.relation == one.old.marks.relation && x.hidden_marks.unsupported
			}) {
			// Every other member of the witnessed equality group had the
			// removed public appearance. The selected member is now independent.
			for x in g
				.areas
				.hand
				.cards
				.iter_mut()
				.chain(&mut g.areas.discard)
				.filter(|x| x.hidden_marks.relation == one.old.marks.relation)
			{
				let history = x.hidden_marks.history_known;
				let unsupported = x.hidden_marks.unsupported;
				x.hidden_marks = HiddenSlotMarks::from_shown(&as_card(a));
				x.hidden_marks.history_known = history;
				x.hidden_marks.unsupported = unsupported;
			}
		}
	} else if c.p == q
		&& one.can_noop
		&& (!c.p.keys().any(|f| f.pips.is_none())
			|| one.old.known_face_card
			|| one
				.old
				.marks
				.enhancement
				.is_some_and(|e| e != crate::data::Enhancement::Stone))
		&& !one.old.marks.unsupported
	{
		// A single card's public appearance did not change. Its previous
		// sort and equality relation still hold, as does the public new mark.
		let card = &mut g.areas.hand.cards[one.hand_slot];
		card.sort_places = one.old.sorted;
		card.hidden_marks.unsupported = false;
		card.hidden_marks.relation = one.old.marks.relation;
	} else {
		g.areas.hand.cards[one.hand_slot].hidden_marks.unsupported = true;
	}
}
pub(crate) fn after(g: &mut Game, a: Action, prior: Option<Capture>) {
	let Some(c) = prior else {
		if g.areas.hidden_transition.is_none() {
			return;
		}
		let active = g
			.areas
			.hand
			.cards
			.iter()
			.filter(|x| x.core.face_down)
			.chain(g.areas.discard.iter().filter(|x| x.wheel_flipped))
			.any(|x| x.hidden_marks.transition_slot != 0);
		if !active {
			g.areas.hidden_transition = None;
			return;
		}
		if matches!(
			a,
			Action::MoveHand { .. }
				| Action::SortHand(_)
				| Action::Play(_)
				| Action::Discard(_)
				| Action::MoveJoker { .. }
		) {
			// Every modeled draw/move updated the public count. Condition final
			// sort evidence before the next action can modify it.
			before_draw(&mut g.areas);
		} else {
			g.areas.hidden_transition = Some(Err(HiddenWorldError::UnsupportedTransitionHistory));
		}
		if g.areas
			.hidden_transition
			.as_ref()
			.is_some_and(Result::is_err)
		{
			for card in g.areas.hand.cards.iter_mut().chain(&mut g.areas.discard) {
				if card.hidden_marks.transition_slot != 0 {
					card.hidden_marks.unsupported = true;
				}
			}
		}
		return;
	};

	if let Some(one) = c.single {
		after_single(g, c, one);
		return;
	}
	let q = counts(&g.areas);
	let shown_change = g
		.areas
		.hand
		.cards
		.iter()
		.find(|x| !x.core.face_down && !x.is_stone())
		.map(|x| {
			if c.suit {
				Change::Suit(x.suit)
			} else {
				Change::Rank(x.rank)
			}
		});
	let change = shown_change.or_else(|| changed(&c.p, &q, c.suit));
	let changes = if let Some(x) = change {
		vec![x]
	} else if c.suit {
		Suit::ALL.into_iter().map(Change::Suit).collect()
	} else {
		Rank::ALL.into_iter().map(Change::Rank).collect()
	};
	let n = g
		.areas
		.hand
		.cards
		.iter()
		.filter(|x| x.core.face_down)
		.count();
	let result = (|| -> Result<Transition, HiddenWorldError> {
		if c.p.keys().any(|f| f.pips.is_none()) {
			return Err(HiddenWorldError::UnsupportedTransitionStone);
		}
		if c.e.places.len() > usize::from(u8::MAX) {
			return Err(HiddenWorldError::ComplexMarks);
		}
		if c.hand != n
			|| c.e.places.len() != n + g.areas.discard.iter().filter(|x| x.wheel_flipped).count()
			|| c.e
				.places
				.iter()
				.any(|p| !p.marks.history_known || p.marks.unsupported)
		{
			return Err(HiddenWorldError::UnsupportedTransitionHistory);
		}
		let mut out = BTreeMap::new();
		for change in changes {
			if let Some(old) = &c.old {
				if old.pool != c.p {
					return Err(HiddenWorldError::UnsupportedTransitionHistory);
				}
				for (row, graph, w) in &old.rows {
					if let Some((row, new, ratio)) = old.current(&c.e, row, graph)?
						&& let Some(y) = projected(&c.p, &q, &row, change, c.hand)
					{
						*out.entry((y, new)).or_default() += *w * ratio;
					}
				}
			} else {
				match enumerate(&c.e, &c.p, &q, change, c.hand) {
					Ok(t) => {
						for (y, graph, w) in t.rows {
							*out.entry((y, graph)).or_default() += w;
						}
					}
					Err(HiddenWorldError::InfeasibleMarks) => {}
					Err(other) => return Err(other),
				}
			}
		}
		Transition::new(
			out,
			q.clone(),
			c.old.as_ref().map_or(c.next_order_id, |t| t.next_order_id),
		)
	})();
	let success = result.is_ok();
	if success && c.old.is_none() {
		let h = g.areas.hand.cards.len();
		for (i, card) in g.areas.hand.cards.iter_mut().enumerate() {
			card.hidden_marks.order_id = u16::try_from(i + 1).unwrap_or(0);
		}
		for (i, card) in g.areas.discard.iter_mut().enumerate() {
			card.hidden_marks.order_id = u16::try_from(h + i + 1).unwrap_or(0);
		}
	}
	g.areas.hidden_transition = Some(result.map(Arc::new));
	for (i, card) in g
		.areas
		.hand
		.cards
		.iter_mut()
		.filter(|c| c.core.face_down)
		.enumerate()
	{
		let m = &mut card.hidden_marks;
		m.unsupported = !success;
		m.transition_slot = u8::try_from(i + 1).unwrap_or(0);
		// Derive marks only from public posterior/output, never actual hidden T.
		match (c.suit, change) {
			(true, Some(Change::Suit(s))) => m.suit = Some(s),
			(false, Some(Change::Rank(r))) => m.ranks = 1 << r.index(),
			(true, _) => m.suit = None,
			(false, _) => {
				m.ranks = 0;
				card.known_face_card = false;
			}
		}
	}
	for (i, card) in g
		.areas
		.discard
		.iter_mut()
		.filter(|c| c.wheel_flipped)
		.enumerate()
	{
		let m = &mut card.hidden_marks;
		m.unsupported = !success;
		m.transition_slot = u8::try_from(n + i + 1).unwrap_or(0);
	}
}

/// UI tie uncertainty is a public exchangeability model, not the actual
/// simulator node counter. Only cloned worlds get these latent keys.
pub(crate) struct KeyPlan {
	seed: u64,
	keys: Vec<f64>,
	births: Vec<Option<super::origin::Birth>>,
}
pub(crate) fn key_plan(
	a: &Areas, graph: &TieGraph, seed: u64, buffered: usize,
) -> Result<KeyPlan, HiddenWorldError> {
	let tracked = a.hidden_transition.is_some();
	let deck = a
		.deck
		.len()
		.checked_sub(buffered)
		.ok_or(HiddenWorldError::InfeasibleMarks)?;
	// Match the complete candidate layout before mutating any physical
    // slots. A hidden slot's candidate is the conditionally dealt card,
    // never that slot's real hidden physical identity.
    use super::origin::Occurrence;
    let mut candidates = a.deck[..buffered].iter();
    let mut layout = a.deck[buffered..].iter().map(|c| Occurrence { appearance: CardFace::of(c), sorted: [None;2] }).collect::<Vec<_>>();
    for c in &a.hand.cards {
        let proposed = if c.core.face_down { candidates.next().ok_or(HiddenWorldError::InfeasibleMarks)? } else { c };
        layout.push(Occurrence { appearance: CardFace::of(proposed), sorted: c.sort_places });
    }
    layout.extend(a.play.iter().map(|c| Occurrence { appearance: CardFace::of(c), sorted: [None;2] }));
    for c in &a.discard {
        let proposed = if c.wheel_flipped { candidates.next().ok_or(HiddenWorldError::InfeasibleMarks)? } else { c };
        layout.push(Occurrence { appearance: CardFace::of(proposed), sorted: [None;2] });
    }
    if candidates.next().is_some() || layout.len() != a.playing_card_count()-buffered { return Err(HiddenWorldError::InfeasibleMarks); }
    let mut certified=a.origin_exchangeable.clone();
    // The determinizer itself makes a fresh uniform permutation of an
    // entirely unseen deck after assigning distinct creation labels. If two
    // known births have identical public appearances and an unanimously
    // witnessed play mark, their assignment to two indistinguishable deck
    // slots is a genuine symmetry even before another SELECT_BLIND.
    if buffered == 0 { certified.extend(whole_deck_exchangeable_pairs(a)); }
    if !a.hidden_sort_anchors.is_empty() || a.hand.cards.iter().chain(&a.discard).any(|c|c.hidden_marks.relation!=0 || c.hidden_marks.transition_slot!=0 || c.hidden_marks.unsupported) {
        // The multi-copy prior does not yet retain older hidden anchors or
        // relation-specific constraints. Do not silently drop those edges.
        certified.retain(|p|a.public_origins.births(*p).is_ok_and(|b|b.len()==2));
    }
    let births = super::origin_assignment::match_births(&a.public_origins,&layout,&certified,seed)
        .map_err(|_| HiddenWorldError::UnsupportedTransitionTie)?.records;
    let h = a.hand.cards.len();
    let id = |i: usize, c: &PlayingCard| {
		if tracked {
			c.hidden_marks.order_id
		} else {
			u16::try_from(i + 1).unwrap_or(0)
		}
	};
	let slots = std::iter::repeat_n(0u16, deck)
		.chain(a.hand.cards.iter().enumerate().map(|(i, c)| id(i, c)))
		.chain(
			a.play
				.iter()
				.map(|c| if tracked { c.hidden_marks.order_id } else { 0 }),
		)
		.chain(a.discard.iter().enumerate().map(|(i, c)| id(h + i, c)))
		.collect::<Vec<_>>();
	let ids = slots
		.iter()
		.copied()
		.filter(|&id| id != 0)
		.collect::<Vec<_>>();
	let mut unique = ids.clone();
	unique.sort_unstable();
	unique.dedup();
	if unique.len() != ids.len() {
		return Err(HiddenWorldError::UnsupportedTransitionHistory);
	}
	// The cards without a certified birth keep every order the player saw
	// them in. The graph has those edges for the classes it weighs already.
	let mut graph = graph.clone();
	for sort in HandSort::ALL {
		let mut seen = BTreeMap::<_, Vec<(u8, u16)>>::new();
		for (i, c) in a.hand.cards.iter().enumerate() {
			let at = deck + i;
			if let (None, Some(place)) = (&births[at], c.sort_places[sort.index()]) {
				seen.entry(layout[at].appearance.pips).or_default().push((place, slots[at]));
			}
		}
		for mut group in seen.into_values().filter(|g| g.len() > 1) {
			group.sort_unstable();
			let ids = group.into_iter().map(|(_, id)| id).collect::<Vec<_>>();
			if ids.contains(&0) {
				return Err(HiddenWorldError::UnsupportedTransitionTie);
			}
			graph.chain(&ids);
		}
	}
	let mut rng = Xorshift::new(splitmix64(seed ^ 0x55495f4b455953));
	if graph.is_empty() {
		return Ok(KeyPlan {
			seed,
			keys: (0..slots.len()).map(|_| rng.unit()).collect(),
			births,
		});
	}
	let (public, mut other) = graph.sample_keys(&ids, slots.len() - ids.len(), &mut rng)?;
	let keys = slots
		.into_iter()
		.map(|id| {
			if id == 0 {
				other.pop()
			} else {
				public.get(&id).copied()
			}
		})
		.collect::<Option<Vec<_>>>()
		.ok_or(HiddenWorldError::InfeasibleMarks)?;
	Ok(KeyPlan { seed, keys, births })
}
impl KeyPlan {
	pub(crate) fn apply(self, a: &mut Areas) {
		debug_assert_eq!(self.keys.len(), a.playing_card_count());
        // A newly supported multi-copy nominal class retains its previously
        // defined public-world uniform RNG labels. Distinct births constrain
        // UI ordering without changing the paired world's shuffle coupling.
        let canonical_multi=a.playing_cards().filter_map(|c| {
            let p=(c.suit,c.rank);
            (!c.is_stone() && a.public_origins.births(p).is_ok_and(|b|b.len()>2)).then_some(p)
        }).collect::<std::collections::BTreeSet<_>>();
		for (i, ((c, key), birth)) in a.playing_cards_mut().zip(self.keys).zip(self.births).enumerate() {
            c.hypothetical_ui_key = Some(key);
            c.hypothetical_origin_valid = false;
            c.hypothetical_birth_order = None;
            // Canonical root labels remain distinct even if a public class
            // has no exact birth association. Uniform RNG only, never UI.
            c.hypothetical_rng_order = Some((1u64<<32) | i as u64);
            c.orig_suit = c.suit;
            if let Some(birth) = birth {
                c.orig_suit = birth.origin();
                c.hypothetical_ui_key = Some(birth.ui_key());
                c.hypothetical_origin_valid = true;
                c.hypothetical_birth_order = Some(u32::from(birth.proto_age()));
                if !canonical_multi.contains(&(c.suit,c.rank)) {
                    c.hypothetical_rng_order = c.hypothetical_birth_order.map(u64::from);
                }
            }
        }
		a.hypothetical_ui_seed = Some(self.seed);
		begin_hypothetical_births(a);
		a.hypothetical_sort_error = false;
        a.hypothetical_approx_rng_used = false;
        a.hypothetical_approx_ui_sort_used = false;
	}
}

// Four low bits certify same-origin suits; the next 26 certify the
// untouched, indistinguishable Checkered pairs by displayed face.
pub(crate) const CHECKERED_CLASSES: u32 = ((1u32 << 26) - 1) << 4;
pub(crate) fn checkered_class(f: usize) -> u32 {
	if f < 26 { 1u32 << (f + 4) } else { 0 }
}
pub(crate) fn public_origin_mask(a: &Areas) -> u32 {
	let mask = a.known_origin_suits;
	if mask & CHECKERED_CLASSES == 0 { return mask; }
	let mut counts = [0u8; 26];
	let mut valid = mask;
	for c in a.playing_cards() {
		let f = face(c);
		if mask & checkered_class(f) != 0 {
			counts[f] = counts[f].saturating_add(1);
			if c.enhancement != Enhancement::Base || c.core.edition.is_some()
				|| c.seal.is_some() || c.perma_bonus != 0.0 {
				valid &= !checkered_class(f);
			}
		}
	}
	for (f, count) in counts.into_iter().enumerate() {
		if count != 2 { valid &= !checkered_class(f); }
	}
	valid
}
pub(crate) fn refresh_checkered_classes(a: &mut Areas) {
	// Only the public inventory certificate changes. An already sampled
	// card's latent origin and age remain its physical properties after
	// enhancement, sale/destruction of another copy, or other transformations.
	a.known_origin_suits = public_origin_mask(a);
}

/// Adding an actually owned new card invalidates the pristine pair of its
/// visible pips. Generating an unowned offer is not an acquisition; a Stone's
/// concealed original pips must never affect public origin certificates.
pub(crate) fn forget_new_origin(a: &mut Areas, c: &PlayingCard) {
	if !c.is_stone() {
		a.known_origin_suits &= !checkered_class(face(c));
		a.public_origins.acquired(CardFace::of(c));
		a.origin_exchangeable.remove(&(c.suit,c.rank));
	}
}

/// A visible acquired card has an explicit fresh-birth witness from its
/// generation event. Other acquisitions retain fail-closed invalidation.
pub(crate) fn acquire_witnessed_origin(
	a: &mut Areas, c: &PlayingCard, witness: Option<super::origin::Birth>,
) {
	let Some(birth) = witness else {
		forget_new_origin(a, c);
		return;
	};
	if c.is_stone() || c.core.face_down {
		forget_new_origin(a, c);
		return;
	}
	let pips = (c.suit, c.rank);
	let census = origin_census(a);
	let before = census.get(&pips).map(Vec::as_slice).unwrap_or_default();
	if a.public_origins
		.acquired_witnessed(CardFace::of(c), birth, before)
		.is_err()
	{
		forget_new_origin(a, c);
	} else {
		a.known_origin_suits &= !checkered_class(face(c));
		a.origin_exchangeable.remove(&pips);
	}
}

/// A fresh card created directly into ownership (Familiar, Grim,
/// Incantation, Certificate) is witnessed at generation, not later pickup.
/// The shown face is sufficient; never read native birth IDs or hidden pips.
pub(crate) fn acquire_generated_origin(a: &mut Areas, c: &PlayingCard) {
	let appearance = (!c.core.face_down && !c.is_stone()).then(|| CardFace::of(c));
	let witness = a.public_origins.witness_creation(appearance);
	acquire_witnessed_origin(a, c, witness);
}

/// Anchor future simulated creations below every existing sampled lineage.
/// The current counter is used only as a zero for future world-local deltas;
/// no root card's hidden physical ID is read.
pub(crate) fn begin_hypothetical_births(a: &mut Areas) {
	a.hypothetical_birth_anchor = Some((a.last_id, birth_floor(a)));
}
/// The lowest tie key of the cards that exist, owned or on offer: a card
/// made later sorts below it.
pub(crate) fn birth_floor(a: &Areas) -> f64 {
	let offers = a.shop_jokers.iter().chain(&a.pack_cards).filter_map(|c| match c {
		crate::card::AnyCard::Playing(c) => Some(c),
		crate::card::AnyCard::Card(_) => None,
	});
	a.playing_cards().chain(offers).filter_map(|c| c.hypothetical_ui_key)
		.min_by(f64::total_cmp).unwrap_or(0.0)
}
pub(crate) fn hypothetical_birth_key(a: &Areas, id: u32) -> Option<f64> {
	let (anchor, floor) = a.hypothetical_birth_anchor?;
	let delta = id.checked_sub(anchor)?;
	(delta != 0).then(|| floor - f64::from(delta) * 50.0 / 1_603_301.0)
}

/// New cards in a sampled world get a world-local age key at creation,
/// including direct hand/pack creation paths that bypass pile `emplace`.
/// No keys are invented for an older unresolved card, and existing keys
/// are never discarded when the public inventory certificate changes.
pub(crate) fn initialize_hypothetical_birth(a: &Areas, c: &mut PlayingCard) {
	if c.hypothetical_ui_key.is_none() && a.hypothetical_ui_seed.is_some() {
		c.hypothetical_ui_key = hypothetical_birth_key(a, c.core.id);
		c.hypothetical_birth_order = a.hypothetical_birth_anchor.and_then(|(anchor,_)| c.core.id.checked_sub(anchor))
            .filter(|&delta| delta>0).and_then(|delta| 52u32.checked_add(delta));
        c.hypothetical_rng_order = a.hypothetical_birth_anchor.and_then(|(anchor,_)| c.core.id.checked_sub(anchor)).filter(|&delta| delta>0).map(|delta| (3u64<<32)|u64::from(delta));
		c.hypothetical_origin_valid = c.hypothetical_ui_key.is_some() && !c.is_stone();
	}
}

/// The public suit multiset certifies unchanged origins for unaffected suits.
pub(crate) fn origin_before(g: &Game, a: Action) -> Option<[usize; 5]> {
	let (k, _) = use_kind(g, a)?;
	if matches!(
		k,
		Kind::Tarot(
			Tarot::Star
				| Tarot::Moon
				| Tarot::Sun
				| Tarot::World
				| Tarot::Death
				| Tarot::Magician
				| Tarot::Empress
				| Tarot::Heirophant
				| Tarot::Lovers
				| Tarot::Chariot
				| Tarot::Justice
				| Tarot::Devil
				| Tarot::Tower
		) | Kind::Spectral(Spectral::Sigil)
	) {
		Some(suit_counts(&g.areas))
	} else {
		None
	}
}
fn suit_counts(a: &Areas) -> [usize; 5] {
	let mut n = [0; 5];
	for c in a.playing_cards() {
		n[if c.is_stone() { 4 } else { c.suit.index() }] += 1;
	}
	n
}
pub(crate) fn origin_after(a: &mut Areas, before: Option<[usize; 5]>) {
	refresh_checkered_classes(a);
	if let Some(old) = before {
		let new = suit_counts(a);
		for i in 0..4 {
			if new[i] > old[i] {
				a.known_origin_suits &= !(1u32 << i);
			}
		}
	}
}



/// The exact visible pair constraint is separate from the coarse suit
/// certificate, which cannot encode a transformed pair's appearance mapping.
/// Concealed/history-anchored pair weighting remains in the existing solver;
/// don't declare these visible-only constraints valid for unseen candidates.
pub(crate) fn visible_origin_pairs(a: &Areas) -> u64 {
    if !a.hidden_sort_anchors.is_empty() { return 0; }
    let mut mask = 0;
    for (i,c) in a.hand.cards.iter().enumerate() {
        if c.core.face_down || c.is_stone() { continue; }
        let pips=(c.suit,c.rank);
        if !a.public_origins.births(pips).is_ok_and(|b| b.len()==2) { continue; }
        let mut others=a.hand.cards[..i].iter().filter(|x| !x.core.face_down && !x.is_stone() && (x.suit,x.rank)==pips);
        let Some(other)=others.next() else { continue };
        if others.next().is_some() { continue; }
        let slots=[other,c].map(|x| super::origin::Occurrence {appearance:CardFace::of(x),sorted:x.sort_places});
        if a.public_origins.pair_support(pips,slots).is_ok_and(|r| r.len()==1) { mask |= 1u64<<face(c); }
    }
    mask
}

/// A visible member of a known heterogeneous two-birth class fixes the
/// other appearance from the public owned-deck census. Condition a sorted
/// unseen slot on this *known* chronology before sampling, rather than
/// rejecting it only after matching the sampled card's public birth.
pub(super) fn constrain_visible_births(a: &Areas, places: &mut [Place]) {
	use super::origin::{Occurrence, OriginError};
	// Historical anchors/transition links require their own joint evidence;
	// never reinterpret a current appearance as an earlier one.
	if places.is_empty() || a.hidden_transition.is_some() || !a.hidden_sort_anchors.is_empty() {
		return;
	}
	let mut census = None;
	for c in a
		.hand
		.cards
		.iter()
		.filter(|c| !c.core.face_down && !c.is_stone())
	{
		let pips = (c.suit, c.rank);
		if !a
			.public_origins
			.births(pips)
			.is_ok_and(|records| records.len() == 2)
		{
			continue;
		}
		let all = census.get_or_insert_with(|| origin_census(a));
		let Some([first, second]) = all.get(&pips).map(Vec::as_slice) else {
			continue;
		};
		let shown = CardFace::of(c);
		let other = if shown == *first {
			*second
		} else if shown == *second {
			*first
		} else {
			continue;
		};
		if shown == other {
			continue;
		}
		if a.hand
			.cards
			.iter()
			.any(|x| !x.core.face_down && CardFace::of(x) == other)
		{
			continue;
		}
		let unplaced = [shown, other].map(|appearance| Occurrence {
			appearance,
			sorted: [None; 2],
		});
		if !a
			.public_origins
			.pair_support(pips, unplaced)
			.is_ok_and(|pairs| pairs.len() == 1)
		{
			continue;
		}
		let mask = 1u64 << face(c);
		for place in places.iter_mut() {
			if !HandSort::ALL.into_iter().any(|sort| {
				c.sort_places[sort.index()].is_some() && place.sorted[sort.index()].is_some()
			}) {
				continue;
			}
			let slots = [
				Occurrence {
					appearance: shown,
					sorted: c.sort_places,
				},
				Occurrence {
					appearance: other,
					sorted: place.sorted,
				},
			];
			match a.public_origins.pair_support(pips, slots) {
				Ok(pairs) if pairs.len() == 1 => place.origin_exact |= mask,
				Err(OriginError::Inconsistent) => place.origin_forbidden |= mask,
				_ => {}
			}
		}
	}
}

/// The owned deck's public display census, never slot identities. A Stone
/// has no pips; hidden positions do not enter this observer.
type OriginCensus = BTreeMap<super::origin::Pips, Vec<CardFace>>;
fn origin_census(a: &Areas) -> OriginCensus {
    let mut out = OriginCensus::new();
    for c in a.playing_cards().map(CardFace::of) {
        if let Some(pips) = c.pips { out.entry(pips).or_default().push(c); }
    }
    for faces in out.values_mut() { faces.sort_unstable(); }
    out
}


/// Exact root-level symmetry for a full unseen deck only. Unlike a partial
/// deal, there is no witnessed position or mark-to-birth association to
/// preserve. This licenses the sampled permutation before run::resample
/// sorts the assigned labels and uniformly shuffles the whole deck.
fn whole_deck_exchangeable_pairs(a: &Areas) -> std::collections::BTreeSet<super::origin::Pips> {
    if a.deck.len()!=a.playing_card_count() || a.hidden_transition.is_some()
        || !a.hidden_sort_anchors.is_empty() || a.deck.iter().any(|c|c.hidden_marks.constrained()) {
        return Default::default();
    }
    origin_census(a).into_iter().filter_map(|(pips,faces)| {
        let [first,second]=faces.as_slice() else {return None};
        let (played,known)=a.copy_history.probability(*first);
        (*first==*second && known && (played==0.0 || played==1.0)
            && a.public_origins.births(pips).is_ok_and(|b|b.len()==2)).then_some(pips)
    }).collect()
}

/// Build a public occurrence layout with visible hand slots identified first.
/// Other occurrences come only from the public deck inventory multiset;
/// they never inherit the physical slot, hidden suit or ID from the real world.
struct VisibleConversion {
    occurrences: BTreeMap<super::origin::Pips, Vec<super::origin::Occurrence>>,
    changes: Vec<super::origin::VisibleChange>,
}
fn visible_conversion(g: &Game, action: Action, census: &OriginCensus) -> Option<VisibleConversion> {
    use super::origin::Occurrence;
    let (kind, targets) = use_kind(g, action)?;
    let Kind::Tarot(tarot @ (Tarot::Strength|Tarot::Star|Tarot::Moon|Tarot::Sun|Tarot::World|Tarot::Death)) = kind else { return None };
    let hand = &g.areas.hand.cards;
    let picked = targets.indices().collect::<Vec<_>>();
    let shown = |i: usize| hand.get(i).filter(|c| !c.core.face_down && !c.is_stone()).map(CardFace::of);
    // Refuse rather than infer a concealed or Stone source/target from the
    // resulting aggregate. Death's source is the rightmost public hand slot,
    // irrespective of the hidden raw IDs or pre-highlight order.
    if picked.is_empty() || picked.iter().any(|&i| shown(i).is_none()) { return None; }
    let death_source = if tarot == Tarot::Death {
        let [_, right] = picked.as_slice() else { return None };
        Some(shown(*right)?)
    } else { None };
    let mut remaining = census.clone();
    let mut occurrences = BTreeMap::<_, Vec<Occurrence>>::new();
    let mut hand_slots = vec![None; hand.len()];
    for (i,c) in hand.iter().enumerate() {
        let Some(face) = shown(i) else { continue };
        let pips = face.pips?;
        let rest = remaining.get_mut(&pips)?;
        rest.remove(rest.iter().position(|f| *f == face)?);
        let group = occurrences.entry(pips).or_default();
        hand_slots[i] = Some((pips, group.len()));
        group.push(Occurrence { appearance: face, sorted: c.sort_places });
    }
    for (pips, faces) in remaining {
        occurrences.entry(pips).or_default().extend(faces.into_iter().map(|appearance| Occurrence { appearance, sorted: [None;2] }));
    }
    let mut changes = Vec::new();
    for (at, &i) in picked.iter().enumerate() {
        if tarot == Tarot::Death && at != 0 { continue; }
        let (pips, slot) = hand_slots[i]?;
        let old = shown(i)?;
        let (suit, rank) = old.pips?;
        let new = match tarot {
            Tarot::Death => death_source?,
            _ => CardFace { pips: Some(match tarot {
                Tarot::Strength => (suit, rank.raised()),
                Tarot::Star => (Suit::Diamonds, rank),
                Tarot::Moon => (Suit::Clubs, rank),
                Tarot::Sun => (Suit::Hearts, rank),
                Tarot::World => (Suit::Spades, rank),
                _ => return None,
            }), ..old },
        };
        changes.push((pips, slot, new));
    }
    Some(VisibleConversion { occurrences, changes })
}

pub(crate) struct BirthBefore {
    census: OriginCensus,
    sigil: Option<Vec<CardFace>>,
    visible_conversion: Option<VisibleConversion>,
    touched: Option<Vec<super::origin::Pips>>,
    pips_changing: bool,
    multi_seen: BTreeMap<super::origin::Pips,usize>,
    multi_touched: std::collections::BTreeSet<super::origin::Pips>,
}
pub(crate) fn birth_before(g: &Game, action: Action) -> BirthBefore {
    let sigil = use_kind(g, action).filter(|(k,_)| *k == Kind::Spectral(Spectral::Sigil))
        .and_then(|_| g.areas.hand.cards.iter().map(|c| {
            (!c.core.face_down && !c.is_stone()).then(|| CardFace::of(c))
        }).collect::<Option<Vec<_>>>());
    let touched = use_kind(g, action).map(|(kind, targets)| {
        let whole = matches!(kind,Kind::Spectral(Spectral::Sigil|Spectral::Ouija));
        g.areas.hand.cards.iter().enumerate().filter(|(i,_)| whole || targets.contains(*i))
            .map(|(_,c)| (!c.core.face_down).then(|| CardFace::of(c).pips).flatten())
            .collect::<Option<Vec<_>>>()
    }).unwrap_or_else(|| Some(Vec::new()));
    let pips_changing=use_kind(g,action).is_some_and(|(k,_)| matches!(k,
        Kind::Tarot(Tarot::Star|Tarot::Moon|Tarot::Sun|Tarot::World|Tarot::Strength|Tarot::Tower|Tarot::Death)
        | Kind::Spectral(Spectral::Sigil|Spectral::Ouija)));
    let mut multi_seen=BTreeMap::new();
    for c in &g.areas.hand.cards {
        let p=(c.suit,c.rank);
        if !c.core.face_down && !c.is_stone() && c.sort_places.iter().any(Option::is_some)
            && g.areas.public_origins.births(p).is_ok_and(|b|b.len()>2) {
            *multi_seen.entry(p).or_insert(0)+=1;
        }
    }
    multi_seen.retain(|_,n|*n>1);
    let mut multi_touched=std::collections::BTreeSet::new();
    if let Action::Play(mask)|Action::Discard(mask)=action {
        for i in mask.indices() {
            let c=&g.areas.hand.cards[i];
            if c.core.face_down {multi_touched.extend(multi_seen.keys().copied());}
            else if multi_seen.contains_key(&(c.suit,c.rank)) {multi_touched.insert((c.suit,c.rank));}
        }
    }
    let census = origin_census(&g.areas);
    let visible_conversion = visible_conversion(g, action, &census);
    BirthBefore { census, sigil, visible_conversion, touched, pips_changing, multi_seen, multi_touched }
}

/// Certify a visible whole-hand suit change from the entire observed census
/// delta, not the actual hidden origin or an observed raw physical id.
fn sigil_transfers(before: &OriginCensus, after: &OriginCensus, hand: &[CardFace])
    -> Option<Vec<(CardFace,CardFace,Option<CardFace>)>> {
    let mut solutions = Vec::new();
    for target in Suit::ALL {
        let mut predicted = before.clone();
        let mut moves = Vec::new();
        let mut valid = true;
        for &old in hand {
            let Some((s,r)) = old.pips else { return None };
            if s == target { continue; }
            let new = CardFace { pips: Some((target,r)), ..old };
            let Some(src) = predicted.get_mut(&(s,r)) else { valid=false; break; };
            if src.as_slice() != [old] { valid=false; break; }
            predicted.remove(&(s,r));
            let dst = predicted.entry((target,r)).or_default();
            let existing = match dst.as_slice() {
                [] => None,
                [existing] => Some(*existing),
                _ => { valid=false; break; }
            };
            dst.push(new);
            dst.sort_unstable();
            moves.push((old,new,existing));
        }
        if valid && predicted == *after { solutions.push(moves); }
    }
    if solutions.len() == 1 { solutions.pop() } else { None }
}

pub(crate) fn birth_after(g: &mut Game, action: Action, before: BirthBefore) {
    use super::origin::Pips;
    let a = &mut g.areas;
    let after = origin_census(a);
    // Older witnessed multi-copy slot relations are not recoverable after
    // a selected card leaves the hand or the whole hand is collected.
    for (p,n) in &before.multi_seen {
        let remaining=a.hand.cards.iter().filter(|c|!c.core.face_down && !c.is_stone() && (c.suit,c.rank)==*p && c.sort_places.iter().any(Option::is_some)).count();
        if remaining<*n || before.multi_touched.contains(p) {a.origin_exchangeable.remove(p);}
    }
    if let Some(touched) = &before.touched {
        for pips in touched { a.origin_exchangeable.remove(pips); }
    } else { a.origin_exchangeable.clear(); }
    let witnessed = before.visible_conversion.as_ref().and_then(|conversion| {
        a.public_origins.transfer_visible_witnessed(&conversion.occurrences, &conversion.changes, &after).ok()
    });
    if let Some(affected) = &witnessed {
        for pips in affected { a.origin_exchangeable.remove(pips); }
    }
    let mut transferred = witnessed.is_some();
    if let Some(transfers) = before.sigil.as_ref().and_then(|hand| sigil_transfers(&before.census,&after,hand)) {
        // Transactional certificate change: no partial application if an
        // otherwise visible conversion involves an uncertified origin.
        let mut trial = a.public_origins.clone();
        if transfers.iter().all(|&(old,new,existing)| trial.transfer_visible(old,new,existing).is_ok()) {
            a.public_origins = trial;
            transferred=true;
        }
    }
    if before.pips_changing && !transferred {
        if let Some(touched)=&before.touched {
            for &pips in touched { a.public_origins.invalidate(pips); }
        }
    }
    for (&pips, old) in &before.census {
        let new = after.get(&pips).map(Vec::as_slice).unwrap_or_default();
        if old.as_slice() == new { continue; }
        a.origin_exchangeable.remove(&pips);
        // A witnessed batch already settled the exact physical association.
        // Do not reapply the generic pair modifier to the old appearances.
        if witnessed.as_ref().is_some_and(|p| p.contains(&pips)) { continue; }
        if let ([x,y],[u,v]) = (old.as_slice(),new) {
            match a.public_origins.modify_pair(pips,[*x,*y],[*u,*v],None) {
                Ok(()) => {},
                Err(super::origin::OriginError::Ambiguous) if !before.pips_changing => a.public_origins.forget_assignment(pips),
                Err(_) => a.public_origins.invalidate(pips),
            }
        }
    }
    let counts = after.iter().map(|(&p,faces)| (p,faces.len())).collect::<BTreeMap<Pips,usize>>();
    a.public_origins.reconcile_counts(&counts);
    // SelectBlind performs a complete native shuffle before the new draw.
    // Identical appearances can only be exchangeable after that witness;
    // clear the certificate on a subsequent mutation or joint observation.
    if action == Action::SelectBlind {
        let unrelated = !a.hand.cards.iter().chain(&a.discard).any(|c| c.hidden_marks.relation!=0 || c.hidden_marks.transition_slot!=0 || c.hidden_marks.unsupported);
        a.origin_exchangeable = after.iter().filter_map(|(&p,faces)| {
            let (played, history_known) = a.copy_history.probability(faces[0]);
            (unrelated && a.hidden_sort_anchors.is_empty() && faces.len()>=2 && faces.iter().all(|f|*f==faces[0]) && before.census.get(&p)==Some(faces)
                && history_known && (played==0.0 || played==1.0)
                && a.public_origins.births(p).is_ok_and(|b| b.len()==faces.len() && (b.len()==2 || b.iter().all(|x|x.origin()==b[0].origin())))).then_some(p)
        }).collect();
    }
    for (&pips, faces) in &after {
        if faces.len()!=2 || !a.public_origins.births(pips).is_ok_and(|b| b.len()==2) { continue; }
        let visible = a.hand.cards.iter().filter(|c| !c.core.face_down && !c.is_stone() && (c.suit,c.rank)==pips).collect::<Vec<_>>();
        let [first,second] = visible.as_slice() else { continue };
        // Even identical faces witnessed together are no longer an
        // unconstrained exchangeable pair. Preserve the observed sort order.
        for sort in HandSort::ALL {
            let (Some(x),Some(y)) = (first.sort_places[sort.index()],second.sort_places[sort.index()]) else { continue };
            if x == y { continue; }
            let (hi,lo) = if x < y { (*first,*second) } else { (*second,*first) };
            if a.public_origins.observe_sorted_pair(pips,[CardFace::of(hi),CardFace::of(lo)],sort).is_err() {
                a.public_origins.invalidate(pips);
            }
            a.origin_exchangeable.remove(&pips);
        }
    }
}

#[cfg(test)]
mod tests {
	use super::*;

	const QKINIRGL_TAPE: &str = "select
move_hand 4 5
move_hand 3 5
move_hand 2 5
move_hand 1 5
play 62
discard 248
discard 240
move_hand 3 7
move_hand 3 7
play 227
cash_out
open 0
pick 0 0
buy 1
sell_joker 1
end_shop
select
discard 234
move_hand 2 3
move_hand 5 7
play 205
move_hand 1 3
play 188
cash_out
end_shop
select
move_hand 3 6
move_hand 0 6
move_hand 0 6
move_hand 0 6
play 124
move_hand 3 4
play 220
discard 46
move_hand 0 1
play 211
cash_out
buy 1
end_shop
select
move_hand 2 5
play 181
discard 163
move_hand 1 3
move_hand 0 3
move_hand 0 4
play 31
cash_out
open 0
sell_consumable 0
pick 4 0
buy 2
use 1 0
end_shop
select
move_hand 0 7
move_hand 5 7
move_hand 4 7
move_hand 2 7
play 248
sell_consumable 0
discard 154
move_hand 4 5
move_hand 0 5
move_hand 1 5
play 61
cash_out
open 1
pick 2 0
open 0
pick 1 0
end_shop
select
discard 248
discard 241
use 0 3
move_hand 5 6
move_hand 4 6
move_hand 2 6
move_hand 2 6
play 124
cash_out
open 0
pick 0 0";

	// The original spent screening worlds are enough to exercise the
	// actual next deal; extra fixed unit-test worlds cover tie order.
	const SCREEN: [&str; 16] = [
		"6LBPKM58", "U7VYDHMZ", "KCEVFCV8", "EAAC3XWZ", "41RTACBW", "ZKDY1PGS", "MI5YJ17Q",
		"JYD1FHQR", "2E6TQDNE", "6XT56MKM", "DKVFXDF5", "LEE7A39D", "2JG1X13L", "J3IY533Y",
		"CEJH9BET", "44LREYT8",
	];

	#[test]
	fn familiar_public_births_survive_replay_and_hidden_resampling() {
		// Recorded QKINIRGL Gold Zodiac history through command 85. Familiar
		// creates Lucky DK, Steel HK and Glass HJ at command 72; the existing
		// originals are still owned. Older equal-pip originals sort first.
		use super::super::origin::Occurrence;
		use crate::Stake;
		use crate::data::Back;

		let mut game = Game::new_run("QKINIRGL", Back::Zodiac, Stake::Gold);

		for (i, line) in QKINIRGL_TAPE.lines().enumerate() {
			game.step_observed(line.parse::<Action>().expect("recorded action"))
				.unwrap_or_else(|e| panic!("command {} ({line}): {e:?}", i + 1));
		}
		let pairs = [
			(Suit::Diamonds, Rank::King, Enhancement::Lucky),
			(Suit::Hearts, Rank::King, Enhancement::Steel),
			(Suit::Hearts, Rank::Jack, Enhancement::Glass),
		];
		for (suit, rank, enhancement) in pairs {
			let pips = (suit, rank);
			let records = game
				.areas
				.public_origins
				.births(pips)
				.expect("witnessed creation chronology");
			assert_eq!(records.len(), 2);
			assert!(records[0].proto_age() < records[1].proto_age());
			// No physical IDs are used: the association must follow from public
			// faces and the observed creation itself, even without sort places.
			let cards = game
				.areas
				.playing_cards()
				.filter(|c| (c.suit, c.rank) == pips)
				.collect::<Vec<_>>();
			assert_eq!(cards.len(), 2);
			let old = cards
				.iter()
				.find(|c| c.enhancement == Enhancement::Base)
				.expect("original plain card");
			let new = cards
				.iter()
				.find(|c| c.enhancement == enhancement)
				.expect("generated enhanced card");
			let slots = [old, new].map(|c| Occurrence {
				appearance: CardFace::of(c),
				sorted: [None; 2],
			});
			assert_eq!(
				game.areas
					.public_origins
					.pair_support(pips, slots)
					.expect("unique witnessed pair"),
				vec![[records[0], records[1]]]
			);
		}
		let mut witnessed_ties = 0;
		let tokens = SCREEN
			.into_iter()
			.map(str::to_owned)
			.chain((0..32).map(|n| format!("BIRTH-QKIN-{n}")));
		for token in tokens {
			let mut world = game.clone();
			world
				.resample_hidden(&token)
				.expect("public-equivalent root");
			for (suit, rank, enhancement) in pairs {
				let mut cards = world
					.areas
					.playing_cards()
					.filter(|c| (c.suit, c.rank) == (suit, rank));
				let first = cards.next().expect("original or new card");
				let second = cards.next().expect("other card");
				let (old, new) = if first.enhancement == Enhancement::Base {
					(first, second)
				} else {
					(second, first)
				};
				assert_eq!(new.enhancement, enhancement);
				assert!(
					old.hypothetical_ui_key.expect("original birth key")
						> new.hypothetical_ui_key.expect("new birth key")
				);
			}
			world.step_observed(Action::EndShop).expect("leave shop");
			world
				.step_observed(Action::SelectBlind)
				.expect("first deal");
			for (suit, rank, enhancement) in pairs {
				let mut cards = world
					.areas
					.hand
					.cards
					.iter()
					.filter(|c| (c.suit, c.rank) == (suit, rank));
				if let (Some(old), Some(new)) = (cards.next(), cards.next()) {
					witnessed_ties += 1;
					assert_eq!(old.enhancement, Enhancement::Base);
					assert_eq!(new.enhancement, enhancement);
				}
			}
		}
		assert!(witnessed_ties > 0, "regression must exercise a dealt tie");
	}

	#[test]
	fn witnessed_dna_copy_preserves_public_births() {
		use crate::card::CardMask;
		use crate::data::{Back, Joker};
		use crate::inject::Inject;
		use crate::Stake;
		let mut g = Game::new_run("BIRTHDNA", Back::Red, Stake::White);
		g.inject(Inject::joker(Joker::Dna));
		g.step_observed(Action::SelectBlind).expect("first blind");
		let original = CardFace::of(&g.areas.hand.cards[0]);
		let pips = original.pips.expect("visible plain face");
		g.step_observed(Action::Play(CardMask::first(1)))
			.expect("first hand, one card activates DNA");
		let births = g.areas.public_origins.births(pips).expect("public copy chronology");
		assert_eq!(births.len(), 2);
		assert!(births[0].proto_age() < 52 && births[1].proto_age() >= 52);
	}

	#[test]
	fn yellow_lookalike32_known_birth_conditions_hidden_tie_mass() {
		use crate::Stake;
		use crate::data::Back;
		use crate::flow::make_playing_card;

		// The public constraint exposed by natural LOOKALIKE32, step 42:
		// a Lucky H7 was created after the plain H7. A face-down slot below
		// the Lucky H7 cannot be the plain H7. A slot above it is as likely
		// to hold that H7 as an otherwise equivalent H8 (not half as likely).
		for (rank, hidden_above) in [(Rank::Six, false), (Rank::Eight, true)] {
			let mut g = Game::new_run("LOOKALIKE32", Back::Yellow, Stake::White);
			let mut new = make_playing_card(
				&mut g.areas,
				0.0,
				0.0,
				Suit::Hearts,
				Rank::Seven,
				Enhancement::Lucky,
			);
			acquire_generated_origin(&mut g.areas, &new);
			let at = g
				.areas
				.deck
				.iter()
				.position(|c| (c.suit, c.rank) == (Suit::Hearts, rank))
				.expect("original neighboring card");
			let mut hidden = g.areas.deck.remove(at);
			hidden.core.face_down = true;
			let neighbor = face(&hidden);
			let tied = face(&new);
			// A public mark allows either candidate. Both witnessed sorts
			// constrain the same known relative order.
			hidden.hidden_marks.allowed_faces = Some((1 << neighbor) | (1 << tied));
			hidden.sort_places = [Some(u8::from(!hidden_above)); 2];
			new.sort_places = [Some(u8::from(hidden_above)); 2];
			g.areas.hand.cards = if hidden_above {
				vec![hidden, new]
			} else {
				vec![new, hidden]
			};
			let posterior = g.hidden_posterior();
			assert!(posterior.available && posterior.conditioned);
			let expected = if hidden_above { 0.5 } else { 0.0 };
			let p = posterior.hand[0].1;
			assert_eq!(p[tied], expected);
			assert_eq!(p[neighbor], 1.0 - expected);
			for n in 0..32 {
				let mut world = g.clone();
				world
					.resample_hidden(&format!("LOOKALIKE32-TIE-{n}"))
					.expect("conditioned hidden world");
				let c = world
					.areas
					.hand
					.cards
					.iter()
					.find(|c| c.core.face_down)
					.expect("one unseen slot");
				assert!(face(c) == neighbor || (hidden_above && face(c) == tied));
			}
		}
	}

	#[test]
	fn whole_deck_identical_pair_is_exchangeable_only_with_complete_unanimous_history() {
		use crate::card::CardLike;
		use crate::data::Back;
		use crate::inject::Inject;
		let mut g = Game::new_run("WHOLEPAIR", Back::Red, crate::Stake::White);
		let pips = (Suit::Hearts, Rank::Queen);
		let shown = CardFace::of(&PlayingCard::new(1, pips.0, pips.1));
		let mut ledger = g.areas.public_origins.clone();
		ledger.record_standard_offers([Some(shown)]);
		let birth = ledger.take_standard_offer(0, 1, Some(shown)).unwrap();
		ledger.acquired_witnessed(shown, birth, &[shown]).unwrap();
		g.inject(Inject::Card {
			suit: pips.0,
			rank: pips.1,
			enhancement: Enhancement::Base,
			edition: None,
			seal: None,
		});
		g.areas.public_origins = ledger;
		let mut history = std::mem::take(&mut g.areas.copy_history);
		history.fresh(g.run.ante);
		history.sync(&g.areas, g.run.ante);
		g.areas.copy_history = history;
		assert!(!g.areas.origin_exchangeable.contains(&pips));
		assert!(whole_deck_exchangeable_pairs(&g.areas).contains(&pips));
		let mut uncertain = g.clone();
		uncertain.areas.copy_history = Default::default();
		assert!(!whole_deck_exchangeable_pairs(&uncertain.areas).contains(&pips));
		// Public play counts: exactly one of two indistinguishable cards
		// marked is not a certificate, while both marked is unanimous.
		for n in [1, 2] {
			let mut played = g.clone();
			for _ in 0..n {
				let i = played
					.areas
					.deck
					.iter()
					.position(|c| CardFace::of(c) == shown)
					.unwrap();
				let mut c = played.areas.deck.remove(i);
				c.core.face_down = false;
				played.areas.hand.cards.push(c);
			}
			let mut history = std::mem::take(&mut played.areas.copy_history);
			history.before_action(
				&played.areas,
				Action::Play(crate::card::CardMask::first(n)),
				played.run.round,
				false,
			);
			played.areas.deck.append(&mut played.areas.hand.cards);
			history.sync(&played.areas, played.run.ante);
			played.areas.copy_history = history;
			assert_eq!(
				played.areas.copy_history.probability(shown),
				(n as f64 / 2.0, true)
			);
			assert_eq!(
				whole_deck_exchangeable_pairs(&played.areas).contains(&pips),
				n == 2
			);
		}
		let mut anchored = g.clone();
		anchored.areas.hidden_sort_anchors.push(Shown {
			sorted: [Some(0), None],
			face: face(&PlayingCard::new(1, pips.0, pips.1)),
			order_id: 1,
		});
		assert!(whole_deck_exchangeable_pairs(&anchored.areas).is_empty());
		let mut partial = g.clone();
		let i = partial
			.areas
			.deck
			.iter()
			.position(|c| CardFace::of(c) == shown)
			.unwrap();
		partial.areas.hand.cards.push(partial.areas.deck.remove(i));
		assert!(whole_deck_exchangeable_pairs(&partial.areas).is_empty());
		let mut unknown = g.clone();
		unknown.areas.public_origins.invalidate(pips);
		assert!(!whole_deck_exchangeable_pairs(&unknown.areas).contains(&pips));
		let mut distinct = g.clone();
		distinct
			.areas
			.deck
			.iter_mut()
			.find(|c| CardFace::of(c) == shown)
			.unwrap()
			.enhancement = Enhancement::Bonus;
		assert!(!whole_deck_exchangeable_pairs(&distinct.areas).contains(&pips));
		let mut related = g.clone();
		related.areas.deck[0].hidden_marks.relation = 1;
		assert!(whole_deck_exchangeable_pairs(&related.areas).is_empty());
		let mut relabelled = g.clone();
		let ids = relabelled
			.areas
			.deck
			.iter()
			.rev()
			.map(|c| c.core.id)
			.collect::<Vec<_>>();
		for (c, id) in relabelled.areas.deck.iter_mut().zip(ids) {
			c.core.id = id;
			c.orig_suit = Suit::Clubs;
			c.played_this_ante = true;
		}
		relabelled.areas.deck.reverse();
		let world = |g: &Game| {
			g.areas
				.playing_cards()
				.map(|c| {
					(
						CardFace::of(c),
						c.creation_order(),
						c.orig_suit,
						c.played_this_ante,
					)
				})
				.collect::<Vec<_>>()
		};
		for seed in ["PAIR1", "PAIR2", "PAIR3", "PAIR4"] {
			let mut first = g.clone();
			let mut second = relabelled.clone();
			for w in [&mut first, &mut second] {
				w.resample_hidden(seed).unwrap();
				w.areas.require_creation_order(crate::game::Area::Deck);
				assert!(!w.hypothetical_rng_order_approximate());
				let q = w
					.areas
					.deck
					.iter()
					.filter(|c| CardFace::of(c) == shown)
					.collect::<Vec<_>>();
				assert_eq!(q.len(), 2);
				assert_ne!(q[0].creation_order(), q[1].creation_order());
			}
			assert_eq!(world(&first), world(&second));
			for w in [&mut first, &mut second] {
				w.step_observed(Action::SelectBlind).unwrap();
			}
			assert_eq!(world(&first), world(&second));
			assert_eq!(
				first.hypothetical_rng_order_reasons(),
				second.hypothetical_rng_order_reasons()
			);
		}
	}

	#[test]
	fn witnessed_unmarked_hidden_pair_order_preserves_births_and_refuses_unsupported_cases() {
		use super::super::origin::PublicOriginLedger;
		use crate::data::Back;
		let old = PlayingCard::new(1, Suit::Hearts, Rank::Jack);
		let mut later = PlayingCard::new(2, Suit::Hearts, Rank::Jack);
		later.enhancement = Enhancement::Wild;
		let roster = Suit::ALL
			.into_iter()
			.flat_map(|s| {
				Rank::ALL
					.into_iter()
					.map(move |r| CardFace::of(&PlayingCard::new(0, s, r)))
			})
			.collect::<Vec<_>>();
		let mut ledger = PublicOriginLedger::initial(Back::Red, &roster).unwrap();
		ledger.record_standard_offers([Some(CardFace::of(&later))]);
		let birth = ledger
			.take_standard_offer(0, 1, Some(CardFace::of(&later)))
			.unwrap();
		ledger
			.acquired_witnessed(CardFace::of(&later), birth, &[CardFace::of(&old)])
			.unwrap();
		let first = |cards: &[PlayingCard]| cards[0].core.id;
		let mut pool = [later, old];
		condition_unmarked_birth_pair_order(&ledger, &evidence(2), &mut pool);
		assert_eq!(
			[pool[0].core.id, pool[1].core.id],
			[old.core.id, later.core.id]
		);
		let mut marked = evidence(2);
		marked.places[0].marks.enhancement = Some(Enhancement::Wild);
		let mut unmatched = evidence(2);
		unmatched.places[0].edition = Some(true);
		let mut relation = evidence(2);
		relation.places[1].marks.relation = 1;
		let mut partial = evidence(1);
		partial.shown.push(Shown {
			sorted: [Some(1), None],
			face: face(&old),
			order_id: 2,
		});
		let mut contradictory = evidence(2);
		contradictory.places[0].sorted[1] = Some(1);
		contradictory.places[1].sorted[1] = Some(0);
		for evidence in [
			marked,
			unmatched,
			relation,
			partial,
			contradictory,
			evidence(0),
		] {
			let mut pool = [later, old];
			condition_unmarked_birth_pair_order(&ledger, &evidence, &mut pool);
			assert_eq!(first(&pool), later.core.id);
		}
		ledger.forget_assignment((old.suit, old.rank));
		let mut ambiguous = [later, old];
		condition_unmarked_birth_pair_order(&ledger, &evidence(2), &mut ambiguous);
		assert_eq!(first(&ambiguous), later.core.id);
	}

    #[test]
    fn witnessed_visible_tarot_mutations_retain_physical_birth_and_refuse_concealed_targets() {
        use crate::card::CardMask;
        use crate::data::Back;
        use crate::Stake;
        use crate::inject::{Consumable, Inject};
        let mut initial=Game::new_run("VISBLACK", Back::Red, Stake::White);
        initial.step_observed(Action::SelectBlind).unwrap();
        for tarot in [Tarot::Strength,Tarot::Moon,Tarot::Death] {
            let mut g=initial.clone();
            let target = if tarot == Tarot::Moon { g.areas.hand.cards.iter().position(|c|c.suit!=Suit::Clubs).unwrap() } else { 0 };
            let old=g.areas.hand.cards[target];
            let pips=(old.suit,old.rank);
            let birth=g.areas.public_origins.births(pips).unwrap()[0];
            g.inject(Inject::Consumable{card:Consumable::Tarot(tarot),edition:None});
            let action=Action::UseConsumable{index:0,targets:if tarot==Tarot::Death { CardMask::first(2) } else { [target].into_iter().collect() }};
            let pred=visible_conversion(&g,action,&origin_census(&g.areas)).expect("visible witness");
            let new=pred.changes[0].2;
            assert_ne!(new.pips,Some(pips));
            for i in if tarot==Tarot::Death { vec![target,1] } else { vec![target] } {
                let mut bad=g.clone(); bad.areas.hand.cards[i].core.face_down=true;
                assert!(visible_conversion(&bad,action,&origin_census(&bad.areas)).is_none());
                let mut bad=g.clone(); bad.areas.hand.cards[i].enhancement=Enhancement::Stone;
                assert!(visible_conversion(&bad,action,&origin_census(&bad.areas)).is_none());
            }
            g.step_observed(action).unwrap();
            let card=g.areas.hand.cards.iter().find(|c|c.core.id==old.core.id).unwrap();
            assert_eq!(CardFace::of(card),new);
            let births=g.areas.public_origins.births(new.pips.unwrap()).expect("witnessed new class");
            assert_eq!(births.len(),2);
            assert!(births.contains(&birth));
            assert!(g.areas.public_origins.births(pips).is_err());
        }
        let mut g=initial;
        g.step_observed(Action::MoveHand{from:0,to:1}).unwrap();
        let target=g.areas.hand.cards[0]; let source=g.areas.hand.cards[1];
        let birth=g.areas.public_origins.births((target.suit,target.rank)).unwrap()[0];
        g.inject(Inject::Consumable{card:Consumable::Tarot(Tarot::Death),edition:None});
        g.step_observed(Action::UseConsumable{index:0,targets:CardMask::first(2)}).unwrap();
        assert_eq!(CardFace::of(g.areas.hand.cards.iter().find(|c|c.core.id==target.core.id).unwrap()),CardFace::of(&source));
        assert!(g.areas.public_origins.births((source.suit,source.rank)).unwrap().contains(&birth));
    }

    /// Every state real play reaches has sampled worlds, and each of them
    /// sorts the hand as the player saw it sorted. Plays every deck with the
    /// effects that make cards look alike, without staging any card.
    #[test]
    fn natural_play_always_has_worlds_that_keep_the_seen_order() {
        use crate::data::{Back,BlindKind};
        use crate::inject::Inject;
        use crate::card::Consumable;
        use crate::rng::Xorshift;
        let makers=[
            Consumable::Tarot(Tarot::Tower),Consumable::Tarot(Tarot::Death),Consumable::Tarot(Tarot::Strength),
            Consumable::Tarot(Tarot::Star),Consumable::Tarot(Tarot::World),Consumable::Tarot(Tarot::Magician),
            Consumable::Spectral(Spectral::Cryptid),Consumable::Spectral(Spectral::Sigil),
            Consumable::Spectral(Spectral::Ouija),Consumable::Spectral(Spectral::Familiar),
            Consumable::Spectral(Spectral::Incantation),
        ];
        let backs=Back::simulated().collect::<Vec<_>>();
        let (mut states,mut ties,mut stones,mut down,mut gated)=(0,0,0,0,0);
        let mut failures=BTreeMap::<String,(usize,String)>::new();
        for n in 0..backs.len()*8 {
            let back=backs[n%backs.len()];
            let mut g=Game::new_run(&format!("LOOKALIKE{n}"),back,crate::Stake::White);
            let mut rng=Xorshift::new(n as u64+1);
            if n%2==0 {g.inject(Inject::joker(crate::data::Joker::Marble));}
            let mut acts=Vec::new();
            let mut effect_on_concealed=false;
            for step in 0..240 {
                if g.is_terminal() {break;}
                if g.flow.phase==crate::game::Phase::BlindSelect && n%3!=0 {
                    g.blind_select.boss=[BlindKind::House,BlindKind::Fish,BlindKind::Mark,BlindKind::Wheel][rng.below(4)];
                }
                if g.flow.phase!=crate::game::Phase::Round {effect_on_concealed=false;}
                if g.flow.phase==crate::game::Phase::Round {
                    // Rounds long enough to reach every kind of hand.
                    if g.round.hands_left<=2.0 {g.blind.chips=g.blind.chips.min(20.0);}
                    if g.areas.consumables.len()<2 && rng.below(3)==0 {
                        g.inject(Inject::Consumable{card:makers[rng.below(makers.len())],edition:None});
                    }
                }
                let shown=|g:&Game| g.areas.hand.cards.iter().map(|c|(!c.core.face_down).then(||CardFace::of(c))).collect::<Vec<_>>();
                let mut resorted=g.clone(); resorted.areas.hand.sort();
                // A hand the player moved cards in is not in sorted order.
                let in_order=shown(&resorted)==shown(&g) && g.areas.hand.cards.iter().all(|c|c.sort_places[g.areas.hand.order.index()].is_some());
                let hand=&g.areas.hand.cards;
                let alike=(0..hand.len()).any(|i|(0..i).any(|j|!hand[i].core.face_down && !hand[j].core.face_down && face(&hand[i])==face(&hand[j])));
                states+=1; ties+=usize::from(alike); down+=usize::from(hand.iter().any(|c|c.core.face_down));
                stones+=usize::from(hand.iter().filter(|c|c.is_stone()).count()>1);
                for k in 0..2 {
                    let mut w=g.clone();
                    let mut fail=|why:String| {let e=failures.entry(why).or_insert_with(||(0,format!("{back:?} {n}/{step}")));e.0+=1;};
                    if let Err(e)=w.resample_hidden(&format!("W{n}-{step}-{k}")) {if effect_on_concealed {gated+=1;} else {fail(format!("{e:?} down={}",hand.iter().any(|c|c.core.face_down)));} continue;}
                    if shown(&w)!=shown(&g) {fail("the visible hand changed".into());}
                    if in_order {
                        w.areas.hand.sort();
                        if shown(&w)!=shown(&g) {fail("the world sorts the seen hand otherwise".into());}
                    }
                    acts.clear(); w.legal_actions(&mut acts);
                    let a=acts[rng.below(acts.len())];
                    w.step_observed(a).expect("a legal action of a world steps");
                    if w.hypothetical_sort_error() {fail(format!("unsupported after {a:?}").split('(').next().unwrap_or("").into());}
                }
                acts.clear(); g.legal_actions(&mut acts);
                // Use what makes look-alikes when it can be used.
                let uses=acts.iter().copied().filter(|a|use_kind(&g,*a).is_some()).collect::<Vec<_>>();
                let a=if !uses.is_empty() && rng.below(2)==0 {uses[rng.below(uses.len())]} else {acts[rng.below(acts.len())]};
                effect_on_concealed|=use_kind(&g,a).is_some() && g.areas.hand.cards.iter().chain(&g.areas.discard).any(|c|c.core.face_down||c.wheel_flipped);
                g.step_observed(a).expect("a legal action steps");
            }
        }
        println!("{states} states, {ties} with look-alikes, {stones} with two Stones, {down} with concealed cards, {gated} worlds withheld after an effect on a concealed hand");
        assert!(failures.is_empty(),"{failures:#?}");
        assert!(states>5000 && ties>1500 && stones>150 && down>300,"{states} states, {ties} ties, {stones} stones, {down} concealed");
    }

    #[test]
    fn erratic_decks_with_many_copies_stay_supported_when_the_hand_refills() {
        use crate::card::{CardLike,CardMask};
        use crate::data::Back;
        let root=Game::new_run("VQ35IL8N",Back::Erratic,crate::Stake::Gold);
        let census=origin_census(&root.areas);
        let multi=census.iter().filter(|(_,faces)|faces.len()>2).map(|(&p,f)|(p,f.len())).collect::<BTreeMap<_,_>>();
        assert!(!multi.is_empty(),"pilot has a public initial multi-copy class");
        let a=root.clone();let mut b=root.clone();
        // Negative control: permute only private route labels, not the public
        // roster or known distinct birth multiset. Never log the route IDs.
        let ids=b.areas.deck.iter().rev().map(|c|c.core.id).collect::<Vec<_>>();
        for (c,id) in b.areas.deck.iter_mut().zip(ids) {c.core.id=id;}
        let public=|g:&Game| g.areas.playing_cards().map(|c|(CardFace::of(c),c.hypothetical_birth_order,c.creation_order())).collect::<Vec<_>>();
        let hand=|g:&Game| g.areas.hand.cards.iter().map(|c|(c.rank.id(),c.suit.index()+1)).collect::<Vec<_>>();
        // Every sampled world, not one pinned deal: the copies get distinct
        // births, relabelling private routes changes nothing, and play on
        // from a hand that holds look-alikes stays supported.
        let mut copies_dealt=0;
        for world in 0..64 {
            let (mut a,mut b)=(a.clone(),b.clone());
            for g in [&mut a,&mut b] {
                g.resample_hidden(&format!("YBS9ABC{world}")).unwrap();
                for (&p,n) in &multi {
                    let copies=g.areas.playing_cards().filter(|c|!c.is_stone() && (c.suit,c.rank)==p).collect::<Vec<_>>();
                    assert_eq!(copies.len(),*n);
                    assert!(copies.iter().all(|c|c.hypothetical_birth_order.is_some() && c.hypothetical_origin_valid && !c.creation_order_exact()));
                    assert_eq!(copies.iter().map(|c|c.hypothetical_birth_order).collect::<std::collections::BTreeSet<_>>().len(),*n);
                    assert_eq!(copies.iter().map(|c|c.core.id).collect::<std::collections::BTreeSet<_>>().len(),*n);
                }
                g.step_observed(Action::SelectBlind).unwrap();
                assert!(!g.hypothetical_sort_error(),"world {world}");
            }
            assert_eq!(public(&a),public(&b),"world {world}");
            let dealt=hand(&a);
            copies_dealt+=usize::from(dealt.iter().enumerate().any(|(i,c)|dealt[..i].contains(c)));
            for g in [&mut a,&mut b] {
                g.step_observed(Action::Play(CardMask::from_bits(0b110_0111))).unwrap();
                assert!(!g.hypothetical_sort_error() && super::super::public_hidden_marks_available(g),"world {world}");
                assert_eq!(g.areas.playing_cards().map(|c|c.core.id).collect::<std::collections::BTreeSet<_>>().len(),g.areas.playing_card_count());
            }
            assert_eq!(public(&a),public(&b),"world {world}");
        }
        assert!(copies_dealt>=16,"look-alikes dealt together in {copies_dealt} of 64 worlds");
    }

    #[test]
    fn sampled_creation_order_is_private_route_invariant() {
        use crate::card::CardLike;
        use crate::data::Back;
        use crate::rng::{Key,PseudoRandom};
        let root=Game::new_run("BIRTHR",Back::Red,crate::Stake::White);
        let mut a=root.clone();
        let mut b=root.clone();
        let ids=b.areas.deck.iter().rev().map(|c| c.core.id).collect::<Vec<_>>();
        for (c,id) in b.areas.deck.iter_mut().zip(ids) { c.core.id=id; c.orig_suit=Suit::Clubs; }
        a.resample_hidden("BIRTHW").unwrap();
        b.resample_hidden("BIRTHW").unwrap();
        assert!(a.areas.deck.iter().chain(&b.areas.deck).all(CardLike::creation_order_available));
        assert!(a.areas.deck.iter().zip(&b.areas.deck).any(|(x,y)|x.core.id!=y.core.id));
        let display=|g:&Game| g.areas.deck.iter().map(|c|(CardFace::of(c),c.creation_order())).collect::<Vec<_>>();
        assert_eq!(display(&a),display(&b));
        let mut ra=PseudoRandom::new("ORDER");let mut rb=ra.clone();
        let key=Key::new_with("birth_test");
        crate::flow::shuffle_area(&mut a.areas.deck,&mut ra,&key);
        crate::flow::shuffle_area(&mut b.areas.deck,&mut rb,&key);
        assert_eq!(display(&a),display(&b));
        let pa=crate::areas::pick_card(&mut ra,"target_test",&a.areas.deck,|_,_|true).unwrap();
        let pb=crate::areas::pick_card(&mut rb,"target_test",&b.areas.deck,|_,_|true).unwrap();
        assert_eq!(CardFace::of(&a.areas.deck[pa]),CardFace::of(&b.areas.deck[pb]));
        assert_eq!(a.areas.non_stone_sorted().iter().map(|c|CardFace::of(c)).collect::<Vec<_>>(),b.areas.non_stone_sorted().iter().map(|c|CardFace::of(c)).collect::<Vec<_>>());
        for g in [&mut a,&mut b] {g.step_observed(Action::SelectBlind).unwrap();assert!(!g.hypothetical_sort_error());}
        assert_eq!(a.areas.hand.cards.iter().map(CardFace::of).collect::<Vec<_>>(),b.areas.hand.cards.iter().map(CardFace::of).collect::<Vec<_>>());
        // A missing birth is a valid uniform-RNG label, not a certified UI
        // comparator or exact hidden chronology. A missing label is still
        // explicitly unsupported.
        let mut unknown=root.clone();
        unknown.areas.public_origins.invalidate((Suit::Spades,Rank::Two));
        unknown.resample_hidden("BIRTHW").unwrap();
        let c=unknown.areas.deck.iter_mut().find(|c|c.suit==Suit::Spades && c.rank==Rank::Two).unwrap();
        assert!(c.creation_order_available());
        assert!(!c.creation_order_exact() && !c.hypothetical_origin_valid);
        let key=c.creation_order();c.core.id=42_000;assert_eq!(c.creation_order(),key);
        unknown.areas.require_creation_order(crate::game::Area::Deck);
        assert!(!unknown.hypothetical_sort_error() && unknown.hypothetical_rng_order_approximate());
        assert_eq!(unknown.hypothetical_rng_order_reasons(), (true, false));
        assert_eq!(unknown.clone().hypothetical_rng_order_reasons(), (true, false));
        unknown.areas.deck.iter_mut().find(|c|c.suit==Suit::Spades && c.rank==Rank::Two).unwrap().hypothetical_rng_order=None;
        unknown.areas.require_creation_order(crate::game::Area::Deck);
        assert!(unknown.hypothetical_sort_error());
        assert_eq!(unknown.hypothetical_rng_order_reasons(), (true, false));
    }

    #[test]
    fn hypothetical_order_quality_separates_uncertified_ui_ties() {
        use crate::data::Back;
        let mut g = Game::new_run("QUALITY", Back::Red, crate::Stake::White);
        assert_eq!(g.hypothetical_rng_order_reasons(), (false, false));
        let mut a = PlayingCard::new(1, Suit::Spades, Rank::Two);
        let mut b = PlayingCard::new(2, Suit::Spades, Rank::Two);
        a.hypothetical_ui_key = Some(0.1);
        b.hypothetical_ui_key = Some(0.2);
        a.hypothetical_rng_order = Some((1u64 << 32) | 1);
        b.hypothetical_rng_order = Some((1u64 << 32) | 2);
        g.areas.hypothetical_ui_seed = Some(42);
        g.areas.hand.cards = vec![a, b];
        g.areas.sort_public_hand();
        assert_eq!(g.hypothetical_rng_order_reasons(), (false, true));
        assert!(g.hypothetical_rng_order_approximate());
        g.areas.require_creation_order(crate::game::Area::Hand);
        assert_eq!(g.hypothetical_rng_order_reasons(), (true, true));
        assert!(!g.hypothetical_sort_error());
        let mut copied = Areas::default();
        copied.clone_from(&g.areas);
        assert!(copied.hypothetical_approx_ui_sort_used && copied.hypothetical_approx_rng_used);
        g.reset_public_target_history();
        assert_eq!(g.hypothetical_rng_order_reasons(), (false, false));
        assert!(!g.hypothetical_rng_order_approximate());
    }

    #[test]
    fn uniform_rng_order_bijection_has_identical_marginals() {
        // Every possible Fisher-Yates index sequence for three distinct
        // physical instances has exactly one permutation for either input
        // ordering. The analogous eligible-index draw is just the inverse
        // bijection, not a claim about a fixed real seed's hidden chronology.
        let outcomes=|initial:[u8;3]| {
            let mut rows=std::collections::BTreeSet::new();
            for i in 0..3 { for j in 0..2 {
                let mut a=initial;a.swap(2,i);a.swap(1,j);
                assert!(rows.insert(a));
            }}
            rows
        };
        assert_eq!(outcomes([0,1,2]),outcomes([2,0,1]));
        assert_eq!(outcomes([0,1,2]).len(),6);
    }

    #[test]
    fn approximate_rng_order_is_private_invariant_through_round() {
        use crate::card::{CardLike,CardMask};
        use crate::data::Back;
        use crate::game::State;
        let mut root=Game::new_run("BIRTHR",Back::Red,crate::Stake::White);
        root.areas.public_origins.invalidate((Suit::Spades,Rank::Two));
        let mut a=root.clone();let mut b=root.clone();
        let ids=b.areas.deck.iter().rev().map(|c|c.core.id).collect::<Vec<_>>();
        for (c,id) in b.areas.deck.iter_mut().zip(ids) {c.core.id=id;c.orig_suit=Suit::Clubs;}
        let public=|g:&Game| g.areas.playing_cards().map(|c|(CardFace::of(c),c.creation_order())).collect::<Vec<_>>();
        for g in [&mut a,&mut b] {g.resample_hidden("BIRTHW").unwrap();assert!(!g.hypothetical_rng_order_approximate());g.step_observed(Action::SelectBlind).unwrap();assert!(g.hypothetical_rng_order_approximate() && !g.hypothetical_sort_error());}
        assert_eq!(public(&a),public(&b));
        for _ in 0..4 {
            if a.flow.state!=State::SelectingHand {break;}
            assert_eq!(a.flow.state,b.flow.state);
            let best=(1..(1u32<<a.areas.hand.cards.len())).map(CardMask::from_bits)
                .filter(|m| m.len()<=5 && a.check(Action::Play(*m)).is_ok())
                .filter_map(|m| a.clone().preview_play(m).ok().map(|score|(score,m)))
                .max_by(|x,y|x.0.total_cmp(&y.0)).unwrap().1;
            for g in [&mut a,&mut b] {g.step_observed(Action::Play(best)).unwrap();assert!(!g.hypothetical_sort_error());}
            assert_eq!(public(&a),public(&b));
            assert_eq!(a.round.chips,b.round.chips);
        }
        assert_eq!(a.flow.state,State::RoundEval,"lawful small blind cleared");
        for g in [&mut a,&mut b] {g.step_observed(Action::CashOut).unwrap();assert!(!g.hypothetical_sort_error() && g.hypothetical_rng_order_approximate());}
        assert_eq!(public(&a),public(&b));assert_eq!(a.run.dollars,b.run.dollars);
        assert_eq!(a.round.idol_card.rank,b.round.idol_card.rank);
        assert_eq!(a.round.idol_card.suit,b.round.idol_card.suit);
    }

	#[test]
	fn new_world_births_have_strict_native_age_order() {
		let mut a = Areas::default();
		a.last_id = 100;
		let mut old = PlayingCard::new(77, Suit::Hearts, Rank::Two);
		old.hypothetical_ui_key = Some(-0.2);
		a.deck.push(old);
		begin_hypothetical_births(&mut a);
		assert_eq!(hypothetical_birth_key(&a, 100), None);
		let mut first = PlayingCard::new(102, Suit::Hearts, Rank::Two);
		let mut second = PlayingCard::new(105, Suit::Hearts, Rank::Two);
		first.hypothetical_ui_key = hypothetical_birth_key(&a, 102);
		second.hypothetical_ui_key = hypothetical_birth_key(&a, 105);
		for sort in HandSort::ALL {
			assert!(old.nominal(sort) > first.nominal(sort));
			assert!(first.nominal(sort) > second.nominal(sort));
		}
		assert_eq!((old.core.id, first.core.id, second.core.id), (77, 102, 105));
	}
	#[test]
	fn checkered_origin_pairs_localize_uncertainty_and_preserve_known_sort_order() {
		let mut a = Areas::default();
		a.known_origin_suits = CHECKERED_CLASSES;
		for s in [Suit::Spades, Suit::Hearts] {
			for r in Rank::ALL {
				a.deck.push(PlayingCard::new(1, s, r));
				a.deck.push(PlayingCard::new(2, s, r));
			}
		}
		let f = Suit::Spades.index() * Rank::ALL.len() + Rank::Two.index();
		let other = Suit::Hearts.index() * Rank::ALL.len() + Rank::Two.index();
		let mut lower = a.deck.remove(0);
		let mut upper = a.deck.remove(0);
		// In both native sort modes Spades origin precedes Clubs origin.
		lower.sort_places = [Some(1); 2];
		upper.sort_places = [Some(0); 2];
		a.hand.cards.extend([lower, upper]);
		a.public_origins = super::super::origin::PublicOriginLedger::initial(crate::data::Back::Checkered,&a.playing_cards().map(CardFace::of).collect::<Vec<_>>()).unwrap();
		let plan=key_plan(&a,&TieGraph::default(),17,0).unwrap();
		plan.apply(&mut a);
		assert_eq!(a.hand.cards[0].orig_suit, Suit::Clubs);
		assert_eq!(a.hand.cards[1].orig_suit, Suit::Spades);
		for sort in HandSort::ALL {
			assert!(a.hand.cards[1].nominal(sort) > a.hand.cards[0].nominal(sort));
		}
		assert_eq!(a.hand.cards[0].core.id, 1);
		assert_eq!(a.hand.cards[1].core.id, 2);
		a.hand.cards[0].enhancement = Enhancement::Steel;
		refresh_checkered_classes(&mut a);
		assert_eq!(a.known_origin_suits & checkered_class(f), 0);
		assert_ne!(a.known_origin_suits & checkered_class(other), 0);
	}
	#[test]
	fn unowned_standard_offers_never_invalidate_pristine_origin_pairs() {
		use crate::card::{AnyCard, CardMask};
		use crate::data::{Back, TagKind};
		use crate::Stake;
		let mut root = Game::new_run("ORIGPACK", Back::Checkered, Stake::White);
		root.run.ante = 2;
		root.blind_select.skip_tags.small = Some(TagKind::Standard);
		let expected = public_origin_mask(&root.areas);
		assert_eq!(expected & CHECKERED_CLASSES, CHECKERED_CLASSES);
		let mut a = root.clone();
		let mut b = root;
		a.resample_hidden("ORIGOFF1").expect("first public world");
		b.resample_hidden("ORIGOFF2").expect("second public world");
		for g in [&mut a,&mut b] {
			g.step_observed(Action::SkipBlind).expect("legal Standard tag");
			assert_eq!(public_origin_mask(&g.areas),expected,"an unopened/unowned offer is not an acquisition");
			assert_eq!(g.areas.known_origin_suits,expected);
		}
		let offers = |g: &Game| g.areas.pack_cards.iter().map(|c| match c {
			AnyCard::Playing(c) => CardFace::of(c),
			_ => panic!("Standard playing card"),
		}).collect::<Vec<_>>();
		assert_ne!(offers(&a), offers(&b), "different sampled offers");
		// Once both unowned packs are skipped, the player-visible builds
		// are identical despite different unobserved future streams.
		let mut skipped_a = a.clone();
		let mut skipped_b = b.clone();
		for skipped in [&mut skipped_a, &mut skipped_b] {
			skipped.step_observed(Action::SkipPack).expect("skip all offers");
		}
		let mut oa = crate::obs::ObsBuf::new();
		let mut ob = crate::obs::ObsBuf::new();
		crate::obs::encode_opts(&skipped_a, &mut oa.as_mut(), true);
		crate::obs::encode_opts(&skipped_b, &mut ob.as_mut(), true);
		assert_eq!(oa.tok_i, ob.tok_i);
		assert_eq!(oa.tok_f, ob.tok_f);
		assert_eq!(oa.glob_i, ob.glob_i);
		assert_eq!(oa.glob_f, ob.glob_f);
		let selected = [&a,&b].into_iter().enumerate().find_map(|(world,g)| {
			g.areas.pack_cards.iter().enumerate().find_map(|(i,c)| match c {
				AnyCard::Playing(c) if !c.is_stone() && checkered_class(face(c)) != 0 => Some((world,i,checkered_class(face(c)))),
				_ => None,
			})
		}).expect("visible Checkered face among generated Standard offers");
		let (world,slot,bit)=selected;
		let (take,skip) = if world==0 { (&mut a,&mut b) } else { (&mut b,&mut a) };
		skip.step_observed(Action::SkipPack).expect("skip without acquisition");
		assert_eq!(public_origin_mask(&skip.areas),expected);
		let count = take.areas.playing_card_count();
		take.step_observed(Action::PickPackCard{index: u8::try_from(slot).unwrap(),targets: CardMask::EMPTY}).expect("acquire offered non-Stone");
		assert_eq!(take.areas.playing_card_count(),count+1);
		assert_eq!(public_origin_mask(&take.areas),expected & !bit);
		assert_eq!(take.areas.known_origin_suits,expected & !bit);
	}

	#[test]
	fn stone_origin_is_not_public_and_real_pips_mutation_invalidates_certificate() {
		use crate::card::CardMask;
		use crate::data::Back;
		use crate::inject::{Consumable, Inject};
		use crate::Stake;
		let mut g=Game::new_run("ORIGSTONE", Back::Checkered, Stake::White);
		let expected=public_origin_mask(&g.areas);
		let mut a=g.clone(); let mut b=g.clone();
		for (world,suit) in [(&mut a,Suit::Hearts),(&mut b,Suit::Spades)] {
			world.inject(Inject::Card { suit,rank:Rank::Seven, enhancement:Enhancement::Stone,edition:None,seal:None });
			assert_eq!(public_origin_mask(&world.areas),expected,"Stone original pips hidden");
			assert_eq!(world.areas.known_origin_suits,expected);
		}
		g.step_observed(Action::SelectBlind).expect("legal blind");
		let slot=g.areas.hand.cards.iter().position(|c|c.suit==Suit::Hearts).expect("heart target");
		let target=g.areas.hand.cards[slot];
		let source_bit=checkered_class(face(&target));
		let dest_bit=checkered_class(Suit::Spades.index()*Rank::ALL.len()+target.rank.index());
		let mut destroyed=g.clone();
		destroyed.inject(Inject::Consumable{ card:Consumable::Tarot(Tarot::HangedMan), edition:None });
		destroyed.step_observed(Action::UseConsumable{index:0,targets:[slot].into_iter().collect::<CardMask>()}).expect("destroy one original");
		assert_eq!(public_origin_mask(&destroyed.areas),expected & !source_bit);
		g.inject(Inject::Consumable{ card:Consumable::Tarot(Tarot::World), edition:None });
		g.step_observed(Action::UseConsumable{index:0,targets:[slot].into_iter().collect::<CardMask>()}).expect("visible suit transformation");
		assert_eq!(public_origin_mask(&g.areas),expected & !(source_bit|dest_bit));
	}

	#[test]
	fn sampled_origin_and_birth_keys_survive_owned_card_modification() {
		use crate::card::CardMask;
		use crate::data::Back;
		use crate::inject::{Consumable, Inject};
		use crate::Stake;
		let mut g=Game::new_run("ORIGWORLD", Back::Checkered, Stake::White);
		g.step_observed(Action::SelectBlind).expect("legal blind");
		g.resample_hidden("ORIGINWORLD").expect("clean sampled origins");
		let slot=g.areas.hand.cards.iter().position(|c|c.hypothetical_origin_valid && !c.is_stone()).expect("valid sampled card");
		let old=g.areas.hand.cards[slot];
		let bit=checkered_class(face(&old));
		assert_ne!(bit,0);
		g.inject(Inject::Consumable{card:Consumable::Tarot(Tarot::Chariot), edition:None});
		g.step_observed(Action::UseConsumable{index:0,targets:[slot].into_iter().collect::<CardMask>()}).expect("pure enhancement");
		let changed=g.areas.hand.cards.iter().find(|c|c.core.id==old.core.id).expect("same physical card");
		assert_eq!(changed.enhancement,Enhancement::Steel);
		assert_eq!((changed.orig_suit,changed.hypothetical_ui_key,changed.hypothetical_origin_valid),(old.orig_suit,old.hypothetical_ui_key,true));
		assert_eq!(public_origin_mask(&g.areas)&bit,0,"public certificate still conservative after enhancement");
		let before=*changed;
		let new=crate::flow::make_playing_card(&mut g.areas,0.0,0.0,Suit::Hearts,Rank::Three,Enhancement::Base);
		let copy=crate::flow::copy_playing_card(&mut g.areas,0.0,new);
		assert!(new.hypothetical_origin_valid && copy.hypothetical_origin_valid);
		assert!(before.hypothetical_ui_key.unwrap()>new.hypothetical_ui_key.unwrap());
		assert!(new.hypothetical_ui_key.unwrap()>copy.hypothetical_ui_key.unwrap());
		assert_ne!(new.core.id,copy.core.id);
		assert!(!g.hypothetical_sort_error());
	}

	fn card(s: Suit, r: Rank) -> CardFace {
		CardFace::of(&PlayingCard::new(0, s, r))
	}
	fn multiset(cards: &[CardFace]) -> Counts {
		let mut out = Counts::new();
		for &c in cards {
			*out.entry(c).or_default() += 1;
		}
		out
	}
	fn face_rows(t: &Transition) -> BTreeMap<Vec<CardFace>, f64> {
		let mut out = BTreeMap::new();
		for (r, _, w) in &t.rows {
			*out.entry(r.clone()).or_default() += *w;
		}
		out
	}
	fn new_faces(
		rows: BTreeMap<Vec<CardFace>, f64>, q: Counts,
	) -> Result<Transition, HiddenWorldError> {
		let n = rows.keys().next().map_or(0, Vec::len);
		Transition::new(
			rows.into_iter()
				.map(|(r, w)| ((r, TieGraph::default()), w))
				.collect(),
			q,
			u16::try_from(n + 1).map_err(|_| HiddenWorldError::ComplexMarks)?,
		)
	}

	fn evidence(n: usize) -> Evidence {
		Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: (0..n)
				.map(|i| Place {
					sorted: [Some(num::byte(i)), None],
					marks: HiddenSlotMarks {
						order_id: u16::try_from(i + 1).unwrap(),
						..HiddenSlotMarks::fresh()
					},
					..Place::default()
				})
				.collect(),
			shown: vec![],
		}
	}
	#[test]
	fn exact_fixed_counts_and_sorted_composition() {
		let h2 = card(Suit::Hearts, Rank::Two);
		let h6 = card(Suit::Hearts, Rank::Six);
		let c3 = card(Suit::Clubs, Rank::Three);
		let s4 = card(Suit::Spades, Rank::Four);
		let d5 = card(Suit::Diamonds, Rank::Five);
		let h3 = card(Suit::Hearts, Rank::Three);
		let h4 = card(Suit::Hearts, Rank::Four);
		let p = multiset(&[h2, h6, c3, s4, d5]);
		let q = multiset(&[h2, h6, h3, h4, d5]);
		let e = evidence(3);
		let t = enumerate(&e, &p, &q, Change::Suit(Suit::Hearts), 3).expect("two candidates");
		let rows = face_rows(&t);
		assert_eq!(rows.len(), 2);
		assert_eq!(rows[&vec![h4, h3, h2]], rows[&vec![h6, h4, h3]]);
		let h9 = card(Suit::Hearts, Rank::Nine);
		let q2 = multiset(&[h2, h9, h9, h9, d5]);
		let valid = t
			.rows
			.iter()
			.filter_map(|(row, _, w)| {
				projected(&q, &q2, row, Change::Rank(Rank::Nine), 3).map(|y| (y, *w))
			})
			.collect::<Vec<_>>();
		assert_eq!(valid.len(), 1);
		assert_eq!(valid[0].0, vec![h9; 3]);
		let impossible = multiset(&[h6, h9, h9, h9, h4]);
		assert!(t.rows.iter().all(|(row, ..)| {
			projected(&q, &impossible, row, Change::Rank(Rank::Nine), 3).is_none()
		}));
	}

	#[test]
	fn unequal_multiplicity_and_next_draw() {
		let h2 = card(Suit::Hearts, Rank::Two);
		let h6 = card(Suit::Hearts, Rank::Six);
		let c3 = card(Suit::Clubs, Rank::Three);
		let s4 = card(Suit::Spades, Rank::Four);
		let d5 = card(Suit::Diamonds, Rank::Five);
		let h3 = card(Suit::Hearts, Rank::Three);
		let h4 = card(Suit::Hearts, Rank::Four);
		let p = multiset(&[h2, h2, h6, c3, s4, d5]);
		let q = multiset(&[h2, h2, h6, h3, h4, d5]);
		let e = evidence(3);
		let t = enumerate(&e, &p, &q, Change::Suit(Suit::Hearts), 3).expect("two weighted worlds");
		let rows = face_rows(&t);
		assert_eq!(rows[&vec![h4, h3, h2]], 2.0 * rows[&vec![h6, h4, h3]]);
		let current = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: (1..=3)
				.map(|id| Place {
					marks: HiddenSlotMarks {
						transition_slot: id,
						..HiddenSlotMarks::fresh()
					},
					..Place::default()
				})
				.collect(),
			shown: vec![],
		};
		let (_, draw) = t
			.marginals(&current, &[h2, h2, h6, h3, h4, d5].map(as_card))
			.expect("weighted draw");
		assert!((draw[face(&as_card(h6))] - 2.0 / 9.0).abs() < 1e-10);
		let h4 = card(Suit::Hearts, Rank::Four);
		let c5 = card(Suit::Clubs, Rank::Five);
		let p = multiset(&[h2, h4, h6, c3, c5]);
		let e = evidence(2);
		let hearts =
			enumerate(&e, &p, &p, Change::Suit(Suit::Hearts), 2).expect("hearts unchanged");
		let clubs = enumerate(&e, &p, &p, Change::Suit(Suit::Clubs), 2).expect("clubs unchanged");
		let wh: f64 = hearts.rows.iter().map(|(_, _, w)| w).sum();
		let wc: f64 = clubs.rows.iter().map(|(_, _, w)| w).sum();
		assert!((wh / (wh + wc) - 0.75).abs() < 1e-10);
	}

	#[test]
	fn overlapping_tie_order_updates_by_ratio_and_never_twice() {
		let f = card(Suit::Hearts, Rank::Four);
		let pool = multiset(&[f, f, f]);
		let mut strong = TieGraph::default();
		strong.chain(&[1, 2, 3]);
		let mut weak = TieGraph::default();
		weak.chain(&[1, 3]);
		let mut t = Transition::new(
			BTreeMap::from([((vec![f; 3], strong), 0.5), ((vec![f; 3], weak), 0.5)]),
			pool.clone(),
			4,
		)
		.expect("two history hypotheses");
		let mut e = evidence(3);
		for (i, p) in e.places.iter_mut().enumerate() {
			p.marks.transition_slot = u8::try_from(i + 1).unwrap();
		}
		t.condition(&e, &pool).expect("observe second sort");
		let mut w = t.rows.iter().map(|(_, _, w)| *w).collect::<Vec<_>>();
		w.sort_by(f64::total_cmp);
		assert!((w[0] - 0.25).abs() < 1e-12);
		assert!((w[1] - 0.75).abs() < 1e-12);
		t.condition(&e, &pool).expect("repeat same evidence");
		let mut w2 = t.rows.iter().map(|(_, _, w)| *w).collect::<Vec<_>>();
		w2.sort_by(f64::total_cmp);
		assert_eq!(w.len(), w2.len());
		// Renormalization can round the same mass by one ulp; repeated
		// evidence must not apply another likelihood factor.
		assert!(w.iter().zip(w2).all(|(a, b)| (a - b).abs() < 1e-12));
	}

	#[test]
	fn public_single_delta_identifies_only_the_observed_appearance() {
		let a = card(Suit::Hearts, Rank::Four);
		let mut b = a;
		b.enhancement = crate::data::Enhancement::Steel;
		b.perma_bonus = 5.0;
		let c = card(Suit::Clubs, Rank::Five);
		let p = multiset(&[a, a, c]);
		let q = multiset(&[a, b, c]);
		assert_eq!(single_delta(&p, &q), Some((a, b)));
		assert_eq!(single_delta(&q, &p), Some((b, a)));
		assert_eq!(single_delta(&p, &p), None);
		assert_eq!(single_delta(&p, &multiset(&[b, b, c])), None);
		let m = HiddenSlotMarks::from_shown(&as_card(b));
		assert!(m.matches(&as_card(b)));
		let mut wrong = b;
		wrong.perma_bonus = 0.0;
		assert!(!m.matches(&as_card(wrong)));
	}

	#[test]
	fn visible_reveal_and_replacement_draw_update_the_exact_weights() {
		let h2 = card(Suit::Hearts, Rank::Two);
		let h6 = card(Suit::Hearts, Rank::Six);
		let h3 = card(Suit::Hearts, Rank::Three);
		let h4 = card(Suit::Hearts, Rank::Four);
		let d5 = card(Suit::Diamonds, Rank::Five);
		let q = multiset(&[h2, h6, h3, h4, d5]);
		let rows = BTreeMap::from([(vec![h4, h3, h2], 1.0), (vec![h6, h4, h3], 1.0)]);
		// H2 is in the first possible hand, but in the deck for the second.
		let mut t = new_faces(rows.clone(), q.clone()).expect("two worlds");
		assert_eq!(t.draw_member(Some(h2), false), Ok(0));
		assert_eq!(face_rows(&t), BTreeMap::from([(vec![h6, h4, h3], 1.0)]));
		// Revealing the first selected slot identifies a different world.
		let mut t = new_faces(rows, q).expect("two worlds");
		t.retire(1, Some(h4)).expect("seen slot");
		assert_eq!(t.active, vec![false, true, true]);
		assert_eq!(t.rows.len(), 1);
		assert_eq!(t.draw_member(Some(h6), false), Ok(0));
		assert_eq!(t.draw_member(None, false), Ok(4));
		assert_eq!(t.active, vec![false, true, true, true]);
		assert_eq!(&t.rows[0].0[1..], &[h3, h2, d5]);
		let e = Evidence {
			sort: HandSort::Rank,
			origin_suits: 0b1111,
			origin_visible_pairs: 0,
			places: [4, 2, 3]
				.into_iter()
				.map(|id| Place {
					marks: HiddenSlotMarks {
						transition_slot: id,
						..HiddenSlotMarks::fresh()
					},
					..Place::default()
				})
				.collect(),
			shown: vec![],
		};
		assert_eq!(
			t.current(&e, &t.rows[0].0, &t.rows[0].1)
				.expect("membership")
				.map(|(r, ..)| r),
			Some(vec![d5, h3, h2])
		);
	}

	#[test]
	fn prior_unseen_discard_is_not_transformed() {
		let h2 = card(Suit::Hearts, Rank::Two);
		let h6 = card(Suit::Hearts, Rank::Six);
		let c3 = card(Suit::Clubs, Rank::Three);
		let s4 = card(Suit::Spades, Rank::Four);
		let d5 = card(Suit::Diamonds, Rank::Five);
		let h3 = card(Suit::Hearts, Rank::Three);
		let h4 = card(Suit::Hearts, Rank::Four);
		let p = multiset(&[h2, h6, c3, s4, d5]);
		let q = multiset(&[h2, h6, h3, h4, d5]);
		let mut e = evidence(3);
		e.places[2].sorted = [None, None];
		let t = enumerate(&e, &p, &q, Change::Suit(Suit::Hearts), 2)
			.expect("fixed hand and one unseen discard");
		assert_eq!(t.rows.len(), 3);
		for (row, _, w) in &t.rows {
			assert_eq!(row[..2], [h4, h3]);
			assert!([h2, h6, d5].contains(&row[2]));
			assert_eq!(*w, 1.0);
		}
	}

	#[test]
	fn no_change_does_not_reveal_random_suit() {
		let h2 = card(Suit::Hearts, Rank::Two);
		let h4 = card(Suit::Hearts, Rank::Four);
		let c3 = card(Suit::Clubs, Rank::Three);
		let c5 = card(Suit::Clubs, Rank::Five);
		let p = multiset(&[h2, h4, c3, c5]);
		let e = evidence(2);
		assert!(changed(&p, &p, true).is_none());
		let t = enumerate(&e, &p, &p, Change::Suit(Suit::Hearts), 2).expect("hearts unchanged");
		let u = enumerate(&e, &p, &p, Change::Suit(Suit::Clubs), 2).expect("clubs unchanged");
		assert_eq!(face_rows(&t), BTreeMap::from([(vec![h4, h2], 1.0)]));
		assert_eq!(face_rows(&u), BTreeMap::from([(vec![c5, c3], 1.0)]));
		assert_eq!(
			enumerate(&e, &p, &p, Change::Suit(Suit::Diamonds), 2).unwrap_err(),
			HiddenWorldError::InfeasibleMarks
		);
	}
}
