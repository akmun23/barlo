//! Exact hard public-slot constraints, separate from the common unmarked DP.
//! Unsorted equal predicates are grouped; sorted marked slots are fixed and
//! counted against the existing rank/suit-order DP. Structural complexity
//! limits are explicit errors, never a fallback to an incompatible world.

use super::*;

const MAX_CELLS: usize = 1_000_000;
const MAX_ASSIGNMENTS: usize = 8_192;

fn constrained(p: &Place) -> bool {
	p.marks.constrained() || p.known_face_card || p.edition.is_some()
}

fn matches(p: &Place, c: &PlayingCard) -> bool {
	p.marks.matches(c)
		&& p.origin_forbidden & (1 << face(c)) == 0
		&& (!p.known_face_card || is_face_card(face(c)))
		&& p.edition.is_none_or(|e| e == c.core.edition.is_some())
}

fn finish(pool: &mut [PlayingCard], fixed: Vec<Option<usize>>) {
	let mut used = vec![false; pool.len()];
	for &i in fixed.iter().flatten() {
		used[i] = true;
	}
	let mut rest = (0..pool.len()).filter(|&i| !used[i]);
	let mut cards = Vec::with_capacity(pool.len());
	for i in fixed {
		cards.push(pool[i.unwrap_or_else(|| rest.next().expect("pool holds every place"))]);
	}
	cards.extend(rest.map(|i| pool[i]));
	pool.copy_from_slice(&cards);
}

struct Group {
	place: Place,
	slots: Vec<usize>,
	stride: usize,
}

struct Matching {
	groups: Vec<Group>,
	states: usize,
	after: Vec<f64>,
}

impl Matching {
	fn new(e: &Evidence, pool: &[PlayingCard]) -> Result<Self, HiddenWorldError> {
		let mut groups: Vec<Group> = Vec::new();
		for (i, p) in e.places.iter().enumerate().filter(|(_, p)| constrained(p)) {
			if let Some(g) = groups.iter_mut().find(|g| g.place == *p) {
				g.slots.push(i);
			} else {
				groups.push(Group {
					place: *p,
					slots: vec![i],
					stride: 0,
				});
			}
		}
		let mut states = 1usize;
		for g in &mut groups {
			g.stride = states;
			states = states
				.checked_mul(g.slots.len() + 1)
				.ok_or(HiddenWorldError::ComplexMarks)?;
		}
		let cells = (pool.len() + 1)
			.checked_mul(states)
			.filter(|&n| n <= MAX_CELLS)
			.ok_or(HiddenWorldError::ComplexMarks)?;
		let mut x = Self {
			groups,
			states,
			after: vec![0.0; cells],
		};
		x.after[pool.len() * states] = 1.0;
		for (i, c) in pool.iter().enumerate().rev() {
			for s in 0..states {
				let mut weight = x.after[(i + 1) * states + s];
				for g in &x.groups {
					let rem = x.remaining(g, s);
					if rem > 0 && matches(&g.place, c) {
						weight += num::float(rem) * x.after[(i + 1) * states + s - g.stride];
					}
				}
				x.after[i * states + s] = weight;
			}
		}
		let total = x.after[states - 1];
		if total <= 0.0 || !total.is_finite() {
			return Err(HiddenWorldError::InfeasibleMarks);
		}
		Ok(x)
	}

	fn remaining(&self, g: &Group, s: usize) -> usize {
		(s / g.stride) % (g.slots.len() + 1)
	}

	fn deal(&self, e: &Evidence, pool: &mut [PlayingCard], rng: &mut Xorshift) {
		let mut open = self
			.groups
			.iter()
			.map(|g| g.slots.clone())
			.collect::<Vec<_>>();
		let mut fixed = vec![None; e.places.len()];
		let mut s = self.states - 1;
		for (i, c) in pool.iter().enumerate() {
			if s == 0 {
				break;
			}
			let next = (i + 1) * self.states;
			let choices = iter::once((None, self.after[next + s])).chain(
				self.groups.iter().enumerate().filter_map(|(k, g)| {
					let rem = self.remaining(g, s);
					(rem > 0 && matches(&g.place, c))
						.then(|| (Some(k), num::float(rem) * self.after[next + s - g.stride]))
				}),
			);
			if let Some(k) = draw(rng, self.after[i * self.states + s], choices) {
				let n = open[k].len();
				let p = open[k].swap_remove(rng.below(n));
				fixed[p] = Some(i);
				s -= self.groups[k].stride;
			}
		}
		finish(pool, fixed);
	}

	fn marginals(&self, e: &Evidence, pool: &[PlayingCard]) -> (Vec<FaceProbs>, FaceProbs) {
		let mut forward = vec![0.0; self.states];
		forward[self.states - 1] = 1.0;
		let mut at = vec![[0.0; FACES]; self.groups.len()];
		for (i, c) in pool.iter().enumerate() {
			let mut next = vec![0.0; self.states];
			for (s, &p) in forward.iter().enumerate().filter(|(_, p)| **p > 0.0) {
				let total = self.after[i * self.states + s];
				if total <= 0.0 {
					continue;
				}
				let n = (i + 1) * self.states;
				next[s] += p * self.after[n + s] / total;
				for (k, g) in self.groups.iter().enumerate() {
					let rem = self.remaining(g, s);
					if rem > 0 && matches(&g.place, c) {
						let mass = p * num::float(rem) * self.after[n + s - g.stride] / total;
						next[s - g.stride] += mass;
						at[k][face(c)] += mass;
					}
				}
			}
			forward = next;
		}
		let mut probs = vec![[0.0; FACES]; e.places.len()];
		let mut remaining = [0.0; FACES];
		for c in pool {
			remaining[face(c)] += 1.0;
		}
		let mut grouped = vec![false; e.places.len()];
		let mut n_grouped = 0;
		for (g, weights) in self.groups.iter().zip(at) {
			n_grouped += g.slots.len();
			for &p in &g.slots {
				grouped[p] = true;
				probs[p] = weights.map(|x| x / num::float(g.slots.len()));
			}
			for (left, w) in remaining.iter_mut().zip(weights) {
				*left = (*left - w).max(0.0);
			}
		}
		let n = pool.len() - n_grouped;
		if n > 0 {
			remaining = remaining.map(|x| x / num::float(n));
		}
		for (p, known) in probs.iter_mut().zip(grouped) {
			if !known {
				*p = remaining;
			}
		}
		let draw = if pool.len() == e.places.len() {
			[0.0; FACES]
		} else {
			remaining
		};
		(probs, draw)
	}
}

struct Assignment {
	cards: Vec<usize>,
	weight: f64,
}
struct Ordered<'a> {
	e: &'a Evidence,
	marked: Vec<usize>,
	ordinary: Vec<usize>,
	dual: bool,
	choices: Vec<Assignment>,
	visits: usize,
}

impl<'a> Ordered<'a> {
	fn new(e: &'a Evidence, pool: &[PlayingCard]) -> Result<Self, HiddenWorldError> {
		let (mut marked, ordinary): (Vec<_>, Vec<_>) = (0..e.places.len()).partition(|&i| {
			let p = &e.places[i];
			p.marks.constrained()
				&& !(p.marks.only_face_mask() && p.sorted[e.sort.index()].is_some())
		});
		// More selective slots first; exact assignment weights are independent of this order.
		marked.sort_by_key(|&i| pool.iter().filter(|c| matches(&e.places[i], c)).count());
		let dual = e
			.places
			.iter()
			.all(|p| p.sorted[e.sort.index()].is_none() || p.sorted.iter().all(Option::is_some));
		let mut o = Self {
			e,
			marked,
			ordinary,
			dual,
			choices: Vec::new(),
			visits: 0,
		};
		o.walk(pool, &mut vec![false; pool.len()], &mut Vec::new())?;
		if o.choices.is_empty() {
			return Err(HiddenWorldError::InfeasibleMarks);
		}
		Ok(o)
	}

	fn relation_fits(
		&self, pool: &[PlayingCard], p: usize, card: &PlayingCard, assigned: &[usize],
	) -> bool {
		let relation = self.e.places[p].marks.relation;
		relation == 0
			|| self.marked.iter().zip(assigned).all(|(&slot, &i)| {
				self.e.places[slot].marks.relation != relation
					|| crate::card::CardFace::of(card) == crate::card::CardFace::of(&pool[i])
			})
	}

	fn walk(
		&mut self, pool: &[PlayingCard], used: &mut [bool], cards: &mut Vec<usize>,
	) -> Result<(), HiddenWorldError> {
		self.visits += 1;
		if self.visits > MAX_ASSIGNMENTS {
			return Err(HiddenWorldError::ComplexMarks);
		}
		if let Some(&p) = self.marked.get(cards.len()) {
			for (i, c) in pool.iter().enumerate() {
				if !used[i]
					&& matches(&self.e.places[p], c)
					&& self.relation_fits(pool, p, c, cards)
				{
					used[i] = true;
					cards.push(i);
					self.walk(pool, used, cards)?;
					cards.pop();
					used[i] = false;
				}
			}
		} else if let Some((b, _, tie)) = self.remaining(pool, cards)? {
			let weight = b.total() * tie;
			if weight > 0.0 {
				self.choices.push(Assignment {
					cards: cards.clone(),
					weight,
				});
			}
		}
		Ok(())
	}

	// Fix marked sorted slots as additional public face anchors. The factor
	// v!/(v+m)! for m fixed equal-face sorted slots relative to v already
	// shown ones preserves the original exact tie-order weighting.
	fn remaining(
		&self, pool: &[PlayingCard], cards: &[usize],
	) -> Result<Option<(Belief, Vec<PlayingCard>, f64)>, HiddenWorldError> {
		let mut shown = self.e.shown.clone();
		let mut tied = [0usize; FACES];
		let mut tie = 1.0;
		for s in &shown {
			tied[s.face] += 1;
		}
		for (&p, &i) in self.marked.iter().zip(cards) {
			let sorted = self.e.places[p].sorted;
			if sorted[self.e.sort.index()].is_some() {
				let f = face(&pool[i]);
				tied[f] += 1;
				if self.e.places[p].origin_exact & (1 << f) == 0 {
					tie /= num::float(tied[f]);
				}
				shown.push(Shown {
					sorted,
					face: f,
					order_id: 0,
				});
			}
		}
		if self.dual {
			for (i, a) in shown.iter().enumerate() {
				for b in &shown[..i] {
					if a.face == b.face
						&& a.sorted.iter().all(Option::is_some)
						&& b.sorted.iter().all(Option::is_some)
						&& ((a.sorted[0] < b.sorted[0]) != (a.sorted[1] < b.sorted[1]))
					{
						return Ok(None);
					}
				}
			}
		}
		let reduced = self
			.ordinary
			.iter()
			.map(|&i| self.e.places[i])
			.collect::<Vec<_>>();
		let rest = pool
			.iter()
			.enumerate()
			.filter(|(i, _)| !cards.contains(i))
			.map(|(_, c)| *c)
			.collect::<Vec<_>>();
		let sorts = [HandSort::Rank, HandSort::Suit];
		let last = [self.e.sort];
		let sorts = if self.dual { &sorts[..] } else { &last[..] };
		let mut overflow = false;
		let belief =
			Belief::count_checked(sorts, self.e.sort, &reduced, &shown, &rest, &mut overflow);
		if overflow {
			return Err(HiddenWorldError::ComplexMarks);
		}
		Ok(belief.map(|b| (b, rest, tie)))
	}

	fn deal(&self, pool: &mut [PlayingCard], rng: &mut Xorshift) -> Result<(), HiddenWorldError> {
		let total = self.choices.iter().map(|a| a.weight).sum();
		let a = draw(rng, total, self.choices.iter().map(|a| (a, a.weight)));
		let (b, mut rest, _) = self
			.remaining(pool, &a.cards)?
			.ok_or(HiddenWorldError::InfeasibleMarks)?;
		b.deal(&mut rest, rng);
		let mut dealt = vec![pool[0]; self.e.places.len()];
		for (&p, &i) in self.marked.iter().zip(&a.cards) {
			dealt[p] = pool[i];
		}
		for (&p, c) in self.ordinary.iter().zip(&rest) {
			dealt[p] = *c;
		}
		dealt.extend_from_slice(&rest[self.ordinary.len()..]);
		pool.copy_from_slice(&dealt);
		Ok(())
	}

	fn marginals(
		&self, pool: &[PlayingCard],
	) -> Result<(Vec<FaceProbs>, FaceProbs), HiddenWorldError> {
		let total: f64 = self.choices.iter().map(|a| a.weight).sum();
		let mut probs = vec![[0.0; FACES]; self.e.places.len()];
		let mut next = [0.0; FACES];
		for a in &self.choices {
			let weight = a.weight / total;
			let (b, ..) = self
				.remaining(pool, &a.cards)?
				.ok_or(HiddenWorldError::InfeasibleMarks)?;
			let (p, d) = b.marginals();
			for (&slot, &card) in self.marked.iter().zip(&a.cards) {
				probs[slot][face(&pool[card])] += weight;
			}
			for (&slot, dist) in self.ordinary.iter().zip(p) {
				for (x, y) in probs[slot].iter_mut().zip(dist) {
					*x += weight * y;
				}
			}
			for (x, y) in next.iter_mut().zip(d) {
				*x += weight * y;
			}
		}
		Ok((probs, next))
	}
}

fn unsorted(e: &Evidence) -> bool {
	e.places
		.iter()
		.all(|p| p.sorted[e.sort.index()].is_none() && p.marks.relation == 0)
}
fn check(e: &Evidence, pool: &[PlayingCard]) -> Result<(), HiddenWorldError> {
	if e.places.iter().any(|p| p.marks.unsupported) {
		return Err(HiddenWorldError::UnsupportedRelation);
	}
	if e.places.len() > pool.len() {
		return Err(HiddenWorldError::InfeasibleMarks);
	}
	Ok(())
}
pub(super) fn deal(
	e: &Evidence, pool: &mut [PlayingCard], rng: &mut Xorshift,
) -> Result<(), HiddenWorldError> {
	check(e, pool)?;
	if unsorted(e) {
		Matching::new(e, pool)?.deal(e, pool, rng);
		Ok(())
	} else {
		Ordered::new(e, pool)?.deal(pool, rng)
	}
}
pub(super) fn marginals(
	e: &Evidence, pool: &[PlayingCard],
) -> Result<(Vec<FaceProbs>, FaceProbs), HiddenWorldError> {
	check(e, pool)?;
	if unsorted(e) {
		Ok(Matching::new(e, pool)?.marginals(e, pool))
	} else {
		Ordered::new(e, pool)?.marginals(pool)
	}
}
