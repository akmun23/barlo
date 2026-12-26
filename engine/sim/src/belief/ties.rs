//! Public equal-face sort evidence is a partial order of latent tie keys.
//! Under the existing uniform hidden tie-order model, every ordering of N
//! distinct public identities is equally likely. The graph likelihood is
//! the number of linear extensions divided by N!. Disjoint components
//! interleave freely, and new evidence is conditioned by the likelihood
//! ratio of the union graph to the previous graph, never independently.
use std::collections::{BTreeSet, HashMap};

use super::HiddenWorldError;

const MAX_STATES: usize = 1_000_000;

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TieGraph(Vec<(u16, u16)>);
impl TieGraph {
	pub(crate) fn chain(&mut self, ids: &[u16]) {
		self.0.extend(ids.windows(2).map(|p| (p[0], p[1])));
		self.0.sort_unstable();
		self.0.dedup();
	}

	pub(crate) fn union(&mut self, other: &Self) {
		self.0.extend_from_slice(&other.0);
		self.0.sort_unstable();
		self.0.dedup();
	}

	pub(crate) fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	fn components(&self, extra: &[u16]) -> Vec<(Vec<u16>, Vec<Vec<usize>>)> {
		let mut nodes = self
			.0
			.iter()
			.flat_map(|&(a, b)| [a, b])
			.chain(extra.iter().copied())
			.collect::<BTreeSet<_>>();
		let mut out = Vec::new();
		while let Some(&first) = nodes.first() {
			let mut component = BTreeSet::from([first]);
			let mut stack = vec![first];
			nodes.remove(&first);
			while let Some(x) = stack.pop() {
				for &(a, b) in &self.0 {
					let next = if a == x {
						Some(b)
					} else if b == x {
						Some(a)
					} else {
						None
					};
					if let Some(y) = next
						&& component.insert(y)
					{
						nodes.remove(&y);
						stack.push(y);
					}
				}
			}
			let vertices = component.into_iter().collect::<Vec<_>>();
			let mut pred = vec![Vec::<usize>::new(); vertices.len()];
			for &(a, b) in &self.0 {
				if let (Ok(i), Ok(j)) = (vertices.binary_search(&a), vertices.binary_search(&b)) {
					pred[j].push(i);
				}
			}
			out.push((vertices, pred));
		}
		out
	}

	pub(crate) fn log_probability(&self) -> Result<f64, HiddenWorldError> {
		let mut total = 0.0;
		for (_, pred) in self.components(&[]) {
			if chain(&pred).is_some() {
				total -= (1..=pred.len())
					.map(|k| super::num::float(k).ln())
					.sum::<f64>();
				continue;
			}
			let bits = bits(&pred)?;
			let p = extend(0, &bits, &mut HashMap::new())?;
			if !p.is_finite() {
				return Ok(p);
			}
			total += p;
		}
		Ok(total)
	}

	/// Realize the assumed exchangeable UI tie keys, conditional on *all*
	/// witnessed order edges. Extra public nodes and anonymous deck cards
	/// have no constraints; sample interleavings exactly and assign sorted
	/// iid uniform order statistics. Raw hidden physical ids are not used.
	pub(crate) fn sample_keys(
		&self, extra: &[u16], anonymous: usize, rng: &mut crate::rng::Xorshift,
	) -> Result<(std::collections::BTreeMap<u16, f64>, Vec<f64>), HiddenWorldError> {
		let mut groups = Vec::<Vec<Option<u16>>>::new();
		for (vertices, pred) in self.components(extra) {
			let order = if let Some(order) = chain(&pred) {
				order
			} else {
				let bits = bits(&pred)?;
				let mut memo = HashMap::new();
				let total = extend(0, &bits, &mut memo)?;
				if !total.is_finite() {
					return Err(HiddenWorldError::InfeasibleMarks);
				}
				let mut used = 0u64;
				let mut out = Vec::new();
				while out.len() < bits.len() {
					let mut choices = Vec::new();
					for (i, &p) in bits.iter().enumerate() {
						if used & (1 << i) == 0 && p & !used == 0 {
							let value = extend(used | (1 << i), &bits, &mut memo)?;
							if value.is_finite() {
								choices.push((i, value));
							}
						}
					}
					let max = choices
						.iter()
						.map(|(_, x)| *x)
						.fold(f64::NEG_INFINITY, f64::max);
					let weights = choices
						.iter()
						.map(|&(i, w)| (i, (w - max).exp()))
						.collect::<Vec<_>>();
					let total = weights.iter().map(|(_, w)| w).sum();
					if total <= 0.0 {
						return Err(HiddenWorldError::InfeasibleMarks);
					}
					let i = super::draw(rng, total, weights);
					used |= 1 << i;
					out.push(i);
				}
				out
			};
			groups.push(order.into_iter().rev().map(|i| Some(vertices[i])).collect());
		}
		groups.extend((0..anonymous).map(|_| vec![None]));
		let n = groups.iter().map(Vec::len).sum();
		let mut keys = (0..n).map(|_| rng.unit()).collect::<Vec<_>>();
		keys.sort_by(|a, b| b.total_cmp(a));
		let mut public = std::collections::BTreeMap::new();
		let mut other = Vec::new();
		for (i, key) in keys.into_iter().enumerate() {
			let mut at = rng.below(n - i);
			let mut choice = None;
			for group in &mut groups {
				if at < group.len() {
					choice = group.pop();
					break;
				}
				at -= group.len();
			}
			match choice.ok_or(HiddenWorldError::InfeasibleMarks)? {
				Some(id) => {
					public.insert(id, key);
				}
				None => other.push(key),
			}
		}
		// Anonymous keys must be exchangeable over physical deck copies.
		for i in (1..other.len()).rev() {
			other.swap(i, rng.below(i + 1));
		}
		Ok((public, other))
	}

	pub(crate) fn ratio_to(&self, old: &Self) -> Result<f64, HiddenWorldError> {
		let a = self.log_probability()?;
		let b = old.log_probability()?;
		if !b.is_finite() {
			return Err(HiddenWorldError::InfeasibleMarks);
		}
		if !a.is_finite() {
			return Ok(0.0);
		}
		let ratio = (a - b).exp();
		if ratio <= 0.0 || ratio > 1.0 + 1e-10 {
			return Err(HiddenWorldError::ComplexMarks);
		}
		Ok(ratio.min(1.0))
	}
}
fn chain(pred: &[Vec<usize>]) -> Option<Vec<usize>> {
	let mut used = vec![false; pred.len()];
	let mut order = Vec::new();
	for _ in 0..pred.len() {
		let available = (0..pred.len())
			.filter(|&i| !used[i] && pred[i].iter().all(|&j| used[j]))
			.collect::<Vec<_>>();
		if available.is_empty() {
			return None;
		}
		if available.len() != 1 {
			return None;
		}
		let i = available[0];
		used[i] = true;
		order.push(i);
	}
	Some(order)
}
fn bits(pred: &[Vec<usize>]) -> Result<Vec<u64>, HiddenWorldError> {
	if pred.len() > 64 {
		return Err(HiddenWorldError::ComplexMarks);
	}
	Ok(pred
		.iter()
		.map(|p| p.iter().fold(0, |m, &j| m | (1u64 << j)))
		.collect())
}

fn log_add(a: f64, b: f64) -> f64 {
	if a == f64::NEG_INFINITY {
		return b;
	}
	if b == f64::NEG_INFINITY {
		return a;
	}
	let m = a.max(b);
	m + ((a - m).exp() + (b - m).exp()).ln()
}
fn extend(used: u64, pred: &[u64], memo: &mut HashMap<u64, f64>) -> Result<f64, HiddenWorldError> {
	let left = pred.len() - used.count_ones() as usize;
	if left == 0 {
		return Ok(0.0);
	}
	if let Some(&p) = memo.get(&used) {
		return Ok(p);
	}
	if memo.len() >= MAX_STATES {
		return Err(HiddenWorldError::ComplexMarks);
	}
	let mut total = f64::NEG_INFINITY;
	for (i, &p) in pred.iter().enumerate() {
		let bit = 1u64 << i;
		if used & bit == 0 && p & !used == 0 {
			total = log_add(total, extend(used | bit, pred, memo)?);
		}
	}
	let value = total - super::num::float(left).ln();
	memo.insert(used, value);
	Ok(value)
}

#[cfg(test)]
mod tests {
	use super::*;
	fn p(g: &TieGraph) -> f64 {
		g.log_probability().expect("tractable").exp()
	}
	#[test]
	fn exact_chain_union_and_ratio() {
		let mut old = TieGraph::default();
		old.chain(&[1, 3]);
		old.chain(&[2, 3]);
		assert!((p(&old) - 1.0 / 3.0).abs() < 1e-12);
		let mut next = old.clone();
		next.chain(&[1, 2]);
		assert!((p(&next) - 1.0 / 6.0).abs() < 1e-12);
		assert!((next.ratio_to(&old).unwrap() - 0.5).abs() < 1e-12);
		let mut same = next.clone();
		same.union(&next);
		assert_eq!(same.ratio_to(&next), Ok(1.0));
		same.chain(&[4, 5]);
		assert!((p(&same) - 1.0 / 12.0).abs() < 1e-12);
		next.chain(&[3, 1]);
		assert_eq!(p(&next), 0.0);
	}
	#[test]
	fn sampled_keys_obey_every_edge_and_are_unbiased_between_extensions() {
		let mut g = TieGraph::default();
		g.chain(&[1, 3]);
		g.chain(&[2, 3]);
		let mut left = 0;
		for seed in 0..2048 {
			let mut rng = crate::rng::Xorshift::new(crate::rng::splitmix64(seed));
			let (k, anon) = g.sample_keys(&[1, 2, 3, 4], 5, &mut rng).expect("possible");
			assert!(k[&1] > k[&3] && k[&2] > k[&3]);
			assert_eq!(anon.len(), 5);
			left += usize::from(k[&1] > k[&2]);
		}
		assert!(left.abs_diff(1024) < 128);
	}

	#[test]
	fn long_chain_counts_without_exponential_enumeration() {
		let mut g = TieGraph::default();
		g.chain(&(1..=200).collect::<Vec<_>>());
		let expected = -(1..=200).map(|n| f64::from(n).ln()).sum::<f64>();
		assert!((g.log_probability().unwrap() - expected).abs() < 1e-10);
	}
}
