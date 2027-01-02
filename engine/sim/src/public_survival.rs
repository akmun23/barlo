//! Exact two-action survival counts for an ordinary, fully visible public
//! card census. The caller supplies score parameters certified for the current
//! mechanics; this module has no access to a game, deck order, or RNG.
//!
//! Physical duplicates remain distinct draw choices. For each legal first
//! mask, every clearing second-play subset requires some subset of the draw
//! pile; count the union of all size-k draws containing one such requirement.
//! Each physical subset of up to five cards is classified just once per call.

use std::{array, sync::OnceLock};

use crate::{balatro::straight_lut, data::HandType};

const HAND: usize = 8;
const CARD_TYPES: usize = 52;
const SELECT: usize = 5;
const MASKS: usize = 1 << HAND;
const CLASSES: usize = 16;
const PARAMS: usize = MASKS * CLASSES * 3;
const SCORE_LIMIT: u64 = 1 << 53; // All integer scores must be exact in f64.
const CARD_BONUS_LIMIT: i64 = 8191; // Five contributions fit in a u16.
const FLUSH_PAIR: u8 = 12;
const FLUSH_TWO_PAIR: u8 = 13;
const FLUSH_TRIPLE: u8 = 14;
const FOUR_WITH_FLUSH: u8 = 15;

/// Rejected public parameter shape/support, or valid integers beyond the
/// kernel's certified arithmetic range. Callers must distinguish these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
	InvalidInput(&'static str),
	OutOfRange(&'static str),
}

type Binomial = [[usize; SELECT + 1]; CARD_TYPES + 1];

fn binomial() -> &'static Binomial {
	static BIN: OnceLock<Binomial> = OnceLock::new();
	BIN.get_or_init(|| {
		let mut b = [[0; SELECT + 1]; CARD_TYPES + 1];
		for n in 0..=CARD_TYPES {
			b[n][0] = 1;
			for k in 1..=n.min(SELECT) {
				b[n][k] = b[n - 1][k - 1] + b[n - 1][k];
			}
		}
		b
	})
}

#[derive(Clone, Copy, Default)]
struct Info {
	class: u8,
	chips: u16,
	mult: u16,
}

#[derive(Clone, Copy, Default)]
struct Param {
	chips: u64,
	mult: u64,
	factor: u64,
}

impl Param {
	#[inline]
	fn score(self, info: Info, plasma: bool) -> u64 {
		let c = self.chips + u64::from(info.chips);
		let m = self.mult + self.factor * u64::from(info.mult);
		if plasma {
			let balance = u64::midpoint(c, m);
			balance * balance
		} else {
			c * m
		}
	}
}

struct Inputs {
	cards: Vec<u8>,
	chips: [u16; CARD_TYPES],
	mult: [u16; CARD_TYPES],
	params: Vec<[Param; CLASSES]>,
	upper: [u64; MASKS],
	plasma: bool,
}

impl Inputs {
	fn new(
		hand: &[u8], deck: &[u8], card_chips: &[i64], card_mult: &[i64], params: &[i64],
		plasma: bool,
	) -> Result<Self, Error> {
		if hand.len() != HAND || hand.len() + deck.len() > CARD_TYPES {
			return Err(Error::InvalidInput(
				"expected eight held cards and at most 52 total cards",
			));
		}
		if hand
			.iter()
			.chain(deck)
			.any(|&c| usize::from(c) >= CARD_TYPES)
		{
			return Err(Error::InvalidInput("ordinary card ID must be in 0..52"));
		}
		if card_chips.len() != CARD_TYPES || card_mult.len() != CARD_TYPES || params.len() != PARAMS
		{
			return Err(Error::InvalidInput(
				"incorrect card bonus or score parameter shape",
			));
		}
		if card_chips.iter().chain(card_mult).any(|&x| x < 0) {
			return Err(Error::InvalidInput("card bonuses must be nonnegative"));
		}
		if card_chips
			.iter()
			.chain(card_mult)
			.any(|&x| x > CARD_BONUS_LIMIT)
		{
			return Err(Error::OutOfRange("card bonus outside exact integer bound"));
		}
		let to_bonus =
			|src: &[i64]| array::from_fn(|i| u16::try_from(src[i]).expect("validated card bonus"));
		let chips = to_bonus(card_chips);
		let mult = to_bonus(card_mult);
		let chip_max = u128::from(*chips.iter().max().expect("52 bonuses")) * SELECT as u128;
		let mult_max = u128::from(*mult.iter().max().expect("52 bonuses")) * SELECT as u128;
		let mut checked = vec![[Param::default(); CLASSES]; MASKS];
		let mut upper_by_mask = [0; MASKS];
		for (mask, classes) in checked.iter_mut().enumerate() {
			if !legal(mask) {
				continue;
			}
			for (class, out) in classes.iter_mut().enumerate() {
				let at = (mask * CLASSES + class) * 3;
				let row = &params[at..at + 3];
				if row[0] < 0 || row[1] <= 0 || row[2] <= 0 {
					return Err(Error::InvalidInput(
						"score parameters require nonnegative integer chips and positive mult/factor",
					));
				}
				if row.iter().any(|&v| v.unsigned_abs() > SCORE_LIMIT) {
					return Err(Error::OutOfRange(
						"score parameter outside exact integer bound",
					));
				}
				let chips = u64::try_from(row[0]).expect("validated chips");
				let mult = u64::try_from(row[1]).expect("validated mult");
				let factor = u64::try_from(row[2]).expect("validated factor");
				let c = u128::from(chips) + chip_max;
				let m = u128::from(mult) + u128::from(factor) * mult_max;
				// Check each intermediate and the worst possible score in the
				// public model. This also prevents overflow in the hot loop.
				if c > u128::from(SCORE_LIMIT) || m > u128::from(SCORE_LIMIT) {
					return Err(Error::OutOfRange(
						"public score intermediate exceeds exact integer range",
					));
				}
				let upper = if plasma {
					u128::midpoint(c, m).pow(2)
				} else {
					c * m
				};
				if upper > u128::from(SCORE_LIMIT) {
					return Err(Error::OutOfRange(
						"public score exceeds exact integer range",
					));
				}
				upper_by_mask[mask] =
					upper_by_mask[mask].max(u64::try_from(upper).expect("bounded score"));
				*out = Param {
					chips,
					mult,
					factor,
				};
			}
		}
		Ok(Self {
			cards: hand.iter().chain(deck).copied().collect(),
			chips,
			mult,
			params: checked,
			upper: upper_by_mask,
			plasma,
		})
	}

	/// Classify a selection under the ordinary poker evaluator. The four
	/// additional classes preserve lower hand memberships of same-suit
	/// selections for stateless type Jokers; their scoring masks are unchanged.
	fn info(&self, ids: &[usize]) -> Info {
		let mut ranks = [0_u8; 13];
		let mut rank_mask = 0_usize;
		let mut highest = 0;
		let suit = self.cards[ids[0]] / 13;
		let mut flush = ids.len() == SELECT;
		for &id in ids {
			let card = self.cards[id];
			let rank = usize::from(card % 13);
			ranks[rank] += 1;
			rank_mask |= 1 << rank;
			highest = highest.max(rank);
			flush &= card / 13 == suit;
		}
		let straight = ids.len() == SELECT && straight_lut()[0][rank_mask] != 0;
		let mut groups = [0_u8; SELECT + 1];
		let mut group_rank = [0_usize; SELECT + 1];
		for (rank, &n) in ranks.iter().enumerate() {
			if n != 0 {
				groups[usize::from(n)] += 1;
				group_rank[usize::from(n)] = rank;
			}
		}
		let class = if groups[5] != 0 {
			if flush {
				HandType::FlushFive as u8
			} else {
				HandType::FiveOfAKind as u8
			}
		} else if groups[3] != 0 && groups[2] != 0 {
			if flush {
				HandType::FlushHouse as u8
			} else {
				HandType::FullHouse as u8
			}
		} else if flush && straight {
			HandType::StraightFlush as u8
		} else if groups[4] != 0 {
			if flush {
				FOUR_WITH_FLUSH
			} else {
				HandType::FourOfAKind as u8
			}
		} else if flush {
			if groups[3] != 0 {
				FLUSH_TRIPLE
			} else if groups[2] == 2 {
				FLUSH_TWO_PAIR
			} else if groups[2] != 0 {
				FLUSH_PAIR
			} else {
				HandType::Flush as u8
			}
		} else if straight {
			HandType::Straight as u8
		} else if groups[3] != 0 {
			HandType::ThreeOfAKind as u8
		} else if groups[2] == 2 {
			HandType::TwoPair as u8
		} else if groups[2] != 0 {
			HandType::Pair as u8
		} else {
			HandType::HighCard as u8
		};
		let mut info = Info {
			class,
			..Info::default()
		};
		let mut high_taken = false;
		for &id in ids {
			let card = usize::from(self.cards[id]);
			let rank = card % 13;
			let scored = match class {
				0..=3 | 5..=7 | FLUSH_PAIR | FLUSH_TWO_PAIR | FLUSH_TRIPLE => true,
				4 | FOUR_WITH_FLUSH => rank == group_rank[4],
				8 => rank == group_rank[3],
				9 | 10 => ranks[rank] == 2,
				_ => rank == highest && !high_taken,
			};
			if scored {
				info.chips += self.chips[card];
				info.mult += self.mult[card];
				high_taken = true;
			}
		}
		info
	}

	#[inline]
	fn score(&self, mask: usize, info: Info) -> u64 {
		self.params[mask][usize::from(info.class)].score(info, self.plasma)
	}
}

fn legal(mask: usize) -> bool {
	(1..=SELECT).contains(&(mask.count_ones() as usize))
}

#[derive(Clone, Copy, Default)]
struct Combo {
	bits: u64,
	// Combinadic offsets for every possible preceding held-card subset size.
	offset: [u32; SELECT + 1],
	index: u32,
}

fn combinations(
	out: &mut Vec<Combo>, n: usize, k: usize, begin: usize, depth: usize, combo: Combo,
) {
	if depth == k {
		out.push(combo);
		return;
	}
	let b = binomial();
	for i in begin..=n - (k - depth) {
		let mut next = combo;
		next.bits |= 1 << i;
		next.index += u32::try_from(b[i][depth + 1]).expect("bounded combinadic");
		for u in 0..=SELECT - k {
			next.offset[u] +=
				u32::try_from(b[i + HAND][depth + 1 + u]).expect("bounded combinadic");
		}
		combinations(out, n, k, i + 1, depth + 1, next);
	}
}

fn build_info(
	input: &Inputs, out: &mut [Info], k: usize, begin: usize, depth: usize, rank: usize,
	ids: &mut [usize; SELECT],
) {
	if depth == k {
		out[rank] = input.info(&ids[..k]);
		return;
	}
	let b = binomial();
	for (i, row) in b
		.iter()
		.enumerate()
		.take(input.cards.len() - (k - depth) + 1)
		.skip(begin)
	{
		ids[depth] = i;
		build_info(input, out, k, i + 1, depth + 1, rank + row[depth + 1], ids);
	}
}

fn combinadic(mut bits: u64) -> usize {
	let b = binomial();
	let mut rank = 0;
	let mut pos = 1;
	while bits != 0 {
		rank += b[bits.trailing_zeros() as usize][pos];
		pos += 1;
		bits &= bits - 1;
	}
	rank
}

/// Count each covered physical draw exactly once, even if several clearing
/// subsets require overlapping cards. Fixed and available are disjoint.
fn cover(win: &mut [bool], count: &mut usize, fixed: u64, mut available: u64, left: usize) {
	if left == 0 {
		let at = combinadic(fixed);
		if !win[at] {
			win[at] = true;
			*count += 1;
		}
		return;
	}
	while available.count_ones() as usize >= left {
		let bit = 1_u64 << available.trailing_zeros();
		available ^= bit;
		cover(win, count, fixed | bit, available, left - 1);
	}
}

/// All 218 legal physical selection masks of an observed eight-card hand.
/// Score parameters are indexed by actual selected mask and category.
///
/// # Errors
/// Invalid input shape, card ID, or score arithmetic outside exact integer range.
///
/// # Panics
/// Only if an internal validated eight-bit mask invariant is broken.
pub fn scores(
	hand: &[u8], card_chips: &[i64], card_mult: &[i64], params: &[i64], plasma: bool,
) -> Result<Vec<(u8, u64)>, Error> {
	let input = Inputs::new(hand, &[], card_chips, card_mult, params, plasma)?;
	let mut out = Vec::with_capacity(218);
	let mut ids = [0; SELECT];
	for mask in 1..MASKS {
		if legal(mask) {
			let mut n = 0;
			for i in 0..HAND {
				if mask & (1 << i) != 0 {
					ids[n] = i;
					n += 1;
				}
			}
			out.push((
				u8::try_from(mask).expect("8-bit mask"),
				input.score(mask, input.info(&ids[..n])),
			));
		}
	}
	Ok(out)
}

struct Prepared<'a> {
	input: &'a Inputs,
	n: usize,
	table: [Vec<Info>; SELECT + 1],
	draws: [Vec<Combo>; SELECT + 1],
	held_rank: [usize; MASKS],
	held_size: [usize; MASKS],
}

impl<'a> Prepared<'a> {
	fn new(input: &'a Inputs, n: usize) -> Self {
		let b = binomial();
		let mut table: [Vec<Info>; SELECT + 1] = array::from_fn(|_| Vec::new());
		let mut draws: [Vec<Combo>; SELECT + 1] = array::from_fn(|_| Vec::new());
		draws[0].push(Combo::default());
		for k in 1..=SELECT {
			table[k].resize(b[n + HAND][k], Info::default());
			build_info(input, &mut table[k], k, 0, 0, 0, &mut [0; SELECT]);
			draws[k].reserve_exact(b[n][k]);
			combinations(&mut draws[k], n, k, 0, 0, Combo::default());
		}
		let mut held_rank = [0; MASKS];
		let held_size: [usize; MASKS] = array::from_fn(|i| i.count_ones() as usize);
		for (mask, rank) in held_rank.iter_mut().enumerate() {
			if held_size[mask] <= SELECT {
				*rank = combinadic(mask as u64);
			}
		}
		Self {
			input,
			n,
			table,
			draws,
			held_rank,
			held_size,
		}
	}

	fn count(&self, mask: usize, k: usize, target: i64, total: usize) -> usize {
		let mut count = 0;
		if target <= 0 {
			count = total;
		} else if target.unsigned_abs() <= self.input.upper[mask] {
			let target = u64::try_from(target).expect("positive validated target");
			let kept = (MASKS - 1) ^ mask;
			let mut win = vec![false; total];
			for (t, combos) in self.draws.iter().enumerate().take(k + 1) {
				let mut choices = Vec::new();
				let mut u = kept;
				loop {
					let size = self.held_size[u] + t;
					if (1..=SELECT).contains(&size) {
						choices.push((self.held_size[u], self.held_rank[u]));
					}
					if u == 0 {
						break;
					}
					u = (u - 1) & kept;
				}
				for combo in combos {
					if t == k && win[combo.index as usize] {
						continue;
					}
					let good = choices.iter().any(|&(size, rank)| {
						let info = self.table[t + size][rank + combo.offset[size] as usize];
						self.input.score(mask, info) >= target
					});
					if !good {
						continue;
					}
					if t == k {
						win[combo.index as usize] = true;
						count += 1;
					} else {
						cover(
							&mut win,
							&mut count,
							combo.bits,
							((1_u64 << self.n) - 1) ^ combo.bits,
							k - t,
						);
					}
					if count == total {
						break;
					}
				}
				if count == total {
					break;
				}
			}
		}
		count
	}
}

/// All 218 first-mask exact success counts with an optimally selected second
/// play, over every unordered physical draw. Parameters are indexed by FIRST
/// move mask and second-play category; targets already subtract first score.
///
/// # Errors
/// Invalid input shape, card ID, draw count, or score arithmetic outside exact integer range.
///
/// # Panics
/// Only if an internal validated mask or bounded combinadic invariant is broken.
pub fn counts(
	hand: &[u8], deck: &[u8], card_chips: &[i64], card_mult: &[i64], params: &[i64],
	targets: &[i64], plasma: bool,
) -> Result<Vec<(u8, u64, u64)>, Error> {
	if !(SELECT..=CARD_TYPES - HAND).contains(&deck.len()) || targets.len() != MASKS {
		return Err(Error::InvalidInput(
			"expected 5..44 public draw cards and 256 score targets",
		));
	}
	if targets.iter().any(|v| v.unsigned_abs() > SCORE_LIMIT) {
		return Err(Error::OutOfRange(
			"score target outside exact integer bound",
		));
	}
	let input = Inputs::new(hand, deck, card_chips, card_mult, params, plasma)?;
	let n = deck.len();
	let b = binomial();
	// No combinatorial allocation if every first choice is already certain
	// or impossible under its conservative public score upper bound.
	if (1..MASKS)
		.filter(|&m| legal(m))
		.all(|m| targets[m] <= 0 || targets[m].unsigned_abs() > input.upper[m])
	{
		return Ok((1..MASKS)
			.filter(|&m| legal(m))
			.map(|m| {
				let total = b[n][m.count_ones() as usize] as u64;
				(
					u8::try_from(m).expect("8-bit mask"),
					if targets[m] <= 0 { total } else { 0 },
					total,
				)
			})
			.collect());
	}
	let prepared = Prepared::new(&input, n);
	let mut out = Vec::with_capacity(218);
	for (mask, &target) in targets.iter().enumerate().skip(1) {
		let k = prepared.held_size[mask];
		if k > SELECT {
			continue;
		}
		let total = b[n][k];
		let count = prepared.count(mask, k, target, total);
		out.push((
			u8::try_from(mask).expect("8-bit mask"),
			count as u64,
			total as u64,
		));
	}
	Ok(out)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::card::PlayingCard;
	use crate::data::{Rank, Suit};
	use crate::hand_eval::{EvalFlags, evaluate};
	use crate::rng::Xorshift;

	fn card(value: u8, id: usize) -> PlayingCard {
		PlayingCard::new(
			u32::try_from(id + 1).expect("test card id"),
			Suit::ALL[usize::from(value / 13)],
			Rank::ALL[usize::from(value % 13)],
		)
	}

	fn parameters() -> Vec<i64> {
		let mut out = vec![0; PARAMS];
		for mask in 1..MASKS {
			for class in 0..CLASSES {
				let i = (mask * CLASSES + class) * 3;
				out[i] = i64::try_from(5 + (mask + class * 19) % 70).expect("test parameter");
				out[i + 1] = i64::try_from(1 + (mask * 2 + class) % 25).expect("test parameter");
				out[i + 2] = i64::try_from(1 + (mask + class) % 3).expect("test parameter");
			}
		}
		out
	}

	fn bonuses() -> ([i64; CARD_TYPES], [i64; CARD_TYPES]) {
		let chips = array::from_fn(|i| i64::try_from(2 + (i * 17) % 57).expect("test chip bonus"));
		let mult = array::from_fn(|i| i64::try_from((i * 3) % 19).expect("test mult bonus"));
		(chips, mult)
	}

	/// Independent source of class and scored membership: the actual native
	/// poker evaluator, not the public subset classifier.
	fn native_info(hand: &[u8], chips: &[i64], mult: &[i64]) -> Info {
		let cards = hand
			.iter()
			.enumerate()
			.map(|(i, &v)| card(v, i))
			.collect::<Vec<_>>();
		let refs = cards.iter().collect::<Vec<_>>();
		let native = evaluate(&refs, EvalFlags::default());
		let top = native.top.expect("nonempty selection");
		let class = if top.hand == HandType::FourOfAKind && native.has(HandType::Flush) {
			FOUR_WITH_FLUSH
		} else if top.hand == HandType::Flush {
			if native.has(HandType::ThreeOfAKind) {
				FLUSH_TRIPLE
			} else if native.has(HandType::TwoPair) {
				FLUSH_TWO_PAIR
			} else if native.has(HandType::Pair) {
				FLUSH_PAIR
			} else {
				top.hand as u8
			}
		} else {
			top.hand as u8
		};
		let mut out = Info {
			class,
			..Info::default()
		};
		for (i, &v) in hand.iter().enumerate() {
			if top.mask & (1 << i) != 0 {
				out.chips += u16::try_from(chips[usize::from(v)]).expect("test chip");
				out.mult += u16::try_from(mult[usize::from(v)]).expect("test mult");
			}
		}
		out
	}

	fn native_score(
		mask: usize, hand: &[u8], chips: &[i64], mult: &[i64], params: &[i64], plasma: bool,
	) -> u64 {
		let info = native_info(hand, chips, mult);
		let at = (mask * CLASSES + usize::from(info.class)) * 3;
		let c = u64::try_from(params[at]).expect("test chips") + u64::from(info.chips);
		let m = u64::try_from(params[at + 1]).expect("test mult")
			+ u64::try_from(params[at + 2]).expect("test factor") * u64::from(info.mult);
		if plasma {
			u64::midpoint(c, m).pow(2)
		} else {
			c * m
		}
	}

	#[test]
	fn ordinary_public_scores_match_native_all_masks_including_duplicates() {
		let (chips, mult) = bonuses();
		let params = parameters();
		let mut rng = Xorshift::new(0x7142_5926_5358_9793);
		let examples = [
			[0, 0, 0, 0, 0, 1, 13, 26],
			[0, 0, 0, 1, 1, 1, 1, 13],
			[0, 0, 1, 1, 2, 2, 3, 4],
			[0, 1, 2, 3, 4, 4, 4, 4],
			[0, 0, 0, 0, 1, 2, 3, 4],
			[0, 1, 2, 3, 12, 4, 15, 28],
			[8, 9, 10, 11, 12, 21, 35, 48],
			[0, 13, 26, 39, 1, 14, 27, 40],
		];
		for rep in 0..160 {
			let hand = if rep < examples.len() {
				examples[rep]
			} else {
				array::from_fn(|_| u8::try_from(rng.next_u64() % 52).expect("ordinary card"))
			};
			let plasma = rep % 2 == 0;
			let got = scores(&hand, &chips, &mult, &params, plasma).expect("test public scores");
			assert_eq!(got.len(), 218);
			for (mask, score) in got {
				let selected = hand
					.iter()
					.enumerate()
					.filter_map(|(i, &v)| (mask & (1 << i) != 0).then_some(v))
					.collect::<Vec<_>>();
				assert_eq!(
					score,
					native_score(usize::from(mask), &selected, &chips, &mult, &params, plasma),
					"hand={hand:?}, mask={mask}"
				);
			}
		}
	}

	#[test]
	fn exact_counts_match_independent_physical_draw_and_native_subset_enumeration() {
		let (chips, mult) = bonuses();
		let params = parameters();
		let cases = [
			([0, 13, 2, 3, 4, 25, 36, 47], vec![1, 12, 14, 24, 38], false),
			([0, 0, 1, 1, 2, 13, 26, 39], vec![0, 1, 1, 2, 3], true),
			([0, 0, 0, 1, 1, 1, 2, 3], vec![0, 1, 2, 2, 3, 4], false),
		];
		for (hand, deck, plasma) in cases {
			let targets = (0..MASKS)
				.map(|m| i64::try_from(10_000 + (m * 211) % 45_000).expect("test target"))
				.collect::<Vec<_>>();
			let got = counts(&hand, &deck, &chips, &mult, &params, &targets, plasma)
				.expect("test exact count");
			assert_eq!(got.len(), 218);
			for (mask, wins, total) in got {
				let k = mask.count_ones();
				let kept = hand
					.iter()
					.enumerate()
					.filter_map(|(i, &v)| (mask & (1 << i) == 0).then_some(v))
					.collect::<Vec<_>>();
				let mut want = 0;
				let mut draws = 0;
				for d in 1..1_usize << deck.len() {
					if d.count_ones() != k {
						continue;
					}
					draws += 1;
					let final_hand = kept
						.iter()
						.copied()
						.chain(
							deck.iter()
								.enumerate()
								.filter_map(|(i, &v)| (d & (1 << i) != 0).then_some(v)),
						)
						.collect::<Vec<_>>();
					let clear = (1..MASKS).filter(|&m| legal(m)).any(|m| {
						let selection = final_hand
							.iter()
							.enumerate()
							.filter_map(|(i, &v)| (m & (1 << i) != 0).then_some(v))
							.collect::<Vec<_>>();
						native_score(
							usize::from(mask),
							&selection,
							&chips,
							&mult,
							&params,
							plasma,
						) >= u64::try_from(targets[usize::from(mask)]).expect("positive target")
					});
					want += u64::from(clear);
				}
				assert_eq!(
					(wins, total),
					(want, draws),
					"hand={hand:?} deck={deck:?} mask={mask}"
				);
			}
		}
	}

	#[test]
	fn exact_counts_ignore_draw_order_and_preserve_physical_multiplicity() {
		let hand = [0, 0, 1, 1, 2, 13, 26, 39];
		let mut deck = [0, 1, 1, 2, 3, 4, 13];
		let (chips, mult) = bonuses();
		let params = parameters();
		let targets = vec![45_000; MASKS];
		let a = counts(&hand, &deck, &chips, &mult, &params, &targets, true).expect("first count");
		deck.reverse();
		let b =
			counts(&hand, &deck, &chips, &mult, &params, &targets, true).expect("permuted count");
		assert_eq!(a, b);
		for (mask, _, total) in a {
			assert_eq!(
				total,
				binomial()[deck.len()][mask.count_ones() as usize] as u64
			);
		}
	}

	#[test]
	fn full_44_card_public_pool_certifies_high_impossible_target_without_enumeration() {
		let hand = [0; HAND];
		let deck = [0; CARD_TYPES - HAND];
		let (chips, mult) = bonuses();
		let params = parameters();
		let mut targets = vec![1_000_000_000; MASKS];
		targets[1] = 0;
		let out = counts(&hand, &deck, &chips, &mult, &params, &targets, false)
			.expect("bounded exact count");
		for (mask, wins, total) in out {
			assert_eq!(
				total,
				binomial()[deck.len()][mask.count_ones() as usize] as u64
			);
			assert_eq!(wins, if mask == 1 { total } else { 0 });
		}
	}

	#[test]
	fn exact_integer_score_boundary_and_odd_plasma_midpoint() {
		let hand = [0; HAND];
		let zero = [0; CARD_TYPES];
		let mut params = vec![0; PARAMS];
		for row in params.as_chunks_mut::<3>().0 {
			row.copy_from_slice(&[1 << 26, 1 << 27, 1]);
		}
		let exact = scores(&hand, &zero, &zero, &params, false).expect("2^53 integer is exact");
		assert!(exact.iter().all(|&(_, v)| v == SCORE_LIMIT));
		params[CLASSES * 3] += 1;
		assert!(matches!(
			scores(&hand, &zero, &zero, &params, false),
			Err(Error::OutOfRange(_))
		));
		for row in params.as_chunks_mut::<3>().0 {
			row.copy_from_slice(&[2, 3, 1]);
		}
		let odd = scores(&hand, &zero, &zero, &params, true).expect("odd plasma midpoint");
		assert!(odd.iter().all(|&(_, v)| v == 4));
		params[CLASSES * 3] = 1 << 28;
		assert!(matches!(
			scores(&hand, &zero, &zero, &params, true),
			Err(Error::OutOfRange(_))
		));
	}

	#[test]
	fn rejects_shape_id_bonus_and_inexact_score_ranges() {
		let hand = [0; HAND];
		let deck = [0; SELECT];
		let (chips, mult) = bonuses();
		let mut params = parameters();
		let mut targets = vec![50; MASKS];
		assert!(matches!(
			scores(&hand[..7], &chips, &mult, &params, false),
			Err(Error::InvalidInput(_))
		));
		assert!(scores(&[52; HAND], &chips, &mult, &params, false).is_err());
		assert!(counts(&hand, &deck[..4], &chips, &mult, &params, &targets, false).is_err());
		assert!(counts(&hand, &deck, &chips[..51], &mult, &params, &targets, false).is_err());
		assert!(matches!(
			scores(&hand, &[8192; CARD_TYPES], &mult, &params, false),
			Err(Error::OutOfRange(_))
		));
		targets[1] = i64::MAX;
		assert!(counts(&hand, &deck, &chips, &mult, &params, &targets, false).is_err());
		params[CLASSES * 3] = i64::MAX;
		assert!(scores(&hand, &chips, &mult, &params, false).is_err());
	}
}
