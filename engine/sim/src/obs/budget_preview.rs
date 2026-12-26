//! Research-only capacity estimator: simulate the actual remaining hand and
//! discard budget in common publicly reseeded futures. Existing observation
//! and action schemas are unchanged. The reference policy is not the actor.

use super::top_plays_limited;
use crate::actions::Action;
use crate::card::CardMask;
use crate::data::{ALL_BLINDS, ALL_PLANETS, ALL_TAGS, HandType, TagKind};
use crate::game::{BlindSlot, Game, Phase};

/// Number of columns returned by the independent capacity preview.
pub const BUDGET_COLUMNS: usize = 9;

fn top(g: &Game) -> Vec<super::Candidate> {
	top_plays_limited(g, 8, 24)
}

fn max_score(g: &Game) -> Option<f64> {
	top(g).iter().map(|p| p.mean).max_by(f64::total_cmp)
}

/// Public-only choice used inside the reference rollout. A discard is
/// evaluated on three independent, paired public worlds before it is tried.
fn choose(g: &Game, plays: &[super::Candidate], unsupported: &mut bool) -> Option<Action> {
	let best = plays.iter().max_by(|a, b| {
		a.p_clear
			.total_cmp(&b.p_clear)
			.then(a.mean.total_cmp(&b.mean))
			.then(b.mask.len().cmp(&a.mask.len()))
	})?;
	let play = Action::Play(best.mask);
	let need = (g.blind.chips - g.round.chips).max(0.0);
	if g.round.discards_left <= 0.0
		|| best.p_clear >= 1.0
		|| best.mean * g.round.hands_left.max(1.0) >= need
	{
		return Some(play);
	}
	let full = CardMask::first(g.areas.hand.cards.len().min(24));
	let mut discards = Vec::new();
	for p in plays {
		let mask: CardMask = (full & !p.mask).indices().take(5).collect();
		let a = Action::Discard(mask);
		if !mask.is_empty() && g.check(a).is_ok() && !discards.contains(&a) {
			discards.push(a);
		}
		if discards.len() == 4 {
			break;
		}
	}
	let mut choice = play;
	let mut value = best.mean;
	for a in discards {
		let mut sum = 0.0;
		let mut n = 0;
		for i in 0..3 {
			let mut v = g.clone();
			// The common sample identifiers are independent of hidden RNG
			// and of the proposed action. No actual draw order is inspected.
			if v.resample_hidden(&format!("BP-DISC-{i}")).is_err() {
				*unsupported = true;
				return None;
			}
			let legal = v.step_observed(a).is_ok();
			if v.hypothetical_sort_error() {
				*unsupported = true;
				return None;
			}
			if legal && v.flow.phase == Phase::Round && !v.is_terminal() {
				sum += max_score(&v)?;
				n += 1;
			}
		}
		if n > 0 && sum / f64::from(n) > value {
			value = sum / f64::from(n);
			choice = a;
		}
	}
	Some(choice)
}

fn enter_round(g: &mut Game) -> bool {
	if g.flow.phase == Phase::Shop && g.step_observed(Action::EndShop).is_err() {
		return false;
	}
	if g.flow.phase == Phase::BlindSelect && g.step_observed(Action::SelectBlind).is_err() {
		return false;
	}
	g.flow.phase == Phase::Round && !g.is_terminal()
}

#[derive(Clone, Copy)]
struct RoundCapacity {
	clear: bool,
	ratio: f64,
	peak: f64,
	hands: f64,
	discards: f64,
}

fn finish_round(g: &mut Game, unsupported: &mut bool) -> Option<RoundCapacity> {
	if g.flow.phase != Phase::Round || g.is_terminal() {
		return None;
	}
	let target = g.blind.chips.max(1.0);
	let old = g.run.blinds_cleared;
	let hands = g.round.hands_left;
	let discards = g.round.discards_left;
	let mut peak: f64 = 0.0;
	let mut score = g.round.chips;
	while g.flow.phase == Phase::Round && !g.is_terminal() && g.run.blinds_cleared == old {
		let plays = top(g);
		peak = peak.max(plays.iter().map(|p| p.mean).fold(0.0, f64::max));
		let action = choose(g, &plays, unsupported)?;
		let before = g.round.hands_left + g.round.discards_left;
		g.step_observed(action).ok()?;
		if g.hypothetical_sort_error() { return None; }
		score = score.max(g.round.chips);
		// If a nonterminal action consumes no resource, the reference cannot
		// certify a completed round. Mark this sample invalid, not a loss.
		if g.flow.phase == Phase::Round
			&& g.run.blinds_cleared == old
			&& g.round.hands_left + g.round.discards_left >= before
		{
			return None;
		}
	}
	let clear = g.run.blinds_cleared > old || g.run_won();
	if clear {
		score = score.max(target);
	}
	Some(RoundCapacity {
		clear,
		ratio: score / target,
		peak: peak / target,
		hands,
		discards,
	})
}

fn world(root: &Game, plan: &[Action], seed: usize) -> Result<Option<(RoundCapacity, bool, f64)>, crate::belief::HiddenWorldError> {
	let mut g = root.clone();
	g.resample_hidden(&format!("BP-WORLD-{seed}"))?;
	let mut unsupported = false;
	let result = (|| {
	let ante = g.run.ante;
	for &a in plan {
		g.step_observed(a).ok()?;
	}
	if !enter_round(&mut g) {
		return None;
	}
	let first = finish_round(&mut g, &mut unsupported)?;
	let mut cleared = if first.clear { 1.0 } else { 0.0 };
	if first.clear {
		while g.run.ante == ante && !g.is_terminal() {
			if g.flow.phase == Phase::RoundEval {
				g.step_observed(Action::CashOut).ok()?;
			}
			if g.run.ante != ante || g.is_terminal() {
				break;
			}
			if !enter_round(&mut g) {
				return None;
			}
			let r = finish_round(&mut g, &mut unsupported)?;
			if !r.clear {
				break;
			}
			cleared += 1.0;
		}
	}
	Some((first, g.run.ante > ante || g.run_won(), cleared))
	})();
	if unsupported || g.hypothetical_sort_error() {
		Err(crate::belief::HiddenWorldError::UnsupportedTransitionTie)
	} else {
		Ok(result)
	}
}

/// Columns: valid sample fraction, next-blind clear fraction, remaining-ante
/// clear fraction, mean next-blind score ratio, lower-decile score ratio,
/// best sampled single-hand ratio, hands, discards, played blind clears.
/// A sampled peak is feasible evidence, not an exhaustive perfect-draw bound.
/// Plan steps (including moving a card before Death) are simulated in order.
/// Unresolved/illegal worlds are excluded and reported by the valid fraction.
#[must_use]
pub fn budget_preview(g: &Game, plan: &[Action], worlds: usize) -> [f32; BUDGET_COLUMNS] {
	if worlds == 0 {
		return [0.0; BUDGET_COLUMNS];
	}
	let mut results = Vec::with_capacity(worlds);
	for seed in 0..worlds {
		match world(g, plan, seed) {
			Ok(Some(v)) => results.push(v),
			Ok(None) => {},
			Err(_) => return [0.0; BUDGET_COLUMNS],
		}
	}
	if results.is_empty() {
		return [0.0; BUDGET_COLUMNS];
	}
	let n = results.len() as f64;
	let mean = |f: fn(&(RoundCapacity, bool, f64)) -> f64| results.iter().map(f).sum::<f64>() / n;
	let mut ratios: Vec<f64> = results.iter().map(|v| v.0.ratio).collect();
	ratios.sort_by(f64::total_cmp);
	let peak = results.iter().map(|v| v.0.peak).fold(0.0, f64::max);
	let values = [
		n / worlds as f64,
		mean(|v| if v.0.clear { 1.0 } else { 0.0 }),
		mean(|v| if v.1 { 1.0 } else { 0.0 }),
		mean(|v| v.0.ratio),
		ratios[(ratios.len() - 1) / 10],
		peak,
		mean(|v| v.0.hands),
		mean(|v| v.0.discards),
		mean(|v| v.2),
	];
	values.map(|x| {
		crate::num::feat(if x.is_nan() {
			0.0
		} else {
			x.clamp(-1.0e6, 1.0e6)
		})
	})
}

/// Public skip-tag facts missing from the legacy flat policy observation:
/// two offered Orbital targets, active/triggered held tag counts and held
/// Orbital target counts. Only the current ante and displayed tags are used;
/// this never exposes hidden draws or future tag assignments.
pub const TAG_CONTEXT_COLUMNS: usize = 4 * HandType::ALL.len() + 2 * ALL_TAGS.len();

#[must_use]
pub fn public_tag_context(g: &Game) -> [f32; TAG_CONTEXT_COLUMNS] {
	const H: usize = HandType::ALL.len();
	const T: usize = ALL_TAGS.len();
	let mut out = [0.0; TAG_CONTEXT_COLUMNS];
	for (i, slot) in [BlindSlot::Small, BlindSlot::Big].into_iter().enumerate() {
		if g.blind_select.skip_tags.of(slot) == Some(TagKind::Orbital)
			&& let Some(h) = g.tags.orbital(g.run.ante, slot)
		{
			out[i * H + h.index()] = 1.0;
		}
	}
	for tag in &g.tags.held {
		let triggered = usize::from(tag.triggered);
		out[2 * H + triggered * T + tag.kind.index()] += 1.0;
		if tag.kind == TagKind::Orbital
			&& let Some(h) = tag.orbital_hand
		{
			out[2 * H + 2 * T + triggered * H + h.index()] += 1.0;
		}
	}
	out
}


/// Public run-history sidecar v1: completed-round unspent discards, next
/// Ectoplasm hand-size penalty, used planet IDs (native order), and counts
/// of boss announcements/rerolls (native order). These are remembered from
/// legitimate public events, not future roll predictions. No individual
/// played-card flag is included; indistinguishable copies may be unknown.
pub const PUBLIC_HISTORY_CONTEXT_V1_COLUMNS: usize = 6 + ALL_PLANETS.len() + ALL_BLINDS.len();

#[must_use]
pub fn public_history_context_v1(g: &Game) -> [f32; PUBLIC_HISTORY_CONTEXT_V1_COLUMNS] {
	let mut out = [0.0; PUBLIC_HISTORY_CONTEXT_V1_COLUMNS];
	out[0] = crate::num::feat(g.run.unused_discards);
	out[1] = crate::num::feat(g.run.ecto_minus);
	for (i, p) in ALL_PLANETS.iter().enumerate() {
		out[2 + i] = f32::from(g.history.planets_used.contains(*p));
	}
	for (i, b) in ALL_BLINDS.iter().enumerate() {
		out[2 + ALL_PLANETS.len() + i] = crate::num::feat(f64::from(g.blind_select.bosses_used[*b]));
	}
	let at = 2 + ALL_PLANETS.len() + ALL_BLINDS.len();
	out[at] = crate::num::feat(g.round.temp_handsize.unwrap_or(0.0));
	out[at + 1] = f32::from(g.blind_select.boss_rerolled);
	out[at + 2] = f32::from(g.history.gros_michel_extinct);
	out[at + 3] = crate::num::feat(g.history.consumable_usage_tarot);
	out
}

/// Publicly seen discard pile: rank/suit counts and Stone count. Cards
/// discarded unseen are part of the unknown pool and must not enter this
/// histogram. Unlike remembered run history this is current visible data.
pub const PUBLIC_DISCARD_CONTEXT_V1_COLUMNS: usize = 53;

#[must_use]
pub fn public_discard_context_v1(g: &Game) -> [f32; PUBLIC_DISCARD_CONTEXT_V1_COLUMNS] {
	use crate::data::Rank;
	let mut out = [0.0; PUBLIC_DISCARD_CONTEXT_V1_COLUMNS];
	for c in super::tokens::seen_discards(&g.areas) {
		let i = if c.is_stone() { 52 } else { c.suit.index() * Rank::ALL.len() + c.rank.index() };
		out[i] += 1.0;
	}
	out
}

/// Per shown hand slot: exchangeable played-this-ante probability and exact
/// history availability, followed by expected owned marked count and known
/// fraction. A hidden hand slot is explicitly unavailable, not a true bit.
pub const PUBLIC_COPY_CONTEXT_V1_COLUMNS: usize = 2 * 24 + 2;

#[must_use]
pub fn public_copy_context_v1(g: &Game) -> [f32; PUBLIC_COPY_CONTEXT_V1_COLUMNS] {
	use crate::card::CardFace;
	use crate::data::BlindKind;
	let mut out = [0.0; PUBLIC_COPY_CONTEXT_V1_COLUMNS];
	let pillar = g.blind.active(BlindKind::Pillar);
	let of = |c: &crate::card::PlayingCard, visible: bool| {
		if pillar && visible { (f64::from(u8::from(c.core.debuff)), true) }
		else { g.areas.copy_history.probability(CardFace::of(c)) }
	};
	for (i, c) in g.areas.hand.cards.iter().take(24).enumerate() {
		if !c.core.face_down {
			let (p, known) = of(c, true);
			out[i] = crate::num::feat(p);
			out[24 + i] = f32::from(known);
		}
	}
	let mut n = 0usize;
	let cards = g.areas.deck.iter().map(|c| (c, false))
		.chain(g.areas.hand.cards.iter().map(|c| (c, !c.core.face_down)))
		.chain(g.areas.play.iter().map(|c| (c, !c.core.face_down)))
		.chain(g.areas.discard.iter().map(|c| (c, !c.wheel_flipped)));
	let mut groups = std::collections::BTreeMap::<_, (usize, usize, usize)>::new();
	for (c, visible) in cards {
		n += 1;
		let (count, seen, marked) = groups.entry(CardFace::of(c)).or_default();
		*count += 1;
		*seen += usize::from(visible);
		*marked += usize::from(visible && c.core.debuff);
	}
	// Added up by face: a sum in deck order would round differently for each
	// order of the hidden deck.
	for (face, (count, seen, marked)) in groups {
		if !pillar {
			let (p, known) = g.areas.copy_history.probability(face);
			out[48] += crate::num::feat(p * crate::num::float(count));
			out[49] += if known { crate::num::feat(crate::num::float(count)) } else { 0.0 };
			continue;
		}
		let (expected, known) = g.areas.copy_history.pillar_prior(face, count, seen, marked, g.run.round)
			.map_or((0.5 * crate::num::float(count-seen), false), |weights| {
				(weights.iter().enumerate().map(|(i, p)| crate::num::float(i) * p).sum::<f64>(), true)
			});
		out[48] += crate::num::feat(crate::num::float(marked) + expected);
		out[49] += crate::num::feat(crate::num::float(if known { count } else { seen }));
	}
	out[49] /= crate::num::feat(crate::num::float(n.max(1)));
	out
}
