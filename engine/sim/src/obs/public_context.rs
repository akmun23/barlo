//! Public context features missing from the flat observation.

use crate::data::{ALL_BLINDS, ALL_PLANETS, ALL_TAGS, HandType, TagKind};
use crate::game::{BlindSlot, Game};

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
	use crate::areas::LooseSeen;
	use crate::card::CardFace;
	use crate::data::BlindKind;
	use crate::num::{feat, float};
	use std::collections::BTreeMap;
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
	let mut groups = BTreeMap::<_, (usize, usize, usize)>::new();
	// What the history cannot tell apart, which its law is over, and the
	// debuffs of the cards it can.
	let mut loose = LooseSeen::new();
	let mut debuffs = BTreeMap::new();
	for (c, visible) in cards {
		n += 1;
		let face = CardFace::of(c);
		let (count, seen, marked) = groups.entry(face).or_default();
		*count += 1;
		*seen += usize::from(visible);
		*marked += usize::from(visible && c.core.debuff);
		let unnamed = loose.entry(face).or_default();
		if !g.areas.copy_history.identified(c.core.id) {
			unnamed[0] += 1;
			unnamed[1] += usize::from(visible);
			unnamed[2] += usize::from(visible && c.core.debuff);
		} else if visible {
			debuffs.insert(c.core.id, c.core.debuff);
		}
	}
	let unseen = if pillar {
		g.areas.copy_history.pillar_unseen(&loose, &debuffs)
	} else {
		BTreeMap::new()
	};
	// Added up by face: a sum in deck order would round differently for each
	// order of the hidden deck.
	for (face, (count, seen, marked)) in groups {
		if !pillar {
			let (p, known) = g.areas.copy_history.probability(face);
			out[48] += crate::num::feat(p * crate::num::float(count));
			out[49] += if known { crate::num::feat(crate::num::float(count)) } else { 0.0 };
			continue;
		}
		let (expected, known) = unseen[&face]
			.map_or((0.5 * float(count-seen), false), |e| (e, true));
		out[48] += feat(float(marked) + expected);
		out[49] += feat(float(if known { count } else { seen }));
	}
	out[49] /= crate::num::feat(crate::num::float(n.max(1)));
	out
}
