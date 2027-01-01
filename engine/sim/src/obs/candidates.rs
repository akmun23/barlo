//! Play candidates: a cheap ranking of the legal plays, the shared chance
//! scenarios they are previewed in, and the [`top_plays`] summary.

use std::collections::HashSet;
use std::mem;

use super::layout::shown_hand;
use crate::actions::{Action, forced_mask};
use crate::belief::HiddenWorldError;
use crate::card::{CardFace, CardMask, PlayingCard};
use crate::data::{HandType, Joker};
use crate::game::{Areas, Blind, Game, Hand, HandLevels, Phase, Scratch};
use crate::hand_eval::EvalFlags;
use crate::rng::{self, PseudoRandom, Xorshift};
use crate::{areas, hand_eval, num, round, run};

/// Plays a build preview simulates per hand (the best by a cheap joker-free
/// estimate).
pub const PREVIEW_PLAYS: usize = 6;
/// Plays previewed per decision for candidates (ranked by a cheap
/// joker-free estimate first).
pub const PREVIEW_BUDGET: usize = 64;
/// Chance scenarios per play whose score depends on luck (for the best
/// `PREVIEW_REFINE` of them by their first scenario; the others are dropped).
pub const PREVIEW_SAMPLES: usize = 6;
/// Chance plays per decision previewed on all `PREVIEW_SAMPLES` scenarios:
/// the best by their first scenario.
pub const PREVIEW_REFINE: usize = 16;

/// What a play scores in one chance scenario.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayPreview {
	pub score: f64,
	/// Whether the score depended on chance (any random draw happened).
	pub chance: bool,
}

/// Whether anything that affects scoring is face down (hand cards or
/// jokers); previews would then reveal hidden information.
#[must_use]
pub fn hidden_scoring_state(areas: &Areas) -> bool {
	face_down_hand(areas) || face_down_jokers(areas)
}

/// A preview must not score a Stone's unknown original pips after a Joker
/// strips its enhancement (Vampire, or Midas Mask with Pareidolia).
/// This is not a restriction on the player's legal play.
#[must_use]
pub fn reveals_stone_pips(areas: &Areas, mask: CardMask) -> bool {
	!(mask & unknown_stone_mask(areas)).is_empty()
}

/// Future blind previews must include currently debuffed owned Jokers,
/// since a new blind may activate them again. Immediate plays use active
/// Jokers. The caller separately handles concealed Joker identities.
pub(super) fn stone_revealing_jokers(areas: &Areas, future: bool) -> bool {
	let has = |j| if future { areas.owns_joker(j) } else { areas.has_joker(j) };
	has(Joker::Vampire) || (has(Joker::MidasMask) && has(Joker::Pareidolia))
}

fn unknown_stone_mask(areas: &Areas) -> CardMask {
	if !stone_revealing_jokers(areas, false) { return CardMask::EMPTY; }
	areas.hand.cards.iter().take(CardMask::CAPACITY).enumerate()
		.filter(|(_, c)| c.is_stone() && !c.core.debuff).map(|(i, _)| i).collect()
}

/// Whether a hand card is face down.
pub(super) fn face_down_hand(areas: &Areas) -> bool {
	areas.hand.cards.iter().any(|c| c.core.face_down)
}

/// Whether a joker is face down.
pub(super) fn face_down_jokers(areas: &Areas) -> bool {
	areas.jokers.iter().any(|c| c.core.face_down)
}

/// The preview of playing `mask` now on a copy of the game (made in
/// `scratch`) that uses the chance scenario `alt` (a reseeded RNG). `None`
/// if the play is not legal.
#[must_use]
pub fn preview_score(
	scratch: &mut Scratch, g: &Game, mask: CardMask, alt: &PseudoRandom,
) -> Option<PlayPreview> {
	preview_in(scratch.trial(g, alt), mask)
}

/// The preview of playing `mask` in `copy`, which is spent on it.
pub(super) fn preview_in(copy: &mut Game, mask: CardMask) -> Option<PlayPreview> {
	if copy.hypothetical_sort_error() { return None; }
	let before = copy.rng.draws();
	let score = copy.preview_play(mask).ok()?;
	if copy.hypothetical_sort_error() { return None; }
	Some(PlayPreview {
		score,
		chance: copy.rng.draws() != before,
	})
}

/// `g` with its face-down jokers dealt again: from what the player's actions
/// showed of them (see [`joker_belief`](crate::joker_belief)), the row at the
/// share `at` of the posterior or an order of the jokers last known, else in a
/// shuffle by `seed`. Each keeps the visible jokers and the sell legality of
/// every face-down slot.
fn dealt_jokers(g: &Game, seed: u64, at: f64) -> Game {
	let mut c = g.clone();
	let belief = mem::take(&mut c.joker_belief);
	if !belief.deal(&mut c.areas.jokers, &mut c.history, at) {
		run::permute_face_down_jokers(&mut c.areas.jokers, |down| {
			rng::splitmix_shuffle(down, seed);
		});
	}
	c
}

/// A scored play: its score over the chance scenarios it was previewed in
/// (see [`top_plays`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
	pub mask: CardMask,
	/// The mean score.
	pub mean: f64,
	/// The lowest score.
	pub min: f64,
	/// The highest score.
	pub max: f64,
	/// Fraction of scenarios that reach the chips still needed.
	pub p_clear: f64,
}

impl Candidate {
	/// The summary of the play `mask` over the scores it sampled; `need` is
	/// the chips still needed to clear the blind.
	fn of(mask: CardMask, scores: &[f64], need: f64) -> Candidate {
		let n = num::float(scores.len());
		Candidate {
			mask,
			mean: scores.iter().sum::<f64>() / n,
			min: scores.iter().copied().fold(f64::INFINITY, f64::min),
			max: scores.iter().copied().fold(f64::NEG_INFINITY, f64::max),
			p_clear: num::float(scores.iter().filter(|&&s| s >= need).count()) / n,
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rough {
	pub mask: CardMask,
	pub estimate: f64,
	/// The play's scoring core: its hand type and scoring cards. `None` for a
	/// play the blind makes score nothing.
	pub core: Option<(HandType, CardMask)>,
}

/// Cheap estimate used to pick which plays to preview (hand
/// level chips plus the scoring cards' chips, times the hand level mult),
/// and the play's scoring core: its hand type and scoring cards (plays with
/// the same core differ only in kickers, which add nothing to the estimate).
/// A play the blind makes score nothing gets an estimate of 0 and no core,
/// behind every other play.
pub(super) fn rough_score(
	areas: &Areas, blind: &Blind, hands: &HandLevels, mask: CardMask, flags: EvalFlags,
) -> Rough {
	// Stack arrays as long as the longest play: this runs for every subset.
	let first = mask.lowest().expect("a play selects a card");
	let (mut idx, mut cards, mut n) = (
		[0usize; Hand::HIGHLIGHT_LIMIT],
		[&areas.hand.cards[first]; Hand::HIGHLIGHT_LIMIT],
		0,
	);
	for i in mask.indices().take(Hand::HIGHLIGHT_LIMIT) {
		(idx[n], cards[n]) = (i, &areas.hand.cards[i]);
		n += 1;
	}
	let top = hand_eval::evaluate(&cards[..n], flags)
		.top
		.expect("a play of at least one card is a hand");
	if round::debuffs_play(blind, n, top.hand) {
		return Rough {
			mask,
			estimate: 0.0,
			core: None,
		};
	}
	let l = &hands[top.hand];
	let mut chips = l.chips;
	let mut core = CardMask::EMPTY;
	let splash = areas.has_joker(Joker::Splash);
	for (k, c) in cards[..n].iter().enumerate() {
		if splash || top.mask >> k & 1 == 1 || c.is_stone() {
			chips += c.chip_bonus();
			core.insert(idx[k]);
		}
	}
	Rough {
		mask,
		estimate: chips * l.mult,
		core: Some((top.hand, core)),
	}
}

/// The `n` plays worth simulating, from their [`rough_score`]s: the smallest
/// play of each scoring core first, best estimate first, then the other
/// plays by estimate. Ranked by the estimate
/// alone, kicker variants of one core fill the budget and crowd out the plays
/// that hold cards back (Steel cards, Baron, Mime, Shoot the Moon).
pub(super) fn shortlist(plays: Vec<Rough>, n: usize) -> Vec<CardMask> {
	shortlist_entries(plays, n).into_iter().map(|p| p.mask).collect()
}

fn shortlist_entries(mut plays: Vec<Rough>, n: usize) -> Vec<Rough> {
	plays.sort_by(|a, b| {
		b.estimate
			.total_cmp(&a.estimate)
			.then(a.mask.len().cmp(&b.mask.len()))
			.then(a.mask.cmp(&b.mask))
	});
	let mut seen = HashSet::new();
	let (mut out, rest): (Vec<_>, Vec<_>) = plays.into_iter().partition(|p| seen.insert(p.core));
	out.extend(rest);
	out.truncate(n);
	out
}

/// Two jokers pay for what is no longer held, so their best play often
/// carries kickers that no scoring core has: Blackboard (every card held is
/// black) and Raised Fist (the lowest rank held). With them, the plays to
/// try beside `cores` (the best scoring cores of the hand, best first):
/// for Blackboard the best two that can take every card that is not black
/// along, for Raised Fist the best two with the lowest ranks added.
pub(super) fn kicker_plays(areas: &Areas, cores: &[CardMask], nh: usize) -> Vec<CardMask> {
	let (board, fist) = (
		areas.owns_joker(Joker::Blackboard),
		areas.owns_joker(Joker::RaisedFist),
	);
	if !(board || fist) {
		return Vec::new();
	}
	let smeared = areas.smeared();
	let red: CardMask = (0..nh)
		.filter(|&i| !areas.hand.cards[i].is_black(smeared))
		.collect();
	let mut low: Vec<usize> = (0..nh).collect();
	low.sort_by_key(|&i| {
		let c = &areas.hand.cards[i];
		// Stones have no public rank and Raised Fist ignores them.
		(c.is_stone(), (!c.is_stone()).then_some(c.rank), i)
	});
	let with_low = |m: CardMask| {
		let add: CardMask = low
			.iter()
			.copied()
			.filter(|&i| !m.contains(i))
			.take(Hand::HIGHLIGHT_LIMIT.saturating_sub(m.len()))
			.collect();
		m | add
	};
	let clears = cores
		.iter()
		.filter(|&&m| board && (red & !m).len() + m.len() <= Hand::HIGHLIGHT_LIMIT)
		.take(2)
		.map(|&m| m | red);
	clears
		.chain(
			cores
				.iter()
				.take(if fist { 2 } else { 0 })
				.map(|&m| with_low(m)),
		)
		.collect()
}

/// The chance scenarios a decision's plays are previewed in: the same
/// scenarios for every play, seeded from visible state only, so they differ
/// between decisions but not between candidates or under `resample_hidden`.
#[derive(Debug)]
pub struct Scenarios<'game> {
	g: &'game Game,
	/// The reseeded RNG of each scenario.
	alts: Vec<PseudoRandom>,
	/// With something face down, each scenario's own world: face-down hand
	/// cards redealt from the unseen pool, face-down jokers (which hide
	/// only their order) spread evenly over the posterior of the scores and
	/// money seen, or without one in a shuffle of a canonical order. Against
	/// The Hook, which picks its cards by their hidden creation order, the
	/// hand counts as created from left to right. Else empty.
	views: Vec<Game>,
	/// Whether something is face down.
	face_down: bool,
}

/// What the scenario seed hashes of a hand card: its face and debuff, or for
/// a face-down card only that it is there (a suit word above every face's).
fn seen_words(c: &PlayingCard) -> [u64; 7] {
	const FACE_DOWN: [u64; 7] = [99, 0, 0, 0, 0, 0, 0];
	if c.core.face_down {
		return FACE_DOWN;
	}
	let face = CardFace::of(c).to_codes();
	[
		u64::from(face.suit) + 1,
		u64::from(face.rank),
		u64::from(face.enhancement),
		u64::from(face.edition),
		u64::from(face.seal),
		u64::from(c.core.debuff),
		face.perma_bonus,
	]
}

impl<'game> Scenarios<'game> {
	/// The first `samples` scenarios of `g`'s decision.
	#[must_use]
	pub fn new(g: &'game Game, samples: usize) -> Result<Scenarios<'game>, crate::belief::HiddenWorldError> {
		if g.hypothetical_sort_error() {
			return Err(crate::belief::HiddenWorldError::UnsupportedTransitionTie);
		}
		// The hand as the player sees it (card ids are hidden state).
		let hand_id = g
			.areas
			.hand
			.cards
			.iter()
			.fold(rng::FNV_OFFSET_BASIS, |h, c| {
				seen_words(c).into_iter().fold(h, rng::fnv1a)
			});
		let base = format!(
			"PV{}~{}~{}~{}~{hand_id:x}",
			g.run.ante, g.run.round, g.round.hands_played, g.round.discards_used
		);
		let alts: Vec<PseudoRandom> = (0..samples)
			.map(|i| PseudoRandom::new_untraced(&format!("{base}~{i}")))
			.collect();
		let hidden_hand = face_down_hand(&g.areas);
		let shuffled = face_down_jokers(&g.areas);
		// Evenly spaced shares from a random start: each scenario alone, the
		// first one too, is a fair draw.
		let share = Xorshift::new(rng::splitmix64(hand_id)).unit();
		let hook = g.blind.active(crate::data::BlindKind::Hook);
		// Hook alone changes only slot annotations. All RNGs use the same view.
		let view_count = if shuffled || hidden_hand { samples } else { usize::from(hook && samples > 0) };
		let views: Vec<Game> = if view_count > 0 {
			(0..view_count)
				.map(|i| {
					let mut v = if shuffled {
						let at = (share + num::float(i) / num::float(samples)).fract();
						dealt_jokers(g, hand_id ^ num::index64(i), at)
					} else {
						g.clone()
					};
					if shuffled {
						// Remember the text visible in the actual public roster, not the
						// sampled one. Unseen targets draw independently of physical RNG
						// and are common to every candidate in this scenario.
						v.round.observe_targets(&g.areas, g.shop.open, g.pack.open.is_some());
						let mut target_rng = PseudoRandom::new_untraced(&format!("{base}~TARGET~{i}"));
						v.round.resample_targets(&mut target_rng);
					}
					if hidden_hand {
						// A world consistent with what the player sees, independent of the
						// hidden assignment.
						let seed = hand_id.rotate_left(17) ^ (num::index64(i) + 1);
						let pillar = v.blind.active(crate::data::BlindKind::Pillar).then_some(v.run.round);
						areas::redeal_unseen(
							&mut v.areas,
							|c| (CardFace::of(c), c.core.debuff && pillar.is_none()),
							|pool| rng::splitmix_shuffle(pool, seed),
							!seed,
						)?;
						// Natural Pillar does not conceal hands. Diagnostic hidden roots
						// nevertheless must not use a raw latent debuff in a preview.
						if pillar.is_some() {
							areas::resample_copy_history(&mut v.areas, pillar, seed);
							if areas::withhold_guessed_pillar(&mut v.areas, &v.blind) {
								return Err(HiddenWorldError::UnsupportedTransitionTie);
							}
						}
					}
					if hook {
						for (slot, c) in (0u32..).zip(&mut v.areas.hand.cards) {
							c.hypothetical_birth_order = Some(slot);
							c.hypothetical_rng_order = Some(u64::from(slot));
						}
					}
					if v.hypothetical_sort_error() { return Err(HiddenWorldError::UnsupportedTransitionTie); }
					Ok(v)
				})
				.collect::<Result<Vec<_>, _>>()?
		} else {
			Vec::new()
		};
		Ok(Scenarios { g, alts, views, face_down: shuffled || hidden_hand })
	}

	/// Whether something is face down, so that every play is a chance play.
	fn hidden(&self) -> bool {
		self.face_down
	}

	/// The game of scenario `i`.
	///
	/// # Panics
	///
	/// If there are own worlds and `i` is not below the `samples` given to
	/// [`Scenarios::new`].
	#[must_use]
	pub fn view(&self, i: usize) -> &Game {
		match self.views.as_slice() {
			[] => self.g,
			[only] => only,
			views => &views[i],
		}
	}

	/// The reseeded RNG of scenario `i`.
	///
	/// # Panics
	///
	/// If `i` is not below the `samples` given to [`Scenarios::new`].
	#[must_use]
	pub fn alt(&self, i: usize) -> &PseudoRandom {
		&self.alts[i]
	}
}

/// A play and its preview in the first scenario.
#[derive(Clone, Copy)]
struct FirstPreview {
	mask: CardMask,
	preview: PlayPreview,
}

/// The plays to simulate: the `n` best by the cheap estimate (see
/// [`shortlist`]), and the kicker plays Blackboard and Raised Fist ask for.
/// Ranked on a view's areas, blind and hand levels: face-down identities must
/// not choose the previewed plays.
fn plays_to_preview(
	g: &Game, view: &Game, n: usize, hand_limit: usize,
	safe: impl Fn(CardMask) -> bool,
) -> Vec<CardMask> {
	let (view_areas, view_blind, view_hands) = (&view.areas, &view.blind, &view.hands);
	let nh = shown_hand(&g.areas.hand.cards).len().min(hand_limit);
	let flags = view_areas.eval_flags();
	let Some(forced) = forced_mask(&g.areas.hand.cards) else {
		return Vec::new();
	};
	if !forced.fits(nh) {
		return Vec::new();
	}
	// Round play legality is exactly 1..=HIGHLIGHT_LIMIT and the forced
	// selection. Enumerate only actor-addressable masks, not every other
	// discard and consumable action or unavailable card position.
	let mut rough = Vec::new();
	CardMask::for_each_subset(nh, Hand::HIGHLIGHT_LIMIT, |mask| {
		if mask.contains_all(forced) {
			let p = rough_score(view_areas, view_blind, view_hands, mask, flags);
            if safe(mask) { rough.push(p); }
		}
	});
	let chosen = shortlist_entries(rough, n);
    let mut plays: Vec<_> = chosen.into_iter().map(|p| p.mask).collect();
	// The cores come first in the shortlist; on a view, like the ranking.
	for m in kicker_plays(view_areas, &plays[..plays.len().min(PREVIEW_PLAYS)], nh) {
		if !plays.contains(&m) && m.fits(nh) && safe(m) && g.check(Action::Play(m)).is_ok() {
            plays.push(m);
		}
	}
	plays
}

/// The `k` best plays (by probability of clearing the blind, then mean
/// score) over shared chance scenarios. Plays are first ranked by a cheap
/// estimate and only the best `PREVIEW_BUDGET` are simulated, once each;
/// the `PREVIEW_REFINE` best plays whose score depended on chance are then
/// simulated on `PREVIEW_SAMPLES` scenarios in total, and the other chance
/// plays are dropped (a single sample is not a fair estimate). With
/// face-down hand cards or jokers every play is a chance play, previewed in
/// worlds that do not reveal them (see [`Scenarios`]).
#[must_use]
pub fn top_plays(g: &Game, k: usize) -> Vec<Candidate> {
	top_plays_limited(g, k, CardMask::CAPACITY)
}

/// Public scoring of one exact ordered PLAY, independent of proposal-table coverage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrderedPlayPreview {
    Unavailable,
    Hidden,
    Estimated { score: Candidate, deterministic: bool, samples: usize },
}

/// Scores only through the original scored-event boundary, not the next draw,
/// shop or terminal continuation. Hidden scoring and latent Stone pips are
/// explicitly withheld; a sampled clear fraction of one is not certainty.
#[must_use]
pub fn ordered_play_preview(g: &Game, order: &[usize]) -> OrderedPlayPreview {
    use OrderedPlayPreview::{Unavailable, Hidden, Estimated};
    if g.flow.phase != Phase::Round || g.hypothetical_sort_error() {
        return Unavailable;
    }
    let Some((moves, n, mask)) = crate::balatro::ordered_play_plan(g.areas.hand.cards.len(), order) else {
        return Unavailable;
    };
    if hidden_scoring_state(&g.areas) {
        return Hidden;
    }
    let original: CardMask = order.iter().copied().collect();
    if g.check(Action::Play(original)).is_err() {
        return Unavailable;
    }
    if reveals_stone_pips(&g.areas, original) {
        return Hidden;
    }
    let Ok(scenarios) = Scenarios::new(g, PREVIEW_SAMPLES) else {
        return Unavailable;
    };
    let need = (g.blind.chips - g.round.chips).max(0.0);
    if !need.is_finite() {
        return Unavailable;
    }
    let mut scratch = Scratch::default();
    let mut scores = [0.0; PREVIEW_SAMPLES];
    let mut sampled = 0;
    let mut chance = false;
    for (i, score) in scores.iter_mut().enumerate() {
        let copy = scratch.trial(scenarios.view(i), scenarios.alt(i));
        let before = copy.rng.draws();
        for &(from, to) in &moves[..n] {
            if crate::actions::try_out(copy, Action::MoveHand {from, to}).is_err() {
                return Unavailable;
            }
        }
        let reorder_chance = copy.rng.draws() != before;
        // The helper shared with preview_score checks the exact native score
        // and stops before future-hand/end-of-round RNG.
        let Some(p) = preview_in(copy, mask) else { return Unavailable; };
        if !p.score.is_finite() || p.score < 0.0 || copy.hypothetical_sort_error() {
            return Unavailable;
        }
        *score = p.score;
        sampled += 1;
        chance |= reorder_chance || p.chance;
        // No RNG draw at all on a completely visible scored path means this
        // exact immediate score does not depend on the scenario seed.
        if i == 0 && !chance {
            break;
        }
    }
    let score = Candidate::of(original, &scores[..sampled], need);
    if !score.mean.is_finite() {
        return Unavailable;
    }
    Estimated { score, deterministic: !chance, samples: sampled }
}

/// Same scoring physics, but only candidates whose picks the caller can address.
#[must_use]
pub fn top_plays_limited(g: &Game, k: usize, hand_limit: usize) -> Vec<Candidate> {
	if k == 0 || g.flow.phase != Phase::Round {
		return Vec::new();
	}
	let Ok(scenarios) = Scenarios::new(g, PREVIEW_SAMPLES) else { return Vec::new(); };
	let view = scenarios.view(0);
	let unsafe_stones = if scenarios.hidden() {
		(0..PREVIEW_SAMPLES).fold(CardMask::EMPTY, |all, i| all | unknown_stone_mask(&scenarios.view(i).areas))
	} else { unknown_stone_mask(&view.areas) };
	let plays = plays_to_preview(
		g,
		view,
		PREVIEW_BUDGET.max(k),
		hand_limit,
		|mask| (mask & unsafe_stones).is_empty(),
	);
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let mut scratch = Scratch::default();
	let mut first: Vec<FirstPreview> = plays
		.iter()
		.filter_map(|&mask| {
			let p = preview_in(scratch.trial(scenarios.view(0), &scenarios.alts[0]), mask)?;
			let preview = PlayPreview {
				chance: p.chance || scenarios.hidden(),
				..p
			};
			Some(FirstPreview { mask, preview })
		})
		.collect();
	let mut chance: Vec<&FirstPreview> = first.iter().filter(|f| f.preview.chance).collect();
	chance.sort_by(|a, b| {
		b.preview
			.score
			.total_cmp(&a.preview.score)
			.then(a.mask.cmp(&b.mask))
	});
	let refined: Vec<CardMask> = chance.iter().take(PREVIEW_REFINE).map(|f| f.mask).collect();
	first.retain(|f| !f.preview.chance || refined.contains(&f.mask));
	let mut out: Vec<Candidate> = first
		.iter()
		.filter_map(|&FirstPreview { mask, preview }| {
			let (mut scores, mut sampled) = ([preview.score; PREVIEW_SAMPLES], 1);
			if preview.chance {
				for (i, alt) in scenarios.alts.iter().enumerate().skip(1) {
					// A score on only the successful worlds would bias the estimate.
					let p = preview_in(scratch.trial(scenarios.view(i), alt), mask)?;
					scores[sampled] = p.score;
					sampled += 1;
				}
			}
			Some(Candidate::of(mask, &scores[..sampled], need))
		})
		.collect();
	out.sort_by(|a, b| {
		b.p_clear
			.total_cmp(&a.p_clear)
			.then(b.mean.total_cmp(&a.mean))
			.then(a.mask.len().cmp(&b.mask.len()))
			.then(a.mask.cmp(&b.mask))
	});
	out.truncate(k);
	out
}

#[cfg(test)]
mod ordered_play_preview_tests {
    use super::*;
    use crate::data::{Back, BlindKind, Edition, Enhancement, Rank, Suit};
    use crate::inject::Inject;
    use crate::Stake;

    fn game() -> Game {
        let mut g = Game::new_run("ORDPREV", Back::Red, Stake::White);
        g.step(Action::SelectBlind).unwrap();
        g
    }

    fn result(g: &Game, order: &[usize]) -> (f64, f64, bool, usize) {
        match ordered_play_preview(g, order) {
            OrderedPlayPreview::Estimated {score, deterministic, samples} =>
                (score.mean, score.p_clear, deterministic, samples),
            other => panic!("unexpected preview {other:?}"),
        }
    }

    #[test]
    fn concealed_joker_target_previews_use_only_public_target_knowledge() {
        use crate::round::{IdolCard, MailRank};
        for back in [Back::Red, Back::Checkered, Back::Erratic, Back::Ghost] {
            let mut g = Game::new_run("JOKERTARGETVIEW", back, Stake::White);
            g.step(Action::SelectBlind).unwrap();
            for joker in [Joker::Idol, Joker::Mail, Joker::Ancient, Joker::Castle] {
                g.inject(Inject::joker(joker));
            }
            for c in &mut g.areas.jokers { c.core.face_down = true; }
            g.reset_public_target_history();
            let mut other = g.clone();
            other.round.idol_card = IdolCard { rank: Rank::Jack, suit: Suit::Clubs, id: Some(Rank::Jack) };
            other.round.mail_rank = MailRank { rank: Rank::Jack, id: Some(Rank::Jack) };
            other.round.ancient_suit = Suit::Clubs;
            other.round.castle_suit = Suit::Diamonds;
            let key = |w: &Game| (w.round.idol_card, w.round.mail_rank, w.round.ancient_suit, w.round.castle_suit);
            let a = Scenarios::new(&g, 32).unwrap();
            let b = Scenarios::new(&other, 32).unwrap();
            let mut varied = false;
            for i in 0..32 {
                assert_eq!(key(a.view(i)), key(b.view(i)));
                varied |= key(a.view(i)) != key(&g);
            }
            assert!(varied, "unknown targets must receive public-sampled values");
            // Scoring output and candidate identities are invariant, not merely the stored targets.
            assert_eq!(top_plays(&g, 8), top_plays(&other, 8));
            // Once the text has been visible, the target remains known even if the Joker is hidden again.
            for c in &mut g.areas.jokers { c.core.face_down = false; }
            g.round.observe_targets(&g.areas, false, false);
            let seen = key(&g);
            for c in &mut g.areas.jokers { c.core.face_down = true; }
            let known = Scenarios::new(&g, 8).unwrap();
            for i in 0..8 { assert_eq!(key(known.view(i)), seen); }
        }
    }

    #[test]
    fn ordered_play_absent_table_can_clear_without_mutating_root() {
        let mut g = game();
        g.round.chips = g.blind.chips - 1.0;
        let table = top_plays_limited(&g, 64, crate::balatro::MAX_HAND);
        let mut unseen = None;
        CardMask::for_each_subset(g.areas.hand.cards.len(), 5, |mask| {
            if unseen.is_none() && !table.iter().any(|c| c.mask == mask) &&
                g.check(Action::Play(mask)).is_ok() {
                unseen = Some(mask);
            }
        });
        let mask = unseen.expect("eight cards have more legal subsets than the table");
        let order: Vec<_> = mask.indices().collect();
        let before = g.to_dump();
        let (score, clear, deterministic, samples) = result(&g, &order);
        assert!(score >= 1.0 && clear == 1.0 && deterministic && samples == 1);
        assert_eq!(before, g.to_dump());
        assert_eq!(ordered_play_preview(&g, &[0, 0]), OrderedPlayPreview::Unavailable);
    }

    #[test]
    fn ordered_play_same_set_different_score_and_no_rng_certificate() {
        let mut g = game();
        g.areas.hand.cards[0].rank = Rank::Two;
        g.areas.hand.cards[1].rank = Rank::Two;
        g.areas.hand.cards[0].core.edition = Some(Edition::Polychrome);
        g.areas.hand.cards[1].enhancement = Enhancement::Mult;
        let flat = result(&g, &[0, 1]);
        let reverse = result(&g, &[1, 0]);
        assert!(flat.2 && reverse.2 && flat.3 == 1 && reverse.3 == 1);
        assert_ne!(flat.0, reverse.0, "Polychrome/flat Mult score depends on physical selected order");
        g.areas.hand.cards[0].enhancement = Enhancement::Lucky;
        let lucky = result(&g, &[0, 1]);
        assert!(!lucky.2 && lucky.3 == PREVIEW_SAMPLES);
        let mut other = g.clone();
        other.rng = PseudoRandom::new_untraced("PRIVATE");
        other.areas.deck.reverse();
        assert_eq!(ordered_play_preview(&g, &[1, 0]), ordered_play_preview(&other, &[1, 0]));
    }

    #[test]
    fn ordered_play_hidden_stone_and_hook_are_not_false_certificates() {
        let mut g = game();
        g.areas.hand.cards[0].core.face_down = true;
        let mut other = g.clone();
        other.areas.hand.cards[0].rank = Rank::Ace;
        assert_eq!(ordered_play_preview(&g, &[0]), OrderedPlayPreview::Hidden);
        assert_eq!(ordered_play_preview(&other, &[0]), OrderedPlayPreview::Hidden);
        g.areas.hand.cards[0].core.face_down = false;
        g.areas.hand.cards[0].enhancement = Enhancement::Stone;
        g.inject(Inject::joker(Joker::Vampire));
        assert_eq!(ordered_play_preview(&g, &[0]), OrderedPlayPreview::Hidden);
        let mut midas = game();
        midas.areas.hand.cards[0].enhancement = Enhancement::Stone;
        midas.inject(Inject::joker(Joker::MidasMask));
        assert!(!reveals_stone_pips(&midas.areas, CardMask::first(1)));
        midas.inject(Inject::joker(Joker::Pareidolia));
        assert_eq!(ordered_play_preview(&midas, &[0]), OrderedPlayPreview::Hidden);
        let mut private = midas.clone();
        private.areas.hand.cards[0].rank = Rank::Ace;
        assert_eq!(ordered_play_preview(&private, &[0]), OrderedPlayPreview::Hidden);

        let mut hook = game();
        hook.blind.kind = Some(BlindKind::Hook);
        let mut private = hook.clone();
        private.rng = PseudoRandom::new_untraced("OTHER");
        // Preserve the actual public order; private chronology is irrelevant
        // in the Scenarios Hook view and must not affect its scoring law.
        let n = private.areas.hand.cards.len();
        for (i, card) in private.areas.hand.cards.iter_mut().enumerate() {
            card.core.id = 10_000 + u32::try_from(n-i).unwrap();
            card.orig_suit = Suit::Clubs;
        }
        let p = result(&hook, &[0]);
        assert!(!p.2 && p.3 == PREVIEW_SAMPLES);
        assert_eq!(ordered_play_preview(&hook, &[0]), ordered_play_preview(&private, &[0]));
    }
}
