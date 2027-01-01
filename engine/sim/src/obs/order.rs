//! Joker order: what the best single joker move would add to a play's score,
//! as an input on the joker-move ops ([`order_gain`]) and as labels at played
//! hands ([`order_label`]).
//!
//! A play is previewed in the current order and after every single move on
//! the decision's shared chance scenarios (see [`Scenarios`]), so nothing here
//! reads the deck order or the game's own RNG. Scores are capped at the chips
//! still needed: a score beyond the blind is worth nothing. A move that
//! changes what the play leaves besides its score (money, jokers,
//! consumables, cards in hand and deck) counts as no gain: where a joker
//! stands then matters beyond the score.

use super::candidates::{PlayPreview, Scenarios, preview_in, reveals_stone_pips};
use super::{OP_ORDER_GAIN, Op, OpKind, PREVIEW_SAMPLES, hidden_scoring_state, op};
use crate::actions::{Action, try_out};
use crate::balatro::{ACT_REORDER_HAND, ACT_REORDER_JOKERS, MAX_HAND, MAX_PICKS, MAX_REORDER_PICKS, ordered_front_moves, ordered_play_plan, sel_verb_index};
use crate::card::{Card, CardFace, CardMask};
use crate::joker::{Op as MultOp, order_role};
use crate::data::{Edition, Enhancement, Joker, Rank};
use crate::game::{Areas, Flow, Game, Phase, Scratch};
use crate::num;

/// Most jokers whose single moves are scored.
pub const ORDER_JOKERS: usize = 6;
/// Scale of the gain input. A zero-initialised input weight moves about one
/// learning rate per optimizer step, so the scale sets how fast the input
/// can act.
pub const ORDER_GAIN_SCALE: f64 = 300.0;
/// The least ratio of capped scores (each plus one) that counts as a gain.
const MIN_GAIN: f64 = 1.01;
/// Moves within this share of the best capped score are labelled with it.
const TIE: f64 = 0.999;

/// A single joker move.
#[derive(Clone, Copy)]
struct Move {
	from: usize,
	to: usize,
}

/// Every single move of `slots` jokers, by source, then destination.
fn single_moves(slots: usize) -> impl Iterator<Item = Move> {
	(0..slots).flat_map(move |from| {
		(0..slots)
			.filter(move |&to| to != from)
			.map(move |to| Move { from, to })
	})
}

/// What a play leaves besides its score.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Side {
	/// The money's bits.
	dollars: u64,
	jokers: usize,
	consumables: usize,
	/// Cards in hand and deck.
	cards: usize,
}

/// One scenario's capped scores of a play.
struct Scores {
	/// In the current order.
	unmoved: f64,
	/// After the move `[from][to]`.
	moved: [[f64; ORDER_JOKERS]; ORDER_JOKERS],
	/// Whether a score involved a random draw.
	chance: bool,
}

/// A play in the shared scenarios, in any joker order.
struct Play<'game> {
	scenarios: Scenarios<'game>,
	scratch: Scratch,
	mask: CardMask,
}

impl Play<'_> {
	/// A copy of scenario `k` after the joker move `mv`.
	fn world(&mut self, k: usize, mv: Option<Move>) -> &mut Game {
		let copy = self
			.scratch
			.trial(self.scenarios.view(k), self.scenarios.alt(k));
		if let Some(Move { from, to }) = mv {
			let joker = copy.areas.jokers.remove(from);
			copy.areas.jokers.insert(to, joker);
		}
		copy
	}

	/// The play's preview in scenario `k` after `mv`. `None` if the play is
	/// not legal.
	fn preview(&mut self, k: usize, mv: Option<Move>) -> Option<PlayPreview> {
		let mask = self.mask;
		preview_in(self.world(k, mv), mask)
	}

	/// Scenario `k`'s capped scores of the play, whose preview in the current
	/// order is `unmoved`; `need` is the chips still needed.
	fn scores(&mut self, k: usize, unmoved: PlayPreview, need: f64) -> Option<Scores> {
		let slots = self.scenarios.view(k).areas.jokers.len();
		let mut chance = unmoved.chance;
		let mut moved = [[0.0; ORDER_JOKERS]; ORDER_JOKERS];
		for mv in single_moves(slots) {
			// One slot down is the order its neighbour makes moving one slot up.
			moved[mv.from][mv.to] = if mv.to + 1 == mv.from {
				moved[mv.to][mv.from]
			} else {
				let preview = self.preview(k, Some(mv))?;
				chance |= preview.chance;
				preview.score.min(need)
			};
		}
		Some(Scores {
			unmoved: unmoved.score.min(need),
			moved,
			chance,
		})
	}

	/// What the play leaves in scenario `k` after `mv`.
	fn side(&mut self, k: usize, mv: Option<Move>) -> Option<Side> {
		let mask = self.mask;
		let copy = self.world(k, mv);
		if copy.hypothetical_sort_error() { return None; }
		copy.preview_hand(mask).ok()?;
		if copy.hypothetical_sort_error() { return None; }
		Some(Side {
			dollars: copy.run.dollars.to_bits(),
			jokers: copy.areas.jokers.len(),
			consumables: copy.areas.consumables.len(),
			cards: copy.areas.hand.cards.len() + copy.areas.deck.len(),
		})
	}
}

/// A play's moves checked against what it leaves in the current order.
struct Sides<'game> {
	play: Play<'game>,
	/// Per scenario the moves were scored on: what the play leaves in the
	/// current order (made when first asked).
	unmoved: Vec<Option<Side>>,
}

impl Sides<'_> {
	/// Whether `mv` leaves the same as the current order besides the score,
	/// in every scenario the moves were scored on.
	fn clean(&mut self, mv: Move) -> bool {
		let Sides { play, unmoved } = self;
		unmoved.iter_mut().enumerate().all(|(k, cached)| {
			let Some(side) = cached.or_else(|| play.side(k, None)) else { return false; };
			*cached = Some(side);
			play.side(k, Some(mv)) == Some(side)
		})
	}
}

fn gains(capped: f64, base: f64) -> bool {
	(capped + 1.0) / (base + 1.0) >= MIN_GAIN
}

/// Whether single joker moves are scored: a round with 2 to `ORDER_JOKERS`
/// jokers and the reorder ops on offer (`can_reorder`), nothing face down
/// (the previews would reveal it), no Ceremonial Dagger (it destroys its
/// right neighbour when a blind is selected).
fn eligible(flow: Flow, areas: &Areas, can_reorder: bool) -> bool {
	flow.phase == Phase::Round
		&& (2..=ORDER_JOKERS).contains(&areas.jokers.len())
		&& can_reorder
		&& !hidden_scoring_state(areas)
		&& !areas.owns_joker(Joker::Ceremonial)
}

/// A move that gains on a play.
struct Gain {
	/// The play's capped score after the move (the mean over the scenarios
	/// used).
	capped: f64,
	mv: Move,
}

/// The single joker moves that would gain on a play.
struct Order<'game> {
	sides: Sides<'game>,
	/// The play's capped score in the current order (the mean over the
	/// scenarios used).
	base: f64,
	/// The moves whose capped score gains on `base` and is no lower than the
	/// current order's in any scenario, best first. What they leave besides
	/// the score is not checked yet (see [`Sides::clean`]).
	moves: Vec<Gain>,
}

impl<'game> Order<'game> {
	/// For the play `mask` of `g`, scored on the first shared scenario; if a
	/// score involved a random draw and `samples` allows, on the first
	/// `samples` scenarios instead. `None` if moves are not scored in `g`
	/// (see [`eligible`]), the play is not legal or it already reaches the
	/// chips still needed.
	fn new(
		g: &'game Game, mask: CardMask, samples: usize, can_reorder: bool,
	) -> Option<Order<'game>> {
		if !eligible(g.flow, &g.areas, can_reorder) || reveals_stone_pips(&g.areas, mask) {
			return None;
		}
		let need = g.blind.chips - g.round.chips;
		let mut play = Play {
			scenarios: Scenarios::new(g, samples).ok()?,
			scratch: Scratch::default(),
			mask,
		};
		// Nothing to gain: skipped before any move is scored.
		let first = play.preview(0, None)?;
		if first.score >= need && (samples == 1 || !first.chance) {
			return None;
		}
		let mut scored = vec![play.scores(0, first, need)?];
		if scored[0].chance {
			for k in 1..samples {
				let unmoved = play.preview(k, None)?;
				scored.push(play.scores(k, unmoved, need)?);
			}
		}
		let count = num::float(scored.len());
		let base = scored.iter().map(|s| s.unmoved).sum::<f64>() / count;
		if base >= need {
			return None;
		}
		let mut moves = Vec::new();
		for mv in single_moves(g.areas.jokers.len()) {
			let after = |s: &Scores| s.moved[mv.from][mv.to];
			let capped = scored.iter().map(after).sum::<f64>() / count;
			if gains(capped, base) && scored.iter().all(|s| after(s) >= s.unmoved) {
				moves.push(Gain { capped, mv });
			}
		}
		moves.sort_by(|a, b| b.capped.total_cmp(&a.capped));
		let sides = Sides {
			play,
			unmoved: vec![None; scored.len()],
		};
		Some(Order { sides, base, moves })
	}
}

/// Fills the gain column (`OP_ORDER_GAIN`) of the joker-move ops of `ops`
/// (those of `g`, as [`ops`](fn@super::ops) lists them): `ORDER_GAIN_SCALE`
/// times the log gain, at most 2, of the top play candidate under the best
/// single move of that joker, on the first shared scenario. It stays zero
/// below a gain of 1%, without a top candidate or one that already reaches
/// the chips still needed, and outside rounds with 2 to `ORDER_JOKERS`
/// jokers, the reorder ops on offer, nothing face down and no Ceremonial
/// Dagger.
pub fn order_gain(g: &Game, ops: &mut [Op]) {
	if !ops.iter().any(|o| o.kind == OpKind::MoveJoker) {
		return;
	}
	let Some(Op {
		kind: OpKind::PlayTop,
		cards: Some(top),
		..
	}) = ops.first()
	else {
		return;
	};
	let Some(mut order) = Order::new(g, top.required, 1, /* can_reorder= */ true) else {
		return;
	};
	// Each joker's first move in the list that leaves nothing else changed is its best.
	let mut best: [Option<f64>; ORDER_JOKERS] = [None; ORDER_JOKERS];
	for &Gain { capped, mv } in &order.moves {
		if best[mv.from].is_none() && order.sides.clean(mv) {
			best[mv.from] = Some(capped);
		}
	}
	for o in ops.iter_mut().filter(|o| o.kind == OpKind::MoveJoker) {
		let best = best[usize::from(o.index)].unwrap_or(order.base);
		let gain = ((best + 1.0) / (order.base + 1.0)).ln();
		o.feats[OP_ORDER_GAIN] = num::feat(ORDER_GAIN_SCALE * gain.min(2.0));
	}
}

/// The label of playing `mask` in `g`: per joker, the destination slots (bit
/// `to` of entry `from`) whose move scores within 0.1% of the best single
/// move, when that gains at least 1% on the current order (all zero when no
/// move does). Scored on the first shared scenario, or on all
/// `PREVIEW_SAMPLES` (mean capped score, a move no worse than the current
/// order in each) if a score involved a random draw. `None` where
/// [`order_gain`] stays zero for want of an eligible state (`max_rearranges`
/// is the limit the ops were offered under, [`OpOptions::max_rearranges`](super::OpOptions::max_rearranges)),
/// and when the play already reaches the chips still needed.
#[must_use]
pub fn order_label(g: &Game, mask: CardMask, max_rearranges: u8) -> Option<[u8; ORDER_JOKERS]> {
	let mut order = Order::new(
		g,
		mask,
		PREVIEW_SAMPLES,
		op::can_reorder(g.flow, max_rearranges),
	)?;
	let mut dest = [0u8; ORDER_JOKERS];
	let mut best = None;
	for &Gain { capped, mv } in &order.moves {
		if best.is_some_and(|b| capped < TIE * b) {
			break;
		}
		if order.sides.clean(mv) {
			best.get_or_insert(capped);
			dest[mv.from] |= 1 << mv.to;
		}
	}
	Some(dest)
}


/// Bounded proposal features, not the action graph or a legal mask.
pub const ORDER_PROPOSALS: usize=6;
pub const ORDER_PROPOSAL_FEATURES: usize=6;
const ORDER_REFINE_WORLDS:usize=4;
const ORDER_TRIALS:usize=12;
#[derive(Clone,Debug,PartialEq)]
pub struct OrderProposal {
    pub selector:i32,
    pub picks:[i32;MAX_PICKS],
    pub mask:u32,
    pub features:[f32;ORDER_PROPOSAL_FEATURES],
}

#[derive(PartialEq)]
struct Inventory {
    playing:Vec<(u32,CardFace)>, jokers:Vec<Card>, consumables:Vec<Card>,
}
fn inventory(a:&Areas)->Inventory {
    let mut playing:Vec<_>=a.hand.cards.iter().chain(&a.deck).chain(&a.discard).chain(&a.play)
        .map(|c|(c.core.id,CardFace::of(c))).collect();
    playing.sort_unstable_by_key(|x|x.0);
    let sorted=|row:&[Card]| {let mut r=row.to_vec();r.sort_unstable_by_key(|c|c.core.id);r};
    Inventory{playing,jokers:sorted(&a.jokers),consumables:sorted(&a.consumables)}
}
struct Outcome { useful:f64, clear:f64, cash:f64, loss:f64, inventory:Inventory }

/// A full actual play in a common public hypothetical world. For held order,
/// preserve the same original selected cards AND their original scoring order;
/// recompute slots after arranging the held cards using the actor's exact moves.
fn ordered_outcomes(scratch:&mut Scratch,worlds:&[Game],order:&[usize],held:bool,mask:CardMask,need:f64,base:Option<&[Outcome]>)->Option<Vec<Outcome>> {
    if base.is_some_and(|b| b.len() != worlds.len()) {return None;}
    // A permutation and its scoring slots are shared by all paired worlds.
    let moves: Vec<_> = ordered_front_moves(order).collect();
    let plan = if held {
        let selected = mask.indices().map(|p| order.iter().position(|&i| i == p)).collect::<Option<Vec<_>>>()?;
        Some(ordered_play_plan(order.len(), &selected)?)
    } else {
        None
    };
    worlds.iter().enumerate().map(|(i, world)| {
        if world.hypothetical_sort_error() {return None;}
        let q=scratch.trial(world,&world.rng);
        for &(from,to) in &moves {
            try_out(q,if held {Action::MoveHand{from,to}} else {Action::MoveJoker{from,to}}).ok()?;
        }
        let mask=if let Some((moves,n,mask))=plan {
            for &(from,to) in &moves[..n] {try_out(q,Action::MoveHand{from,to}).ok()?;}
            mask
        } else {mask};
        let (before,cleared,cash)=(q.round.chips,q.run.blinds_cleared,q.run.dollars);
        try_out(q,Action::Play(mask)).ok()?;
        if q.hypothetical_sort_error() {return None;}
        let clear=q.run.blinds_cleared>cleared;
        let inventory=inventory(&q.areas);
        // A proposal with nonidentical physical effects is not supported.
        // Stop at the first differing world instead of simulating the rest.
        if base.is_some_and(|b| b[i].inventory != inventory) {return None;}
        Some(Outcome{useful:if clear {1.0}else{((q.round.chips-before)/need).clamp(0.0,1.0)},
            clear:f64::from(u8::from(clear)),cash:q.run.dollars-cash,
            loss:f64::from(u8::from(q.is_terminal()&&!q.run_won())),inventory})
    }).collect()
}
fn paired_features(base:&[Outcome],after:&[Outcome])->Option<[f32;ORDER_PROPOSAL_FEATURES]> {
    if base.is_empty()||base.len()!=after.len()||base.iter().zip(after).any(|(a,b)|a.inventory!=b.inventory){return None;}
    let n=num::float(base.len());let pairs=||base.iter().zip(after);
    let mean=pairs().map(|(a,b)|b.useful-a.useful).sum::<f64>()/n;
    let worst=pairs().map(|(a,b)|b.useful-a.useful).fold(f64::INFINITY,f64::min);
    let std=(pairs().map(|(a,b)|(b.useful-a.useful-mean).powi(2)).sum::<f64>()/n).sqrt();
    Some([mean,pairs().map(|(a,b)|b.clear-a.clear).sum::<f64>()/n,worst,
        pairs().map(|(a,b)|b.cash-a.cash).sum::<f64>()/(10.0*n),pairs().map(|(a,b)|b.loss-a.loss).sum::<f64>()/n,std].map(num::feat))
}

/// Structural candidates are public, bounded proposal seeds. Every full legal
/// order remains selectable independently; this catalog is not a strategy gate.
fn candidate_orders(g:&Game,held:bool)->Vec<Vec<usize>> {
    let n=if held {g.areas.hand.cards.len()}else{g.areas.jokers.len()};
    if n<2{return Vec::new();}
    let identity:Vec<usize>=(0..n).collect();let mut result=Vec::new();
    let mut push=|p:Vec<usize>| {if p!=identity&&!result.contains(&p)&&result.len()<ORDER_TRIALS{result.push(p);}};
    let mut sorted=identity.clone();
    if held {
        // Neutral/flat held effects first, then Steel/Kings; paired scoring
        // decides whether this actually helps (including Raised Fist ties).
        sorted.sort_by_key(|&i| {let c=&g.areas.hand.cards[i];
            (c.enhancement==Enhancement::Steel||(!c.is_stone()&&c.rank==Rank::King),if c.is_stone(){0}else{c.rank.id()})});
    }else{
        sorted.sort_by_key(|&i| {let c=&g.areas.jokers[i];
            match (c.joker().and_then(|j|order_role(j).mult).map(|(_,op)|op),c.core.edition) {
                (Some(MultOp::Mul),_)|(_,Some(Edition::Polychrome))=>2,
                (Some(MultOp::Add),_)|(_,Some(Edition::Holo))=>0,_=>1}});
    }
    push(sorted.clone());push(sorted.into_iter().rev().collect());
    push(identity.iter().rev().copied().collect());
    if !held {
        // Copy both strong-scoring types and alternative partners, never assume
        // flat/Xmult is universally the best target (retrigger/economy matter).
        let copies:Vec<_>=identity.iter().copied().filter(|&i|matches!(g.areas.jokers[i].joker(),Some(Joker::Blueprint|Joker::Brainstorm))).collect();
        for &copy in copies.iter().take(2) {
            let mut partners:Vec<_>=identity.iter().copied().filter(|i|!copies.contains(i)).collect();
            partners.sort_by_key(|&i| {let c=&g.areas.jokers[i];
                !matches!(c.joker().and_then(|j|order_role(j).mult).map(|(_,op)|op),Some(MultOp::Mul))});
            for partner in partners.iter().copied().take(2).chain(partners.last().copied()) {
                let mut p:Vec<_>=identity.iter().copied().filter(|&i|i!=copy&&i!=partner).collect();
                if g.areas.jokers[copy].joker()==Some(Joker::Blueprint) {p.insert(0,partner);p.insert(0,copy);}else{p.insert(0,copy);p.insert(0,partner);}
                push(p);
            }
        }
    }
    for shift in [1,n/2,n-1] {let mut p=identity.clone();p.rotate_left(shift);push(p);}
    for i in [0,n/2,n-2] {let mut p=identity.clone();p.swap(i.min(n-2),i.min(n-2)+1);push(p);}
    result
}

/// The play sets whose score cannot expose unknown Stone pips. Keep the
/// other sets: proposal availability is not a legal-action restriction.
fn safe_order_masks(g: &Game, masks: &[CardMask]) -> Vec<CardMask> {
    masks.iter().copied().filter(|&m| !reveals_stone_pips(&g.areas, m)).collect()
}

/// Complete original-slot permutations, scored by actual paired public-world
/// plays. Missing proposals are unknown, not forbidden or worthless orders.
/// No face-down scoring or counterfactual exposing unknown Stone pips.
#[must_use]
pub fn order_proposals(g:&Game,masks:&[CardMask],can_joker:bool,can_held:bool)->Vec<OrderProposal> {
    if g.flow.phase!=Phase::Round||hidden_scoring_state(&g.areas)||g.areas.hand.cards.len()>MAX_HAND
        ||g.areas.jokers.len()>MAX_REORDER_PICKS||masks.is_empty()||masks.len()>2
        ||masks.iter().any(|&m|g.check(Action::Play(m)).is_err()) {return Vec::new();}
    let masks = safe_order_masks(g, masks);
    if masks.is_empty() {return Vec::new();}
    // Held-order proposal screening is conservative, not the legal action gate.
    let held_add=g.areas.has_joker(Joker::RaisedFist)||g.areas.has_joker(Joker::ShootTheMoon);
    let held_mul=g.areas.has_joker(Joker::Baron)||g.areas.hand.cards.iter().any(|c|c.enhancement==Enhancement::Steel);
    let can_held=can_held&&held_add&&(held_mul||g.areas.has_joker(Joker::RaisedFist));
    if !can_joker&&!can_held{return Vec::new();}
    let Ok(scenarios)=Scenarios::new(g,1) else {return Vec::new();};
    let seed=scenarios.alt(0).hashed_seed().to_bits();
    let worlds=(0..ORDER_REFINE_WORLDS).map(|k|{
        let mut w=g.clone();
        w.resample_hidden(&format!("ORD2~{seed:x}~{k}"))?;
        Ok(w)
    }).collect::<Result<Vec<_>, crate::belief::HiddenWorldError>>();
    let Ok(worlds)=worlds else {return Vec::new();};
    if worlds.iter().any(Game::hypothetical_sort_error) {return Vec::new();}
    let need=(g.blind.chips-g.round.chips).max(1.0);
    let identity:Vec<usize>=(0..g.areas.jokers.len()).collect();
    let mut scratch = Scratch::default();
    let bases:Vec<_>=masks.iter().filter_map(|&m|ordered_outcomes(&mut scratch,&worlds,&identity,false,m,need,None).map(|b|(m,b))).collect();
    let mut result=Vec::new();
    for (held,enabled,action) in [(false,can_joker,ACT_REORDER_JOKERS),(true,can_held,ACT_REORDER_HAND)] {
        if !enabled{continue;}
        let mut rows:Vec<_>=candidate_orders(g,held).into_iter().filter_map(|order| {
            let (mask,features)=bases.iter().filter_map(|(m,b)|ordered_outcomes(&mut scratch,&worlds,&order,held,*m,need,Some(b))
                .and_then(|a|paired_features(b,&a)).map(|f|(*m,f))).max_by(|a,b|a.1[0].total_cmp(&b.1[0]))?;
            let mut picks=[-1;MAX_PICKS];for (p,&i) in picks.iter_mut().zip(&order){*p=num::id(i);}
            Some(OrderProposal{selector:num::id(sel_verb_index(action).expect("ordered selector")),picks,mask:mask.bits(),features})
        }).collect();
        rows.sort_by(|a,b| b.features[0].total_cmp(&a.features[0]));
        if rows.len()>ORDER_PROPOSALS {let adverse=rows.pop().expect("row");rows.truncate(ORDER_PROPOSALS-1);rows.push(adverse);}
        result.extend(rows);
    }
    result
}

#[cfg(test)]
mod proposal_tests {
    use super::*;
    use crate::{data::Back, inject::Inject, Stake};

    #[test]
    fn paired_physical_refusal_keeps_exact_features_across_orders() {
        use std::time::{Duration, Instant};
        let (mut full_time, mut early_time) = (Duration::ZERO, Duration::ZERO);
        let (mut accepted, mut refused) = (0, 0);
        for back in [Back::Red, Back::Black, Back::Checkered, Back::Ghost] {
            for jokers in [
                [Joker::Joker, Joker::Cavendish, Joker::Misprint],
                [Joker::MidasMask, Joker::Vampire, Joker::Pareidolia],
                [Joker::Blueprint, Joker::Photograph, Joker::HangingChad],
                [Joker::Vagabond, Joker::Dna, Joker::J8Ball],
            ] {
                let mut g = Game::new_run("ORDERPAIRS", back, Stake::White);
                g.step(Action::SelectBlind).expect("new round");
                g.areas.hand.cards[0].rank = Rank::King;
                g.areas.hand.cards[0].enhancement = Enhancement::Lucky;
                g.areas.hand.cards[1].enhancement = Enhancement::Glass;
                for j in jokers { g.inject(Inject::joker(j)); }
                let worlds: Vec<_> = (0..ORDER_REFINE_WORLDS).map(|k| {
                    let mut w = g.clone(); w.rng.reseed(&format!("PAIR{k}")); w
                }).collect();
                let mut scratch = Scratch::default();
                let need = g.blind.chips.max(1.0);
                for mask in [CardMask::first(1), CardMask::first(2), CardMask::first(5)] {
                    let base = ordered_outcomes(&mut scratch, &worlds, &[0, 1, 2], false, mask, need, None).expect("valid base");
                    for order in candidate_orders(&g, false) {
                        let start = Instant::now();
                        let expected = ordered_outcomes(&mut scratch, &worlds, &order, false, mask, need, None).and_then(|a| paired_features(&base, &a));
                        full_time += start.elapsed();
                        let start = Instant::now();
                        let actual = ordered_outcomes(&mut scratch, &worlds, &order, false, mask, need, Some(&base)).and_then(|a| paired_features(&base, &a));
                        early_time += start.elapsed();
                        assert_eq!(expected, actual);
                        if actual.is_some() { accepted += 1; } else { refused += 1; }
                    }
                }
            }
        }
        assert!(accepted > 0 && refused > 0);
        eprintln!("{accepted} accepted, {refused} refused, full {full_time:?}, early {early_time:?}");
    }

    #[test]
    fn order_proposals_never_score_a_world_with_guessed_pillar_marks() {
        use crate::data::{BlindKind, TagKind};
        for back in [Back::Red, Back::Black, Back::Checkered, Back::Ghost] {
            for disabled in [false, true] {
                let mut g = Game::new_run("ORDERPILLAR", back, Stake::White);
                g.blind_select.boss = BlindKind::Pillar;
                // Keep the fixture in blind selection rather than opening a skip-tag pack.
                g.blind_select.skip_tags.small = Some(TagKind::Investment);
                g.blind_select.skip_tags.big = Some(TagKind::Handy);
                for j in [Joker::Joker, Joker::Cavendish] { g.inject(Inject::joker(j)); }
                if disabled { g.inject(Inject::joker(Joker::Chicot)); }
                for a in [Action::SkipBlind, Action::SkipBlind, Action::SelectBlind] {
                    g.step(a).unwrap();
                }
                let mask = CardMask::first(1);
                assert!(g.check(Action::Play(mask)).is_ok());
                let mut known = g.clone();
                known.resample_hidden("KNOWN").unwrap();
                assert!(!known.hypothetical_sort_error());
                g.reset_public_target_history();
                let mut sampled = g.clone();
                sampled.resample_hidden("UNKNOWN").unwrap();
                assert_eq!(sampled.hypothetical_sort_error(), !disabled);
                let order: Vec<_> = (0..g.areas.jokers.len()).rev().collect();
                let need = g.blind.chips.max(1.0);
                let mut scratch = Scratch::default();
                assert!(ordered_outcomes(&mut scratch, &[known], &order, false, mask, need, None).is_some());
                assert_eq!(ordered_outcomes(&mut scratch, &[sampled], &order, false, mask, need, None).is_some(), disabled);
                if !disabled { assert!(order_proposals(&g, &[mask], true, false).is_empty()); }
                assert!(g.check(Action::Play(mask)).is_ok(), "proposal evidence must not change legality");
            }
        }
    }

    #[test]
    fn order_proposals_screen_only_plays_that_can_reveal_stone_pips() {
        let stone = CardMask::first(1);
        let ordinary = CardMask::from_bits(2);
        for back in [Back::Red, Back::Black, Back::Checkered, Back::Ghost] {
            for (jokers, reveals) in [
                (&[][..], false),
                (&[Joker::Vampire][..], true),
                (&[Joker::MidasMask][..], false),
                (&[Joker::Pareidolia][..], false),
                (&[Joker::MidasMask, Joker::Pareidolia][..], true),
            ] {
                let mut g = Game::new_run("ORDERSTONE", back, Stake::White);
                g.step(Action::SelectBlind).expect("new round");
                g.areas.hand.cards[0].enhancement = Enhancement::Stone;
                for &j in jokers {
                    g.inject(Inject::joker(j));
                }
                let expected = if reveals { vec![ordinary] } else { vec![stone, ordinary] };
                assert_eq!(safe_order_masks(&g, &[stone, ordinary]), expected);
                assert_eq!(safe_order_masks(&g, &[ordinary, stone]), if reveals { vec![ordinary] } else { vec![ordinary, stone] });
                g.areas.hand.cards[0].core.debuff = true;
                assert_eq!(safe_order_masks(&g, &[stone, ordinary]), vec![stone, ordinary]);
                g.areas.hand.cards[0].core.debuff = false;
                if reveals {
                    for j in &mut g.areas.jokers {
                        j.core.debuff = true;
                    }
                    assert_eq!(safe_order_masks(&g, &[stone, ordinary]), vec![stone, ordinary]);
                }
            }
        }
    }
}
