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
use std::sync::Arc;
use crate::actions::{Action, try_out};
use crate::belief::HiddenWorldError;
use crate::event;
use crate::joker_belief::JokerBelief;
use crate::round::stationary_main;
use crate::balatro::{ACT_PLAY, ACT_REORDER_HAND, ACT_REORDER_JOKERS, MAX_HAND, MAX_PICKS, MAX_REORDER_PICKS, ordered_front_moves, ordered_play_plan, sel_verb_index};
use crate::card::{Card, CardFace, CardMask, Forced, PlayingCard};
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
// Exhaustive structural search for normal rows; large Negative-Joker rows
// remain bounded rather than doing unbounded factorial native work.
const EXACT_ORDER_SLOTS:usize=6;
#[derive(Clone,Debug,PartialEq)]
pub struct OrderProposal {
    pub selector:i32,
    pub picks:[i32;MAX_PICKS],
    pub mask:u32,
    pub features:[f32;ORDER_PROPOSAL_FEATURES],
}

#[derive(Clone,Copy,PartialEq)]
struct PhysicalCard {
    zone:u8, id:u32, face:CardFace, played:bool, debuff:bool,
    face_down:bool, wheel_flipped:bool, forced:Forced, times_played:u32,
}
impl PhysicalCard {
    fn new(zone:u8,c:&PlayingCard)->Self {
        Self{zone,id:c.core.id,face:CardFace::of(c),played:c.played_this_ante,
            debuff:c.core.debuff,face_down:c.core.face_down,wheel_flipped:c.wheel_flipped,
            forced:c.forced,times_played:c.times_played}
    }
    fn key(&self)->(u8,u32){(self.zone,self.id)}
}
#[derive(PartialEq)]
struct Inventory {
    playing:Vec<PhysicalCard>, jokers:Vec<Card>, consumables:Vec<Card>,
    unique:bool,
}
fn physical_cards(a:&Areas)->impl Iterator<Item=PhysicalCard> + '_ {
    [&a.hand.cards[..],&a.deck[..],&a.discard[..],&a.play[..]].into_iter().enumerate()
        .flat_map(|(z,row)|row.iter().map(move |c|PhysicalCard::new(num::byte(z),c)))
}
fn inventory(a:&Areas)->Inventory {
    let mut playing:Vec<_>=physical_cards(a).collect();
    playing.sort_unstable_by_key(PhysicalCard::key);
    let sorted=|row:&[Card]| {let mut r=row.to_vec();r.sort_unstable_by_key(|c|c.core.id);r};
    let jokers=sorted(&a.jokers);let consumables=sorted(&a.consumables);
    let unique=playing.windows(2).all(|p|p[0].key()!=p[1].key())&&
        [&jokers,&consumables].iter().all(|r|r.windows(2).all(|p|p[0].core.id!=p[1].core.id));
    Inventory{playing,jokers,consumables,unique}
}
impl Inventory {
    /// Fast exact equality for unique physical keys; duplicate IDs use the
    /// conservative original full sorted material comparison, not a map that
    /// could accidentally merge two distinct cards.
    fn matches(&self,a:&Areas)->bool {
        if !self.unique{return self==&inventory(a);}
        let card_matches=|old:&[Card],now:&[Card]|old.len()==now.len()&&
            now.iter().all(|c|old.binary_search_by_key(&c.core.id,|v|v.core.id)
                .is_ok_and(|i|old[i]==*c))&&
            now.iter().enumerate().all(|(i,c)|!now[i+1..].iter().any(|d|d.core.id==c.core.id));
        if !card_matches(&self.jokers,&a.jokers)||!card_matches(&self.consumables,&a.consumables){return false;}
        let total=a.hand.cards.len()+a.deck.len()+a.discard.len()+a.play.len();
        if self.playing.len()!=total{return false;}
        // Membership AND multiplicity: mark each matched unique slot once.
        // Ordinary decks fit the stack array; unusually large decks keep the
        // same exact sorted representation rather than allocating a huge bitset.
        if total>128{return self==&inventory(a);}
        let mut seen=0u128;
        physical_cards(a).all(|c|self.playing.binary_search_by_key(&c.key(),PhysicalCard::key)
            .is_ok_and(|i|{
                let bit=1u128<<i;let valid=seen&bit==0&&self.playing[i]==c;
                seen|=bit;valid
            }))
    }
}
struct Outcome {
    useful:f64, clear:f64, cash:f64, loss:f64,
    // These are the hand's own effects, before the next deal or round-end
    // bookkeeping. Early clearing is itself an outcome, not a material
    // mismatch. The actor is still free to prefer more hands for scaling.
    inventory:Arc<Inventory>,
}

/// A full actual play in a common public hypothetical world. For held order,
/// preserve the same original selected cards AND their original scoring order;
/// recompute slots after arranging the held cards using the actor's exact moves.
fn ordered_outcomes(scratch:&mut Scratch,worlds:&[Game],order:&[usize],held:bool,mask:CardMask,need:f64,base:Option<&[Outcome]>)->Option<Vec<Outcome>> {
    outcomes_with_picks(scratch,worlds,order,held,None,mask,need,base,false)
}

#[expect(clippy::too_many_arguments,clippy::fn_params_excessive_bools,
    reason="one shared native outcome path for Joker, held and selected orders with explicit diagnostic gates")]
fn outcomes_with_picks(scratch:&mut Scratch,worlds:&[Game],order:&[usize],held:bool,
    picks:Option<&[usize]>,mask:CardMask,need:f64,base:Option<&[Outcome]>,reject_adverse:bool)->Option<Vec<Outcome>> {
    if base.is_some_and(|b| b.len() != worlds.len()) {return None;}
    let moves: Vec<_> = ordered_front_moves(order).collect();
    let plan = if let Some(picks)=picks {
        if held||picks.iter().copied().collect::<CardMask>()!=mask{return None;}
        Some(ordered_play_plan(worlds.first()?.areas.hand.cards.len(),picks)?)
    }else if held {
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
        // Match try_out's non-reorder bookkeeping, then use the real event
        // chain once, capturing material effects at the native hand boundary.
        q.flow.rearranges=0;
        q.joker_belief=JokerBelief::Untracked;
        q.preview_hand(mask).ok()?;
        if q.hypothetical_sort_error() {return None;}
        let inventory=if let Some(b)=base {
            if !b[i].inventory.matches(&q.areas){return None;}
            Arc::clone(&b[i].inventory)
        }else{Arc::new(inventory(&q.areas))};
        event::run_queue(q);
        if q.hypothetical_sort_error() {return None;}
        let clear=q.run.blinds_cleared>cleared;
        let outcome=Outcome{useful:if clear {1.0}else{((q.round.chips-before)/need).clamp(0.0,1.0)},
            clear:f64::from(u8::from(clear)),cash:q.run.dollars-cash,
            loss:f64::from(u8::from(q.is_terminal()&&!q.run_won())),inventory};
        if reject_adverse&&base.is_some_and(|b|!not_worse(&b[i],&outcome)){return None;}
        Some(outcome)
    }).collect()
}
fn paired_features(base:&[Outcome],after:&[Outcome])->Option<[f32;ORDER_PROPOSAL_FEATURES]> {
    if base.is_empty()||base.len()!=after.len(){return None;}
    let n=num::float(base.len());let pairs=||base.iter().zip(after);
    let mean=pairs().map(|(a,b)|b.useful-a.useful).sum::<f64>()/n;
    let worst=pairs().map(|(a,b)|b.useful-a.useful).fold(f64::INFINITY,f64::min);
    let std=(pairs().map(|(a,b)|(b.useful-a.useful-mean).powi(2)).sum::<f64>()/n).sqrt();
    Some([mean,pairs().map(|(a,b)|b.clear-a.clear).sum::<f64>()/n,worst,
        pairs().map(|(a,b)|b.cash-a.cash).sum::<f64>()/(10.0*n),pairs().map(|(a,b)|b.loss-a.loss).sum::<f64>()/n,std].map(num::feat))
}

/// An inactive copy is a structural fact, not a guess about a Joker's
/// usefulness. Follow the actual native Blueprint/Brainstorm chain; a
/// contextual effect can still be absent at the terminal, and its own edition
/// still scores. Do not blanket-prune such copies: sometimes their placement
/// preserves an independent economic or strategic effect.
fn inactive_copies(g:&Game,order:&[usize])->usize {
    let row=&g.areas.jokers;
    let copy=|i:usize|matches!(row[order[i]].joker(),Some(Joker::Blueprint|Joker::Brainstorm));
    (0..order.len()).filter(|&start| {
        if !copy(start)||row[order[start]].core.debuff{return false;}
        let mut i=start;let mut visited=0u32;
        loop {
            let bit=1u32<<i;
            if visited&bit!=0||row[order[i]].core.debuff{return true;}
            visited|=bit;
            match row[order[i]].joker() {
                Some(Joker::Blueprint) if i+1<order.len()=>i+=1,
                Some(Joker::Blueprint)=>return true,
                Some(Joker::Brainstorm)=>i=0,
                _=>return passive_copy_target(&row[order[i]]),
            }
        }
    }).count()
}

/// Explicitly passive, edition-free slots cannot affect this hand's scoring
/// relative to another Joker. Do not infer this from `OrderRole::NONE` (it
/// includes card repetitions, cash, growth, and other real effects).
/// A copier or Baseball makes placement of otherwise passive slots relevant.
fn passive_copy_target(c:&Card)->bool {
    c.ability.x_mult<=1.0&&matches!(c.joker(),
        Some(Joker::CreditCard|Joker::Juggler|Joker::Drunkard|Joker::Troubadour|
            Joker::MerryAndy|Joker::FourFingers|Joker::Smeared|Joker::Pareidolia|
            Joker::Splash|Joker::Shortcut|Joker::RingMaster|Joker::Astronomer|
            Joker::Chaos|Joker::Luchador))
}
fn passive_joker(c:&Card)->bool {
    c.core.edition.is_none()&&passive_copy_target(c)
}

fn permute_slots<F:FnMut(&[usize])>(row:&mut [usize],at:usize,visit:&mut F) {
    if at==row.len(){visit(row);return;}
    for i in at..row.len() {
        row.swap(at,i);
        permute_slots(row,at+1,visit);
        row.swap(at,i);
    }
}

/// The native held-order search keeps the original selected-card scoring
/// order fixed, but retains *all* other physical cards when held scoring
/// effects interact. A card with no direct held multiplier may still
/// change another effect's RNG position, repetition or Raised Fist tie.
/// Do not remove its relative position merely because it looks passive.
fn held_relevant(g:&Game,mask:CardMask)->Vec<usize> {
    (0..g.areas.hand.cards.len()).filter(|&i|!mask.contains(i)).collect()
}

/// Effect-local permutations are additional seeds in large held rows. They
/// do not restrict the full retained search; preserve all active rank ties,
/// modifiers and repeated/random held effects.
fn held_effect_slots(g:&Game,mask:CardMask)->Vec<usize> {
    let row=&g.areas.hand.cards;
    let raised=g.areas.has_joker(Joker::RaisedFist);
    let moon=g.areas.has_joker(Joker::ShootTheMoon);
    let baron=g.areas.has_joker(Joker::Baron);
    // Per-card random cash/retriggers can also make an otherwise ordinary
    // retained card's place affect later effects; keep those positions.
    if g.areas.has_joker(Joker::ReservedParking)||g.areas.has_joker(Joker::Mime) {
        return (0..row.len()).filter(|&i|!mask.contains(i)).collect();
    }
    let lowest=row.iter().enumerate().filter(|(i,c)|!mask.contains(*i)&&!c.is_stone()).map(|(_,c)|c.rank.id()).min();
    row.iter().enumerate().filter(|(i,c)| {
        !mask.contains(*i)&&(c.enhancement==Enhancement::Steel||
          (!c.is_stone()&&((moon&&c.rank==Rank::Queen)||(baron&&c.rank==Rank::King)||
          (raised&&Some(c.rank.id())==lowest))))
    }).map(|(i,_)|i).collect()
}

/// Complete relevant permutations in normal rows; larger rows use a finite
/// polynomial union of structural seeds including every physical copy target.
/// Keeping a passive slot fixed is only allowed when no copy/Baseball makes
/// its placement observable. Native paired plays certify actual outcomes.
fn relevant_slots(g:&Game,held:bool,mask:CardMask)->(Vec<usize>,Vec<usize>) {
    let n=if held {g.areas.hand.cards.len()}else{g.areas.jokers.len()};
    let identity:Vec<usize>=(0..n).collect();
    let copies:Vec<_>=if held {Vec::new()}else{identity.iter().copied().filter(|&i|
        matches!(g.areas.jokers[i].joker(),Some(Joker::Blueprint|Joker::Brainstorm))&&!g.areas.jokers[i].core.debuff).collect()};
    let relevant=if held {held_relevant(g,mask)} else if copies.is_empty()&&!g.areas.has_joker(Joker::Baseball) {
        identity.iter().copied().filter(|&i|!passive_joker(&g.areas.jokers[i])).collect()
    }else{identity};
    (relevant,copies)
}

fn candidate_orders(g:&Game,held:bool,mask:CardMask)->Vec<Vec<usize>> {
    let (relevant,copies)=relevant_slots(g,held,mask);
    let mut result=orders_for_slots(g,held,&relevant,&copies);
    if held && relevant.len()>EXACT_ORDER_SLOTS {
        let active=held_effect_slots(g,mask);
        if active!=relevant {
            for order in orders_for_slots(g,held,&active,&[]) {
                if !result.contains(&order){result.push(order);}
            }
        }
    }
    result
}

fn orders_for_slots(g:&Game,held:bool,relevant:&[usize],copies:&[usize])->Vec<Vec<usize>> {
    let n=if held {g.areas.hand.cards.len()}else{g.areas.jokers.len()};
    let identity:Vec<usize>=(0..n).collect();
    if relevant.len()<2{return Vec::new();}
    let mut result=Vec::new();
    if relevant.len()<=EXACT_ORDER_SLOTS {
        let mut row=relevant.to_vec();
        permute_slots(&mut row,0,&mut |p| {
            if p==relevant{return;}
            let mut order=identity.clone();
            for (&slot,&item) in relevant.iter().zip(p){order[slot]=item;}
            result.push(order);
        });
        return result;
    }
    let mut push=|p:Vec<usize>| {if p!=identity&&!result.contains(&p){result.push(p);}};
    // Full-row structural proposals are projected onto the retained/relevant
    // positions before scoring. This preserves the relative physical effect
    // order without needlessly moving certified idle slots or selected cards.
    let mut member=vec![false;n];
    for &i in relevant{member[i]=true;}
    let project=|full:&[usize]| {
        let mut p=identity.clone();
        let ordered=full.iter().copied().filter(|&i|member[i]);
        for (&slot,item) in relevant.iter().zip(ordered){p[slot]=item;}
        p
    };
    let mut ranked=identity.clone();
    if held {
        ranked.sort_by_key(|&i| {let c=&g.areas.hand.cards[i];
            (c.enhancement==Enhancement::Steel||(!c.is_stone()&&c.rank==Rank::King),if c.is_stone(){0}else{c.rank.id()})});
    }else{
        ranked.sort_by_key(|&i| {let c=&g.areas.jokers[i];
            match (c.joker().and_then(|j|order_role(j).mult).map(|(_,op)|op),c.core.edition) {
                (Some(MultOp::Mul),_)|(_,Some(Edition::Polychrome))=>2,
                (Some(MultOp::Add),_)|(_,Some(Edition::Holo))=>0,_=>1}});
    }
    // Complementary complete structural families: effect ordering, reversal,
    // rotations and single moves. No arbitrary cap displaces earlier seeds.
    push(project(&ranked));ranked.reverse();push(project(&ranked));
    let reversed:Vec<_>=identity.iter().rev().copied().collect();push(project(&reversed));
    for shift in 1..n {
        let mut p=identity.clone();p.rotate_left(shift);push(project(&p));
    }
    for i in [0,n/2,n-2] {
        let mut p=identity.clone();p.swap(i.min(n-2),i.min(n-2)+1);push(project(&p));
    }
    // Include every active copy partner (including copy chains) as well as
    // the structural disabled-copy placements that can move scoring Jokers.
    let copy_placement=|copy:usize,partner:usize| {
        let mut p:Vec<_>=identity.iter().copied().filter(|&i|i!=copy&&i!=partner).collect();
        if g.areas.jokers[copy].joker()==Some(Joker::Blueprint) {p.insert(0,partner);p.insert(0,copy);}else{p.insert(0,copy);p.insert(0,partner);}
        project(&p)
    };
    if !held {
        let all_copies:Vec<_>=identity.iter().copied().filter(|&i|
            matches!(g.areas.jokers[i].joker(),Some(Joker::Blueprint|Joker::Brainstorm))).collect();
        // These representative families use the original physical roster,
        // including a disabled copy slot: moving other scoring Jokers can
        // still be useful, while the paired outcome gate rejects bad orders.
        let mut partners:Vec<_>=identity.iter().copied().filter(|i|!all_copies.contains(i)).collect();
        partners.sort_by_key(|&i| {
            !matches!(g.areas.jokers[i].joker().and_then(|j|order_role(j).mult).map(|(_,op)|op),Some(MultOp::Mul))
        });
        for &copy in all_copies.iter().take(2) {
            for partner in partners.iter().copied().take(2).chain(partners.last().copied()) {
                push(copy_placement(copy,partner));
            }
        }
        let targets:Vec<Vec<_>>=copies.iter().map(|&copy| {
            let mut p:Vec<_>=identity.iter().copied().filter(|&i|i!=copy).collect();
            p.sort_by_key(|&i| {
                let c=&g.areas.jokers[i];
                (c.core.debuff||passive_copy_target(c),
                    !matches!(c.joker().and_then(|j|order_role(j).mult).map(|(_,op)|op),Some(MultOp::Mul)))
            });p
        }).collect();
        for j in 0..n-1 {
            for (&copy,p) in copies.iter().zip(&targets) {
                if let Some(&partner)=p.get(j){push(copy_placement(copy,partner));}
            }
        }
    }
    // All single moves among relevant slots, plus the full-row projections
    // above: O(n²) seeds, with exact native outcome filtering shared.
    for i in 0..relevant.len() {
        for target in 0..relevant.len() {
            if i==target{continue;}
            let mut p=relevant.to_vec();let slot=p.remove(i);p.insert(target,slot);
            let mut order=identity.clone();for (&slot,&item) in relevant.iter().zip(&p){order[slot]=item;}
            push(order);
        }
    }
    result
}

/// The play sets whose score cannot expose unknown Stone pips. Keep the
/// other sets: proposal availability is not a legal-action restriction.
fn safe_order_masks(g: &Game, masks: &[CardMask]) -> Vec<CardMask> {
    masks.iter().copied().filter(|&m| !reveals_stone_pips(&g.areas, m)).collect()
}

/// A diagnostic comparison is distinct from a recommendation. It retains
/// adverse and material-changing candidates for training/review; the gameplay
/// proposal packet contains only robust useful local alternatives.
#[derive(Clone,Debug)]
pub struct OrderComparison {
    pub proposal:OrderProposal,
    pub same_hand_effects:bool,
    pub inactive_copies:usize,
    /// Exact paired f64 deltas [useful score, cleared, cash, loss] in each
    /// matched public world. Use these, not just means, to teach dominance.
    pub world_deltas:[[f64;4];ORDER_REFINE_WORLDS],
}

/// Per-mask coverage, distinct from a certificate of a global optimum.
/// `all_relevant` means the structural permutations used by this search were
/// fully enumerated; roles may have been reduced, or the exact arithmetic
/// score pass may have selected native finalists only. It never certifies
/// every strategic continuation or hidden realization.
#[derive(Clone,Debug)]
pub struct OrderSearchScope {
    pub selector:i32,
    pub mask:u32,
    pub physical_slots:usize,
    pub relevant_slots:usize,
    pub enumerated:usize,
    pub native_attempted:usize,
    pub all_relevant:bool,
    pub arithmetic_ranked:bool,
    pub worlds:usize,
}

#[derive(Default)]
pub struct OrderSearchReport {
    pub recommendations:Vec<OrderProposal>,
    pub comparisons:Vec<OrderComparison>,
    pub scope:Vec<OrderSearchScope>,
}

fn proposal(g:&Game,order:&[usize],held:bool,mask:CardMask,features:[f32;ORDER_PROPOSAL_FEATURES])->OrderProposal {
    let action=if held{ACT_REORDER_HAND}else{ACT_REORDER_JOKERS};
    let mut picks=[-1;MAX_PICKS];for (p,&i) in picks.iter_mut().zip(order){*p=num::id(i);}
    debug_assert!(!held||order.len()==g.areas.hand.cards.len());
    OrderProposal{selector:num::id(sel_verb_index(action).expect("ordered selector")),picks,mask:mask.bits(),features}
}

fn world_deltas(base:&[Outcome],after:&[Outcome])->[[f64;4];ORDER_REFINE_WORLDS]{
    debug_assert_eq!(base.len(),ORDER_REFINE_WORLDS);
    debug_assert_eq!(after.len(),ORDER_REFINE_WORLDS);
    std::array::from_fn(|i| {
        let (a,b)=(&base[i],&after[i]);
        [b.useful-a.useful,b.clear-a.clear,b.cash-a.cash,b.loss-a.loss]
    })
}

fn not_worse(a:&Outcome,b:&Outcome)->bool{
    b.useful>=a.useful&&b.clear>=a.clear&&b.cash>=a.cash&&b.loss<=a.loss
}
fn robust_gain(base:&[Outcome],after:&[Outcome])->bool {
    let pairs=||base.iter().zip(after);
    pairs().all(|(a,b)|not_worse(a,b))
        &&pairs().any(|(a,b)|b.useful>a.useful||b.clear>a.clear||b.cash>a.cash||b.loss<a.loss)
}

/// Evaluate all structural permutations using the *exact operations
/// witnessed by the native scorer* in each public world. No derived score
/// approximation or mathematically reordered floating-point operations.
/// Only stationary main-pass rows enter this shortcut, and any uncertainty
/// in obtaining their trace falls back to native paired scoring.
fn stationary_orders(g:&Game,scratch:&mut Scratch,worlds:&[Game],mask:CardMask,need:f64,
    mut orders:Vec<Vec<usize>>)->Option<Vec<Vec<usize>>> {
    if !stationary_main(g){return None;}
    let identity:Vec<_>=(0..g.areas.jokers.len()).collect();
    let mut traces=Vec::new();
    let mut before=[0.0;ORDER_REFINE_WORLDS];
    for (i,w) in worlds.iter().enumerate() {
        let q=scratch.trial(w,&w.rng);
        q.events.order_trace=Some(Box::default());
        let p=preview_in(q,mask)?;
        // A chance event or a debuffed/no-main hand cannot certify a
        // stationary scoring trace, even if its identity scores match.
        if p.chance{return None;}
        let trace=q.events.order_trace.take()?;
        if trace.score(&identity)?!=p.score{return None;}
        before[i]=p.score.min(need);
        traces.push(trace);
    }
    let mut ranked=Vec::new();
    for order in orders.drain(..) {
        let mut scores=[0.0;ORDER_REFINE_WORLDS];
        for (i,t) in traces.iter().enumerate(){scores[i]=t.score(&order)?.min(need);}
        if scores.iter().zip(&before).any(|(a,b)|a<b)||scores==before{continue;}
        let clear=scores.iter().filter(|&&s|s>=need).count();
        let sum=scores.iter().sum::<f64>();
        let worst=scores.iter().zip(&before).map(|(a,b)|a-b).fold(f64::INFINITY,f64::min);
        let moves=ordered_front_moves(&order).count();
        ranked.push((clear,sum,worst,moves,scores,order));
    }
    ranked.sort_by(|a,b|b.0.cmp(&a.0).then_with(||b.1.total_cmp(&a.1))
        .then_with(||b.2.total_cmp(&a.2)).then_with(||a.3.cmp(&b.3)));
    // Exact score-vector equivalence: at the same clear status/score,
    // a stationary row has no distinct immediate scoring effect. Verify
    // the best representative of each profile by native full outcomes.
    let mut profiles=Vec::new();
    let mut result=Vec::new();
    for (_,_,_,_,scores,order) in ranked {
        if profiles.contains(&scores){continue;}
        profiles.push(scores);result.push(order);
        if result.len()==ORDER_PROPOSALS*2{break;}
    }
    Some(result)
}

fn public_order_worlds(g:&Game)->Option<Vec<Game>>{
    let scenarios=Scenarios::new(g,1).ok()?;
    let seed=scenarios.alt(0).hashed_seed().to_bits();
    let worlds=(0..ORDER_REFINE_WORLDS).map(|k|{
        let mut w=g.clone();
        w.resample_hidden(&format!("ORD2~{seed:x}~{k}"))?;
        Ok(w)
    }).collect::<Result<Vec<_>, HiddenWorldError>>().ok()?;
    (!worlds.iter().any(Game::hypothetical_sort_error)).then_some(worlds)
}

fn best_rows(mut rows:Vec<(OrderProposal,usize,usize)>)->Vec<OrderProposal>{
    rows.sort_by(|a,b| {
        b.0.features[1].total_cmp(&a.0.features[1])
        .then_with(||b.0.features[0].total_cmp(&a.0.features[0]))
        .then_with(||b.0.features[2].total_cmp(&a.0.features[2]))
        .then_with(||b.0.features[3].total_cmp(&a.0.features[3]))
        .then_with(||a.0.features[4].total_cmp(&b.0.features[4]))
        .then_with(||a.1.cmp(&b.1))
        .then_with(||a.2.cmp(&b.2))
    });
    let dominates=|a:&OrderProposal,b:&OrderProposal| {
        a.mask==b.mask&&(0..4).all(|i|a.features[i]>=b.features[i])&&a.features[4]<=b.features[4]
            &&((0..4).any(|i|a.features[i]>b.features[i])||a.features[4]<b.features[4])
    };
    let mut kept:Vec<OrderProposal>=Vec::new();
    for (p,_,_) in &rows {
        if kept.len()==ORDER_PROPOSALS{break;}
        if kept.iter().any(|q|q.mask==p.mask&&q.features==p.features)
            ||rows.iter().any(|(q,_,_)|dominates(q,p)){continue;}
        kept.push(p.clone());
    }
    kept
}

/// Every physical scoring order of one legal selected set (at most five
/// cards). The selected-play macro already accepts ordered picks; this
/// separate public diagnostic/recommendation API does not silently change
/// the meaning of the existing unordered-mask actor input.
#[must_use]
pub fn selected_order_search(g:&Game,mask:CardMask,comparisons:bool)->OrderSearchReport {
    if g.flow.phase!=Phase::Round||hidden_scoring_state(&g.areas)||reveals_stone_pips(&g.areas,mask)
        ||g.areas.hand.cards.len()>MAX_HAND||g.check(Action::Play(mask)).is_err()
        ||!(2..=5).contains(&mask.len()) {return OrderSearchReport::default();}
    let Some(worlds)=public_order_worlds(g) else {return OrderSearchReport::default();};
    let identity:Vec<_>=(0..g.areas.jokers.len()).collect();
    let selected:Vec<_>=mask.indices().collect();
    let Some(selector)=sel_verb_index(ACT_PLAY).map(num::id) else {return OrderSearchReport::default();};
    let mut scratch=Scratch::default();
    let need=(g.blind.chips-g.round.chips).max(1.0);
    let Some(base)=ordered_outcomes(&mut scratch,&worlds,&identity,false,mask,need,None) else {return OrderSearchReport::default();};
    let mut report=OrderSearchReport::default();
    let mut rows=Vec::new();
    let mut row=selected.clone();
    permute_slots(&mut row,0,&mut |order| {
        if order==selected{return;}
        let Some(after)=outcomes_with_picks(&mut scratch,&worlds,&identity,false,Some(order),mask,need,
            if comparisons{None}else{Some(&base)},!comparisons) else {return;};
        let same=base.iter().zip(&after).all(|(a,b)|a.inventory==b.inventory);
        let Some(features)=paired_features(&base,&after) else {return;};
        let mut picks=[-1;MAX_PICKS];
        for (p,&i) in picks.iter_mut().zip(order){*p=num::id(i);}
        let p=OrderProposal{selector,picks,mask:mask.bits(),features};
        if comparisons{report.comparisons.push(OrderComparison{proposal:p.clone(),same_hand_effects:same,inactive_copies:0,world_deltas:world_deltas(&base,&after)});}
        if same&&robust_gain(&base,&after){
            let Some((_,moves,_))=ordered_play_plan(g.areas.hand.cards.len(),order) else {return;};
            rows.push((p,0,moves));
        }
    });
    let total=(1..=selected.len()).product::<usize>()-1;
    report.scope.push(OrderSearchScope{selector,
        mask:mask.bits(),physical_slots:selected.len(),relevant_slots:selected.len(),
        enumerated:total,native_attempted:total,all_relevant:true,arithmetic_ranked:false,worlds:worlds.len()});
    report.recommendations=best_rows(rows);
    report
}

/// Complete original-slot permutations, scored by actual paired public-world
/// plays. Missing proposals are unknown, not forbidden or worthless orders.
/// No face-down scoring or counterfactual exposing unknown Stone pips.
///
/// The optional diagnostic bank is kept out of the gameplay packet; this
/// avoids presenting adverse orders as recommendations merely to fill rows.
#[must_use]
#[expect(clippy::fn_params_excessive_bools, reason="separate native legality gates and optional comparison evidence")]
pub fn order_search(g:&Game,masks:&[CardMask],can_joker:bool,can_held:bool,comparisons:bool)->OrderSearchReport {
    if g.flow.phase!=Phase::Round||hidden_scoring_state(&g.areas)||g.areas.hand.cards.len()>MAX_HAND
        ||g.areas.jokers.len()>MAX_REORDER_PICKS||masks.is_empty()||masks.len()>2
        ||masks.iter().any(|&m|g.check(Action::Play(m)).is_err()) {return OrderSearchReport::default();}
    let masks = safe_order_masks(g, masks);
    if masks.is_empty() {return OrderSearchReport::default();}
    let held_add=g.areas.has_joker(Joker::RaisedFist)||g.areas.has_joker(Joker::ShootTheMoon);
    let held_mul=g.areas.has_joker(Joker::Baron)||g.areas.hand.cards.iter().any(|c|c.enhancement==Enhancement::Steel);
    let can_held=can_held&&held_add&&(held_mul||g.areas.has_joker(Joker::RaisedFist));
    if !can_joker&&!can_held{return OrderSearchReport::default();}
    let Some(worlds)=public_order_worlds(g) else {return OrderSearchReport::default();};
    let need=(g.blind.chips-g.round.chips).max(1.0);
    let identity:Vec<usize>=(0..g.areas.jokers.len()).collect();
    let mut scratch = Scratch::default();
    let bases:Vec<_>=masks.iter().filter_map(|&m|ordered_outcomes(&mut scratch,&worlds,&identity,false,m,need,None).map(|b|(m,b))).collect();
    let mut report=OrderSearchReport::default();
    for (held,enabled) in [(false,can_joker),(true,can_held)] {
        if !enabled{continue;}
        let mut rows:Vec<_>=Vec::new();
        for (mask,base) in &bases {
            let (relevant,_)=relevant_slots(g,held,*mask);
            let candidates=candidate_orders(g,held,*mask);
            let enumerated=candidates.len();
            let fast=if !held&&!comparisons&&stationary_main(g) {
                stationary_orders(g,&mut scratch,&worlds,*mask,need,candidates.clone())
            }else{None};
            let arithmetic_ranked=fast.is_some();
            let candidates=fast.unwrap_or(candidates);
            let Some(selector)=sel_verb_index(if held{ACT_REORDER_HAND}else{ACT_REORDER_JOKERS}).map(num::id) else {continue;};
            report.scope.push(OrderSearchScope{selector,mask:mask.bits(),
                physical_slots:if held{g.areas.hand.cards.len()}else{g.areas.jokers.len()},
                relevant_slots:relevant.len(),enumerated,native_attempted:candidates.len(),
                all_relevant:relevant.len()<=EXACT_ORDER_SLOTS,arithmetic_ranked,worlds:worlds.len()});
            for order in candidates {
                let inactive=if held{0}else{inactive_copies(g,&order)};
                let Some(after)=outcomes_with_picks(&mut scratch,&worlds,&order,held,None,*mask,need,
                    if comparisons{None}else{Some(base)},!comparisons) else {continue;};
                let same=base.iter().zip(&after).all(|(a,b)|a.inventory==b.inventory);
                let Some(features)=paired_features(base,&after) else {continue;};
                let p=proposal(g,&order,held,*mask,features);
                if comparisons {
                    report.comparisons.push(OrderComparison{proposal:p.clone(),same_hand_effects:same,inactive_copies:inactive,world_deltas:world_deltas(base,&after)});
                }
                if same&&robust_gain(base,&after) {
                    // Stable preference on measured ties: fewer inert copies,
                    // then fewer front moves. No identity/no-gain rows.
                    rows.push((p,inactive,ordered_front_moves(&order).count()));
                }
            }
        }
        report.recommendations.extend(best_rows(rows));
    }
    report
}

#[must_use]
#[expect(clippy::fn_params_excessive_bools, reason="preserve the existing independent native reorder gates")]
pub fn order_proposals(g:&Game,masks:&[CardMask],can_joker:bool,can_held:bool)->Vec<OrderProposal> {
    order_search(g,masks,can_joker,can_held,false).recommendations
}

#[cfg(test)]
mod proposal_tests {
    use super::*;
    use crate::{data::Back, inject::Inject, Stake};

    #[test]
    fn native_hand_boundary_resume_matches_full_action() {
        for back in [Back::Red,Back::Plasma,Back::Ghost,Back::Checkered] {
            for jokers in [
                [Joker::Joker,Joker::Cavendish,Joker::Misprint],
                [Joker::MidasMask,Joker::Vampire,Joker::Pareidolia],
                [Joker::Blueprint,Joker::Photograph,Joker::HangingChad],
                [Joker::Vagabond,Joker::Dna,Joker::J8Ball],
            ] {
                let mut g=Game::new_run("ORDERBOUNDARY",back,Stake::White);
                g.step(Action::SelectBlind).unwrap();
                for j in jokers{g.inject(Inject::joker(j));}
                g.areas.hand.cards[0].enhancement=Enhancement::Lucky;
                g.areas.hand.cards[1].enhancement=Enhancement::Glass;
                for remaining in [1.0,3.0] {
                    g.round.hands_left=remaining;
                    for target in [1.0,100000000.0] {
                        g.blind.chips=target;
                        for mask in [CardMask::first(1),CardMask::first(2),CardMask::first(5)] {
                            for order in [[0,1,2],[2,1,0],[1,2,0]] {
                                let mut full=g.clone();
                                for (from,to) in ordered_front_moves(&order) {
                                    try_out(&mut full,Action::MoveJoker{from,to}).unwrap();
                                }
                                let mut resumed=full.clone();
                                try_out(&mut full,Action::Play(mask)).unwrap();
                                resumed.flow.rearranges=0;
                                resumed.joker_belief=crate::joker_belief::JokerBelief::Untracked;
                                resumed.preview_hand(mask).unwrap();
                                crate::event::run_queue(&mut resumed);
                                assert_eq!(resumed.to_dump(),full.to_dump(),"{back:?} {jokers:?} {remaining} {target} {order:?}");
                                assert_eq!(resumed.rng.draws(),full.rng.draws());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stationary_main_trace_matches_every_native_permutation() {
        for back in [Back::Red,Back::Plasma,Back::Ghost,Back::Checkered] {
            for steam in [false,true] {
                let mut g=Game::new_run("ORDTRACE",back,Stake::White);
                g.setup.steamodded=steam;
                g.step(Action::SelectBlind).unwrap();
                for j in [Joker::Joker,Joker::Ramen,Joker::Abstract,Joker::Half,Joker::Throwback,Joker::Stuntman] {
                    g.inject(Inject::joker(j));
                }
                g.areas.jokers[1].ability.x_mult=1.93;
                g.areas.jokers[4].ability.x_mult=1.25;
                g.areas.jokers[0].core.edition=Some(Edition::Polychrome);
                g.areas.jokers[1].core.edition=Some(Edition::Holo);
                g.areas.jokers[5].core.edition=Some(Edition::Foil);
                g.areas.hand.cards[0].enhancement=Enhancement::Mult;
                g.areas.hand.cards[1].enhancement=Enhancement::Steel;
                assert!(crate::round::stationary_main(&g));
                let identity:Vec<_>=(0..6).collect();
                for mask in [CardMask::first(1),CardMask::first(3),CardMask::first(5)] {
                    let mut q=g.clone();q.events.order_trace=Some(Box::default());
                    let base=q.preview_play(mask).unwrap();
                    let trace=q.events.order_trace.take().unwrap();
                    assert_eq!(trace.score(&identity),Some(base));
                    let orders=candidate_orders(&g,false,mask);
                    assert_eq!(orders.len(),719);
                    let mut scratch=Scratch::default();
                    for order in orders {
                        let q=scratch.trial(&g,&g.rng);
                        for (from,to) in ordered_front_moves(&order) {
                            try_out(q,Action::MoveJoker{from,to}).unwrap();
                        }
                        let actual=q.preview_play(mask).unwrap();
                        assert_eq!(trace.score(&order),Some(actual),"{back:?} {steam} {mask:?} {order:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn all_copy_chains_and_passive_slots_are_handled() {
        let mut g=Game::new_run("ORDCOPY",Back::Red,Stake::White);
        g.step(Action::SelectBlind).unwrap();
        for j in [Joker::Blueprint,Joker::Brainstorm,Joker::Joker,Joker::CreditCard,Joker::Half,Joker::Ramen] {
            g.inject(Inject::joker(j));
        }
        let mask=CardMask::first(2);
        assert_eq!(candidate_orders(&g,false,mask).len(),719);
        assert_eq!(inactive_copies(&g,&[0,1,2,3,4,5]),2);
        assert_eq!(inactive_copies(&g,&[2,0,1,3,4,5]),0);
        assert_eq!(inactive_copies(&g,&[2,1,3,4,5,0]),1);
        assert_eq!(inactive_copies(&g,&[3,1,0,2,4,5]),1);
        g.areas.jokers[3].core.edition=Some(Edition::Polychrome);
        assert_eq!(inactive_copies(&g,&[3,1,0,2,4,5]),1);
        g.areas.jokers[3].core.edition=None;
        assert!(!crate::round::stationary_main(&g));
        g.areas.jokers.remove(0);g.areas.jokers.remove(0);
        let orders=candidate_orders(&g,false,mask);
        assert_eq!(orders.len(),5);
        assert!(orders.iter().all(|p|p[1]==1));
    }

    #[test]
    fn large_order_structural_recall_and_held_suborders() {
        let mask=CardMask::first(1);
        for n in 7..=16 {
            let mut g=Game::new_run("ORDLARGE",Back::Red,Stake::White);
            g.step(Action::SelectBlind).unwrap();
            let kinds=[Joker::Blueprint,Joker::Brainstorm,Joker::Cavendish,
                Joker::Joker,Joker::CreditCard,Joker::Half,Joker::Ramen];
            for i in 0..n {g.inject(Inject::joker(kinds[i%kinds.len()]));}
            let identity:Vec<_>=(0..n).collect();
            let orders=candidate_orders(&g,false,mask);
            let mut seen=std::collections::HashSet::new();
            for p in &orders{
                assert!(seen.insert(p.clone()));
                let mut sorted=p.clone();sorted.sort_unstable();assert_eq!(sorted,identity);
            }
            for shift in 1..n {
                let mut p=identity.clone();p.rotate_left(shift);assert!(orders.contains(&p));
            }
            for i in 0..n {
                for j in 0..n {
                    if i==j{continue;}
                    let mut p=identity.clone();let slot=p.remove(i);p.insert(j,slot);
                    assert!(orders.contains(&p));
                    if matches!(g.areas.jokers[i].joker(),Some(Joker::Blueprint|Joker::Brainstorm)) {
                        let mut p:Vec<_>=identity.iter().copied().filter(|&k|k!=i&&k!=j).collect();
                        if g.areas.jokers[i].joker()==Some(Joker::Blueprint){p.insert(0,j);p.insert(0,i);}
                        else{p.insert(0,i);p.insert(0,j);}
                        if p!=identity{assert!(orders.contains(&p));}
                    }
                }
            }
        }
        let mut g=Game::new_run("ORDHELDRECALL",Back::Red,Stake::White);
        g.step(Action::SelectBlind).unwrap();
        g.inject(Inject::joker(Joker::RaisedFist));g.inject(Inject::joker(Joker::Baron));
        for (c,r) in g.areas.hand.cards.iter_mut().zip([Rank::Ace,Rank::Two,Rank::Two,Rank::King,
            Rank::Five,Rank::Six,Rank::Seven,Rank::Eight]) {c.rank=r;c.enhancement=Enhancement::Base;}
        g.areas.hand.cards[4].enhancement=Enhancement::Steel;
        let active=held_effect_slots(&g,mask);
        assert!(active.len()>=3&&active.len()<=6);
        let all=candidate_orders(&g,true,mask);
        let wanted=orders_for_slots(&g,true,&active,&[]);
        assert!(wanted.iter().all(|p|all.contains(p)));
        assert!(all.iter().all(|p|p[0]==0));
        let mask=CardMask::first(2);
        let all=candidate_orders(&g,true,mask);
        assert_eq!(all.len(),719);
        assert!(all.iter().all(|p|p[..2]==[0,1]));
    }

    #[test]
    fn recommendations_keep_only_strict_useful_outcomes_and_identity_on_ties() {
        let mut g=Game::new_run("ORDERRECOMMEND",Back::Red,Stake::White);
        g.step(Action::SelectBlind).unwrap();
        for j in [Joker::Ramen,Joker::Joker,Joker::Half] {g.inject(Inject::joker(j));}
        g.blind.chips=100000.0;
        let mask=CardMask::first(2);
        let report=order_search(&g,&[mask],true,false,true);
        assert!(report.comparisons.len()>=5&&!report.recommendations.is_empty());
        assert!(report.recommendations.iter().all(|p|p.features[0]>0.0&&p.features[2]>=0.0&&p.features[3]>=0.0&&p.features[4]<=0.0));
        assert_eq!(order_proposals(&g,&[mask],true,false),report.recommendations);
        for p in &report.recommendations {
            let comparison=report.comparisons.iter().find(|c|c.proposal==*p).unwrap();
            assert!(comparison.same_hand_effects&&comparison.world_deltas.iter().all(|d|
                d[0]>=0.0&&d[1]>=0.0&&d[2]>=0.0&&d[3]<=0.0));
            assert!(comparison.world_deltas.iter().any(|d|d[0]>0.0||d[1]>0.0||d[2]>0.0||d[3]<0.0));
        }
        g.blind.chips=1.0;
        assert!(order_proposals(&g,&[mask],true,false).is_empty());
    }

    #[test]
    fn selected_orders_keep_physical_picks_and_all_120_positions() {
        use crate::data::Suit;
        let mut g=Game::new_run("ORDSELECTED",Back::Red,Stake::White);
        g.step(Action::SelectBlind).unwrap();
        for j in [Joker::Photograph,Joker::HangingChad]{g.inject(Inject::joker(j));}
        for (c,r) in g.areas.hand.cards.iter_mut().zip([Rank::Ace,Rank::King,Rank::Queen,Rank::Five,Rank::Three]){
            c.rank=r;c.suit=Suit::Hearts;
        }
        g.blind.chips=1000000.0;
        let mask=CardMask::first(5);
        let report=selected_order_search(&g,mask,true);
        assert_eq!(report.comparisons.len(),119);
        assert!(!report.recommendations.is_empty());
        for p in &report.recommendations {
            let picks:Vec<_>=p.picks.iter().copied().filter(|&i|i>=0).map(|i|i as usize).collect();
            assert_eq!(picks.iter().copied().collect::<CardMask>(),mask);
            assert_eq!(p.selector,num::id(sel_verb_index(ACT_PLAY).unwrap()));
            assert!(p.features[0]>0.0);
        }
        assert_eq!(selected_order_search(&g,mask,false).recommendations,report.recommendations);
        g.blind.chips=1.0;
        assert!(selected_order_search(&g,mask,false).recommendations.is_empty());
    }

    #[test]
    fn fast_inventory_matches_full_physical_comparison() {
        let mut g=Game::new_run("ORDINV",Back::Red,Stake::White);
        g.step(Action::SelectBlind).unwrap();
        for j in [Joker::Joker,Joker::Ramen,Joker::Half]{g.inject(Inject::joker(j));}
        let base=inventory(&g.areas);
        assert!(base.matches(&g.areas));
        g.areas.jokers.reverse();g.areas.hand.cards.reverse();
        assert!(base.matches(&g.areas));
        g.areas.hand.cards[0].played_this_ante=true;
        assert!(!base.matches(&g.areas));
        g.areas.hand.cards[0].played_this_ante=false;
        assert!(base.matches(&g.areas));
        let c=g.areas.hand.cards.pop().unwrap();g.areas.deck.push(c);
        assert!(!base.matches(&g.areas));
        g.areas.hand.cards.push(g.areas.deck.pop().unwrap());
        assert!(base.matches(&g.areas));
        g.areas.hand.cards[1]=g.areas.hand.cards[0];
        assert!(!base.matches(&g.areas));
        let duplicate=inventory(&g.areas);
        assert!(duplicate.matches(&g.areas));
    }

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
                    for order in candidate_orders(&g, false, mask) {
                        let start = Instant::now();
                        let expected = ordered_outcomes(&mut scratch, &worlds, &order, false, mask, need, None).filter(|a|base.iter().zip(a).all(|(b,a)|b.inventory==a.inventory)).and_then(|a| paired_features(&base, &a));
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
