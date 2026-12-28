//! Action execution and play previews.

use super::parse::{Action, ActionError};
use crate::card::{AnyCard, CardFace, CardMask};
use crate::data::PackKind;
use crate::event::{self, Event};
use crate::game::{Area, Game, Hand};
use crate::joker_belief::JokerBelief;
use crate::{flow, round, shop};

/// See [`Game::step`].
pub(crate) fn step(g: &mut Game, a: Action) -> Result<(), ActionError> {
	g.check(a)?;
	run(g, a);
	Ok(())
}

/// [`step`] for a game that is thrown away after its outcome is read: the same
/// events, without keeping up what the player can know of the cards. No rule
/// reads that, but it costs more than the action itself.
pub(crate) fn try_out(g: &mut Game, a: Action) -> Result<(), ActionError> {
	g.check(a)?;
	if g.areas.hidden_transition.is_some() {
		// Draws update what is known of transformed face-down cards.
		run(g, a);
	} else {
		execute(g, a, None);
		crate::belief::transition::retire_settled(&mut g.areas);
	}
	Ok(())
}

/// [`step`] for `a` without its check: counts rearranges, queues the
/// action's events and runs them.
pub(crate) fn run(g: &mut Game, a: Action) {
	run_selected_sale(g, a, None);
}

/// A build preview may enumerate one public Invisible copy outcome on a clone.
/// The real action remains `SellJoker`, including checks, event timings, RNG
/// draw count and the usual lifecycle effects. No actor can force this target.
pub(crate) fn preview_invisible_sale(g: &mut Game, index: u8, target: usize) -> Result<(), ActionError> {
	let action = Action::SellJoker(index);
	g.check(action)?;
	assert!(crate::joker::invisible_targets(&g.areas, usize::from(index)).contains(&target));
	run_selected_sale(g, action, Some(target));
	Ok(())
}

fn run_selected_sale(g: &mut Game, a: Action, preview_invisible_target: Option<usize>) {
	let mut public = std::mem::take(&mut g.areas.copy_history);
	public.sync(&g.areas, g.run.ante);
	public.before_action(&g.areas, a, g.run.round, g.setup.unshimmed_steamodded());
	g.areas.copy_history = public;
    g.round.observe_targets(&g.areas, g.shop.open, g.pack.open.is_some());
	let transition_before = crate::belief::transition::before(g, a);
	let origin_before = crate::belief::transition::origin_before(g, a);
	let birth_before = crate::belief::transition::birth_before(g, a);
	execute(g, a, preview_invisible_target);
	crate::belief::transition::origin_after(&mut g.areas, origin_before);
	crate::belief::transition::birth_after(g, a, birth_before);
	crate::belief::transition::after(g, a, transition_before);
	crate::belief::transition::retire_settled(&mut g.areas);
	let mut public = std::mem::take(&mut g.areas.copy_history);
	public.sync(&g.areas, g.run.ante);
	g.areas.copy_history = public;
    g.round.observe_targets(&g.areas, g.shop.open, g.pack.open.is_some());
}

/// Queues the action's events and runs them: the rules alone.
fn execute(g: &mut Game, a: Action, preview_invisible_target: Option<usize>) {
	use Action as A;
	let reorder = matches!(a, A::MoveJoker { .. } | A::MoveHand { .. } | A::SortHand(_));
	g.flow.rearranges = if reorder {
		g.flow.rearranges.saturating_add(1)
	} else {
		0
	};
	if !reorder {
		// Only `Game::step_observed` learns from what an action shows.
		g.joker_belief = JokerBelief::Untracked;
	}
	event::begin_action(&mut g.rng, &mut g.events);
	match a {
		A::SelectBlind => flow::do_select_blind(&g.blind_select, &mut g.round, &mut g.events),
		A::SkipBlind => {
			flow::do_skip_blind(&mut g.blind_select, &mut g.run, &mut g.tags, &mut g.events);
		}
		A::RerollBoss => {
			g.events.push(Event::EaseDollars(-flow::BOSS_REROLL_COST));
			flow::do_reroll_boss(&mut g.blind_select, &mut g.events);
		}
		A::Play(m) => flow::do_play(
			&mut g.flow,
			&mut g.areas,
			&mut g.blind,
			&mut g.events,
			m,
			g.setup.unshimmed_steamodded(),
		),
		A::Discard(m) => {
			let mut sel = [0; Hand::HIGHLIGHT_LIMIT];
			for (slot, i) in sel.iter_mut().zip(m.indices()) {
				*slot = i;
			}
			flow::do_discard(g, &mut sel[..m.len()], /* hook= */ false);
		}
		A::UseConsumable { index, targets } => use_from(g, Area::Consumables, index, targets),
		A::SellJoker(i) => shop::do_sell(g, Area::Jokers, usize::from(i), preview_invisible_target),
		A::SellConsumable(i) => shop::do_sell(g, Area::Consumables, usize::from(i), None),
		A::MoveJoker { from, to } => {
			let c = g.areas.jokers.remove(usize::from(from));
			g.areas.jokers.insert(usize::from(to), c);
			g.joker_belief.moved(usize::from(from), usize::from(to));
		}
		A::MoveHand { from, to } => {
			let c = g.areas.hand.cards.remove(usize::from(from));
			g.areas.hand.cards.insert(usize::from(to), c);
		}
		A::SortHand(order) => {
			g.areas.hand.order = order;
			g.areas.sort_public_hand();
		}
		A::BuyShopCard(i) => {
			shop::do_buy(&g.areas.shop_jokers, &mut g.events, usize::from(i), None);
		}
		A::BuyAndUse { index, targets } => {
			shop::do_buy(
				&g.areas.shop_jokers,
				&mut g.events,
				usize::from(index),
				Some(targets),
			);
		}
		A::RedeemVoucher(i) => use_from(g, Area::ShopVouchers, i, CardMask::EMPTY),
		A::OpenBooster(i) => use_from(g, Area::ShopBoosters, i, CardMask::EMPTY),
		A::Reroll => shop::do_reroll(g.shop.reroll_cost, &mut g.events),
		A::EndShop => shop::do_end_shop(g),
		A::CashOut => round::do_cash_out(g),
		A::PickPackCard { index, targets } => use_from(g, Area::PackCards, index, targets),
		A::SkipPack => shop::do_skip_pack(g),
	}
	event::run_queue(g);
}

/// [`step`] for `Action::Play(mask)` up to queueing the play.
fn begin_play(g: &mut Game, mask: CardMask) -> Result<(), ActionError> {
	g.check(Action::Play(mask))?;
	event::begin_action(&mut g.rng, &mut g.events);
	flow::do_play(
		&mut g.flow,
		&mut g.areas,
		&mut g.blind,
		&mut g.events,
		mask,
		g.setup.unshimmed_steamodded(),
	);
	Ok(())
}

/// See [`Game::preview_play`]: [`step`] for `Action::Play(mask)` up to the
/// scoring.
pub(crate) fn preview_play(g: &mut Game, mask: CardMask) -> Result<f64, ActionError> {
	begin_play(g, mask)?;
	event::run_until_scored(g);
	Ok(g.run.last_hand_score)
}

/// See [`Game::preview_hand`]: [`step`] for `Action::Play(mask)` up to the
/// end of the hand's own chain.
pub(crate) fn preview_hand(g: &mut Game, mask: CardMask) -> Result<f64, ActionError> {
	begin_play(g, mask)?;
	event::run_until_played(g);
	Ok(g.run.last_hand_score)
}

/// Uses the `i`-th card of `area` with the hand cards `targets`.
fn use_from(g: &mut Game, area: Area, i: u8, targets: CardMask) {
	let index = usize::from(i);
	let standard_birth = if area == Area::PackCards && g.pack.open.is_some_and(|p| p.kind == PackKind::Standard) {
		let row = &g.areas.pack_cards;
		let appearance = match &row[index] {
			AnyCard::Playing(c) if !c.core.face_down => Some(CardFace::of(c)),
			_ => None,
		};
		g.areas.public_origins.take_standard_offer(index, row.len(), appearance)
	} else { None };
	let c = g.areas.remove(area, index);
	shop::use_card(g, c, Some(area), targets, standard_birth);
}
