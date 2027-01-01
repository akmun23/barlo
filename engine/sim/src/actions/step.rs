//! Action execution and play previews.

use super::parse::{Action, ActionError};
use crate::card::{CardMask, Consumable, Kind};
use crate::event::{self, Event};
use crate::game::{Area, Areas, Game, Hand};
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
	execute(g, a, None);
	Ok(())
}

/// [`step`] for `a` without its check: counts rearranges, queues the
/// action's events and runs them.
pub(crate) fn run(g: &mut Game, a: Action) {
	let mark_rules = crate::joker_belief::public_copy_mark_rules(g);
	run_with_mark_rules(g, a, mark_rules);
}

/// The tracked roster is temporarily detached while an observed action runs;
/// keep the public reset possibilities captured before that detachment.
pub(crate) fn run_with_mark_rules(g: &mut Game, a: Action, mark_rules: [bool; 3]) {
	run_selected_sale(g, a, None, mark_rules);
}

/// A build preview may enumerate one public Invisible copy outcome on a clone.
/// The real action remains `SellJoker`, including checks, event timings, RNG
/// draw count and the usual lifecycle effects. No actor can force this target.
pub(crate) fn preview_invisible_sale(g: &mut Game, index: u8, target: usize) -> Result<(), ActionError> {
	let action = Action::SellJoker(index);
	g.check(action)?;
	assert!(crate::joker::invisible_targets(&g.areas, usize::from(index)).contains(&target));
	let mark_rules = crate::joker_belief::public_copy_mark_rules(g);
	run_selected_sale(g, action, Some(target), mark_rules);
	Ok(())
}

fn run_selected_sale(g: &mut Game, a: Action, preview_invisible_target: Option<usize>, mark_rules: [bool; 3]) {
	let mut public = std::mem::take(&mut g.areas.copy_history);
	public.sync(&g.areas, g.run.ante);
	public.before_action(&g.areas, a, g.run.round, g.setup.unshimmed_steamodded(), &g.blind, mark_rules);
	g.areas.copy_history = public;
	g.round.observe_targets(&g.areas, g.shop.open, g.pack.open.is_some());
	record_begin(g, a);
	let rebase = crate::consumables::RebaseEvidence::capture(g, a);
	execute(g, a, preview_invisible_target);
	record_settle(&mut g.areas);
	if let Some(rebase) = rebase { rebase.settle(&mut g.areas); }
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
			// Only an explicit comparison of a pre-deal, transformed visible
			// role against a witnessed held role adds UI-order uncertainty.
			// Ordinary future draws are samples of the public marginal law.
			let hand = &g.areas.hand.cards;
			g.areas.hypothetical_approx_ui_sort_used |= hand.iter().any(|a| {
				a.hypothetical_unwitnessed_ui && !a.core.face_down && !a.is_stone()
					&& a.sort_places[order.index()].is_none()
					&& hand.iter().any(|b| {
						!b.core.face_down && !b.is_stone()
							&& b.sort_places.iter().any(Option::is_some)
							&& (!a.hypothetical_origin_valid || !b.hypothetical_origin_valid)
							&& a.shown_sort_key(order).to_bits() == b.shown_sort_key(order).to_bits()
							&& crate::card::CardFace::of(a) != crate::card::CardFace::of(b)
					})
			});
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

/// Tells the public record what is about to be used or played.
fn record_begin(g: &mut Game, a: Action) {
	let used = match a {
		Action::Play(cards) => Some((None, cards)),
		_ => crate::belief::history::use_kind(g, a).and_then(|(kind, targets)| {
			let card = match kind {
				Kind::Tarot(t) => Consumable::Tarot(t),
				Kind::Spectral(s) => Consumable::Spectral(s),
				_ => return None,
			};
			Some((Some(card), targets))
		}),
	};
	// The record begins before the first action of a run changes anything.
	let mut record = g.areas.record.take().unwrap_or_else(|| {
		let record = if g.run.ante == 1 && g.run.round == 0 && g.run.hands_played == 0.0
			&& g.flow.state == crate::flow::State::BlindSelect {
			crate::belief::history::Record::start_run(&mut g.areas, g.setup.back)
		} else {
			crate::belief::history::Record::start(&mut g.areas)
		};
		std::sync::Arc::new(record)
	});
	if let Some((card, targets)) = used {
		std::sync::Arc::make_mut(&mut record).begin(&mut g.areas, card, targets);
	}
	g.areas.record = Some(record);
}

fn record_settle(areas: &mut Areas) {
	if let Some(mut record) = areas.record.take() {
		std::sync::Arc::make_mut(&mut record).settle(areas);
		areas.record = Some(record);
	}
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
	let c = g.areas.remove(area, usize::from(i));
	shop::use_card(g, c, Some(area), targets);
}
