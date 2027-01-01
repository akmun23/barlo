//! The `.bal` script format: what a recording [`BalEnv`](super::BalEnv)
//! writes and what [`load_starts`] replays.
//!
//! A script is the header line `seed S deck D stake N` followed by one line
//! per action. Cards of the hand are listed by position (`play 0 3 4`,
//! `use 1 2`). Text after a `#` is a comment, and blank lines do not count.

use std::error::Error;
use std::fmt::{self, Write as _};
use std::str::SplitWhitespace;

use crate::actions::{self, Action, ActionError};
use crate::card::{AnyCard, CardLike, CardMask, HandSort};
use crate::data::Back;
use crate::game::{Areas, Game, State};
use crate::{MAX_SEED_LEN, Stake, consumables};

/// A mid-run state that episodes can start from, see [`load_starts`].
#[derive(Clone, Debug)]
pub struct StartPoint {
	/// The game at the start point.
	pub game: Game,
	/// The script that leads here: the header and the action lines. The
	/// recording of an episode that starts here begins with it.
	pub script: String,
	/// The caller's number for the point, if it gave one.
	pub id: Option<i32>,
	/// Whether the environment already used its reorder at this decision.
	pub reorder_locked: bool,
	/// Independent full hand reorder gate at this decision.
	pub hand_reorder_locked: bool,
}

/// Why a script does not replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptError {
	/// The script has no line.
	Empty,
	/// The first line is not `seed S deck D stake N`.
	Header(String),
	/// The header's seed is longer than [`MAX_SEED_LEN`] bytes.
	Seed(String),
	/// The header's deck is unknown or needs rules that are not simulated.
	Deck(String),
	/// The header's stake is not the number of a stake.
	Stake(String),
	/// Action line `line` (counted from 1 after the header) is not a line
	/// of the format.
	Unparseable { line: usize, text: String },
	/// Action line `line` is not legal in the game the lines before it lead
	/// to.
	Illegal {
		line: usize,
		text: String,
		cause: Refusal,
	},
	/// A requested step is past the script's last action line, which is
	/// line `lines`.
	TooShort { lines: usize },
	/// The run is over after action line `line`, so no episode starts
	/// there.
	Over { line: usize },
}

impl fmt::Display for ScriptError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ScriptError::Empty => f.write_str("empty script"),
			ScriptError::Header(line) => {
				write!(f, "header '{line}' is not 'seed S deck D stake N'")
			}
			ScriptError::Seed(seed) => {
				write!(f, "seed {seed} is longer than {MAX_SEED_LEN} bytes")
			}
			ScriptError::Deck(deck) => write!(f, "unsupported deck {deck}"),
			ScriptError::Stake(stake) => write!(f, "invalid stake {stake}"),
			ScriptError::Unparseable { line, text } => {
				write!(f, "line {line} '{text}' unparseable")
			}
			ScriptError::Illegal { line, text, cause } => {
				write!(f, "line {line} '{text}' failed: {cause}")
			}
			ScriptError::TooShort { lines } => write!(f, "script has only {lines} action lines"),
			ScriptError::Over { line } => write!(f, "the run is over after line {line}"),
		}
	}
}

impl Error for ScriptError {}

/// Why a script line does not apply to the game it is replayed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
	/// The game does not allow the action.
	Action(ActionError),
	HiddenWorld(crate::belief::HiddenWorldError),
	/// `endless` away from the win screen of a run that is not endless yet.
	NoWinScreen,
	/// `dbg_skip_pack` where no open pack refuses its skip.
	NoStuckPack,
}

impl fmt::Display for Refusal {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Refusal::Action(e) => e.fmt(f),
			Refusal::HiddenWorld(e) => e.fmt(f),
			Refusal::NoWinScreen => {
				f.write_str("not on the win screen of a run that is not endless yet")
			}
			Refusal::NoStuckPack => f.write_str("no open pack refuses its skip"),
		}
	}
}

impl Error for Refusal {}

/// Whether a script header can hold the seed `seed`: 1 to
/// [`MAX_SEED_LEN`] bytes, without whitespace or `#` (which starts a
/// comment).
#[must_use]
pub fn is_script_seed(seed: &str) -> bool {
	!seed.is_empty()
		&& seed.len() <= MAX_SEED_LEN
		&& !seed.contains(|c: char| c.is_whitespace() || c == '#')
}

/// The first line of a script: the run its action lines play.
pub(super) struct Header<'a> {
	pub(super) seed: &'a str,
	pub(super) back: Back,
	pub(super) stake: Stake,
}

impl fmt::Display for Header<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"seed {} deck {} stake {}",
			self.seed,
			self.back.key(),
			u8::from(self.stake)
		)
	}
}

impl<'a> Header<'a> {
	fn parse(line: &'a str) -> Result<Header<'a>, ScriptError> {
		let words: Vec<&str> = line.split_whitespace().collect();
		let &["seed", seed, "deck", deck, "stake", stake] = words.as_slice() else {
			return Err(ScriptError::Header(line.to_string()));
		};
		if seed.len() > MAX_SEED_LEN {
			return Err(ScriptError::Seed(seed.to_string()));
		}
		let back = Back::from_key(deck)
			.filter(|back| back.is_simulated())
			.ok_or_else(|| ScriptError::Deck(deck.to_string()))?;
		let stake = stake
			.parse::<u8>()
			.ok()
			.and_then(|number| Stake::try_from(number).ok())
			.ok_or_else(|| ScriptError::Stake(stake.to_string()))?;
		Ok(Header { seed, back, stake })
	}
}

/// A line of a script after the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step<'a> {
	Act(Action),
	/// Keep playing a won run (Endless Mode); legal only right after the win.
	Endless,
	/// Restart every random stream from this seed. Cards already dealt stay.
	Reseed(&'a str),
	/// Research continuation: replace hidden information, preserving visible voucher.
	Redeal(&'a str),
	/// Skip a pack that the game does not let the player skip, see
	/// [`skip_refused`]; legal only there.
	ForcedSkip,
	/// Identity reorder changes only the environment decision gate.
	ReorderIdentity,
	/// The actor completed a hand permutation (including identity).
	ReorderHandGate,
}

/// Hand positions as a script lists them: each one after a space.
struct Positions(CardMask);

impl fmt::Display for Positions {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		self.0.indices().try_for_each(|i| write!(f, " {i}"))
	}
}

impl fmt::Display for Step<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		use Action as A;
		let act = match *self {
			Step::Act(act) => act,
			Step::Endless => return f.write_str("endless"),
			Step::Reseed(seed) => return write!(f, "dbg_reseed {seed}"),
			Step::Redeal(seed) => return write!(f, "dbg_redeal {seed}"),
			Step::ForcedSkip => return f.write_str("dbg_skip_pack"),
			Step::ReorderIdentity => return f.write_str("dbg_reorder_identity"),
			Step::ReorderHandGate => return f.write_str("dbg_reorder_hand"),
		};
		match act {
			A::Play(cards) => write!(f, "play{}", Positions(cards)),
			A::Discard(cards) => write!(f, "discard{}", Positions(cards)),
			A::UseConsumable { index, targets } => write!(f, "use {index}{}", Positions(targets)),
			A::BuyAndUse { index, targets } => write!(f, "buy_use {index}{}", Positions(targets)),
			A::PickPackCard { index, targets } => write!(f, "pick {index}{}", Positions(targets)),
			A::SellConsumable(i) => write!(f, "sell_cons {i}"),
			A::SortHand(HandSort::Rank) => f.write_str("sort_rank"),
			A::SortHand(HandSort::Suit) => f.write_str("sort_suit"),
			A::SelectBlind
			| A::SkipBlind
			| A::RerollBoss
			| A::SellJoker(_)
			| A::MoveJoker { .. }
			| A::MoveHand { .. }
			| A::BuyShopCard(_)
			| A::RedeemVoucher(_)
			| A::OpenBooster(_)
			| A::Reroll
			| A::EndShop
			| A::CashOut
			| A::SkipPack => act.fmt(f),
		}
	}
}

/// The operands of a line: the words after its verb.
struct Operands<'a>(SplitWhitespace<'a>);

impl<'a> Operands<'a> {
	/// The next operand, a slot number.
	fn slot(&mut self) -> Option<u8> {
		self.0.next()?.parse().ok()
	}

	/// The rest of the operands, hand positions.
	fn positions(self) -> Option<CardMask> {
		self.0
			.map(|word| {
				let i: usize = word.parse().ok()?;
				(i < CardMask::CAPACITY).then_some(i)
			})
			.collect()
	}

	/// `value` if no operand is left.
	fn end<T>(mut self, value: T) -> Option<T> {
		self.0.next().is_none().then_some(value)
	}

	/// The last operand, a seed.
	fn seed(mut self) -> Option<&'a str> {
		let seed = self.0.next().filter(|seed| seed.len() <= MAX_SEED_LEN)?;
		self.end(seed)
	}
}

impl<'a> Step<'a> {
	/// The line that [`Step`]'s `Display` writes as `line`, with any
	/// spacing and with the hand positions in any order.
	fn parse(line: &'a str) -> Option<Step<'a>> {
		use Action as A;
		let mut words = line.split_whitespace();
		let verb = words.next()?;
		let mut ops = Operands(words);
		let act = match verb {
			"play" => A::Play(ops.positions()?),
			"discard" => A::Discard(ops.positions()?),
			"use" => A::UseConsumable {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"buy_use" => A::BuyAndUse {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"pick" => A::PickPackCard {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"move_joker" => {
				let (from, to) = (ops.slot()?, ops.slot()?);
				ops.end(A::MoveJoker { from, to })?
			}
			"move_hand" => {
				let (from, to) = (ops.slot()?, ops.slot()?);
				ops.end(A::MoveHand { from, to })?
			}
			"sell_joker" => {
				let slot = ops.slot()?;
				ops.end(A::SellJoker(slot))?
			}
			"sell_cons" => {
				let slot = ops.slot()?;
				ops.end(A::SellConsumable(slot))?
			}
			"buy" => {
				let slot = ops.slot()?;
				ops.end(A::BuyShopCard(slot))?
			}
			"redeem" => {
				let slot = ops.slot()?;
				ops.end(A::RedeemVoucher(slot))?
			}
			"open" => {
				let slot = ops.slot()?;
				ops.end(A::OpenBooster(slot))?
			}
			"select" => ops.end(A::SelectBlind)?,
			"skip" => ops.end(A::SkipBlind)?,
			"reroll_boss" => ops.end(A::RerollBoss)?,
			"reroll" => ops.end(A::Reroll)?,
			"end_shop" => ops.end(A::EndShop)?,
			"cash_out" => ops.end(A::CashOut)?,
			"skip_pack" => ops.end(A::SkipPack)?,
			"sort_rank" => ops.end(A::SortHand(HandSort::Rank))?,
			"sort_suit" => ops.end(A::SortHand(HandSort::Suit))?,
			"endless" => return ops.end(Step::Endless),
			"dbg_skip_pack" => return ops.end(Step::ForcedSkip),
			"dbg_reorder_identity" => return ops.end(Step::ReorderIdentity),
			"dbg_reorder_hand" => return ops.end(Step::ReorderHandGate),
			"dbg_reseed" => return ops.seed().map(Step::Reseed),
			"dbg_redeal" => return ops.seed().map(Step::Redeal),
			_ => return None,
		};
		Some(Step::Act(act))
	}

	/// Applies the line to `g`.
	///
	/// # Errors
	///
	/// Why the game does not allow the line; `g` is unchanged then.
	pub(super) fn apply(self, g: &mut Game) -> Result<(), Refusal> {
		match self {
			Step::Act(act) => g
				.step_observed(without_ignored_targets(&g.areas, act))
				.map_err(Refusal::Action),
			Step::Endless => {
				let on_win_screen =
					g.run_won() && g.flow.state == State::RoundEval && !g.setup.endless;
				if !on_win_screen {
					return Err(Refusal::NoWinScreen);
				}
				g.setup.endless = true;
				Ok(())
			}
			Step::Reseed(seed) => {
				g.rng.reseed(seed);
				Ok(())
			}
			Step::Redeal(seed) => g.resample_hidden(seed).map_err(Refusal::HiddenWorld),
			Step::ReorderHandGate => {
				if g.areas.hand.cards.len() < 2 || !(g.flow.state == State::SelectingHand || g.flow.state.is_pack()) {
					return Err(Refusal::Action(ActionError::NotAllowed));
				}
				Ok(())
			}
			Step::ReorderIdentity => {
				if g.areas.jokers.len() < 2 || !super::legal::joker_reorder_state(g.flow.state) {
					return Err(Refusal::Action(ActionError::NotAllowed));
				}
				Ok(())
			}
			Step::ForcedSkip => {
				if !skip_refused(g) {
					return Err(Refusal::NoStuckPack);
				}
				actions::run(g, Action::SkipPack);
				Ok(())
			}
		}
	}
}

/// The script of an episode, written as it is played when recording is on
/// ([`BalConfig::record`](super::BalConfig::record)), and empty otherwise.
#[derive(Clone, Debug)]
pub(super) struct Recorder {
	on: bool,
	text: String,
}

impl Recorder {
	pub(super) fn new(on: bool) -> Recorder {
		Recorder {
			on,
			text: String::new(),
		}
	}

	/// Starts the script of a new run.
	pub(super) fn start_run(&mut self, header: &Header<'_>) {
		self.text.clear();
		if self.on {
			writeln!(self.text, "{header}").expect("a String takes every write");
		}
	}

	/// Starts from `script`, the script of a start point.
	pub(super) fn start_from(&mut self, script: &str) {
		self.text.clear();
		if self.on {
			self.text.push_str(script);
		}
	}

	pub(super) fn push(&mut self, step: Step<'_>) {
		if self.on {
			writeln!(self.text, "{step}").expect("a String takes every write");
		}
	}

	pub(super) fn as_str(&self) -> &str {
		&self.text
	}
}

/// Whether `g` is in an open pack that the game does not let the player
/// skip: an Arcana or Spectral pack with an empty hand.
pub(super) fn skip_refused(g: &Game) -> bool {
	g.flow.state.is_pack() && !g.areas.pack_cards.is_empty() && g.check(Action::SkipPack).is_err()
}

fn takes_targets(card: &AnyCard) -> bool {
	card.as_card()
		.is_some_and(|card| consumables::targets(card.kind).is_some())
}

/// `act` as [`Game::step`] takes it. A script lists the hand cards that were
/// highlighted when a card was used, bought and used or picked. The game
/// ignores them if the card takes no targets, where `Game::step` refuses
/// them, so the positions listed for such a card are dropped if they are
/// cards of the hand.
fn without_ignored_targets(areas: &Areas, act: Action) -> Action {
	use Action as A;
	let ignored = |takes_targets: Option<bool>, listed: CardMask| {
		takes_targets == Some(false) && listed.fits(areas.hand.cards.len())
	};
	let at = |cards: &[AnyCard], index: u8| cards.get(usize::from(index)).map(takes_targets);
	let none = CardMask::EMPTY;
	match act {
		A::UseConsumable { index, targets } => {
			let card = areas.consumables.get(usize::from(index));
			let takes = card.map(|card| consumables::targets(card.kind).is_some());
			let targets = if ignored(takes, targets) {
				none
			} else {
				targets
			};
			A::UseConsumable { index, targets }
		}
		A::BuyAndUse { index, targets } if ignored(at(&areas.shop_jokers, index), targets) => {
			A::BuyAndUse {
				index,
				targets: none,
			}
		}
		A::PickPackCard { index, targets } if ignored(at(&areas.pack_cards, index), targets) => {
			A::PickPackCard {
				index,
				targets: none,
			}
		}
		_ => act,
	}
}

/// Whether the jokers were moved since the last line of `script` that decides
/// something. Sorting the hand or moving its cards does not, and neither does
/// a new seed.
fn jokers_reordered(script: &str) -> bool {
	const NO_DECISION: [&str; 6] = [
		"sort_rank",
		"sort_suit",
		"move_hand",
		"dbg_redeal",
		"dbg_reseed",
		"dbg_reorder_hand",
	];
	let mut verbs = script
		.lines()
		.rev()
		.filter_map(|line| line.split_whitespace().next());
	matches!(verbs.find(|verb| !verb.starts_with('#') && !NO_DECISION.contains(verb)), Some("move_joker" | "dbg_reorder_identity"))
}

/// Unlike ordinary move_hand/sort evidence, only the explicit actor marker locks hand reorder.
fn hand_reordered(script: &str) -> bool {
	const NO_DECISION: [&str; 7] = ["sort_rank", "sort_suit", "move_hand", "move_joker", "dbg_reorder_identity", "dbg_redeal", "dbg_reseed"];
	script.lines().rev().filter_map(|line| line.split_whitespace().next())
		.find(|verb| !verb.starts_with('#') && !NO_DECISION.contains(verb)) == Some("dbg_reorder_hand")
}

/// Replays `script` and returns, for each entry of `steps`, the game after
/// that many action lines (`0`: the new run of the header). Lines after the
/// largest step are not read.
///
/// # Errors
///
/// Returns the first reason there is no start point for every step: the
/// header or a line up to the largest step is not of the format, a line is
/// not legal in the game, the script is shorter than a step, or the run is
/// over at a step. No start point is returned then.
pub fn load_starts(script: &str, steps: &[usize]) -> Result<Vec<StartPoint>, ScriptError> {
	if steps.is_empty() {
		return Ok(Vec::new());
	}
	let mut lines = code_lines(script);
	let header_line = lines.next().ok_or(ScriptError::Empty)?;
	let header = Header::parse(header_line)?;
	let mut game = Game::new_run(header.seed, header.back, header.stake);
	game.set_tracing(false);
	load_points(game, format!("{header_line}\n"), lines, steps, 0)
}

fn code_lines(script: &str) -> impl Iterator<Item = &str> {
	script.lines()
		.map(|raw| raw.split_once('#').map_or(raw, |(code, _)| code).trim())
		.filter(|line| !line.is_empty())
}

impl StartPoint {
	/// Replay a suffix from this immutable recorded point using the same
	/// parser and action semantics as a full recording. Counts are relative
	/// to this point; errors retain their absolute recording line number.
	/// Raw, unrecorded points cannot be extended.
	///
	/// # Errors
	/// Refuses invalid suffix commands, insufficient actions or terminal points,
	/// as [`load_starts`] would for the full recording.
	pub fn extend(&self, suffix: &str, steps: &[usize]) -> Result<Vec<StartPoint>, ScriptError> {
		if steps.is_empty() {
			return Ok(Vec::new());
		}
		let first = self.script.lines().count().checked_sub(1).ok_or(ScriptError::Empty)?;
		load_points(self.game.clone(), self.script.clone(), code_lines(suffix), steps, first)
	}
}

fn load_points<'a>(
	mut game: Game, mut text: String, mut lines: impl Iterator<Item = &'a str>,
	steps: &[usize], first: usize,
) -> Result<Vec<StartPoint>, ScriptError> {
	let mut wanted: Vec<usize> = (0..steps.len()).collect();
	wanted.sort_unstable_by_key(|&i| steps[i]);
	let mut wanted = wanted.into_iter().peekable();
	let mut points: Vec<(usize, StartPoint)> = Vec::with_capacity(steps.len());
	let mut line = 0;
	loop {
		while let Some(i) = wanted.next_if(|&i| steps[i] == line) {
			if game.is_terminal() {
				return Err(ScriptError::Over { line: first + line });
			}
			let point = StartPoint {
				game: game.clone(),
				script: text.clone(),
				id: None,
				reorder_locked: jokers_reordered(&text),
				hand_reorder_locked: hand_reordered(&text),
			};
			points.push((i, point));
		}
		if wanted.peek().is_none() {
			break;
		}
		let code = lines.next().ok_or(ScriptError::TooShort { lines: first + line })?;
		line += 1;
		let step = Step::parse(code).ok_or_else(|| ScriptError::Unparseable {
			line: first + line,
			text: code.to_string(),
		})?;
		step.apply(&mut game)
			.map_err(|cause| ScriptError::Illegal {
				line: first + line,
				text: code.to_string(),
				cause,
			})?;
		text.push_str(code);
		text.push('\n');
	}
	points.sort_unstable_by_key(|&(i, _)| i);
	Ok(points.into_iter().map(|(_, point)| point).collect())
}

#[cfg(test)]
mod tests {
	use std::sync::Arc;

	use super::super::{
		ACT_DISCARD, ACT_PICK, ACT_SELL_JOKER, ACT_SKIP_PACK, BalConfig, BalEnv, HS_CTX,
		N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH,
	};
	use super::*;
	use crate::data::{BlindKind, Joker};
	use crate::inject::Inject;
	use crate::{canon, num};

	/// An open Mega Spectral pack with Immolate, and a hand of five (Stuntman
	/// and Merry Andy).
	fn spectral_pack() -> Game {
		let mut game = Game::new_run("H28D9", Back::Red, Stake::White);
		game.inject(Inject::joker(Joker::Stuntman));
		game.inject(Inject::joker(Joker::MerryAndy));
		play(&mut game, &["select", "play 2 3", "cash_out", "open 1"]);
		game
	}

	/// The pack of [`spectral_pack`] after Immolate has destroyed the whole
	/// hand: a pick is left and the game refuses the skip.
	fn stuck_pack() -> Game {
		let mut game = spectral_pack();
		play(&mut game, &["pick 0 0"]);
		assert!(game.areas.hand.cards.is_empty() && skip_refused(&game));
		game
	}

	fn play(game: &mut Game, lines: &[&str]) {
		for line in lines {
			let step = Step::parse(line).expect("a line of the format");
			assert_eq!(step.apply(game), Ok(()), "{line} is legal");
		}
	}

	fn pack_env(game: Game, disable_softlocks: bool) -> BalEnv {
		let mut env = BalEnv::try_new(BalConfig {
			disable_softlocks,
			record: true,
			..BalConfig::default()
		})
		.unwrap();
		let start = StartPoint {
			game,
			script: String::new(),
			id: Some(0),
			reorder_locked: false,
			hand_reorder_locked: false,
		};
		env.set_start(Some(Arc::new(start)), false);
		env.reset("START").expect("feasible test world");
		env
	}

	fn mask(env: &mut BalEnv) -> [u8; N_ACTIONS] {
		let mut mask = [0; N_ACTIONS];
		env.write_all_obs(
			&mut vec![0.0; OBS_SIZE],
			&mut [0.0; SEL_F],
			&mut mask,
			&mut [0; N_SEL_VERBS * SPEC_WIDTH],
			&mut [0; HS_CTX],
		);
		mask
	}

	#[test]
	fn immolate_only_ends_the_episode_after_the_last_sale() {
		let mut env = pack_env(spectral_pack(), false);
		for action in [ACT_PICK, ACT_SELL_JOKER] {
			let info = env.step_select(num::id(action), &[]);
			assert!(!info.illegal && !info.terminated && !info.truncated && !info.dead_end);
			assert_eq!(info.softlocks_avoided, 0);
			assert!(env.game().areas.hand.cards.is_empty());
			let legal = mask(&mut env);
			assert_eq!(legal[ACT_SELL_JOKER], 1);
			assert!(legal[ACT_PICK..=ACT_SKIP_PACK].iter().all(|&x| x == 0));
		}
		let info = env.step_select(num::id(ACT_SELL_JOKER), &[]);
		assert!(info.terminated && !info.won && !info.illegal && !info.dead_end);
		assert_eq!(info.softlocks_avoided, 0);
		assert!(env.game().is_stuck());
		assert_eq!(mask(&mut env), [0; N_ACTIONS]);
		assert!(!env.script().contains("dbg_skip_pack"));
	}

	#[test]
	fn selling_a_joker_unlocks_wraith_after_immolate() {
		use crate::card::Kind;
		use crate::data::Spectral;

		let mut game = spectral_pack();
		for joker in [Joker::Joker, Joker::Popcorn, Joker::Cavendish] {
			game.inject(Inject::joker(joker));
		}
		game.areas.pack_cards.truncate(2);
		let AnyCard::Card(card) = &mut game.areas.pack_cards[1] else {
			panic!("expected a spectral card");
		};
		card.kind = Kind::Spectral(Spectral::Wraith);
		let mut env = pack_env(game, false);
		let info = env.step_select(num::id(ACT_PICK), &[]);
		assert!(!info.illegal && !info.terminated && !info.dead_end);
		assert!(env.game().areas.hand.cards.is_empty());
		assert_eq!(env.game().areas.jokers.len(), 5);
		let legal = mask(&mut env);
		assert!(legal[ACT_PICK..=ACT_SKIP_PACK].iter().all(|&x| x == 0));
		assert_eq!(legal[ACT_SELL_JOKER + 2], 1);

		let sale = env.step_select(num::id(ACT_SELL_JOKER + 2), &[]);
		assert!(!sale.illegal && !sale.terminated);
		assert_eq!(mask(&mut env)[ACT_PICK], 1);
		let pick = env.step_select(num::id(ACT_PICK), &[]);
		assert!(!pick.illegal && !pick.terminated);
		assert_eq!(env.game().areas.jokers.len(), 5);
		assert_eq!(env.game().flow.state, State::Shop);
		assert!(!env.script().contains("dbg_skip_pack"));
	}

	#[test]
	fn a_forced_pack_skip_is_recorded_as_its_own_line_and_replays() {
		let stuck = stuck_pack();
		let mut env = pack_env(stuck.clone(), true);
		let info = env.step_select(num::id(ACT_SKIP_PACK), &[]);
		assert_eq!((info.illegal, info.softlocks_avoided), (false, 1));
		assert_eq!(env.script(), "dbg_skip_pack\n");

		let mut replayed = stuck.clone();
		let skip = Step::parse("dbg_skip_pack").expect("a line of the format");
		assert_eq!(skip.apply(&mut replayed), Ok(()));
		assert_eq!(canon::from_sim(&replayed), canon::from_sim(env.game()));
		assert_ne!(replayed.flow.state, stuck.flow.state, "the pack is left");
	}

	#[test]
	fn a_forced_pack_skip_is_legal_only_where_the_game_refuses_the_skip() {
		let mut stuck = stuck_pack();
		assert!(Step::Act(Action::SkipPack).apply(&mut stuck).is_err());

		let mut open = spectral_pack();
		let before = canon::from_sim(&open);
		assert_eq!(Step::ForcedSkip.apply(&mut open), Err(Refusal::NoStuckPack));
		assert_eq!(canon::from_sim(&open), before);
		assert_eq!(Step::Act(Action::SkipPack).apply(&mut open), Ok(()));
	}

	#[test]
	fn a_forced_pack_skip_ends_a_run_of_rearranges() {
		let mut stuck = stuck_pack();
		play(&mut stuck, &["move_joker 0 1"]);
		assert_eq!(stuck.flow.rearranges, 1);
		assert_eq!(Step::ForcedSkip.apply(&mut stuck), Ok(()));
		assert_eq!(stuck.flow.rearranges, 0);
	}

    #[test]
    fn full_order_markers_survive_start_pool_replay_gate_boundaries() {
        for (text, joker, hand) in [
            ("select\ndbg_reorder_identity",true,false),
            ("select\nmove_hand 1 0\ndbg_reorder_hand",false,true),
            ("select\ndbg_reorder_identity\ndbg_reorder_hand\nsort_suit",true,true),
            ("select\ndbg_reorder_hand\nmove_joker 1 0\ndbg_redeal A",true,true),
            ("select\ndbg_reorder_hand\ndbg_reorder_identity\nplay 0",false,false),
        ] {
            let script=format!("seed TEST deck b_red stake 1\n{text}\n");
            assert_eq!(jokers_reordered(&script),joker);
            assert_eq!(hand_reordered(&script),hand);
        }
    }

	#[test]
	fn only_a_decision_reopens_the_joker_reorder() {
		for (lines, locked) in [
			("select", false),
			("move_joker 0 1", true),
			("move_joker 0 1\nsort_suit\nsort_rank\nmove_hand 3 0", true),
			("move_joker 0 1\nsort_suit\ndbg_redeal A", true),
			("move_joker 0 1\nsort_suit\nplay 0", false),
			("play 0\nsort_suit\nsort_rank", false),
			("sort_suit", false),
		] {
			let script = format!("seed TEST deck b_red stake 1\n{lines}\n");
			assert_eq!(jokers_reordered(&script), locked, "{lines}");
		}
	}

	/// The lines an environment records while it looks at both sorts lead to
	/// its very game, the evidence on the face-down cards included.
	#[test]
	fn exact_clear_receipt_is_diagnostic_and_direct_script_matches_after_later_action() {
		use super::super::{ACT_CASH_OUT, ACT_END_SHOP, ACT_PLAY};
		let mut start = Game::new_run("PREFIXSCRIPT", Back::Red, Stake::White);
		play(&mut start, &["select"]);
		start.blind.chips = 1.0;
		let mut env = pack_env(start.clone(), false);
		let clear = env.step_select(num::id(ACT_PLAY), &[0]);
		assert!(!clear.illegal && clear.blind_clear_prefix_count == 1 && clear.blind_clear_prefix_exact);
		if env.game().flow.state == State::RoundEval {
			assert!(!env.step_select(num::id(ACT_CASH_OUT), &[]).illegal);
		}
		assert_eq!(env.game().flow.state, State::Shop);
		let next = env.step_select(num::id(ACT_END_SHOP), &[]);
		assert!(!next.illegal && next.blind_clear_prefix_count == 0 && !next.blind_clear_prefix_exact);
		let mut replayed = start;
		play(&mut replayed, &env.script().lines().collect::<Vec<_>>());
		assert_eq!(canon::from_sim(&replayed), canon::from_sim(env.game()));
		assert_eq!(replayed.areas, env.game().areas);
		assert_eq!(replayed.flow, env.game().flow);
		assert_eq!(replayed.last_blind_clear, env.game().last_blind_clear);
	}

	#[test]
	fn acquired_sort_evidence_replays_from_its_recorded_lines() {
		let mut start = Game::new_run("SORTS", Back::Red, Stake::White);
		play(&mut start, &["select"]);
		start.blind.kind = Some(BlindKind::Mark);
		for card in &mut start.areas.hand.cards {
			card.core.face_down = true;
		}
		play(&mut start, &["move_hand 0 6", "move_hand 3 1"]);
		let mut env = BalEnv::try_new(BalConfig {
			record: true,
			..BalConfig::default()
		})
		.unwrap();
		let point = StartPoint {
			game: start.clone(),
			script: String::new(),
			id: None,
			reorder_locked: false,
			hand_reorder_locked: false,
		};
		env.set_start(Some(Arc::new(point)), false);
		env.reset("START").expect("feasible test world");
		// Six of the eight hidden cards are gone by the last look.
		for _ in 0..3 {
			assert!(env.acquire_sort_evidence());
			assert!(!env.step_select(num::id(ACT_DISCARD), &[0, 1, 2]).illegal);
		}

		let mut replayed = start;
		play(&mut replayed, &env.script().lines().collect::<Vec<_>>());
		assert_eq!(canon::from_sim(&replayed), canon::from_sim(env.game()));
		assert_eq!(replayed.areas, env.game().areas);
		assert_eq!(replayed.flow, env.game().flow);
	}

	#[test]
	fn acquired_sort_restores_slots_with_duplicate_ids_and_new_metadata() {
		use crate::card::{HandSort, HiddenSlotMarks, PlayingCard};
		let mut start = Game::new_run("SORTDUP", Back::Red, Stake::White);
		play(&mut start, &["select"]);
		start.blind.kind = Some(BlindKind::Mark);
		let same = start.areas.hand.cards[0];
		start.areas.hand.cards[1] = same; // imported exact duplicate native ID and face
		for c in &mut start.areas.hand.cards {
			c.core.face_down = true;
			c.sort_places = [None;2];
			c.hidden_marks = HiddenSlotMarks::fresh();
		}
		// Identical payloads may carry different public history evidence.
		let face = crate::belief::public_face(&same);
		start.areas.hand.cards[0].hidden_marks.allowed_faces = Some(1u64 << face);
		start.areas.hand.cards[1].hidden_marks.allowed_faces = Some(u64::MAX);
		start.areas.hand.cards.swap(0, 6);
		// Verify the permutation helper itself follows the exact insertion/full
		// stable native sort for every hand size, including duplicate ties.
		for n in 0..=start.areas.hand.cards.len() {
			for order in HandSort::ALL {
				let mut h=start.areas.hand.clone();h.cards.truncate(n);h.order=order;
				let permutation=h.sort_permutation(order);
				let expected=permutation.iter().map(|&i|h.cards[i]).collect::<Vec<_>>();
				h.sort();
				let strip=|mut c:PlayingCard|{c.sort_places=[None;2];c};
				assert_eq!(h.cards.iter().copied().map(strip).collect::<Vec<_>>(),expected.into_iter().map(strip).collect::<Vec<_>>());
			}
		}
		let mut env=BalEnv::try_new(BalConfig{record:true,..BalConfig::default()}).unwrap();
		env.set_start(Some(Arc::new(StartPoint{game:start.clone(),script:String::new(),id:None,reorder_locked:false,hand_reorder_locked:false})),false);
		env.reset("START").unwrap();
		let before=env.game().clone();
		assert!(env.acquire_sort_evidence());
		let after=env.game();
		let physical=|mut c:PlayingCard|{c.sort_places=[None;2];c.hidden_marks=HiddenSlotMarks::default();c};
		assert_eq!(before.areas.hand.cards.iter().copied().map(physical).collect::<Vec<_>>(),after.areas.hand.cards.iter().copied().map(physical).collect::<Vec<_>>());
		for (a,b) in before.areas.hand.cards.iter().zip(&after.areas.hand.cards) {
			assert_eq!(a.hidden_marks.allowed_faces,b.hidden_marks.allowed_faces,"slot-specific evidence must remain with its original slot");
			assert!(b.sort_places.iter().all(Option::is_some));
		}
		assert_eq!(before.rng.draws(),after.rng.draws());
		assert_eq!(before.rng.stream_count(),after.rng.stream_count());
		assert_eq!(before.areas.hand.order,after.areas.hand.order);
		let mut before_flow=before.flow.clone();before_flow.rearranges=after.flow.rearranges;
		assert_eq!(before_flow,after.flow);
		assert_eq!(usize::try_from(after.flow.rearranges-before.flow.rearranges).unwrap(),env.script().lines().count());
		let mut replayed=start;
		play(&mut replayed,&env.script().lines().collect::<Vec<_>>());
		assert_eq!(replayed.areas,after.areas);
		assert_eq!(replayed.flow,after.flow);
		assert_eq!(replayed.rng.draws(),after.rng.draws());
	}
}

#[cfg(test)]
#[test]
fn actual_ghost036_entire_linked_continuation_including_sigil(){
 let tape=include_str!("../belief/ghost036-linked-tower.tape");
 let mut p=load_starts(tape,&[437]).unwrap().pop().unwrap();
 let mut boundaries=0;
 for (i,line) in tape.lines().enumerate().skip(438){
   let mut env=super::BalEnv::try_new(super::BalConfig{record:true,..Default::default()}).unwrap();
   env.set_start(Some(std::sync::Arc::new(p.clone())),false);env.reset("STONEQA").unwrap();env.acquire_sort_evidence();
   p.game=env.game().clone();
   assert!(crate::belief::public_hidden_marks_available(&p.game),"root {i}");
   for seed in 0..32 {let mut w=p.game.clone();w.resample_hidden(&format!("GHOST-FULL-{i}-{seed}")).unwrap();assert_eq!(w.hypothetical_rng_order_reasons(),(false,false),"root {i}, world {seed}");}
   Step::parse(line).unwrap().apply(&mut p.game).unwrap();p.script.push_str(line);p.script.push('\n');boundaries+=1;
   if p.game.is_terminal(){assert_eq!(i,620);break;}
 }
 assert_eq!(boundaries,183);assert!(p.game.is_terminal());
}

#[cfg(test)]
#[test]
fn actual_zodiac177_visible_sigil_assembly(){
 let tape="seed XZ5DB8NL deck b_zodiac stake 8;select;discard 4 5 6 7;move_hand 2 4;move_hand 1 4;move_hand 0 4;play 0 1 2 3 4;cash_out;open 0;pick 1;end_shop;select;move_hand 2 7;move_hand 1 7;move_hand 4 7;move_hand 3 7;play 3 4 5 6 7;discard 3 4 5 6 7;move_hand 1 5;move_hand 3 5;move_hand 0 5;move_hand 0 5;play 1 2 3 4 5;cash_out;open 1;move_hand 6 7;move_hand 5 6;move_hand 4 5;move_hand 3 4;move_hand 2 3;pick 0 2 3;open 0;pick 3 0 1 2;pick 2 7;end_shop;select;sell_joker 1;move_hand 3 7;play 6 7;discard 4 6;move_hand 3 6;play 1 2 4 5 6;cash_out;buy 2;open 1;use 0 2 6;move_hand 4 5;move_hand 3 4;move_hand 2 3;move_hand 1 2;move_hand 0 1;pick 0 0 1;redeem 0;open 0;pick 1".replace(';',"\n");
 let points=load_starts(&tape,&[53,54]).unwrap();
 for (i,p) in points.iter().enumerate(){
   println!("ZODIAC {} hand={:?}",53+i,p.game.areas.hand.cards.iter().map(crate::card::CardFace::of).collect::<Vec<_>>());
   let mut moved32=0;
   for seed in 0..512 {
       let mut w=p.game.clone();w.resample_hidden(&format!("SIGIL-ZODIAC-{i}-{seed}")).unwrap();assert_eq!(w.hypothetical_rng_order_reasons(),(false,false),"Zodiac root {}, world {seed}",53+i);
       use crate::data::{Suit,Rank};
       let roles=w.areas.playing_cards().filter(|c|!c.is_stone()&&c.hypothetical_birth_order.is_some_and(|age|[19,32,45].contains(&age))).map(|c|(c.hypothetical_birth_order.unwrap(),(c.suit,c.rank,c.played_this_ante))).collect::<std::collections::BTreeMap<_,_>>();
       assert_eq!(roles.len(),3);assert_eq!(roles[&19],(Suit::Diamonds,Rank::Eight,false));
       assert!(roles.values().all(|(_,r,m)|*r==Rank::Eight&&!*m));
       if i==0{assert_eq!(roles[&32].0,Suit::Spades);assert_eq!(roles[&45].0,Suit::Spades);}
       else {assert!(matches!((roles[&32].0,roles[&45].0),(Suit::Diamonds,Suit::Spades)|(Suit::Spades,Suit::Diamonds)));moved32+=usize::from(roles[&32].0==Suit::Diamonds);}
   }
   if i==1{println!("Zodiac visible selected birth32={moved32}/512");assert!((190..=322).contains(&moved32));}
 }
}
