use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde_json::Value;
use sim::belief::FACES;
use sim::data::{Back, Center};
use sim::game::Game as SimGame;
use sim::inject::Inject;
use sim::joker_belief::JokerSource;
use sim::obs::{self, BuildPreview, Layout, Op, OpOptions};
use sim::rng::Xorshift;
use sim::{Action, CardMask, canon};

use crate::args::{op_options, parse_back, parse_stake};
use crate::reward;
use crate::rows::{OPS_F_SHAPE, OPS_SHAPE, ObsOptions, ObsRow, TOK_F_SHAPE, TOK_I_SHAPE};

/// A seeded run. `clone()` is a full, cheap snapshot (all RNG streams
/// included), suitable for lookahead and tree search.
#[pyclass(module = "antezero_sim")]
pub(crate) struct Game {
	pub(crate) g: SimGame,
	/// Scratch for the legal actions.
	buf: Vec<Action>,
	/// Scratch for the current ops.
	ops: Vec<Op>,
	/// This game's recent build previews (see `sim::obs::build_preview`), kept between `encode` calls.
	previews: Vec<BuildPreview>,
	/// The op settings of `encode` and the factored choices (`candidates` is
	/// given per call).
	pub(crate) options: OpOptions,
}

impl From<SimGame> for Game {
	fn from(mut g: SimGame) -> Game {
		g.set_tracing(false);
		Game {
			g,
			buf: Vec::with_capacity(256),
			ops: Vec::new(),
			previews: Vec::new(),
			options: OpOptions::default(),
		}
	}
}

impl Clone for Game {
	/// A copy of the run; scratch buffers and preview cache start cold.
	fn clone(&self) -> Game {
		Game {
			g: self.g.clone(),
			buf: Vec::new(),
			ops: Vec::new(),
			previews: Vec::new(),
			options: self.options,
		}
	}
}

fn apply(g: &mut SimGame, a: Action) -> PyResult<()> {
	g.step(a)
		.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// `Game.hidden_play_outcomes`: masks, score gains and clears.
type HiddenOutcomes<'py> = (
	Bound<'py, PyArray1<u32>>,
	Bound<'py, PyArray2<f64>>,
	Bound<'py, PyArray2<bool>>,
);

/// See `Game.exact_play_outcomes`.
fn play_outcomes(g: &SimGame) -> PyResult<Vec<(u32, f64, bool)>> {
	let mut actions = Vec::new();
	g.legal_actions(&mut actions);
	let mut scratch = sim::game::Scratch::default();
	let need = g.blind.chips - g.round.chips;
	let mut out = Vec::new();
	for action in actions {
		if let Action::Play(mask) = action {
			let h = scratch.copy(g, &g.rng);
			apply(h, action)?;
			let beat = h.flow.phase != g.flow.phase || h.run.round != g.run.round;
			let gain = h.round.chips - g.round.chips;
			let won = (beat && !h.is_terminal()) || gain >= need;
			out.push((mask.bits(), if won { need } else { gain.max(0.0) }, won));
		}
	}
	Ok(out)
}

/// Fills `ops` with the ops `encode` lists for the current state.
fn current_ops(g: &mut SimGame, options: OpOptions, ops: &mut Vec<Op>) {
	g.update_derived();
	obs::ops(g, &Layout::of(&g.areas, &g.tags), options, ops);
}

/// The action of a factored choice, or `None` if it is not legal; `ops`
/// receives the current ops.
///
/// # Errors
///
/// Returns an error if the state has no op `op`.
fn decode_factored(
	g: &mut SimGame, ops: &mut Vec<Op>, op: usize, cards: u32, dest: u32, options: OpOptions,
) -> PyResult<Option<Action>> {
	current_ops(g, options, ops);
	let o = ops
		.get(op)
		.ok_or_else(|| PyValueError::new_err(format!("op {op} out of range ({})", ops.len())))?;
	let dest = u8::try_from(dest).ok();
	Ok(obs::decode(g, o, CardMask::from_bits(cards), dest))
}

#[pymethods]
impl Game {
	#[new]
	#[pyo3(signature = (seed, back = "b_red", stake = 1, endless = false))]
	fn new(py: Python<'_>, seed: &str, back: &str, stake: u8, endless: bool) -> PyResult<Game> {
		let b = parse_back(back)?;
		if seed.len() > sim::MAX_SEED_LEN {
			return Err(PyValueError::new_err(format!(
				"seeds have at most {} bytes",
				sim::MAX_SEED_LEN
			)));
		}
		let stake = parse_stake(stake)?;
		let mut g = Game::from(py.detach(|| SimGame::new_run(seed, b, stake)));
		g.g.setup.endless = endless;
		Ok(g)
	}

	/// The learning observation of this state (see `sim::obs`): a dict with
	/// `tok_i [MAX_TOKENS, TOK_INT]`, `tok_f [MAX_TOKENS, TOK_FLOAT]`,
	/// `glob_i [GLOB_INT]`, `glob_f [GLOB_FLOAT]` (`[GLOB_FLOAT_V2]` with
	/// `obs_v2`, which appends the last hand's score, chips, mult and share
	/// of the blind), `ops [MAX_OPS, OP_INT]`, `ops_f [MAX_OPS, OP_FLOAT]`,
	/// `n_ops`, `n_tokens`, `n_hand`; with up to `play_candidates` (at most
	/// `MAX_CANDIDATES`) scored plays, with `build_previews` the build
	/// previews of shops, packs and blind select, and with `order_gain` the
	/// gain column of the joker-move ops.
	#[pyo3(signature = (play_candidates = 0, deck_tokens = false, build_previews = true, order_gain = true, obs_v2 = false))]
	#[expect(
		clippy::fn_params_excessive_bools,
		reason = "the Python API takes the flags, by position or by keyword; pyo3 maps each Python flag to a `bool`"
	)]
	fn encode<'py>(
		&mut self, py: Python<'py>, play_candidates: usize, deck_tokens: bool,
		build_previews: bool, order_gain: bool, obs_v2: bool,
	) -> PyResult<Bound<'py, PyDict>> {
		let options = ObsOptions {
			ops: op_options(OpOptions {
				candidates: play_candidates,
				..self.options
			})?,
			deck_tokens,
			previews: build_previews,
			order_gain,
			obs_v2,
		};
		let r = py.detach(|| {
			let mut r = ObsRow::new(obs_v2);
			r.rows()
				.write(&mut self.g, options, &mut self.ops, &mut self.previews);
			r
		});
		let d = PyDict::new(py);
		d.set_item(
			"tok_i",
			PyArray1::from_vec(py, r.obs.tok_i).reshape(TOK_I_SHAPE)?,
		)?;
		d.set_item(
			"tok_f",
			PyArray1::from_vec(py, r.obs.tok_f).reshape(TOK_F_SHAPE)?,
		)?;
		d.set_item("glob_i", PyArray1::from_vec(py, r.obs.glob_i))?;
		d.set_item("glob_f", PyArray1::from_vec(py, r.obs.glob_f))?;
		d.set_item("ops", PyArray1::from_vec(py, r.ops).reshape(OPS_SHAPE)?)?;
		d.set_item(
			"ops_f",
			PyArray1::from_vec(py, r.ops_f).reshape(OPS_F_SHAPE)?,
		)?;
		d.set_item("n_ops", r.n_ops)?;
		d.set_item("n_tokens", r.n_tokens)?;
		d.set_item("n_hand", r.n_hand)?;
		Ok(d)
	}

	/// Applies the factored choice `(op index, card mask, destination)` (as
	/// produced by a policy over `encode(play_candidates)`); `ValueError` if
	/// illegal.
	#[pyo3(signature = (op, cards, dest, play_candidates = 0))]
	fn step_factored(
		&mut self, py: Python<'_>, op: usize, cards: u32, dest: u32, play_candidates: usize,
	) -> PyResult<()> {
		let options = op_options(OpOptions {
			candidates: play_candidates,
			..self.options
		})?;
		py.detach(|| {
			let a = decode_factored(&mut self.g, &mut self.ops, op, cards, dest, options)?
				.ok_or_else(|| PyValueError::new_err("illegal factored action"))?;
			apply(&mut self.g, a)
		})
	}

	/// Replaces the run with the one in `state`, a state dump of the real
	/// game (the mod's `az_state`, or `state_json`) taken at a decision
	/// point; this game's settings (`endless`, `allow_skip`,
	/// `null_sorts`, `max_rearranges`) stay, and no free rearranges have been
	/// made (see `rearranges`). `ValueError` if the dump is not one the
	/// simulator can take.
	fn load_state(&mut self, py: Python<'_>, state: &str) -> PyResult<()> {
		let mut g = py.detach(|| {
			let dump: Value = serde_json::from_str(state)
				.map_err(|e| PyValueError::new_err(format!("state dump: {e}")))?;
			SimGame::from_dump(&dump).map_err(|e| PyValueError::new_err(e.to_string()))
		})?;
		g.set_tracing(false);
		g.setup.endless = self.g.setup.endless;
		self.g = g;
		self.previews.clear();
		Ok(())
	}

	/// False for raw imports whose public observer history is unknown.
	/// The native history carries this bit through vector environments and clones.
	#[getter]
	fn history_complete(&self) -> bool {
		!self.g.history.raw_history_unknown
	}

	/// Diagnostic physical state, not public observer history. May expose actual hidden cards.
	fn state_json(&self) -> String {
		self.g.to_dump().to_string()
	}

	/// Free rearranges (hand and joker moves, sorts) since the last other
	/// action: `encode` stops offering them at `max_rearranges`.
	#[getter]
	fn rearranges(&self) -> u8 {
		self.g.flow.rearranges
	}

	#[setter]
	fn set_rearranges(&mut self, n: u8) {
		self.g.flow.rearranges = n;
	}

	/// Resamples the hidden state (deck order, face-down cards, future
	/// random outcomes, an unseen voucher); the visible state is unchanged.
	/// For determinized lookahead.
	fn resample_hidden(&mut self, seed: &str) -> PyResult<()> {
		self.g.resample_hidden(seed).map_err(|e| PyValueError::new_err(e.to_string()))?;
		self.previews.clear();
		Ok(())
	}

	/// The action code of a factored choice (see `encode`), or `None` if
	/// it is not legal. Raises `ValueError` if the state has no op `op`.
	#[pyo3(signature = (op, cards, dest, play_candidates = 0))]
	fn factored_to_code(
		&mut self, py: Python<'_>, op: usize, cards: u32, dest: u32, play_candidates: usize,
	) -> PyResult<Option<String>> {
		let options = op_options(OpOptions {
			candidates: play_candidates,
			..self.options
		})?;
		let action =
			py.detach(|| decode_factored(&mut self.g, &mut self.ops, op, cards, dest, options))?;
		Ok(action.map(|a| a.to_string()))
	}

	/// Blinds defeated or skipped so far.
	#[getter]
	fn blinds_cleared(&self) -> u32 {
		self.g.run.blinds_cleared
	}

	/// Whether the run was won (the final boss beaten). Use this rather
	/// than `won`, which the game also sets when the final boss is lost.
	#[getter]
	fn run_won(&self) -> bool {
		self.g.run_won()
	}

	/// The shaping potential `w_blind * run position in blinds + w_score *
	/// round progress` used by `VecEnv` (also at terminal states, unless
	/// `terminal_phi=False`).
	#[pyo3(signature = (w_blind = 0.04, w_score = 0.02))]
	fn potential(&self, w_blind: f32, w_score: f32) -> f32 {
		reward::potential(&self.g, w_blind, w_score)
	}

	#[getter]
	fn endless(&self) -> bool {
		self.g.setup.endless
	}

	#[setter]
	fn set_endless(&mut self, v: bool) {
		self.g.setup.endless = v;
	}

	/// Whether `encode` and `step_factored` offer skipping blinds (observation
	/// only: the game itself always allows skips). `VecEnv.game` sets it from
	/// the env's `allow_skip`; a policy trained without skips must play with
	/// it off.
	#[getter]
	fn allow_skip(&self) -> bool {
		self.options.allow_skip
	}

	#[setter]
	fn set_allow_skip(&mut self, v: bool) {
		self.options.allow_skip = v;
	}

	/// Whether `encode` and `step_factored` offer a sort that would move no
	/// card the player can tell apart. Like `allow_skip`, part of the action
	/// set a policy was trained on.
	#[getter]
	fn null_sorts(&self) -> bool {
		self.options.null_sorts
	}

	#[setter]
	fn set_null_sorts(&mut self, v: bool) {
		self.options.null_sorts = v;
	}

	/// Maximum consecutive free reorders offered by `encode` and `step_factored`.
	#[getter]
	fn max_rearranges(&self) -> u8 {
		self.options.max_rearranges
	}

	#[setter]
	fn set_max_rearranges(&mut self, v: u8) {
		self.options.max_rearranges = v;
	}

	/// Whether ×Mult is rounded like Steamodded (`mult + mult * (x - 1)`),
	/// which the real game runs under the bridge, instead of like vanilla
	/// (`mult * x`). The two can differ by one floored chip.
	#[getter]
	fn steamodded(&self) -> bool {
		self.g.setup.steamodded
	}

	#[setter]
	fn set_steamodded(&mut self, v: bool) {
		self.g.setup.steamodded = v;
		self.g.setup.steamodded_shims = false;
		self.previews.clear();
	}

	/// Whether the imported Steamodded mode uses the bridge's vanilla shims.
	#[getter]
	fn steamodded_shims(&self) -> bool {
		self.g.setup.steamodded_shims
	}

	/// Applies an action code (see `legal_codes`). `ValueError` if the code
	/// does not parse, `RuntimeError` if the action is not legal now.
	fn step(&mut self, py: Python<'_>, code: &str) -> PyResult<()> {
		let a: Action = code
			.parse()
			.map_err(|e: sim::ParseError| PyValueError::new_err(e.to_string()))?;
		py.detach(|| apply(&mut self.g, a))
	}

	/// `step` for an action the player really takes, not one tried on a copy:
	/// the game goes on the same, and what it shows of face-down jokers is
	/// remembered (see `joker_posterior`), which `step` forgets.
	fn step_observed(&mut self, py: Python<'_>, code: &str) -> PyResult<()> {
		let a: Action = code
			.parse()
			.map_err(|e: sim::ParseError| PyValueError::new_err(e.to_string()))?;
		py.detach(|| self.g.step_observed(a))
			.map_err(|e| PyRuntimeError::new_err(e.to_string()))
	}

	/// Applies the `i`-th action of `legal_codes()` (cheaper than codes).
	fn step_index(&mut self, py: Python<'_>, i: usize) -> PyResult<()> {
		self.g.legal_actions(&mut self.buf);
		let a = *self.buf.get(i).ok_or_else(|| {
			PyValueError::new_err(format!(
				"action index {i} out of range ({})",
				self.buf.len()
			))
		})?;
		py.detach(|| apply(&mut self.g, a))
	}

	/// Applies a scenario injection code (`inject_joker ...` etc.).
	fn inject(&mut self, py: Python<'_>, code: &str) -> PyResult<()> {
		let i: Inject = code
			.parse()
			.map_err(|e: sim::ParseError| PyValueError::new_err(e.to_string()))?;
		py.detach(|| self.g.inject(i));
		self.previews.clear();
		Ok(())
	}

	/// Exact full-step outcomes of explicit Joker/hand move sequences and a play.
	/// Columns: chip delta, blind cleared, cash delta, immediate loss.
	/// Every candidate shares this world's RNG at the root; nothing is reseeded
	/// or approximated here. Any illegal move or selection raises as Game.step.
	#[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts Python sequences as owned vectors")]
	#[pyo3(signature = (joker_moves, hand_plans, parallel = true))]
	fn exact_ordered_play_outcomes<'py>(
		&self, py: Python<'py>, joker_moves: Vec<Vec<(u8, u8)>>,
		hand_plans: Vec<(Vec<(u8, u8)>, u32)>, parallel: bool,
	) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
		let nj = joker_moves.len();
		let nh = hand_plans.len();
		let cells = nj.checked_mul(nh).and_then(|n| n.checked_mul(4))
			.ok_or_else(|| PyValueError::new_err("too many ordered play candidates"))?;
		let values = py.detach(|| -> PyResult<Vec<f64>> {
			// Group identical hand-move sequences (different masks often require
			// exactly the same reorder). Output remains in the caller's order.
			let mut index = std::collections::HashMap::new();
			let mut groups: Vec<(Vec<(u8, u8)>, Vec<(usize, u32)>)> = Vec::new();
			for (k, (moves, mask)) in hand_plans.iter().enumerate() {
				let group = *index.entry(moves).or_insert_with(|| {
					let i = groups.len();
					groups.push((moves.clone(), Vec::new()));
					i
				});
				groups[group].1.push((k, *mask));
			}
			let before = (self.g.round.chips, self.g.run.blinds_cleared, self.g.run.dollars);
			let mut values = vec![0.0; cells];
			let evaluate = |jm: &Vec<(u8, u8)>, row: &mut [f64]| -> PyResult<()> {
				let mut joker_scratch = sim::game::Scratch::default();
				let mut hand_scratch = sim::game::Scratch::default();
				let mut play_scratch = sim::game::Scratch::default();
				let q = joker_scratch.copy(&self.g, &self.g.rng);
				for &(from, to) in jm {
					apply(q, Action::MoveJoker { from, to })?;
				}
				for (moves, masks) in &groups {
					let h = hand_scratch.copy(q, &q.rng);
					for &(from, to) in moves {
						apply(h, Action::MoveHand { from, to })?;
					}
					for &(k, mask) in masks {
						let g = play_scratch.copy(h, &h.rng);
						apply(g, Action::Play(CardMask::from_bits(mask)))?;
						let i = 4 * k;
						row[i] = g.round.chips - before.0;
						row[i + 1] = f64::from(u8::from(g.run.blinds_cleared > before.1));
						row[i + 2] = g.run.dollars - before.2;
						row[i + 3] = f64::from(u8::from(g.is_terminal() && !g.run_won()));
					}
				}
				Ok(())
			};
			if nh == 0 {
				for jm in &joker_moves { evaluate(jm, &mut [])?; }
			} else if parallel && nj > 1 {
				joker_moves.par_iter().zip(values.par_chunks_mut(nh * 4))
					.try_for_each(|(jm, row)| evaluate(jm, row))?;
			} else {
				for (jm, row) in joker_moves.iter().zip(values.chunks_mut(nh * 4)) {
					evaluate(jm, row)?;
				}
			}
			Ok(values)
		})?;
		PyArray1::from_vec(py, values).reshape([nj, nh, 4])
	}

	/// Evaluate every legal play from the same exact state in stable legal order.
	/// Each play uses a reusable full native snapshot, with the original RNG.
	/// Returns (mask, capped score gain, clears blind), matching the full-step
	/// research puzzle grader, including terminal and post-hand effects.
	fn exact_play_outcomes(&self, py: Python<'_>) -> PyResult<Vec<(u32, f64, bool)>> {
		py.detach(|| play_outcomes(&self.g))
	}

	/// `exact_play_outcomes` in `worlds` worlds the player cannot tell from
	/// this one (see `resample_hidden`), the same for every play: the masks
	/// `[plays]`, the capped score gains `[worlds, plays]` and whether the
	/// play clears the blind `[worlds, plays]`. Reads visible state only.
	/// World `i` is `resample_hidden(f"{seed}~{i}")`.
	fn hidden_play_outcomes<'py>(
		&self, py: Python<'py>, seed: &str, worlds: usize,
	) -> PyResult<HiddenOutcomes<'py>> {
		if seed.len() > sim::MAX_SEED_LEN {
			return Err(PyValueError::new_err(format!(
				"seeds have at most {} bytes",
				sim::MAX_SEED_LEN
			)));
		}
		let rows = py.detach(|| {
			(0..worlds)
				.into_par_iter()
				.map(|i| {
					let mut world = self.g.clone();
					world.resample_hidden(&format!("{seed}~{i}")).map_err(|e| PyValueError::new_err(e.to_string()))?;
					play_outcomes(&world)
				})
				.collect::<PyResult<Vec<_>>>()
		})?;
		let masks: Vec<u32> = rows.first().map_or(Vec::new(), |r| r.iter().map(|p| p.0).collect());
		let shape = [worlds, masks.len()];
		let gains = rows.iter().flatten().map(|p| p.1).collect();
		let clears = rows.iter().flatten().map(|p| p.2).collect();
		Ok((
			PyArray1::from_vec(py, masks),
			PyArray1::from_vec(py, gains).reshape(shape)?,
			PyArray1::from_vec(py, clears).reshape(shape)?,
		))
	}

	/// What the player can know of the cards not seen, exactly, from visible
	/// state only (see `sim::belief`): a dict with `hand_slots [h]` (the
	/// positions of the face-down hand cards), `hand [h, FACES]`,
	/// `discard [d, FACES]` (the cards discarded unseen, in pile order) and
	/// `draw [FACES]` (the next card drawn), each row the probabilities of the
	/// 53 faces: `13 * suit + rank - 2` as in the observation's histogram,
	/// then Stone. `conditioned` tells whether anything but the pool of unseen
	/// cards was known: how the hand was sorted, The Mark, or which cards an
	/// Aura held can be used on.
    fn public_hidden_slot_marks(&self) -> Vec<[f32; sim::belief::PUBLIC_SLOT_MARK_COLUMNS]> {
        sim::belief::public_hidden_slot_marks(&self.g).to_vec()
    }

    fn hypothetical_sort_error(&self) -> bool {
        self.g.hypothetical_sort_error()
    }

    fn hypothetical_rng_order_approximate(&self) -> bool {
        self.g.hypothetical_rng_order_approximate()
    }

    fn public_hidden_marks_available(&self) -> bool {
        sim::belief::public_hidden_marks_available(&self.g)
    }

	fn hidden_posterior<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let p = self.g.hidden_posterior();
		let slots: Vec<i64> = p.hand.iter().map(|&(i, _)| i64::from(sim::num::id(i))).collect();
		let (h, d) = (p.hand.len(), p.discard.len());
		let hand: Vec<f64> = p.hand.iter().flat_map(|&(_, probs)| probs).collect();
		let out = PyDict::new(py);
		out.set_item("conditioned", p.conditioned)?;
		out.set_item("available", p.available)?;
		out.set_item("hand_slots", PyArray1::from_vec(py, slots))?;
		out.set_item("hand", PyArray1::from_vec(py, hand).reshape([h, FACES])?)?;
		out.set_item(
			"discard",
			PyArray1::from_vec(py, p.discard.concat()).reshape([d, FACES])?,
		)?;
		out.set_item("draw", PyArray1::from_vec(py, p.draw.to_vec()))?;
		Ok(out)
	}

	/// Which joker the player can expect in each slot (see
	/// `sim::joker_belief`): where that comes from and per slot the
	/// `(key, probability)`s. The source is `"shown"` (none face down),
	/// `"prior"`, `"evidence"`, or the reason the jokers are not followed and
	/// each that may lie there is as likely: `"unobserved"`, `"start"`,
	/// `"changed"` or `"unexplained"`.
	fn joker_posterior(&self) -> (&'static str, Vec<Vec<(&'static str, f64)>>) {
		let posterior = self.g.joker_posterior();
		let source = match posterior.source {
			JokerSource::Shown => "shown",
			JokerSource::Prior => "prior",
			JokerSource::Evidence => "evidence",
			JokerSource::Fallback(why) => why.name(),
		};
		let slots = posterior.slots.into_iter();
		let named = slots.map(|slot| {
			slot.into_iter()
				.map(|(joker, p)| (Center::Joker(joker).key(), p))
				.collect()
		});
		(source, named.collect())
	}

	/// Codes of all legal actions, in a stable order.
	fn legal_codes(&mut self) -> Vec<String> {
		self.g.legal_actions(&mut self.buf);
		self.buf.iter().map(ToString::to_string).collect()
	}

	fn num_legal(&mut self) -> usize {
		self.g.legal_actions(&mut self.buf);
		self.buf.len()
	}

	/// Flat `key -> value` view of the full state (incl. RNG streams), the
	/// same shape the oracle and the real-game bridge produce.
	fn canonical<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let c = canon::from_sim(&self.g);
		let d = PyDict::new(py);
		for (k, v) in c {
			d.set_item(k, v)?;
		}
		Ok(d)
	}

	fn is_terminal(&self) -> bool {
		self.g.is_terminal()
	}

	/// Plays uniformly random legal actions (seeded) until the game ends or
	/// `max_steps` actions were taken; returns the number of steps.
	#[pyo3(signature = (policy_seed, max_steps = 10_000))]
	fn random_rollout(
		&mut self, py: Python<'_>, policy_seed: u64, max_steps: usize,
	) -> PyResult<usize> {
		py.detach(|| {
			let mut rng = Xorshift::new(policy_seed);
			let mut n = 0;
			while n < max_steps && !self.g.is_terminal() {
				self.g.legal_actions(&mut self.buf);
				if self.buf.is_empty() {
					break;
				}
				let a = self.buf[rng.below(self.buf.len())];
				apply(&mut self.g, a)?;
				n += 1;
			}
			Ok(n)
		})
	}

	fn clone(&self) -> Game {
		Clone::clone(self)
	}

	fn __copy__(&self) -> Game {
		Clone::clone(self)
	}

	fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Game {
		Clone::clone(self)
	}

	#[getter]
	fn phase(&self) -> &'static str {
		self.g.flow.phase.name()
	}

	#[getter]
	fn ante(&self) -> i32 {
		self.g.run.ante
	}

	#[getter]
	fn round(&self) -> i32 {
		self.g.run.round
	}

	#[getter]
	fn dollars(&self) -> f64 {
		self.g.run.dollars
	}

	#[getter]
	fn chips(&self) -> f64 {
		self.g.round.chips
	}

	#[getter]
	fn blind_chips(&self) -> f64 {
		self.g.blind.chips
	}

	/// The game's `G.GAME.won` (also set when the final boss is lost; see
	/// `run_won`).
	#[getter]
	fn won(&self) -> bool {
		self.g.run.won
	}

	#[getter]
	fn seed(&self) -> String {
		self.g.rng.seed().to_string()
	}

	/// Deck (`Back`) key, e.g. `"b_red"`.
	#[getter]
	fn back(&self) -> &'static str {
		self.g.setup.back.key()
	}

	#[getter]
	fn stake(&self) -> u8 {
		self.g.setup.stake.into()
	}

	fn __repr__(&self) -> String {
		format!(
			"Game(seed={:?}, back={:?}, stake={}, ante={}, phase={:?}, dollars={})",
			self.g.rng.seed(),
			self.g.setup.back.key(),
			u8::from(self.g.setup.stake),
			self.g.run.ante,
			self.g.flow.phase.name(),
			self.g.run.dollars
		)
	}
}

/// Deck (`Back`) keys accepted by `Game` and `VecEnv`.
#[pyfunction]
pub(crate) fn backs() -> Vec<&'static str> {
	Back::simulated().map(Back::key).collect()
}

/// The jokers, consumables, vouchers and boosters as `(key, center id,
/// rarity)`: the id a token's center column holds, and a joker's rarity
/// (1 common to 4 legendary; 0 for the other cards).
#[pyfunction]
pub(crate) fn centers() -> Vec<(&'static str, i32, u8)> {
	Center::all_cards()
		.map(|c| {
			let rarity = match c {
				Center::Joker(j) => j.rarity().id(),
				_ => 0,
			};
			(c.key(), obs::center::of(c), rarity)
		})
		.collect()
}
