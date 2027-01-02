//! `StartPool`: start points replayed from `.bal` scripts, and the deck
//! stats of a game.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;
use rayon::prelude::*;
use sim::balatro::{StartPoint, load_starts};
use sim::game::{Game, State};
use sim::data::Joker;
use sim::hand_eval::{self, EvalFlags};
use sim::inject::Inject;
use sim::{Action, Card, CardMask, num};

/// The dict of `BalatroCoreEnv.deck_stats` for `g`.
pub(super) fn deck_stats_dict<'py>(py: Python<'py>, g: &Game) -> PyResult<Bound<'py, PyDict>> {
	let a = &g.areas;
	let rows: Vec<u8> = a
		.deck
		.iter()
		.chain(&a.hand.cards)
		.chain(&a.play)
		.chain(&a.discard)
		.flat_map(|c| {
			[
				c.rank.id(),
				num::byte(c.suit.index()),
				num::byte(c.enhancement.index()),
			]
		})
		.collect();
	let n = rows.len() / 3;
	let kinds = |cs: &[Card]| {
		cs.iter()
			.map(|c| format!("{:?}", c.kind))
			.collect::<Vec<_>>()
	};
	let d = PyDict::new(py);
	d.set_item("cards", PyArray1::from_vec(py, rows).reshape([n, 3])?)?;
	d.set_item("n_deck", a.deck.len())?;
	d.set_item("n_hand", a.hand.cards.len())?;
	d.set_item("hand_size", a.hand.limit.limit)?;
	d.set_item("hands_left", g.round.hands_left)?;
	d.set_item("discards_left", g.round.discards_left)?;
	d.set_item("hands_played", g.round.hands_played)?;
	d.set_item("discards_used", g.round.discards_used)?;
	d.set_item("selecting_hand", g.flow.state == State::SelectingHand)?;
	d.set_item("ante", g.run.ante)?;
	d.set_item("round", g.run.round)?;
	d.set_item("n_consumables", a.consumables.len())?;
	d.set_item("consumables", kinds(&a.consumables))?;
	d.set_item("dollars", g.run.dollars)?;
	d.set_item("n_jokers", a.jokers.len())?;
	d.set_item("jokers", kinds(&a.jokers))?;
	Ok(d)
}

/// Start points for `BalatroCoreEnv.set_start` and
/// `BalatroCoreVecEnv.set_start`: games replayed from `.bal` scripts up to a
/// chosen action. Its ids count from 0 in the order the points were added.
#[pyclass(name = "StartPool", module = "antezero_sim")]
#[derive(Default)]
pub(crate) struct PyStartPool {
	pts: Vec<Arc<StartPoint>>,
}

fn action_counts(ks: &[i32]) -> PyResult<Vec<usize>> {
	ks.iter().map(|&k| usize::try_from(k)).collect::<Result<_, _>>()
		.map_err(|_| PyValueError::new_err("ks must not hold a negative action count"))
}

impl PyStartPool {
	fn append_points(&mut self, points: Vec<StartPoint>) -> Vec<i32> {
		let first = self.pts.len();
		self.pts.extend(points.into_iter().zip(first..).map(|(mut point, id)| {
			point.id = Some(num::id(id));
			Arc::new(point)
		}));
		(first..self.pts.len()).map(num::id).collect()
	}
}

#[pymethods]
impl PyStartPool {
	#[new]
	fn new() -> PyStartPool {
		PyStartPool::default()
	}

	/// The number of start points.
	fn __len__(&self) -> usize {
		self.pts.len()
	}

	/// Replays the `.bal` script and adds the game after each action count
	/// of `ks` as a start point. Returns the ids of the new points, in the
	/// order of `ks`.
	///
	/// Raises `ValueError`, and adds no point, if the script does not give a
	/// start point for every count: its header or a line is not of the
	/// format, a line is not legal in the game, it has fewer lines than a
	/// count, or the run is over at a count. A count below 0 is refused too.
	#[expect(
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts a Python list argument as a Vec by value"
	)]
	fn add(&mut self, py: Python<'_>, script: &str, ks: Vec<i32>) -> PyResult<Vec<i32>> {
		let steps = action_counts(&ks)?;
		let points = py
			.detach(|| load_starts(script, &steps))
			.map_err(|e| PyValueError::new_err(e.to_string()))?;
		Ok(self.append_points(points))
	}

    /// Exact actor capacity rows for noncombat literal starts of one game, in
    /// chronological prefix order. The existing native preview cache may
    /// reuse its public build/item key across these starts; no new model
    /// inputs, private observations, or gameplay are produced.
    #[pyo3(signature=(ids, cached=true))]
    #[expect(clippy::needless_pass_by_value, reason="PyO3 extracts list by value")]
    fn public_capacity_views<'py>(&self, py:Python<'py>, ids:Vec<i32>, cached:bool)
        -> PyResult<(Bound<'py,PyArray2<f32>>,Bound<'py,PyArray3<f32>>)> {
        use super::vec_env::{compute_capacity_view,CAPACITY_GLOB,CAPACITY_ROWS,CAPACITY_COLS};
        if ids.is_empty() || ids.len()>4096 {
            return Err(PyValueError::new_err("capacity batch must contain 1..4096 literal starts"));
        }
        let points=ids.iter().map(|&id|point_of(self,id)).collect::<PyResult<Vec<_>>>()?;
        let mut previous="";
        for p in &points {
            if p.script.is_empty() || !p.script.starts_with(previous)
                || !matches!(p.game.flow.phase,sim::game::Phase::Shop|sim::game::Phase::Pack|sim::game::Phase::BlindSelect)
                || sim::balatro::actor_capacity_overflow(&p.game) {
                return Err(PyValueError::new_err("capacity migration needs ordinary chronological noncombat starts of one literal game"));
            }
            previous=p.script.as_str();
        }
        let n=points.len();
        let (glob,items)=py.detach(|| {
            let mut glob=vec![0.0;n*CAPACITY_GLOB];
            let mut items=vec![0.0;n*CAPACITY_ROWS*CAPACITY_COLS];
            let mut cache=Vec::new();
            for ((p,g),i) in points.iter().zip(glob.chunks_exact_mut(CAPACITY_GLOB))
                .zip(items.chunks_exact_mut(CAPACITY_ROWS*CAPACITY_COLS)) {
                if !cached {cache.clear();}
                let mut game=p.game.clone();
                game.update_derived();
                let vouchers=if game.shop.open {game.areas.shop_vouchers.len()}else{0};
                compute_capacity_view(&game,&mut cache,0..vouchers,g,i);
            }
            (glob,items)
        });
        Ok((PyArray1::from_vec(py,glob).reshape([n,CAPACITY_GLOB])?,
            PyArray1::from_vec(py,items).reshape([n,CAPACITY_ROWS,CAPACITY_COLS])?))
    }


	/// A new bounded pool holding only this immutable recorded point, at id 0.
	/// The original pool and its IDs remain unchanged; later additions to one
	/// pool never retain or mutate points belonging to the other.
	fn isolated(&self, id: i32) -> PyResult<PyStartPool> {
		let point = point_of(self, id)?;
		if point.script.is_empty() {
			return Err(PyValueError::new_err("start has no recorded public history"));
		}
		let root = if id == 0 {
			Arc::clone(point)
		} else {
			let mut root = (**point).clone();
			root.id = Some(0);
			Arc::new(root)
		};
		Ok(PyStartPool { pts: vec![root] })
	}

	/// Replays suffix commands from an immutable recorded point, with relative
	/// action counts. The same script parser applies every command. Any refusal
	/// leaves the pool and original point unchanged.
	#[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts Python lists by value")]
	fn extend_script(&mut self, py: Python<'_>, id: i32, suffix: &str, ks: Vec<i32>) -> PyResult<Vec<i32>> {
		let steps = action_counts(&ks)?;
		let point = point_of(self, id)?;
		let points = py.detach(|| point.extend(suffix, &steps))
			.map_err(|e| PyValueError::new_err(e.to_string()))?;
		Ok(self.append_points(points))
	}

	/// Redraw one immutable recorded point without replaying its entire prefix.
	/// The new point has the same physical transcript as `add` with one
	/// `dbg_redeal` line appended. A refusal adds no point.
	fn redraw(&mut self, py: Python<'_>, id: i32, seed: &str) -> PyResult<i32> {
		if !sim::balatro::is_script_seed(seed) {
			return Err(PyValueError::new_err("invalid redraw seed"));
		}
		let point = point_of(self, id)?;
		if point.script.is_empty() {
			return Err(PyValueError::new_err("start has no recorded public history"));
		}
		let mut next = (**point).clone();
		py.detach(|| next.game.resample_hidden(seed))
			.map_err(|e| PyValueError::new_err(e.to_string()))?;
		next.script.push_str("dbg_redeal ");
		next.script.push_str(seed);
		next.script.push('\n');
		let new_id = num::id(self.pts.len());
		next.id = Some(new_id);
		self.pts.push(Arc::new(next));
		Ok(new_id)
	}

	/// Diagnostic only: adds a history-incomplete raw dump as a
	/// start point after applying the injection codes `inject`, and returns
	/// its id. Explicit opt-in is required. The point has no public replay
	/// lineage and cannot be cloned through the clean-label API.
	#[pyo3(signature = (state, inject = Vec::new(), *, allow_history_loss = false))]
	#[expect(
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts a Python list argument as a Vec by value"
	)]
	fn add_state(
		&mut self, py: Python<'_>, state: &str, inject: Vec<String>, allow_history_loss: bool,
	) -> PyResult<i32> {
		if !allow_history_loss {
			return Err(PyValueError::new_err(
				"raw dumps omit public history; use a recorded script start, or explicitly opt in for diagnostics",
			));
		}
		let game = py.detach(|| -> PyResult<Game> {
			let dump: Value = serde_json::from_str(state)
				.map_err(|e| PyValueError::new_err(format!("state dump: {e}")))?;
			let mut g =
				Game::from_dump(&dump).map_err(|e| PyValueError::new_err(e.to_string()))?;
			g.set_tracing(false);
			for code in &inject {
				let i: Inject = code
					.parse()
					.map_err(|e: sim::ParseError| PyValueError::new_err(e.to_string()))?;
				g.inject(i);
			}
			Ok(g)
		})?;
		let id = num::id(self.pts.len());
		self.pts.push(Arc::new(StartPoint {
			game,
			script: String::new(),
			id: Some(id),
			reorder_locked: false,
			hand_reorder_locked: false,
		}));
		Ok(id)
	}

	/// Publicly determined declared hand names for candidate sets. No
	/// arbitrary hidden redeal: an unresolved selected face or ambiguous
	/// public hand modifier leaves the action as generic PLAY.
	#[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts grouped Python lists by value")]
	fn exact_play_names(
		&self, py: Python<'_>, jobs: Vec<(i32, Vec<u32>)>,
	) -> PyResult<Vec<Vec<Option<&'static str>>>> {
		let roots = jobs.iter().map(|(id, masks)| {
			Ok((point_of(self, *id)?, masks))
		}).collect::<PyResult<Vec<_>>>()?;
		py.detach(|| roots.par_iter().map(|(point, masks)| {
			let g = &point.game;
			let flags = [Joker::FourFingers, Joker::Shortcut, Joker::Smeared]
				.map(|j| sim::joker_belief::public_joker_active(g, j));
			masks.iter().map(|&bits| public_play_name(g, CardMask::from_bits(bits), flags))
				.collect::<PyResult<Vec<_>>>()
		}).collect())
	}

	/// The script that leads to start point `id`: the header line and the
	/// action lines. Raises `ValueError` for an id the pool does not hold.
	fn script(&self, id: i32) -> PyResult<&str> {
		Ok(&point_of(self, id)?.script)
	}

	/// Point `id`'s deck and round counters (see `BalatroCoreEnv.deck_stats`).
	/// Raises `ValueError` for an id the pool does not hold.
	fn deck_stats<'py>(&self, py: Python<'py>, id: i32) -> PyResult<Bound<'py, PyDict>> {
		deck_stats_dict(py, &point_of(self, id)?.game)
	}

	/// Complete native copy of a recorded point retaining public observer
	/// history and RNG. Intended for factored candidate nomination; keep the
	/// original pool id for authoritative BalEnv gating and grading.
	/// Raw, edited dumps have no verifiable public history and are rejected.
	fn clone_game(&self, id: i32) -> PyResult<crate::game::Game> {
		let point = point_of(self, id)?;
		if point.script.is_empty() {
			return Err(PyValueError::new_err("start has no recorded public history"));
		}
		Ok(crate::game::Game::from(point.game.clone()))
	}

	/// Diagnostic physical state, not public observer history. May expose actual hidden cards.
	fn state_json(&self, id: i32) -> PyResult<String> {
		Ok(point_of(self, id)?.game.to_dump().to_string())
	}
}

/// A label can use a hand name only if the selected public faces and every
/// compatible public modifier assignment agree on the name.
fn public_play_name(g: &Game, mask: CardMask, known: [Option<bool>; 3]) -> PyResult<Option<&'static str>> {
	if !mask.fits(sim::balatro::MAX_HAND) || g.check(Action::Play(mask)).is_err() {
		return Err(PyValueError::new_err("invalid public play mask"));
	}
	let cards: Vec<_> = mask.indices().map(|i| &g.areas.hand.cards[i]).collect();
	if cards.iter().any(|c| c.core.face_down) { return Ok(None); }
	let mut name = None;
	for k in 0..8 {
		let v = [k & 1 != 0, k & 2 != 0, k & 4 != 0];
		if known.iter().zip(v).any(|(a, b)| a.is_some_and(|a| a != b)) { continue; }
		let flags = EvalFlags { four_fingers: v[0], shortcut: v[1], smeared: v[2] };
		let h = hand_eval::evaluate(&cards, flags).top.map(|t| t.hand.name());
		if name.is_some() && name != h { return Ok(None); }
		name = h;
	}
	Ok(name)
}

/// Point `id` of `pool`.
///
/// # Errors
///
/// Returns a `ValueError` for an id the pool does not hold.
fn point_of(pool: &PyStartPool, id: i32) -> PyResult<&Arc<StartPoint>> {
	let point = usize::try_from(id).ok().and_then(|i| pool.pts.get(i));
	point.ok_or_else(|| {
		PyValueError::new_err(format!(
			"start id {id} is not in the pool, which holds {} points",
			pool.pts.len()
		))
	})
}

/// What `set_start(pool, id, ...)` asks for: no start point (a new run) for
/// no pool or the id `-1`, and the pool's point `id` otherwise.
///
/// # Errors
///
/// Returns a `ValueError` for any other id the pool does not hold.
pub(super) fn start_point(
	env: &sim::balatro::BalEnv, pool: Option<&PyStartPool>, id: i32,
) -> PyResult<Option<Arc<StartPoint>>> {
	let Some(pool) = pool.filter(|_| id != -1) else {
		return Ok(None);
	};
	let point = point_of(pool, id)?;
	if env.capacity_overflow(&point.game) {
		return Err(PyValueError::new_err("actor capacity overflow at start: unsupported public actor zone"));
	}
	Ok(Some(Arc::clone(point)))
}
