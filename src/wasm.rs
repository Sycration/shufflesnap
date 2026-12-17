//! JavaScript interface (wasm-bindgen).  Points are `Float64Array`s of `n * 2` values, cells
//! `Int32Array`s; options are plain objects with camelCase keys, absent keys take the defaults.
//! Everything runs on one thread; there is no GPU engine.

use crate::exact::ExactOptions;
use crate::grid::Partial;
use crate::init::Init;
use crate::normalize::Normalize;
use crate::schedule::{Preset, Schedule};
use crate::{Error, Options, Solver};
use js_sys::{Array, Float64Array, Int32Array, Object, Reflect};
use wasm_bindgen::prelude::*;

type R<T> = std::result::Result<T, JsError>;

fn err(e: Error) -> JsError {
    JsError::new(&e.to_string())
}

fn bad(s: &str) -> JsError {
    JsError::new(s)
}

fn field(o: &JsValue, k: &str) -> Option<JsValue> {
    if !o.is_object() {
        return None;
    }
    Reflect::get(o, &JsValue::from_str(k)).ok().filter(|v| !v.is_undefined() && !v.is_null())
}

fn num(o: &JsValue, k: &str) -> R<Option<f64>> {
    field(o, k).map(|v| v.as_f64().ok_or_else(|| bad(&format!("{k} must be a number")))).transpose()
}

fn text(o: &JsValue, k: &str) -> R<Option<String>> {
    field(o, k).map(|v| v.as_string().ok_or_else(|| bad(&format!("{k} must be a string")))).transpose()
}

fn flag(o: &JsValue, k: &str) -> R<Option<bool>> {
    field(o, k).map(|v| v.as_bool().ok_or_else(|| bad(&format!("{k} must be a boolean")))).transpose()
}

fn ints(v: &JsValue) -> Vec<i32> {
    Int32Array::new(v).to_vec()
}

fn rows<const K: usize>(v: &JsValue) -> R<Vec<[i32; K]>> {
    // an array of rows, or a flat array of K values per row
    let flat: Vec<i32> = if Array::is_array(v) && Array::from(v).iter().all(|r| Array::is_array(&r)) {
        Array::from(v).iter().flat_map(|r| ints(&r)).collect()
    } else {
        ints(v)
    };
    if !flat.len().is_multiple_of(K) {
        return Err(bad(&format!("rows of {K} values expected")));
    }
    Ok(flat.chunks(K).map(|c| std::array::from_fn(|i| c[i])).collect())
}

fn set(o: &Object, k: &str, v: impl Into<JsValue>) {
    let _ = Reflect::set(o, &JsValue::from_str(k), &v.into());
}

fn solver_of(s: &str) -> R<Solver> {
    Ok(match s {
        "hungarian" => Solver::Hungarian,
        "jv" => Solver::Jv,
        "hungarian_greedy" => Solver::HungarianGreedy,
        "auction" => Solver::Auction,
        "geometric" => Solver::Geometric,
        _ => return Err(bad("solver must be 'hungarian', 'jv', 'hungarian_greedy', 'auction' or 'geometric'")),
    })
}

fn normalize_of(s: Option<String>) -> R<Normalize> {
    Ok(match s.as_deref() {
        None | Some("bbox") => Normalize::Bbox,
        Some("fit") => Normalize::Fit,
        Some("none") => Normalize::None,
        _ => return Err(bad("normalize must be 'bbox', 'fit' or 'none'")),
    })
}

fn init_of(v: Option<JsValue>) -> R<Init> {
    Ok(match v {
        None => Init::Random,
        Some(v) => match v.as_string().as_deref() {
            Some("random") => Init::Random,
            Some("bisect") => Init::Bisect,
            Some("rowsort") => Init::Rowsort,
            Some(_) => return Err(bad("init must be 'random', 'bisect', 'rowsort' or an array of cells")),
            None => Init::Explicit(ints(&v)),
        },
    })
}

fn schedule_of(v: Option<JsValue>) -> R<Option<Schedule>> {
    Ok(match v {
        None => None,
        Some(v) => Some(match v.as_string().as_deref() {
            Some("geometric") => Schedule::Geometric,
            Some("halving") => Schedule::Halving,
            Some("flat") => Schedule::Flat,
            Some(_) => return Err(bad("schedule must be 'geometric', 'halving', 'flat' or a stage table")),
            None => Schedule::Custom(rows::<4>(&v)?),
        }),
    })
}

fn usize_of(x: Option<f64>) -> Option<usize> {
    x.map(|v| v.max(0.0) as usize)
}

// ---- grids ---------------------------------------------------------------------------------

/// A set of usable cells on a lattice.
#[wasm_bindgen]
pub struct Grid(crate::Grid);

#[wasm_bindgen]
impl Grid {
    /// A grid from a row-major `(height, width)` mask (non-zero = usable).
    #[wasm_bindgen(constructor)]
    pub fn new(mask: &[u8], width: usize, height: usize, pitch_x: Option<f64>, pitch_y: Option<f64>) -> R<Grid> {
        let m = mask.iter().map(|&b| b != 0).collect();
        crate::Grid::new(m, width, height, (pitch_x.unwrap_or(1.0), pitch_y.unwrap_or(1.0))).map(Grid).map_err(err)
    }

    pub fn rectangle(width: usize, height: usize, pitch_x: Option<f64>, pitch_y: Option<f64>) -> R<Grid> {
        crate::Grid::rectangle(width, height, (pitch_x.unwrap_or(1.0), pitch_y.unwrap_or(1.0))).map(Grid).map_err(err)
    }

    /// Smallest lattice with `width / height ~ aspect` holding `n` cells; `partial` is "center"
    /// (default), "start" or "free".
    #[wasm_bindgen(js_name = forCount)]
    pub fn for_count(n: usize, aspect: Option<f64>, partial: Option<String>, pitch_x: Option<f64>, pitch_y: Option<f64>) -> R<Grid> {
        let p = match partial.as_deref() {
            None | Some("center") => Partial::Center,
            Some("start") => Partial::Start,
            Some("free") => Partial::Free,
            _ => return Err(bad("partial must be 'center', 'start' or 'free'")),
        };
        crate::Grid::for_count(n, aspect.unwrap_or(1.0), p, (pitch_x.unwrap_or(1.0), pitch_y.unwrap_or(1.0)))
            .map(Grid)
            .map_err(err)
    }

    pub fn disk(n: usize, pitch_x: Option<f64>, pitch_y: Option<f64>) -> R<Grid> {
        crate::Grid::disk(n, (pitch_x.unwrap_or(1.0), pitch_y.unwrap_or(1.0))).map(Grid).map_err(err)
    }

    /// A grid shaped like a grayscale image `(h0, w0, channels)` (dark = inside) with `n` cells.
    #[wasm_bindgen(js_name = fromImage)]
    pub fn from_image(
        image: &[f64], h0: usize, w0: usize, channels: usize, n: usize, threshold: Option<f64>, invert: Option<bool>,
        pitch_x: Option<f64>, pitch_y: Option<f64>,
    ) -> R<Grid> {
        crate::Grid::from_image(
            image, h0, w0, channels, n, threshold.unwrap_or(0.5), invert.unwrap_or(false),
            (pitch_x.unwrap_or(1.0), pitch_y.unwrap_or(1.0)),
        )
        .map(Grid)
        .map_err(err)
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width()
    }
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> usize {
        self.0.height()
    }
    #[wasm_bindgen(getter, js_name = nCells)]
    pub fn n_cells(&self) -> usize {
        self.0.n_cells()
    }
    #[wasm_bindgen(getter)]
    pub fn pitch(&self) -> Vec<f64> {
        vec![self.0.pitch().0, self.0.pitch().1]
    }
    /// Row-major `(height, width)`, 1 = usable.
    #[wasm_bindgen(getter)]
    pub fn mask(&self) -> Vec<u8> {
        self.0.mask().iter().map(|&b| b as u8).collect()
    }
    /// Cell id of every lattice position, -1 where unusable.
    #[wasm_bindgen(getter)]
    pub fn index(&self) -> Vec<i32> {
        self.0.index().to_vec()
    }
    /// Column and row of every cell.
    #[wasm_bindgen(getter)]
    pub fn lattice(&self) -> Vec<i32> {
        self.0.lattice().to_vec()
    }
    /// Coordinates of every cell.
    #[wasm_bindgen(getter)]
    pub fn centers(&self) -> Vec<f64> {
        self.0.centers().to_vec()
    }
    /// Column and row of the given cells.
    pub fn xy(&self, cells: &[i32]) -> R<Vec<i32>> {
        if cells.iter().any(|&c| c < 0 || c as usize >= self.0.n_cells()) {
            return Err(bad("cell out of range"));
        }
        Ok(self.0.xy(cells))
    }
}

// ---- assign --------------------------------------------------------------------------------

/// Outcome of [`assign`].
#[wasm_bindgen]
pub struct AssignResult(crate::AssignResult);

#[wasm_bindgen]
impl AssignResult {
    /// The cell of every point.
    #[wasm_bindgen(getter)]
    pub fn cell(&self) -> Vec<i32> {
        self.0.cell.clone()
    }
    /// The normalized points.
    #[wasm_bindgen(getter)]
    pub fn points(&self) -> Vec<f64> {
        self.0.points.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn grid(&self) -> Grid {
        Grid(self.0.grid.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn cost(&self) -> f64 {
        self.0.cost
    }
    #[wasm_bindgen(getter)]
    pub fn finished(&self) -> bool {
        self.0.finished
    }
    /// Rows of 11: elapsed_s, cost, stage, round, phase, sx, sy, windows, solved, improved, moved.
    #[wasm_bindgen(getter)]
    pub fn trace(&self) -> Vec<f64> {
        self.0.trace.concat()
    }
    /// The stage table that was run, rows of 4.
    #[wasm_bindgen(getter)]
    pub fn stages(&self) -> Vec<i32> {
        self.0.stages.concat()
    }
    #[wasm_bindgen(getter)]
    pub fn window(&self) -> usize {
        self.0.window
    }
    /// Seconds: normalizeS, initS, solveS, exactS, totalS.
    #[wasm_bindgen(getter)]
    pub fn timings(&self) -> Object {
        let t = self.0.timings;
        let o = Object::new();
        set(&o, "normalizeS", t.normalize_s);
        set(&o, "initS", t.init_s);
        set(&o, "solveS", t.solve_s);
        set(&o, "exactS", t.exact_s);
        set(&o, "totalS", t.total_s);
        o
    }
    #[wasm_bindgen(getter, js_name = lowerBound)]
    pub fn lower_bound(&self) -> Option<f64> {
        self.0.lower_bound
    }
    #[wasm_bindgen(getter)]
    pub fn gap(&self) -> Option<f64> {
        self.0.gap
    }
    #[wasm_bindgen(getter)]
    pub fn certified(&self) -> Option<bool> {
        self.0.certified
    }
    #[wasm_bindgen(getter, js_name = snapshotNames)]
    pub fn snapshot_names(&self) -> Vec<String> {
        self.0.snapshots.iter().map(|s| s.0.clone()).collect()
    }
    pub fn snapshot(&self, i: usize) -> Option<Vec<i32>> {
        self.0.snapshots.get(i).map(|s| s.1.clone())
    }
    /// Lattice column and row of every point's cell.
    pub fn xy(&self) -> Vec<i32> {
        self.0.xy()
    }
    #[wasm_bindgen(getter, js_name = meanSqDisplacement)]
    pub fn mean_sq_displacement(&self) -> f64 {
        self.0.mean_sq_displacement()
    }
}

/// Assigns every point to its own grid cell, minimizing the total squared displacement.
/// `Grid.forCount(n)` is the usual grid for `n` points.  Options: preset ("fast",
/// "balanced", "quality"), normalize ("bbox", "fit", "none"), init ("random", "bisect",
/// "rowsort" or cells), seed, window, schedule ("geometric", "halving", "flat" or stage rows),
/// ratio, startStride, roundsPerStride, finalRounds, offsets, timeBudget, skipClean, tolRel,
/// snapshots, solver, exact, exactTimeLimit.
#[wasm_bindgen]
pub fn assign(points: &[f64], grid: &Grid, options: JsValue) -> R<AssignResult> {
    let o = &options;
    let d = Options::default();
    let opts = Options {
        preset: match text(o, "preset")?.as_deref() {
            None | Some("balanced") => Preset::Balanced,
            Some("fast") => Preset::Fast,
            Some("quality") => Preset::Quality,
            _ => return Err(bad("preset must be 'fast', 'balanced' or 'quality'")),
        },
        normalize: normalize_of(text(o, "normalize")?)?,
        init: init_of(field(o, "init"))?,
        seed: num(o, "seed")?.map_or(d.seed, |s| s as u64),
        window: usize_of(num(o, "window")?),
        schedule: schedule_of(field(o, "schedule"))?,
        ratio: num(o, "ratio")?,
        start_stride: usize_of(num(o, "startStride")?),
        rounds_per_stride: num(o, "roundsPerStride")?.map_or(d.rounds_per_stride, |x| x as i32),
        final_rounds: num(o, "finalRounds")?.map(|x| x as i32),
        offsets: field(o, "offsets").map(|v| rows::<2>(&v)).transpose()?,
        time_budget: num(o, "timeBudget")?,
        threads: 1,
        skip_clean: flag(o, "skipClean")?.unwrap_or(d.skip_clean),
        tol_rel: num(o, "tolRel")?.unwrap_or(d.tol_rel),
        snapshots: flag(o, "snapshots")?.unwrap_or(false),
        solver: text(o, "solver")?.map_or(Ok(d.solver), |s| solver_of(&s))?,
        exact: flag(o, "exact")?.unwrap_or(false),
        exact_time_limit: num(o, "exactTimeLimit")?,
        device: crate::Device::Cpu,
    };
    crate::assign(points, Some(&grid.0), &opts).map(AssignResult).map_err(err)
}

// ---- schedule, normalization, start --------------------------------------------------------

/// The stage table, rows of 4 `(sx, sy, maxRounds, stopWhenNoMoves)`.
#[wasm_bindgen(js_name = buildSchedule)]
pub fn build_schedule(
    width: usize, height: usize, window: usize, schedule: JsValue, start_stride: Option<usize>,
    rounds_per_stride: Option<i32>, final_rounds: Option<i32>, ratio: Option<f64>,
) -> R<Vec<i32>> {
    let s = schedule_of((!schedule.is_undefined() && !schedule.is_null()).then_some(schedule))?.unwrap_or(Schedule::Halving);
    crate::build_schedule(width, height, window, &s, start_stride, rounds_per_stride.unwrap_or(1), final_rounds, ratio.unwrap_or(2.0))
        .map(|t| t.concat())
        .map_err(err)
}

/// The tilings of one round, rows of 2.
#[wasm_bindgen(js_name = defaultOffsets)]
pub fn default_offsets(window: usize) -> Vec<i32> {
    crate::default_offsets(window).concat()
}

#[wasm_bindgen(js_name = normalizePoints)]
pub fn normalize_points(points: &[f64], grid: &Grid, mode: Option<String>) -> R<Vec<f64>> {
    crate::normalize_points(points, &grid.0, normalize_of(mode)?).map_err(err)
}

/// The starting cell of every normalized point; `init` "random" (default), "bisect", "rowsort" or cells.
#[wasm_bindgen(js_name = initialAssignment)]
pub fn initial_assignment(points: &[f64], grid: &Grid, init: JsValue, seed: Option<f64>) -> R<Vec<i32>> {
    let i = init_of((!init.is_undefined() && !init.is_null()).then_some(init))?;
    crate::initial_assignment(points, &grid.0, &i, seed.unwrap_or(0.0) as u64).map_err(err)
}

/// Improves `cell` in place under a stage table; returns `{ trace, finished }`.
#[wasm_bindgen(js_name = runSchedule)]
pub fn run_schedule(
    points: &[f64], grid: &Grid, cell: &mut [i32], stages: JsValue, window: usize, offsets: JsValue,
    time_budget: Option<f64>, tol_rel: Option<f64>, skip_clean: Option<bool>, solver: Option<String>,
) -> R<Object> {
    let st = rows::<4>(&stages)?;
    let of = if offsets.is_undefined() || offsets.is_null() { None } else { Some(rows::<2>(&offsets)?) };
    let (tr, fin) = crate::run_schedule(
        points, &grid.0, cell, &st, window, of.as_deref(), time_budget, 1, tol_rel.unwrap_or(1e-12),
        skip_clean.unwrap_or(true), solver.map_or(Ok(Solver::Geometric), |s| solver_of(&s))?,
    )
    .map_err(err)?;
    let o = Object::new();
    set(&o, "trace", Float64Array::from(&tr.concat()[..]));
    set(&o, "finished", fin);
    Ok(o)
}

// ---- metrics -------------------------------------------------------------------------------

/// Throws unless every point has its own usable cell.
#[wasm_bindgen(js_name = validateAssignment)]
pub fn validate_assignment(cell: &[i32], n_points: usize, grid: &Grid) -> R<()> {
    crate::metrics::validate_assignment(cell, n_points, &grid.0).map_err(err)
}

#[wasm_bindgen(js_name = assignmentCost)]
pub fn assignment_cost(points: &[f64], grid: &Grid, cell: &[i32]) -> R<f64> {
    crate::metrics::validate_assignment(cell, cell.len(), &grid.0).map_err(err)?;
    Ok(crate::metrics::assignment_cost(points, &grid.0, cell))
}

/// `{ meanSq, rms, mean, median, p95, p99, max }`.
#[wasm_bindgen(js_name = displacementStats)]
pub fn displacement_stats(points: &[f64], grid: &Grid, cell: &[i32]) -> R<Object> {
    crate::metrics::validate_assignment(cell, cell.len(), &grid.0).map_err(err)?;
    let s = crate::metrics::displacement_stats(points, &grid.0, cell);
    let o = Object::new();
    for (k, v) in [("meanSq", s.mean_sq), ("rms", s.rms), ("mean", s.mean), ("median", s.median), ("p95", s.p95), ("p99", s.p99), ("max", s.max)] {
        set(&o, k, v);
    }
    Ok(o)
}

// ---- the certified exact solver ------------------------------------------------------------

/// The optimal assignment of the normalized points, started from `cell0`, with a lower bound.
/// Options: k, radius, maxViol, maxRounds, relGap, block, timeLimit, expand.  Returns `{ cell,
/// cost, lowerBound, gap, certified, tolerance, timeS, rounds }`.
#[wasm_bindgen(js_name = solveCertified)]
pub fn solve_certified(points: &[f64], grid: &Grid, cell0: &[i32], options: JsValue) -> R<Object> {
    let o = &options;
    let d = ExactOptions::default();
    let opts = ExactOptions {
        k: usize_of(num(o, "k")?).unwrap_or(d.k),
        radius: num(o, "radius")?.map_or(d.radius, |x| x as i32),
        max_viol: usize_of(num(o, "maxViol")?).unwrap_or(d.max_viol),
        max_rounds: usize_of(num(o, "maxRounds")?).unwrap_or(d.max_rounds),
        rel_gap: num(o, "relGap")?.unwrap_or(d.rel_gap),
        threads: 1,
        block: usize_of(num(o, "block")?).unwrap_or(d.block),
        verbose: false,
        time_limit: num(o, "timeLimit")?,
        expand: num(o, "expand")?.map_or(d.expand, |x| x as i32),
    };
    let r = crate::exact::solve_certified(points, &grid.0, cell0, &opts).map_err(err)?;
    let out = Object::new();
    set(&out, "cell", Int32Array::from(&r.cell[..]));
    set(&out, "cost", r.cost);
    set(&out, "lowerBound", r.lower_bound);
    set(&out, "gap", r.gap);
    set(&out, "certified", r.certified);
    set(&out, "tolerance", r.tolerance);
    set(&out, "timeS", r.time_s);
    let rounds = Array::new();
    for s in &r.rounds {
        let o = Object::new();
        set(&o, "round", s.round as f64);
        set(&o, "step", s.step);
        for (k, v) in [
            ("edges", s.edges as f64),
            ("cost", s.cost),
            ("lowerBound", s.lower_bound),
            ("gap", s.gap),
            ("violations", s.violations as f64),
            ("bids", s.bids as f64),
            ("paths", s.paths as f64),
            ("pops", s.pops as f64),
            ("priced", s.priced as f64),
            ("eps", s.eps),
            ("tSolve", s.t_solve),
            ("tBound", s.t_bound),
            ("tRound", s.t_round),
        ] {
            set(&o, k, v);
        }
        rounds.push(&o);
    }
    set(&out, "rounds", rounds);
    Ok(out)
}

/// Lagrangian lower bound for cell potentials `v`: `{ lowerBound, u, arg, violI, violJ }`.
#[wasm_bindgen(js_name = lowerBound)]
pub fn lower_bound(points: &[f64], grid: &Grid, v: &[f64], cell: &[i32], eps: Option<f64>, max_viol: Option<usize>, block: Option<usize>) -> R<Object> {
    let r = crate::exact::lower_bound(points, &grid.0, v, cell, eps.unwrap_or(0.0), max_viol.unwrap_or(0), block.unwrap_or(8), 1)
        .map_err(err)?;
    let o = Object::new();
    set(&o, "lowerBound", r.lb);
    set(&o, "u", Float64Array::from(&r.pricing.u[..]));
    set(&o, "arg", Int32Array::from(&r.pricing.arg[..]));
    set(&o, "violI", Int32Array::from(&r.pricing.vi[..]));
    set(&o, "violJ", Int32Array::from(&r.pricing.vj[..]));
    Ok(o)
}

/// Cell potentials from the displacement field of `cell`.
#[wasm_bindgen(js_name = displacementPotential)]
pub fn displacement_potential(points: &[f64], grid: &Grid, cell: &[i32]) -> R<Vec<f64>> {
    crate::exact::displacement_potential(points, &grid.0, cell, 1).map_err(err)
}

/// The optimum by a dense Hungarian solve (small problems).
#[wasm_bindgen(js_name = solveDense)]
pub fn solve_dense(points: &[f64], grid: &Grid) -> R<Vec<i32>> {
    crate::exact::solve_dense(points, &grid.0).map_err(err)
}

// ---- reference, generator, kernels ---------------------------------------------------------

/// The serial reference implementation (for checking).
#[wasm_bindgen(js_name = referenceSnap)]
pub fn reference_snap(points: &[f64], mask: &[u8], width: usize, height: usize, window: usize, ratio: f64, start: &[i32], tol: f64) -> R<Vec<i32>> {
    let m: Vec<bool> = mask.iter().map(|&b| b != 0).collect();
    crate::reference::snap(points, &m, width, height, window, ratio, start, tol).map_err(err)
}

/// NumPy's `default_rng(seed)`.
#[wasm_bindgen]
pub struct Rng(crate::rng::Pcg64);

#[wasm_bindgen]
impl Rng {
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u64) -> Rng {
        Rng(crate::rng::Pcg64::new(seed))
    }
    #[wasm_bindgen(js_name = nextU64)]
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
    #[wasm_bindgen(js_name = nextU32)]
    pub fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }
    /// Uniform in `[0, max]`.
    pub fn interval(&mut self, max: u64) -> u64 {
        self.0.interval(max)
    }
    pub fn permutation(&mut self, n: usize) -> Vec<i32> {
        self.0.permutation(n)
    }
}

/// Exact assignment of a `k x m` cost matrix (`k <= m`): `{ rowToCol, total }`.
#[wasm_bindgen(js_name = solveLap)]
pub fn solve_lap(cost: &[f64], k: usize, m: usize, solver: Option<String>) -> R<Object> {
    let s = solver.map_or(Ok(Solver::Jv), |s| solver_of(&s))?;
    let (ans, total) = crate::kernels::solve_lap(cost, k, m, s).map_err(err)?;
    let o = Object::new();
    set(&o, "rowToCol", Int32Array::from(&ans[..]));
    set(&o, "total", total);
    Ok(o)
}

/// Solves `L phi = b` in place for the graph Laplacian of an `h x w` lattice.
#[wasm_bindgen(js_name = neumannPoisson)]
pub fn neumann_poisson(b: &mut [f64], h: usize, w: usize) -> R<()> {
    crate::kernels::neumann_poisson(b, h, w, 1).map_err(err)
}
