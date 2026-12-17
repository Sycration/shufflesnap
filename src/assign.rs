//! Public ShuffleSnap interface: [`assign`].

use crate::device::Device;
use crate::exact::{self, ExactOptions};
use crate::grid::{Grid, Partial};
use crate::init::{Init, check_cells, initial_assignment};
use crate::normalize::{Normalize, normalize_points};
use crate::schedule::{Preset, Schedule, build_schedule, default_offsets};
use crate::{Error, Result};
use crate::kernels;
use crate::kernels::{Problem, ScheduleParams, Solver};
use crate::time::Instant;

/// Columns of a trace row.
pub const TRACE_COLUMNS: [&str; 11] = [
    "elapsed_s", // seconds since assign() was called (includes normalization and start)
    "cost",      // total squared displacement after the phase
    "stage",     // stage index in the schedule (-1 for the starting assignment)
    "round",     // round index within the stage
    "phase",     // offset index within the round
    "sx", "sy",
    "windows",   // windows in the phase
    "solved",    // windows actually solved (others skipped as unchanged)
    "improved",  // windows whose occupants were reassigned
    "moved",     // points that changed cell
];

/// One row of the trace of a run (see [`TRACE_COLUMNS`]).
pub type TraceRow = [f64; 11];

fn check_budget(b: Option<f64>) -> Result<Option<f64>> {
    match b {
        None => Ok(None),
        Some(t) if t.is_nan() || t < 0.0 => {
            Err(Error::invalid("time_budget must be None or a non-negative number of seconds"))
        }
        Some(t) => Ok(Some(t)),
    }
}

/// Low-level: improve `pos` (one distinct cell per point) in place under a stage table.  `p` are
/// the normalized points.  Returns `(trace, finished)`.
#[allow(clippy::too_many_arguments)]
pub fn run_schedule(
    p: &[f64], grid: &Grid, pos: &mut [i32], stages: &[[i32; 4]], window: usize, offsets: Option<&[[i32; 2]]>,
    time_budget: Option<f64>, threads: usize, tol_rel: f64, skip_clean: bool, solver: Solver,
) -> Result<(Vec<TraceRow>, bool)> {
    let (n, m) = (p.len() / 2, grid.n_cells());
    if pos.len() != n {
        return Err(Error::invalid("pos must have one entry per point"));
    }
    check_cells(pos, m)?;
    let mut occ = vec![-1i32; m];
    for (i, &c) in pos.iter().enumerate() {
        occ[c as usize] = i as i32;
    }
    let default;
    let offsets = match offsets {
        Some(o) => o,
        None => {
            default = default_offsets(window);
            &default
        }
    };
    let tb = check_budget(time_budget)?;
    if stages.is_empty() {
        return Err(Error::invalid(
            "stages must be a non-empty table of (sx, sy, max_rounds, stop_when_no_moves)",
        ));
    }
    if stages.iter().any(|s| s[0] < 1 || s[1] < 1) {
        return Err(Error::invalid("strides must be at least 1"));
    }
    if tb.is_none() && stages.iter().any(|s| s[2] < 0 && s[3] == 0) {
        return Err(Error::invalid(
            "a stage with unlimited rounds never stops without stop_when_no_moves=1 or a time budget",
        ));
    }
    let pb = Problem::new(p, grid.index(), grid.width(), grid.height(), grid.centers())?;
    let sp = ScheduleParams { stages, offsets, window, time_budget: tb, threads, tol_rel, skip_clean, solver };
    let (flat, finished) = kernels::run_schedule(&pb, &mut occ, pos, &sp)?;
    let trace = flat
        .chunks(kernels::TRACE_COLS)
        .map(|r| {
            let mut a = [0.0; 11];
            a.copy_from_slice(r);
            a
        })
        .collect();
    Ok((trace, finished))
}

/// Options of [`assign`].
#[derive(Clone, Debug)]
pub struct Options {
    /// Bundle of `window` / `schedule` / `ratio`; explicit arguments override it.
    pub preset: Preset,
    /// How points are mapped into the grid frame.
    pub normalize: Normalize,
    /// Starting assignment.
    pub init: Init,
    pub seed: u64,
    /// Window side in subgrid cells, 1 to 32 (8 means at most 64 cells per window).
    pub window: Option<usize>,
    pub schedule: Option<Schedule>,
    pub ratio: Option<f64>,
    pub start_stride: Option<usize>,
    pub rounds_per_stride: i32,
    pub final_rounds: Option<i32>,
    pub offsets: Option<Vec<[i32; 2]>>,
    /// Wall-clock budget in seconds for the whole call, including normalization and the start.
    /// The best assignment so far is returned when it expires; `0` returns the start itself.
    pub time_budget: Option<f64>,
    /// Worker threads (0 = all, or `$OMP_NUM_THREADS`).  Results do not depend on the thread count.
    pub threads: usize,
    pub skip_clean: bool,
    pub tol_rel: f64,
    /// Keep a copy of the assignment after every stage.
    pub snapshots: bool,
    pub solver: Solver,
    /// After ShuffleSnap, solve exactly (see [`exact::solve_certified`]) and fill in the bound.
    pub exact: bool,
    pub exact_time_limit: Option<f64>,
    /// Where to solve.  The GPU has windows of 5, 8, 12 and 16 cells; `time_budget`, `snapshots`,
    /// `tol_rel` and solvers other than the geometric one need the CPU.  On the GPU the trace stays
    /// empty, and with `exact` the exact phase still runs on the CPU.
    pub device: Device,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            preset: Preset::Balanced,
            normalize: Normalize::Bbox,
            init: Init::Random,
            seed: 0,
            window: None,
            schedule: None,
            ratio: None,
            start_stride: None,
            rounds_per_stride: 1,
            final_rounds: None,
            offsets: None,
            time_budget: None,
            threads: 0,
            skip_clean: true,
            tol_rel: 1e-12,
            snapshots: false,
            solver: Solver::Geometric,
            exact: false,
            exact_time_limit: None,
            device: Device::Auto,
        }
    }
}

/// Seconds spent in each part of [`assign`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub normalize_s: f64,
    pub init_s: f64,
    pub solve_s: f64,
    pub exact_s: f64,
    pub total_s: f64,
}

/// Outcome of [`assign`].
///
/// `cell[i]` is the id of the cell given to point `i`; [`AssignResult::xy`] gives its lattice
/// column/row.  `cost` is the total squared displacement in grid units between the normalized
/// `points` and their cell centers.
///
/// With `exact`, `lower_bound` is a proven lower bound on the optimal cost, `gap = cost -
/// lower_bound`, and `certified` says whether the gap is within the solver's tolerance (i.e. `cell`
/// is optimal).  Otherwise all three are `None`.
#[derive(Clone, Debug)]
pub struct AssignResult {
    pub cell: Vec<i32>,
    pub grid: Grid,
    /// The normalized points, `(n, 2)` row-major.
    pub points: Vec<f64>,
    pub cost: f64,
    pub finished: bool,
    pub trace: Vec<TraceRow>,
    pub timings: Timings,
    /// The stage table that was run.
    pub stages: Vec<[i32; 4]>,
    pub window: usize,
    pub snapshots: Vec<(String, Vec<i32>)>,
    pub lower_bound: Option<f64>,
    pub gap: Option<f64>,
    pub certified: Option<bool>,
    /// Where it was solved: [`Device::Gpu`] or [`Device::Cpu`].
    pub device: Device,
    /// On the GPU: its name, the phases run and the windows solved.
    pub gpu: Option<GpuRun>,
    /// Why the GPU was not used although it was asked for with [`Device::Auto`] and the options
    /// allowed it (it failed or ran out of memory); `None` otherwise.
    pub fallback: Option<String>,
    /// With `exact`: the cost before the exact phase, the exact solver's tolerance and its rounds.
    pub exact_info: Option<ExactInfo>,
}

/// What the exact phase of [`assign`] did.
#[derive(Clone, Debug)]
pub struct ExactInfo {
    pub shufflesnap_cost: f64,
    pub tolerance: f64,
    pub rounds: Vec<exact::RoundStats>,
}

/// What [`assign`] did on the GPU.
#[derive(Clone, Debug)]
pub struct GpuRun {
    pub name: String,
    pub phases: usize,
    pub windows_solved: i64,
}

impl AssignResult {
    /// Lattice column and row of every point's cell, `(n, 2)` row-major.
    pub fn xy(&self) -> Vec<i32> {
        self.grid.xy(&self.cell)
    }
    pub fn mean_sq_displacement(&self) -> f64 {
        self.cost / self.cell.len().max(1) as f64
    }
}

/// Assign every point to its own grid cell, minimizing total squared displacement.
///
/// `points` is `(n, 2)` row-major (for example a UMAP embedding).  `grid` defaults to a near-square
/// grid with exactly `n` cells; with more cells than points the solver also chooses which cells stay
/// empty.
pub fn assign(points: &[f64], grid: Option<&Grid>, opts: &Options) -> Result<AssignResult> {
    let t_start = Instant::now();
    let time_budget = check_budget(opts.time_budget)?;
    let exact_time_limit = check_budget(opts.exact_time_limit)?;
    let window = opts.window.unwrap_or(opts.preset.window());
    let schedule = opts.schedule.clone().unwrap_or(Schedule::Geometric);
    let ratio = opts.ratio.unwrap_or(opts.preset.ratio());
    if !points.len().is_multiple_of(2) {
        return Err(Error::invalid("points must have shape (n, 2)"));
    }
    let n = points.len() / 2;
    let owned;
    let grid = match grid {
        Some(g) => g,
        None => {
            owned = Grid::for_count(n.max(1), 1.0, Partial::Center, (1.0, 1.0))?;
            &owned
        }
    };
    if n > grid.n_cells() {
        return Err(Error::invalid(format!("{n} points do not fit into {} cells", grid.n_cells())));
    }
    let stages = build_schedule(
        grid.width(), grid.height(), window, &schedule, opts.start_stride, opts.rounds_per_stride, opts.final_rounds,
        ratio,
    )?;
    let since = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64();
    let offsets = opts.offsets.as_deref();
    let mut use_gpu = false;
    if opts.device != Device::Cpu {
        match gpu_unsupported(n, window, time_budget, opts.snapshots, opts.solver, opts.tol_rel, &stages) {
            Some(why) if opts.device == Device::Gpu => {
                return Err(Error::invalid(format!("not available on the GPU: {why}")));
            }
            Some(_) => {}
            None => match crate::device::device_info() {
                Ok(_) => use_gpu = true,
                Err(e) if opts.device == Device::Gpu => return Err(e),
                Err(_) => {}
            },
        }
    }
    let mut fallback = None;
    let mut gpu = None;
    let mut snaps: Vec<(String, Vec<i32>)> = Vec::new();
    let mut trace: Vec<TraceRow> = Vec::new();
    let mut finished = true;
    let mut cost = f64::NAN;
    // normalization, the random start and the cost are computed in the engine
    let (mut t_norm, mut t_init) = (t_start, t_start);
    let mut pos = Vec::new();
    if use_gpu {
        let start = match &opts.init {
            Init::Random => None,
            init => {
                let pn = normalize_points(points, grid, opts.normalize)?;
                t_norm = Instant::now();
                Some(initial_assignment(&pn, grid, init, opts.seed)?)
            }
        };
        t_init = Instant::now();
        match solve_gpu(points, grid, opts.normalize, start.as_deref(), opts.seed, window, &stages, offsets, opts.skip_clean) {
            Ok((r, name)) => {
                gpu = Some(GpuRun { name, phases: r.phases, windows_solved: r.solved });
                pos = r.cell;
                cost = r.cost;
                finished = r.finished;
            }
            Err(e @ (Error::Unavailable(_) | Error::OutOfMemory(_))) if opts.device == Device::Auto => {
                fallback = Some(e.to_string())
            }
            Err(e) => return Err(e),
        }
    }
    let pn = normalize_points(points, grid, opts.normalize)?;
    if gpu.is_none() {
        t_norm = Instant::now();
        pos = initial_assignment(&pn, grid, &opts.init, opts.seed)?;
        t_init = Instant::now();
        let remaining = time_budget.map(|b| (b - since(t_start, t_init)).max(0.0));
        (trace, finished) = run_cpu(&pn, grid, &mut pos, &stages, window, offsets, remaining, opts, t_init, &mut snaps)?;
    }
    let t_ss = Instant::now();
    for r in trace.iter_mut() {
        r[0] += since(t_start, t_init);
    }
    if gpu.is_none() || opts.exact {
        cost = kernels::assignment_cost(&pn, grid.centers(), &pos, opts.threads);
    }
    let (mut lower_bound, mut gap, mut certified) = (None, None, None);
    let mut exact_info = None;
    if opts.exact {
        let eo = ExactOptions { threads: opts.threads, time_limit: exact_time_limit, ..Default::default() };
        let ex = exact::solve_certified(&pn, grid, &pos, &eo)?;
        exact_info = Some(ExactInfo { shufflesnap_cost: cost, tolerance: ex.tolerance, rounds: ex.rounds.clone() });
        if ex.cost <= cost {
            // guard against rounding ever making it worse
            pos = ex.cell;
            cost = ex.cost;
        }
        lower_bound = Some(ex.lower_bound);
        gap = Some(cost - ex.lower_bound);
        certified = Some(cost - ex.lower_bound <= ex.tolerance);
    }
    let t_end = Instant::now();
    Ok(AssignResult {
        cell: pos,
        grid: grid.clone(),
        points: pn,
        cost,
        finished,
        trace,
        timings: Timings {
            normalize_s: since(t_start, t_norm),
            init_s: since(t_norm, t_init),
            solve_s: since(t_init, t_ss),
            exact_s: since(t_ss, t_end),
            total_s: since(t_start, t_end),
        },
        stages,
        window,
        snapshots: snaps,
        lower_bound,
        gap,
        certified,
        device: if gpu.is_some() { Device::Gpu } else { Device::Cpu },
        gpu,
        fallback,
        exact_info,
    })
}

/// The schedule on the CPU, stage by stage if snapshots are asked for.
#[allow(clippy::too_many_arguments)]
fn run_cpu(
    pn: &[f64], grid: &Grid, pos: &mut [i32], stages: &[[i32; 4]], window: usize, offsets: Option<&[[i32; 2]]>,
    remaining: Option<f64>, opts: &Options, t_init: Instant, snaps: &mut Vec<(String, Vec<i32>)>,
) -> Result<(Vec<TraceRow>, bool)> {
    let since = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64();
    if !opts.snapshots {
        return run_schedule(
            pn, grid, pos, stages, window, offsets, remaining, opts.threads, opts.tol_rel, opts.skip_clean, opts.solver,
        );
    }
    let (mut trace, mut finished) = (Vec::new(), true);
    snaps.push(("start".into(), pos.to_vec()));
    for (si, st) in stages.iter().enumerate() {
        let t_stage = Instant::now();
        let budget = remaining.map(|r| (r - since(t_init, t_stage)).max(0.0));
        if budget.is_some_and(|b| b <= 0.0) {
            finished = false;
            break;
        }
        let (mut tr, fin) = run_schedule(
            pn, grid, pos, std::slice::from_ref(st), window, offsets, budget, opts.threads, opts.tol_rel,
            opts.skip_clean, opts.solver,
        )?;
        if si != 0 {
            tr.remove(0);
        }
        for r in tr.iter_mut() {
            r[0] += since(t_init, t_stage);
            if r[2] >= 0.0 {
                r[2] = si as f64;
            }
        }
        trace.extend(tr);
        snaps.push((format!("stage{si}:s={}x{}", st[0], st[1]), pos.to_vec()));
        if !fin {
            finished = false;
            break;
        }
    }
    Ok((trace, finished))
}

/// Why these options need the CPU, or `None`.
fn gpu_unsupported(
    n: usize, window: usize, time_budget: Option<f64>, snapshots: bool, solver: Solver, tol_rel: f64, stages: &[[i32; 4]],
) -> Option<String> {
    if n == 0 {
        return Some("no points".into());
    }
    if ![5, 8, 12, 16].contains(&window) {
        return Some(format!("window={window} (the GPU has 5, 8, 12 and 16)"));
    }
    if time_budget.is_some() {
        return Some("time_budget".into());
    }
    if snapshots {
        return Some("snapshots".into());
    }
    if solver != Solver::Geometric {
        return Some(format!("solver={solver:?}"));
    }
    if tol_rel != 1e-12 {
        return Some("tol_rel".into());
    }
    if stages.is_empty() || stages.iter().any(|s| s[0] < 1 || s[1] < 1 || (s[2] < 0 && s[3] == 0)) {
        return Some("this schedule".into());
    }
    None
}

/// ShuffleSnap on the process-wide GPU; `points` in their own coordinates (they are normalized in
/// the engine) and `start` the starting cells, or `None` for a random start drawn on the GPU (another
/// permutation than the CPU's for the same seed).  Returns the result and the GPU's name.
#[allow(clippy::too_many_arguments)]
fn solve_gpu(
    points: &[f64], grid: &Grid, normalize: Normalize, start: Option<&[i32]>, seed: u64, window: usize,
    stages: &[[i32; 4]], offsets: Option<&[[i32; 2]]>, skip_clean: bool,
) -> Result<(GpuResult, String)> {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        use crate::gpu::{GpuProblem, Points};
        // more flags are kept in the last column by the engine
        let stages: Vec<[i32; 4]> = stages.iter().map(|s| [s[0], s[1], s[2], (s[3] != 0) as i32]).collect();
        let default = default_offsets(window);
        let offs = offsets.unwrap_or(&default);
        let (w, h) = (grid.width(), grid.height());
        let masked = grid.n_cells() != w * h;
        let (mut c0, mut r0, mut c1, mut r1) = (usize::MAX, usize::MAX, 0, 0);
        if masked {
            for (p, _) in grid.mask().iter().enumerate().filter(|m| *m.1) {
                let (x, y) = (p % w, p / w);
                (c0, r0, c1, r1) = (c0.min(x), r0.min(y), c1.max(x), r1.max(y));
            }
        } else {
            (c0, r0, c1, r1) = (0, 0, w - 1, h - 1);
        }
        let pb = GpuProblem {
            points: Points::F64(points),
            width: w,
            height: h,
            rank: masked.then(|| grid.index()),
            cells: grid.n_cells(),
            pitch: grid.pitch(),
            cell_box: [c0 as f64, r0 as f64, c1 as f64, r1 as f64],
            normalize: match normalize {
                Normalize::None => 0,
                Normalize::Bbox => 1,
                Normalize::Fit => 2,
            },
            init: start,
            seed,
            window,
            stages: &stages,
            offsets: offs,
            skip_clean: skip_clean && offs == &default[..],
            start_kind: 2,
            count_steps: false,
            phase_times: false,
        };
        crate::device::with_gpu(|g| Ok((g.solve(&pb)?, g.info().name.clone())))
    }
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    {
        let _ = (points, grid, normalize, start, seed, window, stages, offsets, skip_clean);
        Err(Error::Unavailable("no usable GPU: this build has no GPU engine".into()))
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::gpu::GpuResult;
/// Stand-in for the GPU engine's result in builds without it.
#[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
struct GpuResult {
    cell: Vec<i32>,
    cost: f64,
    finished: bool,
    phases: usize,
    solved: i64,
}
