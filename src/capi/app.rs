//! C API of the library level: grids, schedules, normalization, starts, `assign`, the certified
//! exact solver, metrics, the reference solver, the NumPy-compatible generator and the device.
//!
//! Enumerations are `int32_t` codes:
//! - preset: 0 fast, 1 balanced, 2 quality
//! - normalize: 0 bbox, 1 fit, 2 none
//! - init: 0 random, 1 bisect, 2 rowsort, 3 explicit
//! - schedule: 0 geometric, 1 halving, 2 flat, 3 custom
//! - partial: 0 center, 1 start, 2 free
//! - solver: 0 Hungarian, 1 Jonker-Volgenant, 2 greedy Hungarian, 3 auction, 4 geometric
//! - device: 0 auto, 1 gpu, 2 cpu
//!
//! Optional numbers are NaN (floating point) or negative (integers) when absent.

use super::{put_f64, put_i32, set_error, sl, slm, solver, status, SsVecF64, SsVecI32};
use crate::device::Device;
use crate::exact::{ExactOptions, ExactResult};
use crate::grid::{Grid, Partial};
use crate::init::Init;
use crate::normalize::Normalize;
use crate::schedule::{Preset, Schedule};
use crate::{AssignResult, Error, Options, Result};
use std::ffi::{CString, c_char};

fn null(what: &str) -> Error {
    Error::invalid(format!("{what} is a null pointer"))
}

fn preset(id: i32) -> Result<Preset> {
    Ok(match id {
        0 => Preset::Fast,
        1 => Preset::Balanced,
        2 => Preset::Quality,
        _ => return Err(Error::invalid("unknown preset")),
    })
}

fn normalize(id: i32) -> Result<Normalize> {
    Ok(match id {
        0 => Normalize::Bbox,
        1 => Normalize::Fit,
        2 => Normalize::None,
        _ => return Err(Error::invalid("unknown normalization")),
    })
}

fn device(id: i32) -> Result<Device> {
    Ok(match id {
        0 => Device::Auto,
        1 => Device::Gpu,
        2 => Device::Cpu,
        _ => return Err(Error::invalid("unknown device")),
    })
}

fn device_id(d: Device) -> i32 {
    match d {
        Device::Auto => 0,
        Device::Gpu => 1,
        Device::Cpu => 2,
    }
}

fn opt_f64(x: f64) -> Option<f64> {
    (!x.is_nan()).then_some(x)
}

fn rows<const K: usize>(p: *const i32, n: usize) -> Vec<[i32; K]> {
    unsafe { sl(p, K * n) }.chunks(K).map(|r| std::array::from_fn(|i| r[i])).collect()
}

/// Writes a string into a caller's buffer of `len` bytes (cut short and always terminated).
fn put_str(s: &str, out: *mut c_char, len: usize) {
    if out.is_null() || len == 0 {
        return;
    }
    let b = s.as_bytes();
    let k = b.len().min(len - 1);
    let dst = unsafe { slm(out as *mut u8, len) };
    dst[..k].copy_from_slice(&b[..k]);
    dst[k] = 0;
}

// ---- grids ---------------------------------------------------------------------------------

/// Opaque set of usable cells.
pub struct SsGrid(Grid);

fn grid<'a>(g: *const SsGrid) -> Result<&'a Grid> {
    unsafe { g.as_ref() }.map(|g| &g.0).ok_or_else(|| null("grid"))
}

fn put_grid(out: *mut *mut SsGrid, g: Grid) -> Result<()> {
    if out.is_null() {
        return Err(null("out"));
    }
    unsafe { *out = Box::into_raw(Box::new(SsGrid(g))) };
    Ok(())
}

/// A grid from a row-major `(h, w)` mask (non-zero = usable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_new(mask: *const u8, w: usize, h: usize, pitch_x: f64, pitch_y: f64, out: *mut *mut SsGrid) -> i32 {
    status((|| {
        let m = unsafe { sl(mask, w * h) }.iter().map(|&b| b != 0).collect();
        put_grid(out, Grid::new(m, w, h, (pitch_x, pitch_y))?)
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_rectangle(w: usize, h: usize, pitch_x: f64, pitch_y: f64, out: *mut *mut SsGrid) -> i32 {
    status((|| put_grid(out, Grid::rectangle(w, h, (pitch_x, pitch_y))?))())
}

/// Smallest lattice with `width / height ~ aspect` holding `n` cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_for_count(
    n: usize, aspect: f64, partial: i32, pitch_x: f64, pitch_y: f64, out: *mut *mut SsGrid,
) -> i32 {
    status((|| {
        let p = match partial {
            0 => Partial::Center,
            1 => Partial::Start,
            2 => Partial::Free,
            _ => return Err(Error::invalid("partial must be 0 (center), 1 (start) or 2 (free)")),
        };
        put_grid(out, Grid::for_count(n, aspect, p, (pitch_x, pitch_y))?)
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_disk(n: usize, pitch_x: f64, pitch_y: f64, out: *mut *mut SsGrid) -> i32 {
    status((|| put_grid(out, Grid::disk(n, (pitch_x, pitch_y))?))())
}

/// A grid shaped like a grayscale image `(h0, w0, channels)` with exactly `n` cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_from_image(
    image: *const f64, h0: usize, w0: usize, channels: usize, n: usize, threshold: f64, invert: i32, pitch_x: f64,
    pitch_y: f64, out: *mut *mut SsGrid,
) -> i32 {
    status((|| {
        let img = unsafe { sl(image, h0 * w0 * channels) };
        put_grid(out, Grid::from_image(img, h0, w0, channels, n, threshold, invert != 0, (pitch_x, pitch_y))?)
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_free(g: *mut SsGrid) {
    if !g.is_null() {
        drop(unsafe { Box::from_raw(g) });
    }
}

/// Width, height, usable cells and pitch; any pointer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_shape(g: *const SsGrid, w: *mut usize, h: *mut usize, n_cells: *mut usize, pitch: *mut f64) -> i32 {
    status((|| {
        let g = grid(g)?;
        unsafe {
            if !w.is_null() {
                *w = g.width();
            }
            if !h.is_null() {
                *h = g.height();
            }
            if !n_cells.is_null() {
                *n_cells = g.n_cells();
            }
            if !pitch.is_null() {
                slm(pitch, 2).copy_from_slice(&[g.pitch().0, g.pitch().1]);
            }
        }
        Ok(())
    })())
}

/// The mask into `out` (`w * h` bytes, 1 = usable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_mask(g: *const SsGrid, out: *mut u8) -> i32 {
    status((|| {
        let g = grid(g)?;
        for (o, &b) in unsafe { slm(out, g.width() * g.height()) }.iter_mut().zip(g.mask()) {
            *o = b as u8;
        }
        Ok(())
    })())
}

/// Cell id of every lattice position (`w * h`, -1 where unusable); valid while the grid lives.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_index(g: *const SsGrid) -> *const i32 {
    grid(g).map_or(std::ptr::null(), |g| g.index().as_ptr())
}

/// Column and row of every cell (`n_cells * 2`); valid while the grid lives.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_lattice(g: *const SsGrid) -> *const i32 {
    grid(g).map_or(std::ptr::null(), |g| g.lattice().as_ptr())
}

/// Coordinates of every cell (`n_cells * 2`); valid while the grid lives.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_centers(g: *const SsGrid) -> *const f64 {
    grid(g).map_or(std::ptr::null(), |g| g.centers().as_ptr())
}

/// Column and row of `k` cells into `out` (`2 k`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_xy(g: *const SsGrid, cell: *const i32, k: usize, out: *mut i32) -> i32 {
    status((|| {
        let g = grid(g)?;
        let c = unsafe { sl(cell, k) };
        if c.iter().any(|&c| c < 0 || c as usize >= g.n_cells()) {
            return Err(Error::invalid("cell out of range"));
        }
        unsafe { slm(out, 2 * k) }.copy_from_slice(&g.xy(c));
        Ok(())
    })())
}

// ---- schedule, normalization, start --------------------------------------------------------

/// Window side and stride ratio of a preset.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_preset(id: i32, window: *mut usize, ratio: *mut f64) -> i32 {
    status((|| {
        let p = preset(id)?;
        unsafe {
            if !window.is_null() {
                *window = p.window();
            }
            if !ratio.is_null() {
                *ratio = p.ratio();
            }
        }
        Ok(())
    })())
}

/// The stage table, rows of 4: `(sx, sy, max_rounds, stop_when_no_moves)`.  `stages` and
/// `n_stages` are the rows of a custom schedule.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_build_schedule(
    w: usize, h: usize, window: usize, schedule: i32, stages: *const i32, n_stages: usize, start_stride: i64,
    rounds_per_stride: i32, final_rounds: i32, ratio: f64, out: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let s = schedule_of(schedule, stages, n_stages)?;
        let ss = (start_stride > 0).then_some(start_stride as usize);
        let fin = (final_rounds >= 0).then_some(final_rounds);
        let t = crate::build_schedule(w, h, window, &s, ss, rounds_per_stride, fin, ratio)?;
        put_i32(out, t.concat());
        Ok(())
    })())
}

fn schedule_of(id: i32, stages: *const i32, n: usize) -> Result<Schedule> {
    Ok(match id {
        0 => Schedule::Geometric,
        1 => Schedule::Halving,
        2 => Schedule::Flat,
        3 => Schedule::Custom(rows::<4>(stages, n)),
        _ => return Err(Error::invalid("unknown schedule")),
    })
}

/// The tilings of one round: rows of 2.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_default_offsets(window: usize, out: *mut *mut SsVecI32) -> i32 {
    put_i32(out, crate::default_offsets(window).concat());
    0
}

/// The points `(n, 2)` in the grid frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_normalize_points(p: *const f64, n: usize, g: *const SsGrid, mode: i32, out: *mut *mut SsVecF64) -> i32 {
    status((|| {
        put_f64(out, crate::normalize_points(unsafe { sl(p, 2 * n) }, grid(g)?, normalize(mode)?)?);
        Ok(())
    })())
}

/// The starting cell of every normalized point; `cells` (n) for `init` 3 (explicit).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_initial_assignment(
    p: *const f64, n: usize, g: *const SsGrid, init: i32, cells: *const i32, seed: u64, out: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let i = init_of(init, cells, n)?;
        put_i32(out, crate::initial_assignment(unsafe { sl(p, 2 * n) }, grid(g)?, &i, seed)?);
        Ok(())
    })())
}

fn init_of(id: i32, cells: *const i32, n: usize) -> Result<Init> {
    Ok(match id {
        0 => Init::Random,
        1 => Init::Bisect,
        2 => Init::Rowsort,
        3 if cells.is_null() => return Err(null("cells")),
        3 => Init::Explicit(unsafe { sl(cells, n) }.to_vec()),
        _ => return Err(Error::invalid("unknown start")),
    })
}

/// The schedule in place on `pos` (the cell of every normalized point); `trace` receives rows of
/// 11 doubles.  `offsets` null: the default ones.  `time_budget` NaN: none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_run_schedule(
    p: *const f64, n: usize, g: *const SsGrid, pos: *mut i32, stages: *const i32, n_stages: usize, window: usize,
    offsets: *const i32, n_offsets: usize, time_budget: f64, threads: usize, tol_rel: f64, skip_clean: i32,
    solver_id: i32, trace: *mut *mut SsVecF64, finished: *mut i32,
) -> i32 {
    status((|| {
        let st = rows::<4>(stages, n_stages);
        let of = (!offsets.is_null()).then(|| rows::<2>(offsets, n_offsets));
        let (tr, fin) = crate::run_schedule(
            unsafe { sl(p, 2 * n) }, grid(g)?, unsafe { slm(pos, n) }, &st, window, of.as_deref(), opt_f64(time_budget),
            threads, tol_rel, skip_clean != 0, solver(solver_id)?,
        )?;
        put_f64(trace, tr.concat());
        if !finished.is_null() {
            unsafe { *finished = fin as i32 };
        }
        Ok(())
    })())
}

// ---- assign --------------------------------------------------------------------------------

/// Options of `ss_assign`; `ss_options_default` fills in the defaults.
#[repr(C)]
pub struct SsOptions {
    pub preset: i32,
    pub normalize: i32,
    pub init: i32,
    /// `n` starting cells for `init` 3.
    pub init_cells: *const i32,
    pub seed: u64,
    /// 0: the preset's.
    pub window: i32,
    pub schedule: i32,
    /// Rows of 4 for `schedule` 3.
    pub stages: *const i32,
    pub n_stages: usize,
    /// NaN: the preset's.
    pub ratio: f64,
    /// < 1: none.
    pub start_stride: i32,
    pub rounds_per_stride: i32,
    /// < 0: until a round moves nothing.
    pub final_rounds: i32,
    /// Rows of 2; null: the default tilings.
    pub offsets: *const i32,
    pub n_offsets: usize,
    /// NaN: none.
    pub time_budget: f64,
    pub threads: i32,
    pub skip_clean: i32,
    pub tol_rel: f64,
    pub snapshots: i32,
    pub solver: i32,
    pub exact: i32,
    /// NaN: none.
    pub exact_time_limit: f64,
    pub device: i32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_options_default(o: *mut SsOptions) {
    let d = Options::default();
    if let Some(o) = unsafe { o.as_mut() } {
        *o = SsOptions {
            preset: 1,
            normalize: 0,
            init: 0,
            init_cells: std::ptr::null(),
            seed: d.seed,
            window: 0,
            schedule: 0,
            stages: std::ptr::null(),
            n_stages: 0,
            ratio: f64::NAN,
            start_stride: 0,
            rounds_per_stride: d.rounds_per_stride,
            final_rounds: -1,
            offsets: std::ptr::null(),
            n_offsets: 0,
            time_budget: f64::NAN,
            threads: 0,
            skip_clean: d.skip_clean as i32,
            tol_rel: d.tol_rel,
            snapshots: 0,
            solver: 4,
            exact: 0,
            exact_time_limit: f64::NAN,
            device: device_id(d.device),
        };
    }
}

fn options(o: &SsOptions, n: usize) -> Result<Options> {
    Ok(Options {
        preset: preset(o.preset)?,
        normalize: normalize(o.normalize)?,
        init: init_of(o.init, o.init_cells, n)?,
        seed: o.seed,
        window: (o.window > 0).then_some(o.window as usize),
        schedule: Some(schedule_of(o.schedule, o.stages, o.n_stages)?),
        ratio: opt_f64(o.ratio),
        start_stride: (o.start_stride > 0).then_some(o.start_stride as usize),
        rounds_per_stride: o.rounds_per_stride,
        final_rounds: (o.final_rounds >= 0).then_some(o.final_rounds),
        offsets: (!o.offsets.is_null()).then(|| rows::<2>(o.offsets, o.n_offsets)),
        time_budget: opt_f64(o.time_budget),
        threads: o.threads.max(0) as usize,
        skip_clean: o.skip_clean != 0,
        tol_rel: o.tol_rel,
        snapshots: o.snapshots != 0,
        solver: solver(o.solver)?,
        exact: o.exact != 0,
        exact_time_limit: opt_f64(o.exact_time_limit),
        device: device(o.device)?,
    })
}

/// Outcome of `ss_assign`.
pub struct SsResult {
    r: AssignResult,
    stages: Vec<i32>,
    trace: Vec<f64>,
    names: Vec<CString>,
    gpu_name: CString,
    fallback: CString,
    steps: Vec<CString>,
}

/// Assigns every point `(n, 2)` to its own cell of `grid` (null: a near-square grid of exactly
/// `n` cells).  `options` null: the defaults.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_assign(
    p: *const f64, n: usize, g: *const SsGrid, opts: *const SsOptions, out: *mut *mut SsResult,
) -> i32 {
    status((|| {
        if out.is_null() {
            return Err(null("out"));
        }
        let o = match unsafe { opts.as_ref() } {
            Some(o) => options(o, n)?,
            None => Options::default(),
        };
        let g = if g.is_null() { None } else { Some(grid(g)?) };
        let r = crate::assign(unsafe { sl(p, 2 * n) }, g, &o)?;
        let cs = |s: &str| CString::new(s.replace('\0', " ")).unwrap_or_default();
        let res = SsResult {
            stages: r.stages.concat(),
            trace: r.trace.concat(),
            names: r.snapshots.iter().map(|s| cs(&s.0)).collect(),
            gpu_name: cs(r.gpu.as_ref().map_or("", |g| &g.name)),
            fallback: cs(r.fallback.as_deref().unwrap_or("")),
            steps: r.exact_info.iter().flat_map(|e| e.rounds.iter().map(|s| cs(s.step))).collect(),
            r,
        };
        unsafe { *out = Box::into_raw(Box::new(res)) };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_free(r: *mut SsResult) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

fn res<'a>(r: *const SsResult) -> Option<&'a SsResult> {
    unsafe { r.as_ref() }
}

fn put_len(len: *mut usize, n: usize) {
    if !len.is_null() {
        unsafe { *len = n };
    }
}

/// The cell of every point (`*n` entries); valid while the result lives.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_cell(r: *const SsResult, n: *mut usize) -> *const i32 {
    res(r).map_or(std::ptr::null(), |r| {
        put_len(n, r.r.cell.len());
        r.r.cell.as_ptr()
    })
}

/// The normalized points (`*n` rows of 2).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_points(r: *const SsResult, n: *mut usize) -> *const f64 {
    res(r).map_or(std::ptr::null(), |r| {
        put_len(n, r.r.points.len() / 2);
        r.r.points.as_ptr()
    })
}

/// The grid the points were assigned to (a new handle).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_grid(r: *const SsResult, out: *mut *mut SsGrid) -> i32 {
    status((|| put_grid(out, res(r).ok_or_else(|| null("result"))?.r.grid.clone()))())
}

/// Cost, whether the schedule finished, the window, and where it ran (device code 1 or 2); any
/// pointer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_summary(
    r: *const SsResult, cost: *mut f64, finished: *mut i32, window: *mut usize, device: *mut i32,
) -> i32 {
    status((|| {
        let r = &res(r).ok_or_else(|| null("result"))?.r;
        unsafe {
            if !cost.is_null() {
                *cost = r.cost;
            }
            if !finished.is_null() {
                *finished = r.finished as i32;
            }
            if !window.is_null() {
                *window = r.window;
            }
            if !device.is_null() {
                *device = device_id(r.device);
            }
        }
        Ok(())
    })())
}

/// Seconds: normalize, init, solve, exact, total.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_timings(r: *const SsResult, out: *mut f64) -> i32 {
    status((|| {
        let t = res(r).ok_or_else(|| null("result"))?.r.timings;
        unsafe { slm(out, 5) }.copy_from_slice(&[t.normalize_s, t.init_s, t.solve_s, t.exact_s, t.total_s]);
        Ok(())
    })())
}

/// The trace, `*rows` rows of 11 (see the Rust `TRACE_COLUMNS`); empty on the GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_trace(r: *const SsResult, rows: *mut usize) -> *const f64 {
    res(r).map_or(std::ptr::null(), |r| {
        put_len(rows, r.trace.len() / 11);
        r.trace.as_ptr()
    })
}

/// The stage table that was run, `*rows` rows of 4.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_stages(r: *const SsResult, rows: *mut usize) -> *const i32 {
    res(r).map_or(std::ptr::null(), |r| {
        put_len(rows, r.stages.len() / 4);
        r.stages.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_n_snapshots(r: *const SsResult) -> usize {
    res(r).map_or(0, |r| r.names.len())
}

/// Name and cells (`*n` entries) of snapshot `i`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_snapshot(r: *const SsResult, i: usize, name: *mut *const c_char, n: *mut usize) -> *const i32 {
    match res(r) {
        Some(r) if i < r.names.len() => {
            if !name.is_null() {
                unsafe { *name = r.names[i].as_ptr() };
            }
            put_len(n, r.r.snapshots[i].1.len());
            r.r.snapshots[i].1.as_ptr()
        }
        _ => std::ptr::null(),
    }
}

/// With `exact`: lower bound, gap and whether the result is certified optimal.  Returns 1 if the
/// exact phase did not run (the outputs are then left alone).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_bound(r: *const SsResult, lower_bound: *mut f64, gap: *mut f64, certified: *mut i32) -> i32 {
    let Some(r) = res(r) else { return set_error(&null("result")) };
    let (Some(lb), Some(g), Some(c)) = (r.r.lower_bound, r.r.gap, r.r.certified) else { return 1 };
    unsafe {
        if !lower_bound.is_null() {
            *lower_bound = lb;
        }
        if !gap.is_null() {
            *gap = g;
        }
        if !certified.is_null() {
            *certified = c as i32;
        }
    }
    0
}

/// On the GPU: its name (empty otherwise), the phases run and the windows solved.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_gpu(r: *const SsResult, phases: *mut i64, windows_solved: *mut i64) -> *const c_char {
    res(r).map_or(std::ptr::null(), |r| {
        if let Some(g) = &r.r.gpu {
            unsafe {
                if !phases.is_null() {
                    *phases = g.phases as i64;
                }
                if !windows_solved.is_null() {
                    *windows_solved = g.windows_solved;
                }
            }
        }
        r.gpu_name.as_ptr()
    })
}

/// Why the GPU was not used under device 0 (auto) although the options allowed it; empty if it was
/// used or not asked for.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_fallback(r: *const SsResult) -> *const c_char {
    res(r).map_or(std::ptr::null(), |r| r.fallback.as_ptr())
}

/// With `exact`: the cost before the exact phase, the exact solver's tolerance and its rounds.
/// Returns 1 if the exact phase did not run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_exact_info(
    r: *const SsResult, shufflesnap_cost: *mut f64, tolerance: *mut f64, n_rounds: *mut usize,
) -> i32 {
    let Some(r) = res(r) else { return set_error(&null("result")) };
    let Some(e) = &r.r.exact_info else { return 1 };
    unsafe {
        if !shufflesnap_cost.is_null() {
            *shufflesnap_cost = e.shufflesnap_cost;
        }
        if !tolerance.is_null() {
            *tolerance = e.tolerance;
        }
    }
    put_len(n_rounds, e.rounds.len());
    0
}

/// Round `i` of the exact phase of `ss_assign`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_result_exact_round(r: *const SsResult, i: usize, out: *mut SsRoundStats) -> i32 {
    status((|| {
        let r = res(r).ok_or_else(|| null("result"))?;
        let e = r.r.exact_info.as_ref().ok_or_else(|| Error::invalid("no exact phase"))?;
        let s = e.rounds.get(i).ok_or_else(|| Error::invalid("no such round"))?;
        *unsafe { out.as_mut() }.ok_or_else(|| null("out"))? = round_stats(s, &r.steps[i]);
        Ok(())
    })())
}

fn round_stats(s: &crate::exact::RoundStats, step: &CString) -> SsRoundStats {
    SsRoundStats {
        round: s.round,
        step: step.as_ptr(),
        edges: s.edges,
        cost: s.cost,
        lower_bound: s.lower_bound,
        gap: s.gap,
        violations: s.violations,
        bids: s.bids,
        paths: s.paths,
        pops: s.pops,
        priced: s.priced,
        eps: s.eps,
        t_solve: s.t_solve,
        t_bound: s.t_bound,
        t_round: s.t_round,
    }
}

// ---- the certified exact solver ------------------------------------------------------------

/// Options of `ss_solve_certified`; `ss_exact_options_default` fills in the defaults.
#[repr(C)]
pub struct SsExactOptions {
    pub k: usize,
    pub radius: i32,
    pub max_viol: usize,
    pub max_rounds: usize,
    pub rel_gap: f64,
    pub threads: usize,
    pub block: usize,
    pub verbose: i32,
    /// NaN: none.
    pub time_limit: f64,
    pub expand: i32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_exact_options_default(o: *mut SsExactOptions) {
    let d = ExactOptions::default();
    if let Some(o) = unsafe { o.as_mut() } {
        *o = SsExactOptions {
            k: d.k,
            radius: d.radius,
            max_viol: d.max_viol,
            max_rounds: d.max_rounds,
            rel_gap: d.rel_gap,
            threads: d.threads,
            block: d.block,
            verbose: d.verbose as i32,
            time_limit: f64::NAN,
            expand: d.expand,
        };
    }
}

/// Statistics of one round of the exact solver.
#[repr(C)]
pub struct SsRoundStats {
    pub round: usize,
    /// "auction", "repair", ... (static)
    pub step: *const c_char,
    pub edges: i64,
    pub cost: f64,
    pub lower_bound: f64,
    pub gap: f64,
    pub violations: usize,
    pub bids: i64,
    pub paths: i64,
    pub pops: i64,
    pub priced: usize,
    pub eps: f64,
    pub t_solve: f64,
    pub t_bound: f64,
    pub t_round: f64,
}

/// Outcome of `ss_solve_certified`.
pub struct SsExactResult {
    r: ExactResult,
    steps: Vec<CString>,
}

/// The optimal assignment of the normalized points, started from `cell0`, with a lower bound.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_solve_certified(
    p: *const f64, n: usize, g: *const SsGrid, cell0: *const i32, opts: *const SsExactOptions, out: *mut *mut SsExactResult,
) -> i32 {
    status((|| {
        if out.is_null() {
            return Err(null("out"));
        }
        let o = match unsafe { opts.as_ref() } {
            Some(o) => ExactOptions {
                k: o.k,
                radius: o.radius,
                max_viol: o.max_viol,
                max_rounds: o.max_rounds,
                rel_gap: o.rel_gap,
                threads: o.threads,
                block: o.block,
                verbose: o.verbose != 0,
                time_limit: opt_f64(o.time_limit),
                expand: o.expand,
            },
            None => ExactOptions::default(),
        };
        let r = crate::exact::solve_certified(unsafe { sl(p, 2 * n) }, grid(g)?, unsafe { sl(cell0, n) }, &o)?;
        let steps = r.rounds.iter().map(|s| CString::new(s.step).unwrap_or_default()).collect();
        unsafe { *out = Box::into_raw(Box::new(SsExactResult { r, steps })) };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_exact_result_free(r: *mut SsExactResult) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

/// The cells (`*n`), and cost, lower bound, gap, tolerance and seconds into `values` (5) and
/// whether it is certified into `certified`; any output pointer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_exact_result(
    r: *const SsExactResult, n: *mut usize, values: *mut f64, certified: *mut i32, n_rounds: *mut usize,
) -> *const i32 {
    let Some(r) = (unsafe { r.as_ref() }) else { return std::ptr::null() };
    let e = &r.r;
    put_len(n, e.cell.len());
    put_len(n_rounds, e.rounds.len());
    if !values.is_null() {
        unsafe { slm(values, 5) }.copy_from_slice(&[e.cost, e.lower_bound, e.gap, e.tolerance, e.time_s]);
    }
    if !certified.is_null() {
        unsafe { *certified = e.certified as i32 };
    }
    e.cell.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_exact_result_round(r: *const SsExactResult, i: usize, out: *mut SsRoundStats) -> i32 {
    status((|| {
        let r = unsafe { r.as_ref() }.ok_or_else(|| null("result"))?;
        let s = r.r.rounds.get(i).ok_or_else(|| Error::invalid("no such round"))?;
        let o = unsafe { out.as_mut() }.ok_or_else(|| null("out"))?;
        *o = round_stats(s, &r.steps[i]);
        Ok(())
    })())
}

/// Lagrangian lower bound for the cell potentials `v` (`n_cells`) and the assignment `cell`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_lower_bound(
    p: *const f64, n: usize, g: *const SsGrid, v: *const f64, cell: *const i32, eps: f64, max_viol: usize, block: usize,
    threads: usize, lb: *mut f64, u: *mut *mut SsVecF64, arg: *mut *mut SsVecI32, viol_i: *mut *mut SsVecI32,
    viol_j: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let g = grid(g)?;
        let r = crate::exact::lower_bound(
            unsafe { sl(p, 2 * n) }, g, unsafe { sl(v, g.n_cells()) }, unsafe { sl(cell, n) }, eps, max_viol, block, threads,
        )?;
        if !lb.is_null() {
            unsafe { *lb = r.lb };
        }
        put_f64(u, r.pricing.u);
        put_i32(arg, r.pricing.arg);
        put_i32(viol_i, r.pricing.vi);
        put_i32(viol_j, r.pricing.vj);
        Ok(())
    })())
}

/// Cell potentials from the displacement field of `cell`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_displacement_potential(
    p: *const f64, n: usize, g: *const SsGrid, cell: *const i32, threads: usize, out: *mut *mut SsVecF64,
) -> i32 {
    status((|| {
        put_f64(out, crate::exact::displacement_potential(unsafe { sl(p, 2 * n) }, grid(g)?, unsafe { sl(cell, n) }, threads)?);
        Ok(())
    })())
}

/// The optimum by a dense Hungarian solve (small problems).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_solve_dense(p: *const f64, n: usize, g: *const SsGrid, out: *mut *mut SsVecI32) -> i32 {
    status((|| {
        put_i32(out, crate::exact::solve_dense(unsafe { sl(p, 2 * n) }, grid(g)?)?);
        Ok(())
    })())
}

// ---- metrics, reference, generator ---------------------------------------------------------

/// 0 if every one of the `n` points has its own usable cell.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_validate_assignment(cell: *const i32, n: usize, g: *const SsGrid) -> i32 {
    status((|| crate::metrics::validate_assignment(unsafe { sl(cell, n) }, n, grid(g)?))())
}

/// Total squared displacement of the normalized points; NaN for an invalid assignment.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_grid_assignment_cost(p: *const f64, n: usize, g: *const SsGrid, cell: *const i32) -> f64 {
    let (Ok(g), c) = (grid(g), unsafe { sl(cell, n) }) else { return f64::NAN };
    if crate::metrics::validate_assignment(c, n, g).is_err() {
        return f64::NAN;
    }
    crate::metrics::assignment_cost(unsafe { sl(p, 2 * n) }, g, c)
}

/// mean_sq, rms, mean, median, p95, p99, max into `out` (7).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_displacement_stats(p: *const f64, n: usize, g: *const SsGrid, cell: *const i32, out: *mut f64) -> i32 {
    status((|| {
        let g = grid(g)?;
        let c = unsafe { sl(cell, n) };
        crate::metrics::validate_assignment(c, n, g)?;
        let s = crate::metrics::displacement_stats(unsafe { sl(p, 2 * n) }, g, c);
        unsafe { slm(out, 7) }.copy_from_slice(&[s.mean_sq, s.rms, s.mean, s.median, s.p95, s.p99, s.max]);
        Ok(())
    })())
}

/// The serial reference implementation (for checking).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_reference_snap(
    p: *const f64, n: usize, mask: *const u8, w: usize, h: usize, window: usize, ratio: f64, start: *const i32, tol: f64,
    out: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let m: Vec<bool> = unsafe { sl(mask, w * h) }.iter().map(|&b| b != 0).collect();
        put_i32(out, crate::reference::snap(unsafe { sl(p, 2 * n) }, &m, w, h, window, ratio, unsafe { sl(start, n) }, tol)?);
        Ok(())
    })())
}

/// NumPy's `default_rng(seed)` (PCG64 seeded through SeedSequence).
pub struct SsRng(crate::rng::Pcg64);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_new(seed: u64) -> *mut SsRng {
    Box::into_raw(Box::new(SsRng(crate::rng::Pcg64::new(seed))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_free(r: *mut SsRng) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_next_u64(r: *mut SsRng) -> u64 {
    unsafe { r.as_mut() }.map_or(0, |r| r.0.next_u64())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_next_u32(r: *mut SsRng) -> u32 {
    unsafe { r.as_mut() }.map_or(0, |r| r.0.next_u32())
}

/// A uniform integer in `[0, max]` (NumPy's masked rejection).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_interval(r: *mut SsRng, max: u64) -> u64 {
    unsafe { r.as_mut() }.map_or(0, |r| r.0.interval(max))
}

/// `rng.permutation(n)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rng_permutation(r: *mut SsRng, n: usize, out: *mut *mut SsVecI32) -> i32 {
    status((|| {
        let r = unsafe { r.as_mut() }.ok_or_else(|| null("generator"))?;
        put_i32(out, r.0.permutation(n));
        Ok(())
    })())
}

// ---- device --------------------------------------------------------------------------------

/// The process-wide GPU: name, API and driver into the buffers (cut short to `len` bytes), whether
/// its reductions are subgroup operations, the largest buffer.  -4 if there is none (the message
/// says why).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_device_info(
    name: *mut c_char, backend: *mut c_char, driver: *mut c_char, len: usize, subgroups: *mut i32, max_buffer: *mut u64,
) -> i32 {
    status((|| {
        let i = crate::device_info()?;
        put_str(&i.name, name, len);
        put_str(&i.backend, backend, len);
        put_str(&i.driver, driver, len);
        unsafe {
            if !subgroups.is_null() {
                *subgroups = i.subgroups as i32;
            }
            if !max_buffer.is_null() {
                *max_buffer = i.max_buffer;
            }
        }
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub extern "C" fn ss_gpu_available() -> i32 {
    crate::gpu_available() as i32
}

/// Frees the GPU buffers kept between calls.
#[unsafe(no_mangle)]
pub extern "C" fn ss_release() {
    crate::release()
}

/// Batches of small exact assignments on the process-wide GPU.  `p`: `(batch, n, 2)`.  With
/// `window > 0` the targets are the cells of a `window x window` grid; otherwise `q` has
/// `q_sets` sets of `n` targets: 1 (shared) or `batch`.  `out`: `batch * n` targets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_solve_lap_batch(
    p: *const f32, q: *const f32, q_sets: usize, batch: usize, n: usize, window: usize, ordered: i32, out: *mut i32,
) -> i32 {
    status((|| {
        let q = (!q.is_null()).then(|| unsafe { sl(q, 2 * n * q_sets) });
        let r = crate::solve_lap_batch(unsafe { sl(p, 2 * batch * n) }, q, batch, n, window, ordered != 0)?;
        unsafe { slm(out, batch * n) }.copy_from_slice(&r);
        Ok(())
    })())
}
