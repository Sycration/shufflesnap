//! C API.  Every function returns 0 on success and a negative code on failure
//! (`-1` invalid argument, `-2` internal error, `-3` null pointer, `-4` no usable GPU or a GPU
//! failure, `-5` out of GPU memory); `ss_last_error` has the
//! message of the last failure on the calling thread.  Output vectors are opaque handles
//! (`SsVecF64`, `SsVecI32`) read with `ss_vec_*` and released with `ss_vec_*_free`.
//!
//! Arrays are row-major.  Pointers must be valid for the stated lengths during the call.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::kernels::auction::SparseAuction;
use crate::kernels::lap::Solver;
use crate::kernels::schedule::{Problem, ScheduleParams};
use crate::{Error, Result};
use std::cell::RefCell;
use std::ffi::{CString, c_char};

mod app;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
mod gpu;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn set_error(e: &Error) -> i32 {
    LAST_ERROR.with(|l| *l.borrow_mut() = CString::new(e.to_string().replace('\0', " ")).unwrap_or_default());
    match e {
        Error::Invalid(_) => -1,
        Error::Logic(_) => -2,
        Error::Unavailable(_) => -4,
        Error::OutOfMemory(_) => -5,
    }
}

pub(crate) fn status(r: Result<()>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => set_error(&e),
    }
}

/// Message of the last error on this thread; valid until the next failing call.
#[unsafe(no_mangle)]
pub extern "C" fn ss_last_error() -> *const c_char {
    LAST_ERROR.with(|l| l.borrow().as_ptr())
}

pub(crate) unsafe fn sl<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

pub(crate) unsafe fn slm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 || p.is_null() { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(p, n) } }
}

pub(crate) fn solver(id: i32) -> Result<Solver> {
    Solver::from_id(id).ok_or_else(|| Error::invalid("unknown window solver"))
}

// ---- output vectors -------------------------------------------------------------------

pub struct SsVecF64(Vec<f64>);
pub struct SsVecI32(Vec<i32>);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_f64_len(v: *const SsVecF64) -> usize {
    unsafe { v.as_ref() }.map_or(0, |v| v.0.len())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_f64_data(v: *const SsVecF64) -> *const f64 {
    unsafe { v.as_ref() }.map_or(std::ptr::null(), |v| v.0.as_ptr())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_f64_free(v: *mut SsVecF64) {
    if !v.is_null() {
        drop(unsafe { Box::from_raw(v) });
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_i32_len(v: *const SsVecI32) -> usize {
    unsafe { v.as_ref() }.map_or(0, |v| v.0.len())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_i32_data(v: *const SsVecI32) -> *const i32 {
    unsafe { v.as_ref() }.map_or(std::ptr::null(), |v| v.0.as_ptr())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_vec_i32_free(v: *mut SsVecI32) {
    if !v.is_null() {
        drop(unsafe { Box::from_raw(v) });
    }
}

pub(crate) fn put_f64(out: *mut *mut SsVecF64, v: Vec<f64>) {
    if !out.is_null() {
        unsafe { *out = Box::into_raw(Box::new(SsVecF64(v))) };
    }
}
pub(crate) fn put_i32(out: *mut *mut SsVecI32, v: Vec<i32>) {
    if !out.is_null() {
        unsafe { *out = Box::into_raw(Box::new(SsVecI32(v))) };
    }
}

// ---- kernels --------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn ss_max_threads() -> i32 {
    crate::kernels::resolve_threads(0) as i32
}

/// Runs a schedule in place on `(occ, pos)`.  `stages` has `n_stages` rows of 4 `i32`
/// (`sx, sy, max_rounds, stop_when_no_moves`), `offsets` has `n_offsets` rows of 2 `i32`.
/// A negative `time_budget` means none.  `trace` receives rows of 11 doubles; `finished` is
/// set to 0 if the budget ran out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_run_schedule(
    p: *const f64, n: usize, grid: *const i32, w: usize, h: usize, c: *const f64, m: usize, occ: *mut i32,
    pos: *mut i32, stages: *const i32, n_stages: usize, offsets: *const i32, n_offsets: usize, window: usize,
    time_budget: f64, threads: usize, tol_rel: f64, skip_clean: i32, solver_id: i32, trace: *mut *mut SsVecF64,
    finished: *mut i32,
) -> i32 {
    status((|| {
        let (p, grid, c) = unsafe { (sl(p, 2 * n), sl(grid, w * h), sl(c, 2 * m)) };
        let pb = Problem::new(p, grid, w, h, c)?;
        let st: Vec<[i32; 4]> = unsafe { sl(stages, 4 * n_stages) }.chunks(4).map(|r| [r[0], r[1], r[2], r[3]]).collect();
        let of: Vec<[i32; 2]> = unsafe { sl(offsets, 2 * n_offsets) }.chunks(2).map(|r| [r[0], r[1]]).collect();
        let sp = ScheduleParams {
            stages: &st,
            offsets: &of,
            window,
            time_budget: Some(time_budget),
            threads,
            tol_rel,
            skip_clean: skip_clean != 0,
            solver: solver(solver_id)?,
        };
        let (tr, fin) = crate::kernels::run_schedule(&pb, unsafe { slm(occ, m) }, unsafe { slm(pos, n) }, &sp)?;
        put_f64(trace, tr);
        if !finished.is_null() {
            unsafe { *finished = fin as i32 };
        }
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_init_bisect(p: *const f64, n: usize, c: *const f64, m: usize, pos: *mut i32) -> i32 {
    status(crate::kernels::init_bisect(unsafe { sl(p, 2 * n) }, unsafe { sl(c, 2 * m) }, unsafe { slm(pos, n) }))
}

/// Exact small LAP: `cost` is `k x m` with `k <= m`; `row2col` receives `k` columns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_solve_lap(
    cost: *const f64, k: usize, m: usize, solver_id: i32, row2col: *mut i32, total: *mut f64,
) -> i32 {
    status((|| {
        let (ans, t) = crate::kernels::solve_lap(unsafe { sl(cost, k * m) }, k, m, solver(solver_id)?)?;
        unsafe { slm(row2col, k) }.copy_from_slice(&ans);
        if !total.is_null() {
            unsafe { *total = t };
        }
        Ok(())
    })())
}

/// One window: points `p` `(k, 2)` and cells `c` `(m, 2)`, as the kernel solves it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_solve_window(
    p: *const f64, k: usize, c: *const f64, m: usize, solver_id: i32, row2col: *mut i32, total: *mut f64,
) -> i32 {
    status((|| {
        let (ans, t) = crate::kernels::solve_window(unsafe { sl(p, 2 * k) }, unsafe { sl(c, 2 * m) }, solver(solver_id)?)?;
        unsafe { slm(row2col, k) }.copy_from_slice(&ans);
        if !total.is_null() {
            unsafe { *total = t };
        }
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_assignment_cost(
    p: *const f64, n: usize, c: *const f64, m: usize, pos: *const i32, threads: usize,
) -> f64 {
    let pos = unsafe { sl(pos, n) };
    let (p, c) = unsafe { (sl(p, 2 * n), sl(c, 2 * m)) };
    if pos.iter().any(|&q| q < 0 || q as usize >= m) {
        return f64::NAN;
    }
    crate::kernels::assignment_cost(p, c, pos, threads)
}

/// The windows of a phase as rows of 6 `i32` (`a, b, i0, i1, j0, j1`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_list_windows(
    grid: *const i32, w: usize, h: usize, sx: i32, sy: i32, window: i32, ox: i32, oy: i32, out: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        if sx < 1 || sy < 1 || window < 1 {
            return Err(Error::invalid("strides and window must be at least 1"));
        }
        let wins = crate::kernels::list_windows(unsafe { sl(grid, w * h) }, w, h, sx, sy, window, ox, oy);
        put_i32(out, wins.iter().flat_map(|x| [x.a, x.b, x.i0, x.i1, x.j0, x.j1]).collect());
        Ok(())
    })())
}

/// Lagrangian bound.  `viol_i` / `viol_j` receive the violating arcs; `u` and `arg` (length `n`)
/// are written to the given buffers if not null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_dual_bound(
    p: *const f64, n: usize, grid: *const i32, w: usize, h: usize, c: *const f64, m: usize, v: *const f64,
    pos: *const i32, eps: f64, max_viol: usize, block: usize, threads: usize, lb: *mut f64, u: *mut f64, arg: *mut i32,
    viol_i: *mut *mut SsVecI32, viol_j: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let pb = Problem::new(unsafe { sl(p, 2 * n) }, unsafe { sl(grid, w * h) }, w, h, unsafe { sl(c, 2 * m) })?;
        let r = crate::kernels::dual_bound(&pb, unsafe { sl(v, m) }, unsafe { sl(pos, n) }, eps, max_viol, block, threads)?;
        if !lb.is_null() {
            unsafe { *lb = r.lb };
        }
        if !u.is_null() {
            unsafe { slm(u, n) }.copy_from_slice(&r.pricing.u);
        }
        if !arg.is_null() {
            unsafe { slm(arg, n) }.copy_from_slice(&r.pricing.arg);
        }
        put_i32(viol_i, r.pricing.vi);
        put_i32(viol_j, r.pricing.vj);
        Ok(())
    })())
}

/// Pricing of the points in `subset` (`k` indices); `u` and `arg` have length `k`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_dual_prices(
    p: *const f64, n: usize, grid: *const i32, w: usize, h: usize, c: *const f64, m: usize, v: *const f64,
    pos: *const i32, subset: *const i32, k: usize, eps: f64, max_viol: usize, block: usize, threads: usize, u: *mut f64,
    arg: *mut i32, viol_i: *mut *mut SsVecI32, viol_j: *mut *mut SsVecI32,
) -> i32 {
    status((|| {
        let pb = Problem::new(unsafe { sl(p, 2 * n) }, unsafe { sl(grid, w * h) }, w, h, unsafe { sl(c, 2 * m) })?;
        let r = crate::kernels::dual_prices(
            &pb, unsafe { sl(v, m) }, unsafe { sl(pos, n) }, unsafe { sl(subset, k) }, eps, max_viol, block, threads,
        )?;
        unsafe { slm(u, k) }.copy_from_slice(&r.u);
        unsafe { slm(arg, k) }.copy_from_slice(&r.arg);
        put_i32(viol_i, r.vi);
        put_i32(viol_j, r.vj);
        Ok(())
    })())
}

/// Solve `L phi = b` in place for the graph Laplacian of an `h x w` lattice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_neumann_poisson(b: *mut f64, h: usize, w: usize, threads: usize) -> i32 {
    status(crate::kernels::neumann_poisson(unsafe { slm(b, h * w) }, h, w, threads))
}

/// Starting cell potentials from the displacement field of the assignment `cell`; `v` has length `m`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_displacement_potential(
    p: *const f64, n: usize, grid: *const i32, w: usize, h: usize, lattice: *const i32, centers: *const f64, m: usize,
    pitch_x: f64, pitch_y: f64, cell: *const i32, threads: usize, v: *mut f64,
) -> i32 {
    status((|| {
        let r = crate::kernels::displacement_potential(
            unsafe { sl(p, 2 * n) }, unsafe { sl(grid, w * h) }, w, h, unsafe { sl(lattice, 2 * m) },
            unsafe { sl(centers, 2 * m) }, (pitch_x, pitch_y), unsafe { sl(cell, n) }, threads,
        )?;
        unsafe { slm(v, m) }.copy_from_slice(&r);
        Ok(())
    })())
}

// ---- sparse auction -------------------------------------------------------------------

/// Opaque auction state (it keeps its own copies of the arrays it needs).
pub struct SsAuction(SparseAuction);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_new(
    p: *const f64, n: usize, grid: *const i32, w: usize, h: usize, c: *const f64, m: usize, cell0: *const i32,
    v0: *const f64, pitch_x: f64, pitch_y: f64, k: usize, radius: i32, threads: usize, out: *mut *mut SsAuction,
) -> i32 {
    status((|| {
        let pb = Problem::new(unsafe { sl(p, 2 * n) }, unsafe { sl(grid, w * h) }, w, h, unsafe { sl(c, 2 * m) })?;
        let a = SparseAuction::new(&pb, unsafe { sl(cell0, n) }, unsafe { sl(v0, m) }, (pitch_x, pitch_y), k, radius, threads)?;
        unsafe { *out = Box::into_raw(Box::new(SsAuction(a))) };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_free(a: *mut SsAuction) {
    if !a.is_null() {
        drop(unsafe { Box::from_raw(a) });
    }
}

/// `*complete` is 0 if `time_limit` (>= 0 seconds) ran out first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_run(
    a: *mut SsAuction, eps0: f64, eps_final: f64, alpha: f64, time_limit: f64, complete: *mut i32,
) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        let ok = a.0.run(eps0, eps_final, alpha, time_limit)?;
        unsafe { *complete = ok as i32 };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_repair(a: *mut SsAuction, eps: f64, time_limit: f64, complete: *mut i32) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        let ok = a.0.repair(eps, time_limit)?;
        unsafe { *complete = ok as i32 };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_take_dirty(a: *mut SsAuction, out: *mut *mut SsVecI32) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        put_i32(out, a.0.take_dirty());
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_add_arcs(
    a: *mut SsAuction, vi: *const i32, vj: *const i32, n: usize, added: *mut i64,
) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        let r = a.0.add_arcs(unsafe { sl(vi, n) }, unsafe { sl(vj, n) })?;
        if !added.is_null() {
            unsafe { *added = r };
        }
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_max_slack(a: *mut SsAuction) -> f64 {
    unsafe { a.as_mut() }.map_or(f64::NAN, |a| a.0.max_slack())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_cells(a: *mut SsAuction, out: *mut *mut SsVecI32) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        put_i32(out, a.0.cells());
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_potentials(a: *mut SsAuction, out: *mut *mut SsVecF64) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        put_f64(out, a.0.potentials());
        Ok(())
    })())
}

/// `stats` receives `bids, paths, pops, n_arcs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_auction_stats(a: *mut SsAuction, stats: *mut i64) -> i32 {
    status((|| {
        let a = unsafe { a.as_mut() }.ok_or_else(|| Error::invalid("null auction"))?;
        let s = unsafe { slm(stats, 4) };
        s.copy_from_slice(&[a.0.bids, a.0.paths, a.0.pops, a.0.n_arcs()]);
        Ok(())
    })())
}
