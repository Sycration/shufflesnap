//! C API of the GPU engine itself (an engine per handle, explicit problems), as `engine.h` of the
//! original package.  `ss_assign` and `ss_solve_lap_batch` use the process-wide GPU instead.

use super::{put_i32, sl, slm, status, SsVecI32};
use crate::gpu::{Gpu, GpuProblem, GpuResult, Points};
use crate::{Error, Result};
use std::ffi::c_char;

/// An engine on one GPU, with the buffers it keeps between calls.
pub struct SsGpu(Gpu);

fn gpu<'a>(g: *mut SsGpu) -> Result<&'a mut Gpu> {
    unsafe { g.as_mut() }.map(|g| &mut g.0).ok_or_else(|| Error::invalid("GPU is a null pointer"))
}

/// Opens the fastest GPU (or the one `WGPU_ADAPTER_NAME` names).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_new(out: *mut *mut SsGpu) -> i32 {
    status((|| {
        if out.is_null() {
            return Err(Error::invalid("out is a null pointer"));
        }
        let g = Gpu::new()?;
        unsafe { *out = Box::into_raw(Box::new(SsGpu(g))) };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_free(g: *mut SsGpu) {
    if !g.is_null() {
        drop(unsafe { Box::from_raw(g) });
    }
}

/// Frees the buffers kept between calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_release(g: *mut SsGpu) {
    if let Ok(g) = gpu(g) {
        g.release();
    }
}

/// Name, API and driver into the buffers (`len` bytes each), subgroups, largest buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_info(
    g: *mut SsGpu, name: *mut c_char, backend: *mut c_char, driver: *mut c_char, len: usize, subgroups: *mut i32,
    max_buffer: *mut u64,
) -> i32 {
    status((|| {
        let i = gpu(g)?.info().clone();
        for (s, out) in [(&i.name, name), (&i.backend, backend), (&i.driver, driver)] {
            if !out.is_null() && len > 0 {
                let b = s.as_bytes();
                let k = b.len().min(len - 1);
                let dst = unsafe { slm(out as *mut u8, len) };
                dst[..k].copy_from_slice(&b[..k]);
                dst[k] = 0;
            }
        }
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

/// A ShuffleSnap problem (see `GpuProblem` in the Rust API).
#[repr(C)]
pub struct SsGpuProblem {
    /// `(n, 2)`: `double`, or `float` if `is_float32`.
    pub points: *const std::ffi::c_void,
    pub is_float32: i32,
    pub n: usize,
    pub width: usize,
    pub height: usize,
    /// `(height, width)`: rank of every usable position among the usable cells, -1 elsewhere; null
    /// if all positions are usable.
    pub rank: *const i32,
    pub cells: usize,
    pub pitch: [f64; 2],
    /// Lattice x0, y0, x1, y1 of the usable cells' bounding box.
    pub cell_box: [f64; 4],
    /// 0 none, 1 bbox, 2 fit.
    pub normalize: i32,
    /// `n` starting cells, or null for a seeded random start.
    pub init: *const i32,
    pub seed: u64,
    pub window: usize,
    /// Rows of 4: sx, sy, max rounds (< 0: unlimited), stop when nothing moves (bit 0; bits 1 and
    /// up pick the tilings of a stage of fixed length).
    pub stages: *const i32,
    pub n_stages: usize,
    /// Rows of 2.
    pub offsets: *const i32,
    pub n_offsets: usize,
    pub skip_clean: i32,
    /// 0 Poisson, 1 quantile, 2 the previous phase's duals.
    pub start_kind: i32,
    pub count_steps: i32,
    pub phase_times: i32,
}

/// Outcome of `ss_gpu_solve`.
pub struct SsGpuResult {
    r: GpuResult,
    trace: Vec<i32>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_solve(g: *mut SsGpu, pb: *const SsGpuProblem, out: *mut *mut SsGpuResult) -> i32 {
    status((|| {
        let g = gpu(g)?;
        let pb = unsafe { pb.as_ref() }.ok_or_else(|| Error::invalid("problem is a null pointer"))?;
        if out.is_null() {
            return Err(Error::invalid("out is a null pointer"));
        }
        let points = if pb.is_float32 != 0 {
            Points::F32(unsafe { sl(pb.points as *const f32, 2 * pb.n) })
        } else {
            Points::F64(unsafe { sl(pb.points as *const f64, 2 * pb.n) })
        };
        let stages: Vec<[i32; 4]> = unsafe { sl(pb.stages, 4 * pb.n_stages) }.chunks(4).map(|r| [r[0], r[1], r[2], r[3]]).collect();
        let offsets: Vec<[i32; 2]> = unsafe { sl(pb.offsets, 2 * pb.n_offsets) }.chunks(2).map(|r| [r[0], r[1]]).collect();
        let p = GpuProblem {
            points,
            width: pb.width,
            height: pb.height,
            rank: (!pb.rank.is_null()).then(|| unsafe { sl(pb.rank, pb.width * pb.height) }),
            cells: pb.cells,
            pitch: (pb.pitch[0], pb.pitch[1]),
            cell_box: pb.cell_box,
            normalize: pb.normalize,
            init: (!pb.init.is_null()).then(|| unsafe { sl(pb.init, pb.n) }),
            seed: pb.seed,
            window: pb.window,
            stages: &stages,
            offsets: &offsets,
            skip_clean: pb.skip_clean != 0,
            start_kind: pb.start_kind,
            count_steps: pb.count_steps != 0,
            phase_times: pb.phase_times != 0,
        };
        let r = g.solve(&p)?;
        let trace = r.trace.concat();
        unsafe { *out = Box::into_raw(Box::new(SsGpuResult { r, trace })) };
        Ok(())
    })())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_result_free(r: *mut SsGpuResult) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

/// The cells (`*n`); cost, ax, bx, ay, by, setup_s, solve_s, total_s into `values` (8); solved,
/// moved, phases, finished into `counts` (4).  Outputs may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_result(r: *const SsGpuResult, n: *mut usize, values: *mut f64, counts: *mut i64) -> *const i32 {
    let Some(r) = (unsafe { r.as_ref() }) else { return std::ptr::null() };
    let g = &r.r;
    if !n.is_null() {
        unsafe { *n = g.cell.len() };
    }
    if !values.is_null() {
        unsafe { slm(values, 8) }
            .copy_from_slice(&[g.cost, g.map[0], g.map[1], g.map[2], g.map[3], g.setup_s, g.solve_s, g.total_s]);
    }
    if !counts.is_null() {
        unsafe { slm(counts, 4) }.copy_from_slice(&[g.solved, g.moved, g.phases as i64, g.finished as i64]);
    }
    g.cell.as_ptr()
}

/// Per phase (`*rows`): stage, round, offset, sx, sy, windows solved, improved, points moved.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_result_trace(r: *const SsGpuResult, rows: *mut usize) -> *const i32 {
    let Some(r) = (unsafe { r.as_ref() }) else { return std::ptr::null() };
    if !rows.is_null() {
        unsafe { *rows = r.trace.len() / 8 };
    }
    r.trace.as_ptr()
}

/// Seconds per phase (`*n`, if asked for).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_result_phase_times(r: *const SsGpuResult, n: *mut usize) -> *const f64 {
    let Some(r) = (unsafe { r.as_ref() }) else { return std::ptr::null() };
    if !n.is_null() {
        unsafe { *n = r.r.phase_times.len() };
    }
    r.r.phase_times.as_ptr()
}

/// Search steps per phase (`*n`, if asked for).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_result_steps(r: *const SsGpuResult, n: *mut usize) -> *const i64 {
    let Some(r) = (unsafe { r.as_ref() }) else { return std::ptr::null() };
    if !n.is_null() {
        unsafe { *n = r.r.steps.len() };
    }
    r.r.steps.as_ptr()
}

/// Batches of small exact assignments (see `ss_solve_lap_batch`); `gpu_seconds` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_gpu_lap(
    g: *mut SsGpu, p: *const f32, q: *const f32, q_sets: usize, batch: usize, n: usize, window: usize, ordered: i32,
    out: *mut *mut SsVecI32, gpu_seconds: *mut f64,
) -> i32 {
    status((|| {
        let g = gpu(g)?;
        let q = (!q.is_null()).then(|| unsafe { sl(q, 2 * n * q_sets) });
        let (r, s) = g.solve_lap(unsafe { sl(p, 2 * batch * n) }, q, batch, n, window, ordered != 0)?;
        put_i32(out, r);
        if !gpu_seconds.is_null() {
            unsafe { *gpu_seconds = s };
        }
        Ok(())
    })())
}
