//! The strided-window schedule.
//!
//! Conventions:
//!   `p`    `(N, 2)` row-major f64   point coordinates, already normalized into grid units.
//!   `grid` `(H, W)` row-major i32   cell id of every lattice position, or -1 if masked out.
//!   `c`    `(M, 2)` row-major f64   coordinates of every valid cell (x, y), same frame as `p`.
//!   `occ`  `(M,)` i32               point occupying each cell, or -1 when the cell is empty.
//!   `pos`  `(N,)` i32               cell of each point (inverse of `occ`).
//! A lattice position is `(x, y)` with `0 <= x < W` (column) and `0 <= y < H` (row).

use crate::kernels::lap::{Solver, WindowSolver};
use crate::kernels::parallel::{Chunks, Shared, resolve_threads, run_team, team_size};
use crate::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use crate::time::{Duration, Instant};

/// The cells and points of a problem.
#[derive(Clone, Copy)]
pub struct Problem<'a> {
    pub n: usize,
    pub m: usize,
    pub w: usize,
    pub h: usize,
    pub p: &'a [f64],
    pub grid: &'a [i32],
    pub c: &'a [f64],
}

impl<'a> Problem<'a> {
    pub fn new(p: &'a [f64], grid: &'a [i32], w: usize, h: usize, c: &'a [f64]) -> Result<Self> {
        if !p.len().is_multiple_of(2) || !c.len().is_multiple_of(2) {
            return Err(Error::invalid("P and C must have shape (n, 2)"));
        }
        if grid.len() != w * h {
            return Err(Error::invalid("grid must have height * width entries"));
        }
        Ok(Problem { n: p.len() / 2, m: c.len() / 2, w, h, p, grid, c })
    }
}

/// A window is the set of lattice positions `(a + i*sx, b + j*sy)` for `i` in `[i0, i1)` and
/// `j` in `[j0, j1)`: a rectangle in the coordinates of residue subgrid `(a, b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub a: i32,
    pub b: i32,
    pub i0: i32,
    pub i1: i32,
    pub j0: i32,
    pub j1: i32,
}

/// Tile every residue subgrid of stride `(sx, sy)` with `w`-by-`w` windows whose tiling is
/// shifted by `(ox, oy)` subgrid cells.  Windows that fall partly outside the subgrid are
/// clipped, never dropped, on all four sides, so every lattice position belongs to exactly one
/// window of the phase.  Windows with fewer than two valid cells are omitted.
pub fn make_windows(grid: &[i32], gw: usize, gh: usize, sx: i32, sy: i32, w: i32, ox: i32, oy: i32) -> Vec<Window> {
    let mut out = Vec::new();
    let (gw, gh) = (gw as i32, gh as i32);
    let shx = (w - (ox % w)) % w;
    let shy = (w - (oy % w)) % w;
    let mut b = 0;
    while b < sy && b < gh {
        let hb = (gh - b + sy - 1) / sy;
        let nwy = (hb + shy + w - 1) / w;
        let mut a = 0;
        while a < sx && a < gw {
            let wa = (gw - a + sx - 1) / sx;
            let nwx = (wa + shx + w - 1) / w;
            for ky in 0..nwy {
                let v0 = ky * w - shy;
                let j0 = v0.max(0);
                let j1 = hb.min(v0 + w);
                if j0 >= j1 {
                    continue;
                }
                for kx in 0..nwx {
                    let u0 = kx * w - shx;
                    let i0 = u0.max(0);
                    let i1 = wa.min(u0 + w);
                    if i0 >= i1 {
                        continue;
                    }
                    let mut cnt = 0;
                    'count: for j in j0..j1 {
                        let y = b as i64 + j as i64 * sy as i64;
                        for i in i0..i1 {
                            if grid[(y * gw as i64 + a as i64 + i as i64 * sx as i64) as usize] >= 0 {
                                cnt += 1;
                                if cnt >= 2 {
                                    break 'count;
                                }
                            }
                        }
                    }
                    if cnt >= 2 {
                        out.push(Window { a, b, i0, i1, j0, j1 });
                    }
                }
            }
            a += 1;
        }
        b += 1;
    }
    out
}

/// Deterministic (thread-count independent) total squared displacement.
pub fn total_cost(p: &[f64], c: &[f64], pos: &[i32], threads: usize) -> f64 {
    let n = pos.len();
    let block = 8192usize;
    let nblocks = n.div_ceil(block);
    let chunks = Chunks::new(n as i64, block as i64);
    let team = team_size(resolve_threads(threads), (nblocks / 4) as i64);
    let parts = run_team(team, |_| {
        let mut mine = Vec::new();
        while let Some((a, e)) = chunks.take() {
            let mut s = 0.0;
            for i in a as usize..e as usize {
                let cc = pos[i] as usize;
                let dx = p[2 * i] - c[2 * cc];
                let dy = p[2 * i + 1] - c[2 * cc + 1];
                s += dx * dx + dy * dy;
            }
            mine.push((a as usize / block, s));
        }
        mine
    });
    let mut part = vec![0.0f64; nblocks.max(1)];
    for (b, s) in parts.into_iter().flatten() {
        part[b] = s;
    }
    part.iter().sum()
}

#[derive(Clone, Copy, Default, Debug)]
pub struct PhaseStats {
    pub windows: i64,
    pub solved: i64,
    pub improved: i64,
    pub moved: i64,
    pub gain: f64,
}

struct Deadline {
    t: Option<Instant>,
    hit: AtomicBool,
}

impl Deadline {
    fn passed(&self) -> bool {
        if self.hit.load(Ordering::Relaxed) {
            return true;
        }
        if let Some(t) = self.t
            && Instant::now() >= t {
                self.hit.store(true, Ordering::Relaxed);
                return true;
            }
        false
    }
}

/// Solve every window of one phase exactly.  Windows are disjoint, so they are processed in
/// parallel without locks.  A window whose cells have not changed occupant since it was last
/// solved is already optimal and is skipped when `skip_clean` is set; this never changes the
/// result.
#[allow(clippy::too_many_arguments)]
fn run_phase(
    pb: &Problem, occ: &mut [i32], pos: &mut [i32], pcell: &mut [f64], stamp: &mut [i64], wins: &[Window],
    last_solved: &mut [i64],
    sx: i32, sy: i32, w: usize, phase_id: i64, skip_clean: bool, tol_rel: f64, nthreads: usize, dl: &Deadline,
    solver: Solver,
) -> PhaseStats {
    let nw = wins.len() as i64;
    let maxc = w * w;
    let chunks = Chunks::new(nw, 8);
    let occ_s = Shared::new(occ);
    let pos_s = Shared::new(pos);
    let stamp_s = Shared::new(stamp);
    let pcell_s = Shared::new(pcell);
    let ls_s = Shared::new(last_solved);
    let team = team_size(nthreads, 2 + nw * (w * w * w) as i64 / 13600);
    let parts = run_team(team, |_| {
        let mut st = PhaseStats::default();
        let mut cells = vec![0i32; maxc];
        let mut rows = vec![0i32; maxc];
        let mut curcol = vec![0usize; maxc];
        let mut oldocc = vec![0i32; maxc];
        let mut newocc = vec![0i32; maxc];
        let mut ans = vec![0i32; maxc];
        let mut cost = vec![0.0f64; maxc * maxc];
        let mut pxy = vec![0.0f64; 2 * maxc];
        let mut cxy = vec![0.0f64; 2 * maxc];
        let mut cx = vec![0.0f64; maxc];
        let mut cy = vec![0.0f64; maxc];
        let mut solve = WindowSolver::new(solver);
        let mut counter: i64 = 0;
        while let Some((lo, hi)) = chunks.take() {
            for wi in lo as usize..hi as usize {
                if dl.hit.load(Ordering::Relaxed) {
                    continue;
                }
                counter += 1;
                if dl.t.is_some() && (counter & 15) == 0 && dl.passed() {
                    continue;
                }
                let win = &wins[wi];
                let mut m = 0usize;
                for j in win.j0..win.j1 {
                    let row = (win.b + j * sy) as usize * pb.w;
                    for i in win.i0..win.i1 {
                        let id = pb.grid[row + (win.a + i * sx) as usize];
                        if id >= 0 {
                            cells[m] = id;
                            m += 1;
                        }
                    }
                }
                // SAFETY: windows of one phase are disjoint, so no other thread touches these
                // cells, the points in them, or this window's `last_solved` entry.
                unsafe {
                    let mut k = 0usize;
                    let mut maxstamp = -1i64;
                    for c in 0..m {
                        let o = *occ_s.at(cells[c] as usize);
                        oldocc[c] = o;
                        if o >= 0 {
                            rows[k] = o;
                            curcol[k] = c;
                            k += 1;
                        }
                        maxstamp = maxstamp.max(*stamp_s.at(cells[c] as usize));
                    }
                    if k == 0 {
                        continue;
                    }
                    let ls = ls_s.at(wi);
                    if skip_clean && *ls >= 0 && maxstamp <= *ls {
                        continue;
                    }
                    for c in 0..m {
                        let (x, y) = (pb.c[2 * cells[c] as usize], pb.c[2 * cells[c] as usize + 1]);
                        cxy[2 * c] = x;
                        cxy[2 * c + 1] = y;
                        cx[c] = x;
                        cy[c] = y;
                    }
                    for r in 0..k {
                        // the occupant's coordinates, stored by cell: a local read, where
                        // `p[rows[r]]` would be a cache miss
                        let cc = cells[curcol[r]] as usize;
                        let px = *pcell_s.at(2 * cc);
                        let py = *pcell_s.at(2 * cc + 1);
                        pxy[2 * r] = px;
                        pxy[2 * r + 1] = py;
                        let crow = &mut cost[r * m..(r + 1) * m];
                        for ((cv, &x), &y) in crow.iter_mut().zip(&cx[..m]).zip(&cy[..m]) {
                            let dx = px - x;
                            let dy = py - y;
                            *cv = dx * dx + dy * dy;
                        }
                    }
                    let mut cur = 0.0;
                    for r in 0..k {
                        cur += cost[r * m + curcol[r]];
                    }
                    let best = solve.solve(
                        &cost[..k * m], k, m, &mut ans[..k], Some(&pxy[..2 * k]), Some(&cxy[..2 * m]),
                    );
                    st.solved += 1;
                    *ls = phase_id;
                    // Accept only strict improvements beyond rounding noise; ties never move,
                    // which makes the cost strictly decreasing and guarantees termination.
                    if best < cur - tol_rel * cur {
                        newocc[..m].fill(-1);
                        for r in 0..k {
                            newocc[ans[r] as usize] = rows[r];
                        }
                        for r in 0..k {
                            let cc = cells[ans[r] as usize] as usize;
                            *pcell_s.at(2 * cc) = pxy[2 * r];
                            *pcell_s.at(2 * cc + 1) = pxy[2 * r + 1];
                        }
                        for c in 0..m {
                            if newocc[c] != oldocc[c] {
                                *occ_s.at(cells[c] as usize) = newocc[c];
                                *stamp_s.at(cells[c] as usize) = phase_id;
                                if newocc[c] >= 0 {
                                    *pos_s.at(newocc[c] as usize) = cells[c];
                                    st.moved += 1;
                                }
                            }
                        }
                        st.improved += 1;
                        st.gain += cur - best;
                    }
                }
            }
        }
        st
    });
    let mut st = PhaseStats { windows: nw, ..Default::default() };
    for p in parts {
        st.solved += p.solved;
        st.improved += p.improved;
        st.moved += p.moved;
        st.gain += p.gain;
    }
    st
}

/// Number of columns of a trace row: elapsed_s, cost, stage, round, phase, sx, sy, windows,
/// solved, improved, moved.
pub const TRACE_COLS: usize = 11;

/// Parameters of [`run_schedule`].
#[derive(Clone, Debug)]
pub struct ScheduleParams<'a> {
    /// Rows `(sx, sy, max_rounds, stop_when_no_moves)`; `max_rounds < 0` means unlimited.
    pub stages: &'a [[i32; 4]],
    /// Rows `(ox, oy)`: the phases of one round, in order.
    pub offsets: &'a [[i32; 2]],
    pub window: usize,
    /// Wall-clock budget in seconds; `None` (or a negative or non-finite number) for none.
    pub time_budget: Option<f64>,
    pub threads: usize,
    pub tol_rel: f64,
    pub skip_clean: bool,
    pub solver: Solver,
}

/// Run a ShuffleSnap schedule in place on `(occ, pos)`.  Returns `(trace, finished)`: `trace`
/// is a flat list of rows of [`TRACE_COLS`] values (elapsed_s, cost, stage, round, phase, sx,
/// sy, windows, solved, improved, moved); `finished` is false if the time budget expired
/// before the schedule completed.
pub fn run_schedule(pb: &Problem, occ: &mut [i32], pos: &mut [i32], sp: &ScheduleParams) -> Result<(Vec<f64>, bool)> {
    if occ.len() != pb.m || pos.len() != pb.n {
        return Err(Error::invalid("occ must have length M and pos length N"));
    }
    if sp.window < 1 || sp.window > 32 {
        return Err(Error::invalid("window must be in [1, 32]"));
    }
    let nthreads = resolve_threads(sp.threads);
    let t0 = Instant::now();
    let deadline = sp
        .time_budget
        .filter(|b| *b >= 0.0 && b.is_finite())
        .and_then(|b| Duration::try_from_secs_f64(b).ok())
        .and_then(|d| t0.checked_add(d));
    let dl = Deadline { t: deadline, hit: AtomicBool::new(false) };
    let mut trace: Vec<f64> = Vec::new();
    let mut finished = true;
    let mut stamp = vec![-1i64; pb.m];
    // coordinates of each cell's occupant (unused for empty cells)
    let mut pcell = vec![0.0f64; 2 * pb.m];
    for (i, &c) in pos.iter().enumerate() {
        if c < 0 || c as usize >= pb.m || occ[c as usize] != i as i32 {
            return Err(Error::invalid("occ and pos must be inverse assignments"));
        }
        pcell[2 * c as usize] = pb.p[2 * i];
        pcell[2 * c as usize + 1] = pb.p[2 * i + 1];
    }
    let mut phase_id = 0i64;
    let record = |trace: &mut Vec<f64>, pos: &[i32], s: i64, r: i64, k: i64, sx: i32, sy: i32, ps: &PhaseStats| {
        let el = t0.elapsed().as_secs_f64();
        let c = total_cost(pb.p, pb.c, pos, nthreads);
        trace.extend_from_slice(&[
            el, c, s as f64, r as f64, k as f64, sx as f64, sy as f64, ps.windows as f64, ps.solved as f64,
            ps.improved as f64, ps.moved as f64,
        ]);
    };
    record(&mut trace, pos, -1, -1, -1, 0, 0, &PhaseStats::default());
    let window = sp.window as i32;
    let kphases = sp.offsets.len();
    for (s, st) in sp.stages.iter().enumerate() {
        if !finished {
            break;
        }
        let (sx, sy) = (st[0].max(1), st[1].max(1));
        let max_rounds: i64 = if st[2] < 0 { i64::MAX } else { st[2] as i64 };
        let stop_nm = st[3] != 0;
        let wl: Vec<Vec<Window>> = sp
            .offsets
            .iter()
            .map(|o| make_windows(pb.grid, pb.w, pb.h, sx, sy, window, o[0], o[1]))
            .collect();
        let mut ls: Vec<Vec<i64>> = wl.iter().map(|x| vec![-1i64; x.len()]).collect();
        let mut r = 0i64;
        while r < max_rounds {
            let mut round_moves = 0i64;
            for k in 0..kphases {
                if dl.passed() {
                    finished = false;
                    break;
                }
                let ps = run_phase(
                    pb, occ, pos, &mut pcell, &mut stamp, &wl[k], &mut ls[k], sx, sy, sp.window, phase_id, sp.skip_clean,
                    sp.tol_rel, nthreads, &dl, sp.solver,
                );
                phase_id += 1;
                round_moves += ps.moved;
                record(&mut trace, pos, s as i64, r, k as i64, sx, sy, &ps);
                if dl.hit.load(Ordering::Relaxed) {
                    finished = false;
                    break;
                }
            }
            if !finished {
                break;
            }
            if stop_nm && round_moves == 0 {
                break;
            }
            r += 1;
        }
    }
    Ok((trace, finished))
}

fn cmp_by(arr: &[f64], ax: usize) -> impl Fn(&i32, &i32) -> std::cmp::Ordering + '_ {
    move |u: &i32, v: &i32| {
        let (u, v) = (*u as usize, *v as usize);
        let a0 = arr[2 * u + ax];
        let b0 = arr[2 * v + ax];
        if a0 != b0 {
            return a0.partial_cmp(&b0).unwrap_or(std::cmp::Ordering::Equal);
        }
        let a1 = arr[2 * u + 1 - ax];
        let b1 = arr[2 * v + 1 - ax];
        if a1 != b1 {
            return a1.partial_cmp(&b1).unwrap_or(std::cmp::Ordering::Equal);
        }
        u.cmp(&v)
    }
}

/// Recursive bisection start: split the cell set at its median along its longer extent, split
/// the points at the proportional rank along the same axis, recurse.  Writes the cell of every
/// point to `pos`.
pub fn init_bisect(p: &[f64], c: &[f64], pos: &mut [i32]) -> Result<()> {
    let n = p.len() / 2;
    let m = c.len() / 2;
    if n > m {
        return Err(Error::invalid("more points than cells"));
    }
    if pos.len() != n {
        return Err(Error::invalid("pos must have length N"));
    }
    let mut pidx: Vec<i32> = (0..n as i32).collect();
    let mut cidx: Vec<i32> = (0..m as i32).collect();
    struct Task {
        pb: usize,
        pe: usize,
        cb: usize,
        ce: usize,
    }
    let mut stack = vec![Task { pb: 0, pe: n, cb: 0, ce: m }];
    while let Some(t) = stack.pop() {
        let np = t.pe - t.pb;
        let nc = t.ce - t.cb;
        if np == 0 {
            continue;
        }
        if nc == 1 {
            pos[pidx[t.pb] as usize] = cidx[t.cb];
            continue;
        }
        let (mut xmin, mut xmax, mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for i in t.cb..t.ce {
            let j = cidx[i] as usize;
            let (x, y) = (c[2 * j], c[2 * j + 1]);
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
        let ax = if (xmax - xmin) >= (ymax - ymin) { 0 } else { 1 };
        let half = nc / 2;
        cidx[t.cb..t.ce].select_nth_unstable_by(half, cmp_by(c, ax));
        let mut kl = (np * half + nc / 2) / nc;
        kl = kl.max(np.saturating_sub(nc - half));
        kl = kl.min(np.min(half));
        if kl > 0 && kl < np {
            pidx[t.pb..t.pe].select_nth_unstable_by(kl, cmp_by(p, ax));
        }
        stack.push(Task { pb: t.pb, pe: t.pb + kl, cb: t.cb, ce: t.cb + half });
        stack.push(Task { pb: t.pb + kl, pe: t.pe, cb: t.cb + half, ce: t.ce });
    }
    Ok(())
}

/// Exact small LAP, for independent testing of the window solvers.  `cost` is `k x m`
/// row-major with `k <= m`.  Returns the column of every row and the total cost.
pub fn solve_lap(cost: &[f64], k: usize, m: usize, solver: Solver) -> Result<(Vec<i32>, f64)> {
    if k > m {
        return Err(Error::invalid("need rows <= cols"));
    }
    if cost.len() != k * m {
        return Err(Error::invalid("cost must have k * m entries"));
    }
    let mut ans = vec![0i32; k];
    let mut s = WindowSolver::new(solver);
    let total = if k > 0 { s.solve(cost, k, m, &mut ans, None, None) } else { 0.0 };
    Ok((ans, total))
}

/// One window as the kernel sees it: squared distances from points `p` `(k, 2)` to cells `c`
/// `(m, 2)`, solved with the coordinates available to the solver (for the geometric start).
pub fn solve_window(p: &[f64], c: &[f64], solver: Solver) -> Result<(Vec<i32>, f64)> {
    let k = p.len() / 2;
    let m = c.len() / 2;
    if !p.len().is_multiple_of(2) || !c.len().is_multiple_of(2) {
        return Err(Error::invalid("P and C must have shape (n, 2)"));
    }
    if k > m {
        return Err(Error::invalid("need points <= cells"));
    }
    let mut cost = vec![0.0; k * m];
    for r in 0..k {
        for cc in 0..m {
            let dx = p[2 * r] - c[2 * cc];
            let dy = p[2 * r + 1] - c[2 * cc + 1];
            cost[r * m + cc] = dx * dx + dy * dy;
        }
    }
    let mut ans = vec![0i32; k];
    let mut s = WindowSolver::new(solver);
    let total = if k > 0 { s.solve(&cost, k, m, &mut ans, Some(p), Some(c)) } else { 0.0 };
    Ok((ans, total))
}

/// The windows of a phase, as `(a, b, i0, i1, j0, j1)`.
pub fn list_windows(grid: &[i32], gw: usize, gh: usize, sx: i32, sy: i32, window: i32, ox: i32, oy: i32) -> Vec<Window> {
    make_windows(grid, gw, gh, sx, sy, window, ox, oy)
}
