//! Certified exact point-to-grid assignment.
//!
//! The solver never forms the dense `N x M` cost matrix.  It needs a feasible starting
//! assignment, in practice a ShuffleSnap result, and uses it twice: for candidate arcs (every point
//! may go to the cells around its starting cell and to the cells nearest to itself) and for starting
//! potentials (one Poisson solve on the starting displacement field, [`displacement_potential`]).
//!
//! Then
//!
//! 1. an epsilon-scaling auction on the candidate arcs ends with an assignment and cell potentials
//!    `v` that are within `M * eps` of optimal on those arcs;
//! 2. a global pricing pass over *all* usable cells computes the Lagrangian lower bound
//!    `LB(v) = sum_i min_j (c_ij - v_j) + sum_j v_j - (M - N) max_j v_j` and every arc whose reduced
//!    cost undercuts the point's current cell;
//! 3. the violating arcs are added, and each point that now has a better cell gets a shortest
//!    augmenting path;
//!
//! and steps 2 and 3 repeat, pricing only the points that step 3 touched, until the gap closes.  The
//! lower bound is valid for any potentials, so `cost - lower_bound` is a certified optimality gap
//! whatever the auction did; `certified` means it is at most `rel_gap * cost` (or the floating-point
//! rounding error of the bound, if that is larger).

use crate::grid::Grid;
use crate::{Error, Result};
use crate::kernels;
use crate::kernels::{Problem, SparseAuction};
use crate::time::Instant;

/// The auction divides eps by this factor between phases.
const ALPHA: f64 = 5.0;

/// Options of [`solve_certified`].
#[derive(Clone, Debug)]
pub struct ExactOptions {
    /// Cells nearest to each point that are candidates.
    pub k: usize,
    /// Radius of the lattice block around the starting cell whose cells are candidates.
    pub radius: i32,
    /// Violating arcs collected per point and pricing pass.
    pub max_viol: usize,
    pub max_rounds: usize,
    pub rel_gap: f64,
    pub threads: usize,
    /// Leaf size of the pricing quadtree.
    pub block: usize,
    pub verbose: bool,
    /// Seconds after which the last complete assignment is returned.
    pub time_limit: Option<f64>,
    /// Radius of the lattice neighbourhood of a violating point's best-priced cell that is added too.
    pub expand: i32,
}

impl Default for ExactOptions {
    fn default() -> Self {
        ExactOptions {
            k: 12,
            radius: 2,
            max_viol: 8,
            max_rounds: 200,
            rel_gap: 1e-9,
            threads: 0,
            block: 8,
            verbose: false,
            time_limit: None,
            expand: 1,
        }
    }
}

/// Statistics of one round of [`solve_certified`].
#[derive(Clone, Debug)]
pub struct RoundStats {
    pub round: usize,
    pub step: &'static str,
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

/// Outcome of [`solve_certified`].
#[derive(Clone, Debug)]
pub struct ExactResult {
    pub cell: Vec<i32>,
    pub cost: f64,
    pub lower_bound: f64,
    /// `cost - lower_bound`.
    pub gap: f64,
    /// Whether `gap <= tolerance`, i.e. `cell` is optimal.
    pub certified: bool,
    /// `rel_gap * cost`, unless the rounding error of the bound is larger.
    pub tolerance: f64,
    pub rounds: Vec<RoundStats>,
    pub time_s: f64,
}

fn problem<'a>(p: &'a [f64], grid: &'a Grid) -> Result<Problem<'a>> {
    Problem::new(p, grid.index(), grid.width(), grid.height(), grid.centers())
}

/// Global Lagrangian bound for potentials `v`.
pub fn lower_bound(p: &[f64], grid: &Grid, v: &[f64], cell: &[i32], eps: f64, max_viol: usize, block: usize, threads: usize) -> Result<kernels::DualBound> {
    kernels::dual_bound(&problem(p, grid)?, v, cell, eps, max_viol, block, threads)
}

/// Cell potentials `v = -2 phi` where `grad phi` is the least-squares fit to the displacement field
/// `p_i - c_cell(i)` of an assignment (see the module documentation).
pub fn displacement_potential(p: &[f64], grid: &Grid, cell: &[i32], threads: usize) -> Result<Vec<f64>> {
    kernels::displacement_potential(
        p, grid.index(), grid.width(), grid.height(), grid.lattice(), grid.centers(), grid.pitch(), cell, threads,
    )
}

/// Pairwise summation (the error grows with `log n`, not `n`).
fn pairwise_sum(a: &[f64]) -> f64 {
    if a.len() <= 128 {
        let mut s = 0.0;
        for &x in a {
            s += x;
        }
        s
    } else {
        let h = (a.len() / 2) & !7;
        pairwise_sum(&a[..h]) + pairwise_sum(&a[h..])
    }
}

/// Allowance for the rounding error of the bound `sum(u) + sum(v) - surplus_term`.
fn rounding(u: &[f64], v: &[f64], surplus_term: f64) -> f64 {
    let au: Vec<f64> = u.iter().map(|x| x.abs()).collect();
    let av: Vec<f64> = v.iter().map(|x| x.abs()).collect();
    8.0 * f64::EPSILON * (pairwise_sum(&au) + pairwise_sum(&av) + surplus_term.abs())
}

/// `np.spacing(x)` for `x >= 0`: the distance to the next double.
fn spacing(x: f64) -> f64 {
    f64::from_bits(x.to_bits() + 1) - x
}

/// Arcs from each point in `rows` to the lattice neighbourhood of the matching cell.
fn neighborhood_arcs(grid: &Grid, rows: &[i32], cells: &[i32], radius: i32) -> (Vec<i32>, Vec<i32>) {
    let (w, h) = (grid.width() as i64, grid.height() as i64);
    let lat = grid.lattice();
    let index = grid.index();
    let (mut rr, mut cc) = (Vec::new(), Vec::new());
    for dy in -radius as i64..=radius as i64 {
        for dx in -radius as i64..=radius as i64 {
            for (&r, &c) in rows.iter().zip(cells) {
                let x = lat[2 * c as usize] as i64 + dx;
                let y = lat[2 * c as usize + 1] as i64 + dy;
                if x >= 0 && x < w && y >= 0 && y < h {
                    let id = index[(y * w + x) as usize];
                    if id >= 0 {
                        rr.push(r);
                        cc.push(id);
                    }
                }
            }
        }
    }
    (rr, cc)
}

/// Pricing state: `u[i] = min_j (c_ij - v_j)` and its cell, for every point.
struct Pricer<'a> {
    pb: Problem<'a>,
    u: Vec<f64>,
    arg: Vec<i32>,
    n: usize,
    m: usize,
    opts: &'a ExactOptions,
}

struct Priced {
    vi: Vec<i32>,
    vj: Vec<i32>,
    lb: f64,
    fp: f64,
}

impl Pricer<'_> {
    /// Update `u` and `arg` for the points in `sub`; return their violating arcs, the bound and
    /// the rounding tolerance.
    fn price(&mut self, sub: &[i32], cell: &[i32], v: &[f64], eps: f64) -> Result<Priced> {
        // 2 eps: rounding in the slacks
        let r = kernels::dual_prices(&self.pb, v, cell, sub, 2.0 * eps, self.opts.max_viol, self.opts.block, self.opts.threads)?;
        for (t, &i) in sub.iter().enumerate() {
            self.u[i as usize] = r.u[t];
            self.arg[i as usize] = r.arg[t];
        }
        let vmax = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let surplus = if self.m > self.n { (self.m - self.n) as f64 * vmax } else { 0.0 };
        // squared distances are not negative
        let lb = (pairwise_sum(&self.u) + pairwise_sum(v) - surplus).max(0.0);
        Ok(Priced { vi: r.vi, vj: r.vj, lb, fp: rounding(&self.u, v, surplus) })
    }
}

/// Exact assignment of normalized points `p` to `grid` with an optimality certificate.
///
/// `cell0` is any feasible starting assignment.  It seeds the candidate arcs and the starting
/// potentials, so the closer it is to optimal the less work is left; a ShuffleSnap result is the
/// intended start.  The auction and the augmenting paths run on one thread; `threads` applies to the
/// pricing pass.
///
/// If `time_limit` (seconds) runs out, the last complete assignment is returned with its bound, or
/// `cell0` if no round finished.
pub fn solve_certified(p: &[f64], grid: &Grid, cell0: &[i32], opts: &ExactOptions) -> Result<ExactResult> {
    let t0 = Instant::now();
    let (n, m) = (p.len() / 2, grid.n_cells());
    if cell0.len() != n {
        return Err(Error::invalid("cell0 must have one cell per point"));
    }
    let pb = problem(p, grid)?;
    let left = || -> f64 {
        match opts.time_limit {
            None => -1.0,
            Some(t) => (t - t0.elapsed().as_secs_f64()).max(0.0),
        }
    };
    let v0 = displacement_potential(p, grid, cell0, opts.threads)?;
    let cost0 = kernels::assignment_cost(p, grid.centers(), cell0, opts.threads);
    let mut auction =
        SparseAuction::new(&pb, cell0, &v0, grid.pitch(), opts.k, opts.radius, opts.threads)?;
    let vabs_max = |v: &[f64]| v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let eps_for = |cost: f64, v: &[f64]| {
        // M persons (points and surplus cells) may each be eps away from their best cell; eps
        // below the resolution of the potentials would do nothing
        (0.25 * opts.rel_gap * cost / m as f64).max(2.0 * spacing(vabs_max(v)))
    };
    let mut pricer = Pricer { pb, u: vec![0.0; n], arg: vec![0; n], n, m, opts };
    let mut eps_final = eps_for(cost0, &v0);
    let mut stats: Vec<RoundStats> = Vec::new();
    let mut result: Option<ExactResult> = None;
    if cost0 > 0.0 {
        let mut step = "auction";
        let mut tr = Instant::now();
        let (mut bids, mut paths, mut pops) = (auction.bids, auction.paths, auction.pops);
        let first = (auction.max_slack() / ALPHA).max(eps_final);
        let mut ok = auction.run(first, eps_final, ALPHA, left())?;
        for rnd in 0..opts.max_rounds {
            if !ok {
                break; // out of time
            }
            let t_solve = tr.elapsed().as_secs_f64();
            let cell = auction.cells();
            let v = auction.potentials();
            let cost = kernels::assignment_cost(p, grid.centers(), &cell, opts.threads);
            // Price the points that moved, had their cell's potential changed or got arcs since they
            // were last priced.  The others keep their old u: potentials only decrease, so it is
            // still a lower bound on their true u (the bound stays valid) and they cannot have new
            // violating arcs.
            let mut sub = auction.take_dirty();
            let mut pr = pricer.price(&sub, &cell, &v, eps_final)?;
            let mut tol = (opts.rel_gap * cost).max(pr.fp);
            if cost - pr.lb > tol && pr.vi.is_empty() && sub.len() < n {
                // ... except arcs beyond max_viol per point that an earlier pass left out
                sub = (0..n as i32).collect();
                pr = pricer.price(&sub, &cell, &v, eps_final)?;
                tol = (opts.rel_gap * cost).max(pr.fp);
            }
            let lb = pr.lb.min(cost); // rounding can put the bound a hair above the cost
            let gap = cost - lb;
            let st = RoundStats {
                round: rnd,
                step,
                edges: auction.n_arcs(),
                cost,
                lower_bound: lb,
                gap,
                violations: pr.vi.len(),
                bids: auction.bids - bids,
                paths: auction.paths - paths,
                pops: auction.pops - pops,
                priced: sub.len(),
                eps: eps_final,
                t_solve,
                t_bound: tr.elapsed().as_secs_f64() - t_solve,
                t_round: tr.elapsed().as_secs_f64(),
            };
            if opts.verbose {
                eprintln!("{st:?}");
            }
            stats.push(st);
            result = Some(ExactResult {
                cell,
                cost,
                lower_bound: lb,
                gap,
                certified: gap <= tol,
                tolerance: tol,
                rounds: Vec::new(),
                time_s: 0.0,
            });
            if gap <= tol || (opts.time_limit.is_some() && left() <= 0.0) {
                break;
            }
            tr = Instant::now();
            (bids, paths, pops) = (auction.bids, auction.paths, auction.pops);
            if !pr.vi.is_empty() {
                let (mut add_r, mut add_c) = (pr.vi.clone(), pr.vj.clone());
                if opts.expand > 0 {
                    // also offer each violating point the neighbourhood of its best-priced cell
                    let mut vp = pr.vi.clone();
                    vp.sort_unstable();
                    vp.dedup();
                    let cells: Vec<i32> = vp.iter().map(|&i| pricer.arg[i as usize]).collect();
                    let (er, ec) = neighborhood_arcs(grid, &vp, &cells, opts.expand);
                    add_r.extend(er);
                    add_c.extend(ec);
                }
                auction.add_arcs(&add_r, &add_c)?;
                step = "repair";
                ok = auction.repair(eps_final, left())?;
            } else {
                // No arc violates, so what is left of the gap is eps: the start was far from the
                // cost found.  Match eps to that cost, down to the resolution of the potentials.
                let target = eps_for(cost, &v);
                if eps_final <= target {
                    break;
                }
                step = "auction";
                ok = auction.run(eps_final / ALPHA, target, ALPHA, left())?;
                eps_final = target;
            }
        }
    }
    let mut result = match result {
        Some(r) => r,
        None => {
            // nothing to do (zero cost) or out of time in the first round: return the start with a bound
            let v = auction.potentials();
            let all: Vec<i32> = (0..n as i32).collect();
            let pr = pricer.price(&all, cell0, &v, 0.0)?;
            let lb = pr.lb.min(cost0);
            let tol = (opts.rel_gap * cost0).max(pr.fp);
            ExactResult {
                cell: cell0.to_vec(),
                cost: cost0,
                lower_bound: lb,
                gap: cost0 - lb,
                certified: cost0 - lb <= tol,
                tolerance: tol,
                rounds: Vec::new(),
                time_s: 0.0,
            }
        }
    };
    result.rounds = stats;
    result.time_s = t0.elapsed().as_secs_f64();
    Ok(result)
}

/// Exact assignment through a dense `N x M` cost matrix (memory about `8 N M` bytes).
pub fn solve_dense(p: &[f64], grid: &Grid) -> Result<Vec<i32>> {
    let (n, m) = (p.len() / 2, grid.n_cells());
    let c = grid.centers();
    let mut cost = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            let dx = p[2 * i] - c[2 * j];
            let dy = p[2 * i + 1] - c[2 * j + 1];
            cost[i * m + j] = dx * dx + dy * dy;
        }
    }
    Ok(kernels::solve_lap(&cost, n, m, kernels::Solver::Hungarian)?.0)
}
