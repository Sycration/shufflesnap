//! Duality tools used to certify assignments.
//!
//! For cell potentials `v` (any real vector) the Lagrangian dual of the assignment LP
//! `min sum c_ij x_ij, sum_j x_ij = 1 (points), sum_i x_ij <= 1 (cells)` gives the lower bound
//! `LB(v) = sum_i min_j (c_ij - v_j) + sum_j v_j - (M - N) * max_j v_j` on the optimal total
//! cost.  With `c_ij` the squared distance between point `i` and cell `j` the inner minimum is
//! found exactly by branch and bound on a quadtree of the lattice.

use crate::kernels::parallel::{Chunks, Shared, resolve_threads, run_team};
use crate::kernels::schedule::Problem;
use crate::{Error, Result};

const INF: f64 = f64::INFINITY;

/// Quadtree over the lattice.  Level 0 has one node per `leaf x leaf` block of positions; each
/// higher level merges 2 x 2 nodes, up to a single root.  A node stores two lower bounds on
/// `c - v` over its usable cells (none: `vmax = -inf`, and the node is never opened): the box
/// of the cell centers with their largest potential, and a plane under `w_j = |c_j|^2 - v_j`.
/// The plane offset is lowered by a margin that covers floating point rounding.
pub struct PriceTree {
    w: usize,
    h: usize,
    leaf: usize,
    nx: Vec<usize>,
    ny: Vec<usize>,
    off: Vec<usize>,
    xmin: Vec<f64>,
    xmax: Vec<f64>,
    ymin: Vec<f64>,
    ymax: Vec<f64>,
    vmax: Vec<f64>,
    a: Vec<f64>,
    gx: Vec<f64>,
    gy: Vec<f64>,
}

#[derive(Clone, Copy, Default)]
struct Mom {
    n: f64,
    x: f64,
    y: f64,
    w: f64,
    xx: f64,
    xy: f64,
    yy: f64,
    xw: f64,
    yw: f64,
}

impl Mom {
    fn add(&mut self, k: &Mom) {
        self.n += k.n;
        self.x += k.x;
        self.y += k.y;
        self.w += k.w;
        self.xx += k.xx;
        self.xy += k.xy;
        self.yy += k.yy;
        self.xw += k.xw;
        self.yw += k.yw;
    }
}

impl PriceTree {
    /// `pmax2` is the largest `|p|^2` of the points that will be priced (for the rounding margin).
    pub fn build(grid: &[i32], w: usize, h: usize, c: &[f64], v: &[f64], leaf: usize, pmax2: f64) -> PriceTree {
        let leaf = leaf.max(1);
        let (mut nx_v, mut ny_v, mut off_v) = (Vec::new(), Vec::new(), Vec::new());
        let mut total = 0usize;
        let (mut nx, mut ny) = (w.div_ceil(leaf), h.div_ceil(leaf));
        loop {
            nx_v.push(nx);
            ny_v.push(ny);
            off_v.push(total);
            total += nx * ny;
            if nx == 1 && ny == 1 {
                break;
            }
            nx = nx.div_ceil(2);
            ny = ny.div_ceil(2);
        }
        let levels = nx_v.len();
        let mut t = PriceTree {
            w,
            h,
            leaf,
            nx: nx_v,
            ny: ny_v,
            off: off_v,
            xmin: vec![INF; total],
            xmax: vec![-INF; total],
            ymin: vec![INF; total],
            ymax: vec![-INF; total],
            vmax: vec![-INF; total],
            a: vec![INF; total],
            gx: vec![0.0; total],
            gy: vec![0.0; total],
        };
        // moments of (x, y, w) per node, for a least-squares plane; x and y relative to the lattice centre
        let mut mom = vec![Mom::default(); total];
        let (mut c2max, mut vabs) = (0.0f64, 0.0f64);
        let (x0, y0) = {
            let (mut xlo, mut xhi, mut ylo, mut yhi) = (INF, -INF, INF, -INF);
            for q in 0..w * h {
                let id = grid[q];
                if id < 0 {
                    continue;
                }
                let id = id as usize;
                xlo = xlo.min(c[2 * id]);
                xhi = xhi.max(c[2 * id]);
                ylo = ylo.min(c[2 * id + 1]);
                yhi = yhi.max(c[2 * id + 1]);
                c2max = c2max.max(c[2 * id] * c[2 * id] + c[2 * id + 1] * c[2 * id + 1]);
                vabs = vabs.max(v[id].abs());
            }
            (0.5 * (xlo + xhi), 0.5 * (ylo + yhi))
        };
        for y in 0..h {
            for x in 0..w {
                let id = grid[y * w + x];
                if id < 0 {
                    continue;
                }
                let id = id as usize;
                let (cx, cy) = (c[2 * id], c[2 * id + 1]);
                let n = (y / leaf) * t.nx[0] + x / leaf;
                t.xmin[n] = t.xmin[n].min(cx);
                t.xmax[n] = t.xmax[n].max(cx);
                t.ymin[n] = t.ymin[n].min(cy);
                t.ymax[n] = t.ymax[n].max(cy);
                t.vmax[n] = t.vmax[n].max(v[id]);
                let (rx, ry, ww) = (cx - x0, cy - y0, cx * cx + cy * cy - v[id]);
                let m = &mut mom[n];
                m.n += 1.0;
                m.x += rx;
                m.y += ry;
                m.w += ww;
                m.xx += rx * rx;
                m.xy += rx * ry;
                m.yy += ry * ry;
                m.xw += rx * ww;
                m.yw += ry * ww;
            }
        }
        for l in 1..levels {
            for y in 0..t.ny[l - 1] {
                for x in 0..t.nx[l - 1] {
                    let cidx = t.off[l - 1] + y * t.nx[l - 1] + x;
                    if t.vmax[cidx] == -INF {
                        continue;
                    }
                    let n = t.off[l] + (y / 2) * t.nx[l] + x / 2;
                    t.xmin[n] = t.xmin[n].min(t.xmin[cidx]);
                    t.xmax[n] = t.xmax[n].max(t.xmax[cidx]);
                    t.ymin[n] = t.ymin[n].min(t.ymin[cidx]);
                    t.ymax[n] = t.ymax[n].max(t.ymax[cidx]);
                    t.vmax[n] = t.vmax[n].max(t.vmax[cidx]);
                    let k = mom[cidx];
                    mom[n].add(&k);
                }
            }
        }
        // Slopes from the moments.  Any slope gives a valid plane (the offset below takes care
        // of that), so a degenerate fit just falls back to the axes it can resolve.
        for n in 0..total {
            let m = &mom[n];
            if m.n < 2.0 {
                continue;
            }
            let sxx = m.xx - m.x * m.x / m.n;
            let syy = m.yy - m.y * m.y / m.n;
            let sxy = m.xy - m.x * m.y / m.n;
            let sxw = m.xw - m.x * m.w / m.n;
            let syw = m.yw - m.y * m.w / m.n;
            let det = sxx * syy - sxy * sxy;
            let (mut gx, mut gy) = (0.0, 0.0);
            if det > 1e-9 * sxx * syy && det > 0.0 {
                gx = (sxw * syy - syw * sxy) / det;
                gy = (syw * sxx - sxw * sxy) / det;
            } else {
                if sxx > 0.0 {
                    gx = sxw / sxx;
                }
                if syy > 0.0 && !(sxx > 0.0) {
                    gy = syw / syy;
                }
            }
            if gx.is_finite() && gy.is_finite() {
                t.gx[n] = gx;
                t.gy[n] = gy;
            }
        }
        // Offsets: the largest a with w >= a + g . c on every cell of the node, at every level.
        for y in 0..h {
            for x in 0..w {
                let id = grid[y * w + x];
                if id < 0 {
                    continue;
                }
                let id = id as usize;
                let (cx, cy) = (c[2 * id], c[2 * id + 1]);
                let ww = cx * cx + cy * cy - v[id];
                let (mut nxl, mut nyl) = (x / leaf, y / leaf);
                for l in 0..levels {
                    let n = t.off[l] + nyl * t.nx[l] + nxl;
                    t.a[n] = t.a[n].min(ww - t.gx[n] * cx - t.gy[n] * cy);
                    nxl >>= 1;
                    nyl >>= 1;
                }
            }
        }
        let ulp = 64.0 * f64::EPSILON;
        for n in 0..total {
            if t.vmax[n] == -INF {
                continue;
            }
            let xa = t.xmin[n].abs().max(t.xmax[n].abs());
            let ya = t.ymin[n].abs().max(t.ymax[n].abs());
            t.a[n] -= ulp
                * (pmax2
                    + c2max
                    + vabs
                    + t.a[n].abs()
                    + (t.gx[n].abs() + 2.0 * pmax2.sqrt()) * xa
                    + (t.gy[n].abs() + 2.0 * pmax2.sqrt()) * ya);
        }
        t
    }
}

#[derive(Clone, Copy)]
pub struct PointDual {
    pub u: f64,
    pub arg: i32,
}

#[derive(Clone, Copy)]
struct PriceNode {
    lb: f64,
    level: usize,
    x: usize,
    y: usize,
}

/// Depth-first branch and bound from the root, nearest child first.  `best_init`/`arg_init` are
/// an incumbent (the point's own cell), so for most points only the nodes around the point and
/// around its cell are opened.  Collects up to `max_viol` cells with reduced cost below `thresh`
/// (the most violated first) in `viol`.  `stack` is scratch space.
#[allow(clippy::too_many_arguments)]
fn point_min_reduced(
    t: &PriceTree, grid: &[i32], c: &[f64], v: &[f64], px: f64, py: f64, best_init: f64, arg_init: i32, thresh: f64,
    max_viol: usize, viol: &mut Vec<(f64, i32)>, stack: &mut Vec<PriceNode>,
) -> PointDual {
    let mut best = best_init;
    let mut arg = arg_init;
    let lim_v = if max_viol > 0 { thresh } else { -INF };
    let p2 = px * px + py * py;
    let bound = |level: usize, x: usize, y: usize| -> f64 {
        let a = t.off[level] + y * t.nx[level] + x;
        if t.vmax[a] == -INF {
            return INF;
        }
        let dx = if px < t.xmin[a] { t.xmin[a] - px } else if px > t.xmax[a] { px - t.xmax[a] } else { 0.0 };
        let dy = if py < t.ymin[a] { t.ymin[a] - py } else if py > t.ymax[a] { py - t.ymax[a] } else { 0.0 };
        let hx = t.gx[a] - 2.0 * px;
        let hy = t.gy[a] - 2.0 * py;
        let plane = p2 + t.a[a] + (hx * t.xmin[a]).min(hx * t.xmax[a]) + (hy * t.ymin[a]).min(hy * t.ymax[a]);
        (dx * dx + dy * dy - t.vmax[a]).max(plane)
    };
    stack.clear();
    let top = t.nx.len() - 1;
    stack.push(PriceNode { lb: bound(top, 0, 0), level: top, x: 0, y: 0 });
    while let Some(n) = stack.pop() {
        if !(n.lb < best.max(lim_v)) {
            continue;
        }
        if n.level == 0 {
            let x1 = ((n.x + 1) * t.leaf).min(t.w);
            let y1 = ((n.y + 1) * t.leaf).min(t.h);
            for y in n.y * t.leaf..y1 {
                for x in n.x * t.leaf..x1 {
                    let j = grid[y * t.w + x];
                    if j < 0 {
                        continue;
                    }
                    let ju = j as usize;
                    let dx = px - c[2 * ju];
                    let dy = py - c[2 * ju + 1];
                    let r = dx * dx + dy * dy - v[ju];
                    if r < best {
                        best = r;
                        arg = j;
                    }
                    if max_viol > 0 && r < thresh {
                        viol.push((r, j));
                    }
                }
            }
            continue;
        }
        // open the children, pushing the most promising last so that it is popped first
        let mut kids = [PriceNode { lb: 0.0, level: 0, x: 0, y: 0 }; 4];
        let mut nk = 0;
        let l = n.level - 1;
        let cut = best.max(lim_v);
        for dy in 0..2 {
            for dx in 0..2 {
                let x = 2 * n.x + dx;
                let y = 2 * n.y + dy;
                if x >= t.nx[l] || y >= t.ny[l] {
                    continue;
                }
                let lb = bound(l, x, y);
                if lb < cut {
                    kids[nk] = PriceNode { lb, level: l, x, y };
                    nk += 1;
                }
            }
        }
        kids[..nk].sort_by(|a, b| b.lb.partial_cmp(&a.lb).unwrap_or(std::cmp::Ordering::Equal));
        stack.extend_from_slice(&kids[..nk]);
    }
    if viol.len() > max_viol {
        viol.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        viol.truncate(max_viol);
    }
    PointDual { u: best, arg }
}

/// Output of pricing: `u[t] = min_j (c_ij - v_j)` and `arg[t]` the minimizing cell for the
/// `t`-th point `i`, and in `(vi, vj)` up to `max_viol` cells per point whose reduced cost is
/// below that of the point's current cell by more than `eps`.
#[derive(Default, Debug, Clone)]
pub struct Pricing {
    pub u: Vec<f64>,
    pub arg: Vec<i32>,
    pub vi: Vec<i32>,
    pub vj: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
fn price_points(
    pb: &Problem, vp: &[f64], posp: &[i32], sub: Option<&[i32]>, k: usize, eps: f64, max_viol: usize, block: usize,
    threads: usize,
) -> Pricing {
    let mut u = vec![0.0f64; k];
    let mut arg = vec![0i32; k];
    let mut pmax2 = 0.0f64;
    for t in 0..k {
        let i = sub.map_or(t, |s| s[t] as usize);
        pmax2 = pmax2.max(pb.p[2 * i] * pb.p[2 * i] + pb.p[2 * i + 1] * pb.p[2 * i + 1]);
    }
    let tree = PriceTree::build(pb.grid, pb.w, pb.h, pb.c, vp, block.max(1), pmax2);
    let chunks = Chunks::new(k as i64, 256);
    let us = Shared::new(&mut u);
    let args = Shared::new(&mut arg);
    let parts = run_team(threads, |_| {
        let mut viol: Vec<(f64, i32)> = Vec::new();
        let mut stack: Vec<PriceNode> = Vec::new();
        let (mut tvi, mut tvj) = (Vec::new(), Vec::new());
        while let Some((lo, hi)) = chunks.take() {
            for t in lo as usize..hi as usize {
                let i = sub.map_or(t, |s| s[t] as usize);
                let (px, py) = (pb.p[2 * i], pb.p[2 * i + 1]);
                let o = posp[i] as usize;
                let dx = px - pb.c[2 * o];
                let dy = py - pb.c[2 * o + 1];
                let own = dx * dx + dy * dy - vp[o];
                viol.clear();
                let pd = point_min_reduced(
                    &tree, pb.grid, pb.c, vp, px, py, own, o as i32, own - eps, max_viol, &mut viol, &mut stack,
                );
                // SAFETY: every `t` is handed to exactly one thread.
                unsafe {
                    *us.at(t) = pd.u;
                    *args.at(t) = pd.arg;
                }
                for q in &viol {
                    if q.1 as usize == o {
                        continue;
                    }
                    tvi.push(i as i32);
                    tvj.push(q.1);
                }
            }
        }
        (tvi, tvj)
    });
    let mut out = Pricing { u, arg, vi: Vec::new(), vj: Vec::new() };
    for (a, b) in parts {
        out.vi.extend(a);
        out.vj.extend(b);
    }
    out
}

fn pricing_check(pb: &Problem, v: &[f64], pos: &[i32]) -> Result<()> {
    if v.len() != pb.m || pos.len() != pb.n {
        return Err(Error::invalid("bad v/pos length"));
    }
    if pos.iter().any(|&c| c < 0 || c as usize >= pb.m) {
        return Err(Error::invalid("pos out of range"));
    }
    Ok(())
}

/// Result of [`dual_bound`]: the bound `lb = sum(u) + sum(v) - (M - N) max(v)` and the pricing of all points.
#[derive(Debug, Clone)]
pub struct DualBound {
    pub lb: f64,
    pub pricing: Pricing,
}

/// Global Lagrangian lower bound for cell potentials `v`.
pub fn dual_bound(
    pb: &Problem, v: &[f64], pos: &[i32], eps: f64, max_viol: usize, block: usize, threads: usize,
) -> Result<DualBound> {
    pricing_check(pb, v, pos)?;
    let mut vmax = -INF;
    let mut vsum = 0.0;
    for &x in v {
        vmax = vmax.max(x);
        vsum += x;
    }
    let pricing = price_points(pb, v, pos, None, pb.n, eps, max_viol, block, resolve_threads(threads));
    // Deterministic summation.
    let mut usum = 0.0;
    for &x in &pricing.u {
        usum += x;
    }
    let lb = usum + vsum - (pb.m - pb.n) as f64 * if pb.m > pb.n { vmax } else { 0.0 };
    Ok(DualBound { lb, pricing })
}

/// The same pricing for the points listed in `subset` only; `u` and `arg` are in the order of `subset`.
pub fn dual_prices(
    pb: &Problem, v: &[f64], pos: &[i32], subset: &[i32], eps: f64, max_viol: usize, block: usize, threads: usize,
) -> Result<Pricing> {
    pricing_check(pb, v, pos)?;
    if subset.iter().any(|&i| i < 0 || i as usize >= pb.n) {
        return Err(Error::invalid("subset out of range"));
    }
    Ok(price_points(pb, v, pos, Some(subset), subset.len(), eps, max_viol, block, resolve_threads(threads)))
}
