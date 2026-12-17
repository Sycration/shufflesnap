//! Small dense rectangular linear assignment solvers used inside ShuffleSnap windows.
//!
//! All solvers take a row-major cost matrix with `k` rows (occupants) and `m` columns
//! (cells), `k <= m`, and return, for every row, the column it is assigned to so that every
//! row gets a distinct column and the total cost is minimal.  All are exact for real-valued
//! costs up to floating point rounding; they differ in the start they use.

const INF: f64 = f64::INFINITY;

/// Window solver ids (the same numbers as in the C API).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Solver {
    /// Shortest augmenting paths with potentials.
    Hungarian = 0,
    /// Jonker-Volgenant (1987).
    Jv = 1,
    /// Hungarian with a greedy start.
    HungarianGreedy = 2,
    /// Eps-scaled auction followed by an exact Hungarian finish.
    Auction = 3,
    /// Starting duals from per-axis optimal transport (the default of the library).
    Geometric = 4,
}

impl Solver {
    pub fn from_id(id: i32) -> Option<Solver> {
        Some(match id {
            0 => Solver::Hungarian,
            1 => Solver::Jv,
            2 => Solver::HungarianGreedy,
            3 => Solver::Auction,
            4 => Solver::Geometric,
            _ => return None,
        })
    }
}

/// Rows of the cost matrix: the first `k` come from `a`, any further ones are zero (padding).
#[derive(Clone, Copy)]
struct Rows<'a> {
    a: &'a [f64],
    k: usize,
    m: usize,
    zero: &'a [f64],
}

impl<'a> Rows<'a> {
    #[inline(always)]
    fn row(&self, i: usize) -> &'a [f64] {
        if i < self.k { &self.a[i * self.m..(i + 1) * self.m] } else { &self.zero[..self.m] }
    }
}

fn grow<T: Clone + Default>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

/// Shortest augmenting path for row `i` (1-based arrays as in the classic formulation).
#[allow(clippy::too_many_arguments)]
fn hung_augment(
    rows: Rows, m: usize, i: usize, u: &mut [f64], v: &mut [f64], minv: &mut [f64], p: &mut [usize],
    way: &mut [usize], used: &mut [bool],
) {
    p[0] = i;
    let mut j0 = 0usize;
    minv[..=m].fill(INF);
    used[..=m].fill(false);
    loop {
        used[j0] = true;
        let i0 = p[j0];
        let arow = rows.row(i0 - 1);
        let ui0 = u[i0];
        let mut delta = INF;
        let mut j1 = 0usize;
        for j in 1..=m {
            if used[j] {
                continue;
            }
            let cur = arow[j - 1] - ui0 - v[j];
            if cur < minv[j] {
                minv[j] = cur;
                way[j] = j0;
            }
            if minv[j] < delta {
                delta = minv[j];
                j1 = j;
            }
        }
        for j in 0..=m {
            if used[j] {
                u[p[j]] += delta;
                v[j] -= delta;
            } else {
                minv[j] -= delta;
            }
        }
        j0 = j1;
        if p[j0] == 0 {
            break;
        }
    }
    loop {
        let j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
        if j0 == 0 {
            break;
        }
    }
}

#[derive(Default)]
pub struct LapWork {
    u: Vec<f64>,
    v: Vec<f64>,
    minv: Vec<f64>,
    p: Vec<usize>,
    way: Vec<usize>,
    used: Vec<bool>,
    todo: Vec<usize>,
}

impl LapWork {
    fn ensure(&mut self, k: usize, m: usize) {
        grow(&mut self.u, k + 1);
        grow(&mut self.v, m + 1);
        grow(&mut self.minv, m + 1);
        grow(&mut self.p, m + 1);
        grow(&mut self.way, m + 1);
        grow(&mut self.used, m + 1);
    }
}

fn finish(a: &[f64], k: usize, m: usize, p: &[usize], row2col: &mut [i32]) -> f64 {
    for j in 1..=m {
        if p[j] != 0 {
            row2col[p[j] - 1] = (j - 1) as i32;
        }
    }
    let mut total = 0.0;
    for r in 0..k {
        total += a[r * m + row2col[r] as usize];
    }
    total
}

/// Hungarian method (shortest augmenting paths with potentials), `k <= m`.
/// Returns the optimal total cost; `row2col[r]` receives the column of row `r`.
pub fn lap_hungarian(a: &[f64], k: usize, m: usize, row2col: &mut [i32], w: &mut LapWork) -> f64 {
    w.ensure(k, m);
    let rows = Rows { a, k, m, zero: &[] };
    w.u[..=k].fill(0.0);
    w.v[..=m].fill(0.0);
    w.p[..=m].fill(0);
    w.way[..=m].fill(0);
    for i in 1..=k {
        hung_augment(rows, m, i, &mut w.u, &mut w.v, &mut w.minv, &mut w.p, &mut w.way, &mut w.used);
    }
    finish(a, k, m, &w.p, row2col)
}

/// Hungarian method with a greedy warm start: row reduction `u_i = min_j a_ij` (`v = 0`),
/// then every row whose minimizing column is still free is matched on its zero reduced-cost
/// edge; only the remaining rows are augmented by shortest paths.
pub fn lap_hungarian_greedy(a: &[f64], k: usize, m: usize, row2col: &mut [i32], w: &mut LapWork) -> f64 {
    w.ensure(k, m);
    let rows = Rows { a, k, m, zero: &[] };
    w.v[..=m].fill(0.0);
    w.p[..=m].fill(0);
    w.way[..=m].fill(0);
    w.u[0] = 0.0;
    let mut todo = std::mem::take(&mut w.todo);
    todo.clear();
    for i in 1..=k {
        let arow = rows.row(i - 1);
        let mut mn = arow[0];
        let mut jm = 0;
        for j in 1..m {
            if arow[j] < mn {
                mn = arow[j];
                jm = j;
            }
        }
        w.u[i] = mn;
        if w.p[jm + 1] == 0 {
            w.p[jm + 1] = i;
        } else {
            todo.push(i);
        }
    }
    for &i in &todo {
        hung_augment(rows, m, i, &mut w.u, &mut w.v, &mut w.minv, &mut w.p, &mut w.way, &mut w.used);
    }
    w.todo = todo;
    finish(a, k, m, &w.p, row2col)
}

// ---------------------------------------------------------------------------------------
// Auction with an exact finish.
//
// Rectangular problems are padded to m x m with m - k zero-cost rows.  The auction ends
// eps-optimal, not optimal, so its prices seed a Hungarian finish: (1) tighten prices,
// (2) set v_j = -price_j and u_i = min_j (c_ij - v_j), a feasible dual, (3) augment the
// remaining rows along shortest paths.
// ---------------------------------------------------------------------------------------

#[derive(Default)]
pub struct AuctionWork {
    price: Vec<f64>,
    zero: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    minv: Vec<f64>,
    owner: Vec<i32>,
    assigned: Vec<usize>,
    queue: Vec<usize>,
    p: Vec<usize>,
    way: Vec<usize>,
    todo: Vec<usize>,
    used: Vec<bool>,
}

// eps schedule, relative to the cost range
const AUCTION_EPS0: f64 = 0.05;
const AUCTION_EPSF: f64 = 1e-3;
const AUCTION_THETA: f64 = 8.0;

pub fn lap_auction(a: &[f64], k: usize, m: usize, row2col: &mut [i32], w: &mut AuctionWork) -> f64 {
    let n = m;
    if w.price.len() < n + 1 {
        let l = n + 1;
        w.price.resize(l, 0.0);
        w.zero = vec![0.0; l];
        w.u.resize(l, 0.0);
        w.v.resize(l, 0.0);
        w.minv.resize(l, 0.0);
        w.owner.resize(l, 0);
        w.assigned.resize(l, 0);
        w.queue.resize(l, 0);
        w.p.resize(l, 0);
        w.way.resize(l, 0);
        w.used.resize(l, false);
    }
    let zero = std::mem::take(&mut w.zero);
    let rows = Rows { a, k, m, zero: &zero };
    let mut cmin = INF;
    let mut cmax = -INF;
    for &x in &a[..k * m] {
        cmin = cmin.min(x);
        cmax = cmax.max(x);
    }
    if k < m {
        cmin = cmin.min(0.0);
        cmax = cmax.max(0.0);
    }
    let range = cmax - cmin;
    w.price[..n].fill(0.0);
    for i in 0..n {
        w.assigned[i] = i;
    }
    if range > 0.0 && n > 1 {
        let mut eps = range * AUCTION_EPS0;
        let epsf = range * AUCTION_EPSF;
        loop {
            w.owner[..n].fill(-1);
            for i in 0..n {
                w.queue[i] = i; // circular queue, full: head == tail
            }
            let (mut qh, mut qt, mut nq) = (0usize, 0usize, n);
            while nq > 0 {
                let i = w.queue[qh];
                qh = if qh + 1 == n { 0 } else { qh + 1 };
                nq -= 1;
                let r = rows.row(i);
                let (mut b1, mut b2) = (INF, INF);
                let mut j1 = 0;
                for j in 0..n {
                    let x = r[j] + w.price[j];
                    if x < b2 {
                        if x < b1 {
                            b2 = b1;
                            b1 = x;
                            j1 = j;
                        } else {
                            b2 = x;
                        }
                    }
                }
                w.price[j1] += (b2 - b1) + eps;
                let prev = w.owner[j1];
                w.owner[j1] = i as i32;
                w.assigned[i] = j1;
                if prev >= 0 {
                    w.queue[qt] = prev as usize;
                    qt = if qt + 1 == n { 0 } else { qt + 1 };
                    nq += 1;
                }
            }
            if eps <= epsf {
                break;
            }
            eps = (eps / AUCTION_THETA).max(epsf);
        }
    }
    // 1. tighten
    for i in 0..n {
        let r = rows.row(i);
        let ja = w.assigned[i];
        let mut m2 = INF;
        for j in 0..n {
            if j != ja {
                m2 = m2.min(r[j] + w.price[j]);
            }
        }
        if r[ja] + w.price[ja] > m2 {
            w.price[ja] = m2 - r[ja];
        }
    }
    // 2. feasible dual and tight initial matching (1-based arrays as in lap_hungarian)
    w.v[0] = 0.0;
    w.p[..=n].fill(0);
    w.way[..=n].fill(0);
    for j in 0..n {
        w.v[j + 1] = -w.price[j];
    }
    w.todo.clear();
    for i in 0..n {
        let r = rows.row(i);
        let mut mn = INF;
        let mut jm = 0;
        for j in 0..n {
            let x = r[j] + w.price[j];
            if x < mn {
                mn = x;
                jm = j;
            }
        }
        w.u[i + 1] = mn;
        let ja = w.assigned[i];
        if r[ja] + w.price[ja] <= mn && w.p[ja + 1] == 0 {
            w.p[ja + 1] = i + 1;
        } else if w.p[jm + 1] == 0 {
            w.p[jm + 1] = i + 1;
        } else {
            w.todo.push(i + 1);
        }
    }
    // 3. shortest augmenting paths for the unmatched rows
    let todo = std::mem::take(&mut w.todo);
    for &i in &todo {
        hung_augment(rows, n, i, &mut w.u, &mut w.v, &mut w.minv, &mut w.p, &mut w.way, &mut w.used);
    }
    w.todo = todo;
    for j in 1..=n {
        if w.p[j] != 0 && w.p[j] <= k {
            row2col[w.p[j] - 1] = (j - 1) as i32;
        }
    }
    let mut total = 0.0;
    for r in 0..k {
        total += a[r * m + row2col[r] as usize];
    }
    w.zero = zero;
    total
}

// ---------------------------------------------------------------------------------------
// Geometric window solver for squared-distance costs c_ij = |p_i - q_j|^2 between k points
// and m cells.  Exact like lap_hungarian; the geometry only builds the starting duals:
//   1. Quantile start: per axis, the optimal 1D map (sorted points to sorted cells) has a
//      convex potential psi; the start is the separable sum of both axes' potentials
//      v(q) = |q|^2 - 2 psi(q), in window-centred coordinates.
//   2. Row reduction, greedy matching on each row's argmin, column reduction.
//   3. Kuhn's augmenting paths restricted to tight edges for the rows still free.
//   4. Shortest augmenting paths (Crouse 2016 form: Dijkstra over a shrinking list of
//      unscanned columns, lazy dual updates, ties broken towards free columns).
// Rectangular problems (k < m) are padded to m x m with zero-cost rows when they use the
// geometric start.  Without geometry the start is v = 0.
// ---------------------------------------------------------------------------------------

#[derive(Default)]
pub struct GeoWork {
    u: Vec<f64>,
    v: Vec<f64>,
    spc: Vec<f64>,
    dist: Vec<f64>,
    zero: Vec<f64>,
    ps: Vec<f64>,
    cs: Vec<f64>,
    keys: Vec<u64>,
    cv: Vec<f64>,
    psi: Vec<f64>,
    scanned: Vec<usize>,
    imp: Vec<u64>,
    walk: Vec<(usize, usize)>,
    masks: Vec<u64>,
    row4col: Vec<i32>,
    col4row: Vec<i32>,
    srows: Vec<usize>,
    todo: Vec<usize>,
    rest: Vec<usize>,
    tight: Vec<u64>,
    tight_ok: Vec<bool>,
    seen: Vec<u64>,
    stk_row: Vec<usize>,
    stk_cur: Vec<usize>,
}

impl GeoWork {
    fn ensure(&mut self, m: usize) {
        if self.u.len() < m {
            let words = m.div_ceil(64);
            self.u.resize(m, 0.0);
            self.v.resize(m, 0.0);
            self.spc.resize(m, 0.0);
            self.dist.resize(m, 0.0);
            self.zero = vec![0.0; m];
            self.ps.resize(m, 0.0);
            self.cs.resize(m, 0.0);
            self.keys.resize(m, 0);
            self.scanned.resize(m, 0);
            self.imp.resize(m * words, 0);
            self.row4col.resize(m, 0);
            self.col4row.resize(m, 0);
            self.srows.resize(m, 0);
            self.tight.resize(m * words, 0);
            self.tight_ok.resize(m, false);
            self.seen.resize(words, 0);
            self.masks.resize(2 * words, 0);
        }
    }
}

/// Sort doubles (no NaN) through integer keys with the same order, which is faster than
/// comparing doubles in a closure.
fn sort_f64(x: &mut [f64], keys: &mut [u64]) {
    let keys = &mut keys[..x.len()];
    for (k, &v) in keys.iter_mut().zip(x.iter()) {
        let b = v.to_bits();
        *k = if b >> 63 == 1 { !b } else { b | (1 << 63) };
    }
    keys.sort_unstable();
    for (v, &k) in x.iter_mut().zip(keys.iter()) {
        *v = f64::from_bits(if k >> 63 == 1 { k & !(1 << 63) } else { !k });
    }
}

/// `v_j` = sum over axes of `(q_j^2 - 2 psi(q_j))`, coordinates centred on the cells' mean.
fn geo_quantile_duals(p: &[f64], c: &[f64], k: usize, m: usize, v: &mut [f64], w: &mut GeoWork) {
    let mut c0 = [0.0f64; 2];
    for j in 0..m {
        c0[0] += c[2 * j];
        c0[1] += c[2 * j + 1];
    }
    c0[0] /= m as f64;
    c0[1] /= m as f64;
    v[..m].fill(0.0);
    for t in 0..2 {
        let ps = &mut w.ps[..k];
        let cs = &mut w.cs[..m];
        for i in 0..k {
            ps[i] = p[2 * i + t] - c0[t];
        }
        for j in 0..m {
            cs[j] = c[2 * j + t] - c0[t];
        }
        sort_f64(ps, &mut w.keys);
        sort_f64(cs, &mut w.keys);
        w.cv.clear();
        w.psi.clear();
        let mut acc = 0.0;
        let mut j = 0;
        while j < m {
            let mut e = j;
            while e < m && cs[e] == cs[j] {
                e += 1;
            }
            if let Some(&last) = w.cv.last() {
                // point quantile at cumulative cell mass j / m (linear interpolation)
                let pos = j as f64 / m as f64 * k as f64 - 0.5;
                let q = if pos <= 0.0 {
                    ps[0]
                } else if pos >= (k as f64 - 1.0) {
                    ps[k - 1]
                } else {
                    let lo = pos as usize;
                    ps[lo] + (pos - lo as f64) * (ps[lo + 1] - ps[lo])
                };
                acc += (cs[j] - last) * q;
            }
            w.cv.push(cs[j]);
            w.psi.push(acc);
            j = e;
        }
        for j in 0..m {
            let cc = c[2 * j + t] - c0[t];
            let idx = w.cv.partition_point(|&x| x < cc);
            v[j] += cc * cc - 2.0 * w.psi[idx];
        }
    }
}

/// One shortest augmenting path from free row `cur` (Dijkstra over the columns), then the dual
/// update and augmentation.
///
/// Each step relaxes all `m` columns with a plain minimum and selects the next column with a
/// vector minimum, so neither loop branches on the data.  A scanned column is marked by
/// `spc[j] = -inf` (no relaxation lowers it further and it is never selected again) and keeps its
/// distance in `dist[j]`.  Instead of a predecessor per column, step `s` records which columns
/// its row improved (`imp`, one bitmask per step); the predecessor of a column is the row of the
/// last step that improved it.  `free` has a bit per free column; the sink's bit is cleared.
#[allow(clippy::too_many_arguments)]
fn geo_augment(
    rows: Rows, m: usize, cur: usize, u: &mut [f64], v: &mut [f64], spc: &mut [f64], dist: &mut [f64],
    scanned: &mut [usize], row4col: &mut [i32], col4row: &mut [i32], srows: &mut [usize], imp: &mut [u64],
    free: &mut [u64], eqm: &mut [u64], walk: &mut Vec<(usize, usize)>,
) {
    let words = m.div_ceil(64);
    let (v, spc, dist, row4col) = (&mut v[..m], &mut spc[..m], &mut dist[..m], &mut row4col[..m]);
    spc.fill(INF);
    let (mut nsr, mut i) = (0usize, cur);
    let mut min_val = 0.0;
    let sink;
    loop {
        srows[nsr] = i;
        let r = &rows.row(i)[..m];
        let lowest = crate::kernels::simd::relax(min_val, u[i], r, v, spc, &mut imp[nsr * words..(nsr + 1) * words]);
        // the column that attains it, a free one if there is a tie
        crate::kernels::simd::eq_mask(spc, lowest, eqm);
        let mut index = usize::MAX;
        for (wd, (&e, &f)) in eqm[..words].iter().zip(&free[..words]).enumerate() {
            if e & f != 0 {
                index = wd * 64 + (e & f).trailing_zeros() as usize;
                break;
            }
            if e != 0 && index == usize::MAX {
                index = wd * 64 + e.trailing_zeros() as usize;
            }
        }
        if index == usize::MAX {
            // only unreachable columns are left (not possible with finite costs)
            index = (0..m).find(|&j| spc[j] != f64::NEG_INFINITY).unwrap();
        }
        min_val = lowest;
        let j = index;
        dist[j] = lowest;
        scanned[nsr] = j;
        spc[j] = f64::NEG_INFINITY;
        nsr += 1;
        if row4col[j] < 0 {
            sink = j;
            break;
        }
        i = row4col[j] as usize;
    }
    // the augmenting path: a column's predecessor is the row of the last step that improved it
    walk.clear();
    let mut j = sink;
    let mut s = nsr - 1; // steps after the one that scanned j cannot have improved it
    loop {
        while imp[s * words + j / 64] >> (j % 64) & 1 == 0 {
            s -= 1;
        }
        let ii = srows[s];
        walk.push((j, ii));
        if ii == cur {
            break;
        }
        j = col4row[ii] as usize;
    }
    u[cur] += min_val;
    for s in 1..nsr {
        u[srows[s]] += min_val - dist[col4row[srows[s]] as usize];
    }
    for &j in &scanned[..nsr] {
        v[j] -= min_val - dist[j];
    }
    for &(j, ii) in walk.iter() {
        row4col[j] = ii as i32;
        col4row[ii] = j as i32;
    }
    free[sink / 64] &= !(1u64 << (sink % 64));
}

/// Windows with empty cells (k < m) are solved as the rectangular problem from v = 0 when
/// they look uniform (few rows collide on their cheapest cell): padding them would add one
/// shortest-path search per empty cell.  Clustered ones are padded and use the geometric start.
const GEO_RECT_COLLIDE: f64 = 0.5;

/// Row reduction `u_i = min_j (c_ij - v_j)` and greedy matching on each row's argmin.
fn geo_greedy(rows: Rows, m: usize, n: usize, w: &mut GeoWork) {
    w.row4col[..m].fill(-1);
    w.todo.clear();
    let v = &w.v[..m];
    for i in 0..n {
        let r = &rows.row(i)[..m];
        let mn = crate::kernels::simd::diff_min(r, v);
        let jm = crate::kernels::simd::diff_eq_first(r, v, mn).unwrap_or(0);
        w.u[i] = mn;
        if w.row4col[jm] < 0 {
            w.row4col[jm] = i as i32;
            w.col4row[i] = jm as i32;
        } else {
            w.col4row[i] = -1;
            w.todo.push(i);
        }
    }
}

/// Kuhn's augmenting paths on tight edges (`c_ij - u_i - v_j <= 0`) for the rows in `w.todo`
/// (iterative DFS, one visit per column and root).  The tight columns of a row are a bitmask,
/// made when the row is first visited; the duals do not change during this step.  Rows without
/// a path go to `w.rest`.
fn geo_kuhn(rows: Rows, m: usize, n: usize, w: &mut GeoWork) {
    let words = m.div_ceil(64);
    w.tight_ok[..n].fill(false);
    w.rest.clear();
    let todo = std::mem::take(&mut w.todo);
    for &i0 in &todo {
        w.seen[..words].fill(0);
        w.stk_row.clear();
        w.stk_row.push(i0);
        w.stk_cur.clear();
        w.stk_cur.push(0);
        let mut found = false;
        while let Some(&i) = w.stk_row.last() {
            if !w.tight_ok[i] {
                let r = &rows.row(i)[..m];
                let ui = w.u[i];
                crate::kernels::simd::tight_mask(r, ui, &w.v[..m], &mut w.tight[i * words..(i + 1) * words]);
                w.tight_ok[i] = true;
            }
            let top = w.stk_cur.len() - 1;
            // next tight, unseen column at or after the cursor
            let mut next = None;
            let mut wd = w.stk_cur[top] / 64;
            let mut from = w.stk_cur[top] % 64;
            while wd < words {
                let bits = w.tight[i * words + wd] & !w.seen[wd] & (u64::MAX << from);
                if bits != 0 {
                    next = Some(wd * 64 + bits.trailing_zeros() as usize);
                    break;
                }
                wd += 1;
                from = 0;
            }
            let Some(j) = next else {
                w.stk_row.pop();
                w.stk_cur.pop();
                continue;
            };
            w.seen[j / 64] |= 1 << (j % 64);
            if w.row4col[j] < 0 {
                let mut jj = j as i32;
                for s in (0..w.stk_row.len()).rev() {
                    let ii = w.stk_row[s];
                    let old = w.col4row[ii];
                    w.row4col[jj as usize] = ii as i32;
                    w.col4row[ii] = jj;
                    jj = old;
                }
                found = true;
                break;
            }
            w.stk_cur[top] = j + 1;
            w.stk_row.push(w.row4col[j] as usize);
            w.stk_cur.push(0);
        }
        if !found {
            w.rest.push(i0);
        }
    }
    w.todo = todo;
}

/// `p` and `c` (row-major `(x, y)` pairs of the window's points and cells) enable the
/// geometric start; without them the start is `v = 0`.
pub fn lap_geometric(
    a: &[f64], k: usize, m: usize, row2col: &mut [i32], w: &mut GeoWork, p: Option<&[f64]>, c: Option<&[f64]>,
) -> f64 {
    w.ensure(m);
    let zero = std::mem::take(&mut w.zero);
    let rows = Rows { a, k, m, zero: &zero };
    let geometry = p.is_some() && c.is_some() && k > 0;
    let mut n = m; // rows: square or padded
    if k < m {
        w.v[..m].fill(0.0);
        geo_greedy(rows, m, k, w);
        if !geometry || (w.todo.len() as f64) <= GEO_RECT_COLLIDE * k as f64 {
            n = k;
        }
    }
    if n == m {
        // 1. quantile start (square or padded)
        if geometry {
            let mut v = std::mem::take(&mut w.v);
            geo_quantile_duals(p.unwrap(), c.unwrap(), k, m, &mut v, w);
            w.v = v;
        } else {
            w.v[..m].fill(0.0);
        }
        geo_greedy(rows, m, n, w);
        // column reduction v_j = min_i (c_ij - u_i): keeps the duals feasible, never lowers v,
        // and leaves the greedy edges tight (row by row, so the inner loop is contiguous)
        if !w.todo.is_empty() {
            let v = &mut w.v[..m];
            v.fill(INF);
            for i in 0..n {
                let r = &rows.row(i)[..m];
                let ui = w.u[i];
                crate::kernels::simd::col_reduce(r, ui, v);
            }
        }
    }
    if !w.todo.is_empty() {
        // 3. Kuhn's augmenting paths on tight edges
        geo_kuhn(rows, m, n, w);
        // 4. shortest augmenting paths for the rest
        let rest = std::mem::take(&mut w.rest);
        if !rest.is_empty() {
            let words = m.div_ceil(64);
            let (free, eqm) = w.masks.split_at_mut(words);
            for (wd, f) in free.iter_mut().enumerate() {
                let mut bits = 0u64;
                for j in wd * 64..(wd * 64 + 64).min(m) {
                    bits |= ((w.row4col[j] < 0) as u64) << (j - wd * 64);
                }
                *f = bits;
            }
            for &i in &rest {
                geo_augment(
                    rows, m, i, &mut w.u, &mut w.v, &mut w.spc, &mut w.dist, &mut w.scanned, &mut w.row4col,
                    &mut w.col4row, &mut w.srows, &mut w.imp, free, eqm, &mut w.walk,
                );
            }
        }
        w.rest = rest;
    }
    let mut total = 0.0;
    for r in 0..k {
        row2col[r] = w.col4row[r];
        total += a[r * m + w.col4row[r] as usize];
    }
    w.zero = zero;
    total
}

// ---------------------------------------------------------------------------------------
// Jonker-Volgenant (1987) dense LAP: column reduction, reduction transfer, two rounds of
// augmenting row reduction, then Dijkstra-style augmentation.  Rectangular problems are
// solved as m x m with m - k virtual zero-cost rows.
// ---------------------------------------------------------------------------------------

#[derive(Default)]
pub struct JvWork {
    v: Vec<f64>,
    d: Vec<f64>,
    rowsol: Vec<i32>,
    colsol: Vec<i32>,
    freer: Vec<usize>,
    collist: Vec<usize>,
    pred: Vec<usize>,
    matches: Vec<i32>,
}

// The scan bounds grow inside the loops on purpose, as in the published algorithm.
#[allow(clippy::mut_range_bound)]
pub fn lap_jv(a: &[f64], k: usize, m: usize, row2col: &mut [i32], w: &mut JvWork) -> f64 {
    let n = m;
    grow(&mut w.v, n);
    grow(&mut w.d, n);
    grow(&mut w.rowsol, n);
    grow(&mut w.colsol, n);
    grow(&mut w.freer, n);
    grow(&mut w.collist, n);
    grow(&mut w.pred, n);
    grow(&mut w.matches, n);
    let JvWork { v, d, rowsol, colsol, freer, collist, pred, matches } = w;
    let cost = |i: usize, j: usize| -> f64 { if i < k { a[i * m + j] } else { 0.0 } };
    matches[..n].fill(0);
    // column reduction
    for j in (0..n).rev() {
        let mut mn = cost(0, j);
        let mut imin = 0;
        for i in 1..n {
            let c = cost(i, j);
            if c < mn {
                mn = c;
                imin = i;
            }
        }
        v[j] = mn;
        matches[imin] += 1;
        if matches[imin] == 1 {
            rowsol[imin] = j as i32;
            colsol[j] = imin as i32;
        } else if v[j] < v[rowsol[imin] as usize] {
            let j1 = rowsol[imin] as usize;
            rowsol[imin] = j as i32;
            colsol[j] = imin as i32;
            colsol[j1] = -1;
        } else {
            colsol[j] = -1;
        }
    }
    // reduction transfer
    let mut numfree = 0usize;
    for i in 0..n {
        if matches[i] == 0 {
            freer[numfree] = i;
            numfree += 1;
        } else if matches[i] == 1 {
            let j1 = rowsol[i] as usize;
            let mut mn = INF;
            for j in 0..n {
                if j != j1 {
                    mn = mn.min(cost(i, j) - v[j]);
                }
            }
            if mn < INF {
                v[j1] -= mn;
            }
        }
    }
    // augmenting row reduction (two passes); the guard bounds rare float ping-pong
    for _ in 0..2 {
        let mut kk = 0usize;
        let prvnumfree = numfree;
        numfree = 0;
        let mut guard: i64 = 0;
        let guard_max: i64 = 8 * (n as i64) * (n as i64);
        while kk < prvnumfree {
            let i = freer[kk];
            kk += 1;
            let mut umin = cost(i, 0) - v[0];
            let mut usubmin = INF;
            let mut j1 = 0usize;
            let mut j2: i64 = -1;
            for j in 1..n {
                let h = cost(i, j) - v[j];
                if h < usubmin {
                    if h >= umin {
                        usubmin = h;
                        j2 = j as i64;
                    } else {
                        usubmin = umin;
                        umin = h;
                        j2 = j1 as i64;
                        j1 = j;
                    }
                }
            }
            let mut i0 = colsol[j1];
            let strict = umin < usubmin;
            if strict {
                v[j1] -= usubmin - umin;
            } else if i0 > -1 && j2 >= 0 {
                j1 = j2 as usize;
                i0 = colsol[j1];
            }
            rowsol[i] = j1 as i32;
            colsol[j1] = i as i32;
            if i0 > -1 {
                if strict {
                    guard += 1;
                }
                if strict && guard < guard_max {
                    kk -= 1;
                    freer[kk] = i0 as usize;
                } else {
                    freer[numfree] = i0 as usize;
                    numfree += 1;
                }
            }
        }
    }
    // augmentation
    for f in 0..numfree {
        let freerow = freer[f];
        for j in (0..n).rev() {
            d[j] = cost(freerow, j) - v[j];
            pred[j] = freerow;
            collist[j] = j;
        }
        let (mut low, mut up) = (0usize, 0usize);
        let mut last: i64 = 0;
        let mut endofpath = 0usize;
        let mut found = false;
        let mut mn = 0.0;
        loop {
            if up == low {
                last = low as i64 - 1;
                mn = d[collist[up]];
                up += 1;
                for kx in up..n {
                    let j = collist[kx];
                    let h = d[j];
                    if h <= mn {
                        if h < mn {
                            up = low;
                            mn = h;
                        }
                        collist[kx] = collist[up];
                        collist[up] = j;
                        up += 1;
                    }
                }
                for kx in low..up {
                    if colsol[collist[kx]] < 0 {
                        endofpath = collist[kx];
                        found = true;
                        break;
                    }
                }
            }
            if !found {
                let j1 = collist[low];
                low += 1;
                let i = colsol[j1] as usize;
                let h = cost(i, j1) - v[j1] - mn;
                for kx in up..n {
                    let j = collist[kx];
                    let v2 = cost(i, j) - v[j] - h;
                    if v2 < d[j] {
                        pred[j] = i;
                        if v2 == mn {
                            if colsol[j] < 0 {
                                endofpath = j;
                                found = true;
                                break;
                            }
                            collist[kx] = collist[up];
                            collist[up] = j;
                            up += 1;
                        }
                        d[j] = v2;
                    }
                }
            }
            if found {
                break;
            }
        }
        for kx in 0..=last {
            if kx < 0 {
                continue;
            }
            let j1 = collist[kx as usize];
            v[j1] += d[j1] - mn;
        }
        loop {
            let i = pred[endofpath];
            colsol[endofpath] = i as i32;
            let j1 = endofpath;
            endofpath = rowsol[i] as usize;
            rowsol[i] = j1 as i32;
            if i == freerow {
                break;
            }
        }
    }
    let mut total = 0.0;
    for r in 0..k {
        row2col[r] = rowsol[r];
        total += a[r * m + rowsol[r] as usize];
    }
    total
}

/// A window solver with its work space.
pub struct WindowSolver {
    pub solver: Solver,
    lw: LapWork,
    jw: JvWork,
    aw: AuctionWork,
    gw: GeoWork,
}

impl WindowSolver {
    pub fn new(solver: Solver) -> Self {
        WindowSolver {
            solver,
            lw: LapWork::default(),
            jw: JvWork::default(),
            aw: AuctionWork::default(),
            gw: GeoWork::default(),
        }
    }

    /// Solve the `k x m` row-major cost matrix `a`; `p` and `c` are the coordinates of the
    /// points and cells (`(x, y)` pairs), used by the geometric solver.
    pub fn solve(
        &mut self, a: &[f64], k: usize, m: usize, row2col: &mut [i32], p: Option<&[f64]>, c: Option<&[f64]>,
    ) -> f64 {
        match self.solver {
            Solver::Jv => lap_jv(a, k, m, row2col, &mut self.jw),
            Solver::HungarianGreedy => lap_hungarian_greedy(a, k, m, row2col, &mut self.lw),
            Solver::Auction => lap_auction(a, k, m, row2col, &mut self.aw),
            Solver::Geometric => lap_geometric(a, k, m, row2col, &mut self.gw, p, c),
            Solver::Hungarian => lap_hungarian(a, k, m, row2col, &mut self.lw),
        }
    }
}
