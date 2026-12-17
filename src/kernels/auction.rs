//! Sparse epsilon-scaling auction for the point-to-cell assignment (used by the exact solver).
//!
//! Persons `0..N` are the points; each has an explicit sorted list of candidate cells and pays
//! `c(i, j) = |p_i - c_j|^2`.  Persons `N..M` are dummies that stand for the surplus cells: a
//! dummy pays 0 on every cell.  With the dummies the problem is square.
//!
//! A person prefers the cell `j` that minimizes `c(i, j) - v[j]`.  A bid takes the best cell
//! `j1` and lowers `v[j1]` by `(second best - best) + eps`, which displaces the previous
//! owner.  Potentials only ever decrease.  The invariant is eps-complementary slackness: every
//! assigned person is within `eps` of its best candidate.  When all persons are assigned,
//! `cost <= sum_i min_j (c_ij - v_j) + sum_j v_j + M * eps`.
//!
//! `run` lowers eps geometrically.  After `add_arcs`, `repair` gives each point that has a
//! better cell a shortest augmenting path instead of bidding.  The dummies bid as one: `level`
//! caps the potential of every dummy-held cell (see `pot`).

use crate::kernels::mem::{huge, huge_copy, huge_with_capacity};
use crate::kernels::parallel::{Chunks, Shared, resolve_threads, run_team};
use crate::kernels::schedule::Problem;
use crate::{Error, Result};
use std::cmp::{Ordering, Reverse};

use std::collections::BinaryHeap;
use crate::time::Instant;

const INF: f64 = f64::INFINITY;
const HUB: i32 = -2;

/// `(potential, cell)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry(f64, i32);

/// `(x, j)` as one integer whose order is that of `x`, then `j` (the doubles are never NaN), so
/// that the heaps compare a single `u128`.  `unpack` returns the exact double.
#[inline(always)]
fn pack(x: f64, j: i32) -> u128 {
    let b = x.to_bits();
    let k = if b >> 63 == 1 { !b } else { b | (1 << 63) };
    (k as u128) << 32 | ((j as u32) ^ 0x8000_0000) as u128
}

#[inline(always)]
fn unpack(p: u128) -> Entry {
    let k = (p >> 32) as u64;
    let b = if k >> 63 == 1 { k & !(1 << 63) } else { !k };
    Entry(f64::from_bits(b), ((p as u32) ^ 0x8000_0000) as i32)
}

/// Candidate cells of point `i`: the usable cells of the `(2 radius + 1)^2` lattice block around
/// its cell in `cell0` (so `cell0` itself is always a candidate) and the `k` nearest usable cells
/// in the 5 x 5 block around the point.  Sorted and unique, written to `buf`.
#[allow(clippy::too_many_arguments)]
fn candidate_row(
    i: usize, w: usize, h: usize, p: &[f64], c: &[f64], grid: &[i32], cell0: &[i32], px: f64, py: f64, k: usize,
    radius: i64, buf: &mut Vec<i32>, nearest: &mut Vec<(f64, i32)>,
) {
    buf.clear();
    let b = cell0[i] as usize;
    // lround: halfway cases away from zero, as `f64::round`
    let bx = (c[2 * b] / px).round() as i64;
    let by = (c[2 * b + 1] / py).round() as i64;
    for y in (by - radius).max(0)..=(by + radius).min(h as i64 - 1) {
        for x in (bx - radius).max(0)..=(bx + radius).min(w as i64 - 1) {
            let j = grid[y as usize * w + x as usize];
            if j >= 0 {
                buf.push(j);
            }
        }
    }
    if k > 0 {
        nearest.clear();
        let fx = (p[2 * i] / px).max(0.0).min((w - 1) as f64);
        let fy = (p[2 * i + 1] / py).max(0.0).min((h - 1) as f64);
        let qx = fx.round() as i64;
        let qy = fy.round() as i64;
        for y in (qy - 2).max(0)..=(qy + 2).min(h as i64 - 1) {
            for x in (qx - 2).max(0)..=(qx + 2).min(w as i64 - 1) {
                let j = grid[y as usize * w + x as usize];
                if j < 0 {
                    continue;
                }
                let ex = p[2 * i] - c[2 * j as usize];
                let ey = p[2 * i + 1] - c[2 * j as usize + 1];
                nearest.push((ex * ex + ey * ey, j));
            }
        }
        if nearest.len() > k {
            nearest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            nearest.truncate(k);
        }
        buf.extend(nearest.iter().map(|q| q.1));
    }
    buf.sort_unstable();
    buf.dedup();
}

pub struct SparseAuction {
    n: usize,
    m: usize,
    p: Vec<f64>, // own copies, on huge pages; points in internal order
    c: Vec<f64>,
    perm: Vec<i32>, // internal point -> external point
    inv: Vec<i32>,  // external point -> internal point
    start: Vec<usize>, // CSR of candidate cells per point
    adj: Vec<i32>,
    v: Vec<f64>,       // cell potentials; read them through pot()
    pcell: Vec<i32>,   // person -> cell or -1 (M persons)
    occ: Vec<i32>,     // cell -> person or -1
    slack: Vec<f64>,   // per person: an upper bound on how far it is from its best candidate
    dirty: Vec<bool>,  // per point: moved, got arcs or had its cell's potential changed since take_dirty()
    solo: Vec<f64>,    // per point with a single candidate: its last step (allocated on first use)
    dheld: Vec<bool>,  // per cell: held by a dummy (surplus cells only)
    level: f64,        // cap on the potential of dummy-held cells
    heap: BinaryHeap<u128>, // lazy max-heap (packed) of (v[j], j), one entry per cell no dummy holds
    /// Work counters: auction bids, augmenting paths, cells they popped.
    pub bids: i64,
    pub paths: i64,
    pub pops: i64,
    dist: Vec<f64>,
    pred: Vec<i32>,
    done: Vec<bool>,
    threads: usize,
}

impl SparseAuction {
    /// Build the candidate arcs and start from the assignment `cell0` (the dummies take the
    /// cells it leaves empty) with potentials `v0`.  `pitch` is the cell pitch of the grid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pb: &Problem, cell0: &[i32], v0: &[f64], pitch: (f64, f64), k: usize, radius: i32, threads: usize,
    ) -> Result<Self> {
        if cell0.len() != pb.n || v0.len() != pb.m {
            return Err(Error::invalid("cell0 must have length N and v0 length M"));
        }
        if pb.n > pb.m {
            return Err(Error::invalid("more points than cells"));
        }
        if !(pitch.0 > 0.0) || !(pitch.1 > 0.0) || radius < 0 {
            return Err(Error::invalid("bad pitch or radius"));
        }
        if cell0.iter().any(|&c| c < 0 || c as usize >= pb.m) {
            return Err(Error::invalid("cell0 out of range"));
        }
        let nthreads = resolve_threads(threads);
        let n = pb.n;
        // Points are numbered internally in the order of their starting cells, so that persons
        // that bid one after the other touch neighbouring cells (the arrays stay in cache).
        let mut owner = vec![-1i32; pb.m];
        for (i, &c) in cell0.iter().enumerate() {
            if std::mem::replace(&mut owner[c as usize], i as i32) >= 0 {
                return Err(Error::invalid("cell0 is not a valid assignment"));
            }
        }
        let perm: Vec<i32> = owner.iter().copied().filter(|&i| i >= 0).collect();
        drop(owner);
        let mut inv = vec![0i32; n];
        for (t, &i) in perm.iter().enumerate() {
            inv[i as usize] = t as i32;
        }
        let mut p: Vec<f64> = huge_with_capacity(2 * n);
        for &i in &perm {
            p.extend_from_slice(&pb.p[2 * i as usize..2 * i as usize + 2]);
        }
        let cell0: Vec<i32> = perm.iter().map(|&i| cell0[i as usize]).collect();
        let cell0 = &cell0[..];
        let mut start = vec![0usize; n + 1];
        let mut adj: Vec<i32> = Vec::new();
        // two passes (count, fill) so the rows can be built in parallel without a buffer per point
        for pass in 0..2 {
            let chunks = Chunks::new(n as i64, 1024);
            let start_s = Shared::new(&mut start);
            let adj_s = Shared::new(&mut adj);
            run_team(nthreads, |_| {
                let mut buf = Vec::new();
                let mut nearest = Vec::new();
                while let Some((lo, hi)) = chunks.take() {
                    for i in lo as usize..hi as usize {
                        candidate_row(
                            i, pb.w, pb.h, &p, pb.c, pb.grid, cell0, pitch.0, pitch.1, k, radius as i64, &mut buf,
                            &mut nearest,
                        );
                        // SAFETY: row `i` is built by exactly one thread; in the second pass the
                        // ranges `start[i]..start[i + 1]` are disjoint and `start` is read-only.
                        unsafe {
                            if pass == 0 {
                                *start_s.at(i + 1) = buf.len();
                            } else {
                                std::ptr::copy_nonoverlapping(buf.as_ptr(), adj_s.ptr().add(*start_s.ptr().add(i)), buf.len());
                            }
                        }
                    }
                }
            });
            if pass == 0 {
                for i in 0..n {
                    start[i + 1] += start[i];
                }
                adj = huge(start[n], 0);
            }
        }
        let mut a = SparseAuction {
            n,
            m: pb.m,
            p,
            c: huge_copy(pb.c),
            perm,
            inv,
            start,
            adj,
            v: huge_copy(v0),
            pcell: huge(pb.m, -1),
            occ: huge(pb.m, -1),
            slack: huge(pb.m, INF),
            dirty: huge(n, true),
            solo: Vec::new(),
            dheld: Vec::new(),
            level: INF,
            heap: BinaryHeap::new(),
            bids: 0,
            paths: 0,
            pops: 0,
            dist: Vec::new(),
            pred: Vec::new(),
            done: Vec::new(),
            threads: nthreads,
        };
        a.init(cell0)?;
        Ok(a)
    }

    #[inline(always)]
    fn cost(&self, i: usize, j: usize) -> f64 {
        let dx = self.p[2 * i] - self.c[2 * j];
        let dy = self.p[2 * i + 1] - self.c[2 * j + 1];
        dx * dx + dy * dy
    }

    #[inline(always)]
    fn pot(&self, j: usize) -> f64 {
        if !self.dheld.is_empty() && self.dheld[j] { self.v[j].min(self.level) } else { self.v[j] }
    }

    fn init(&mut self, cell0: &[i32]) -> Result<()> {
        let (n, m) = (self.n, self.m);
        for i in 0..n {
            let j = cell0[i];
            if j < 0 || j as usize >= m || self.occ[j as usize] >= 0 {
                return Err(Error::invalid("cell0 is not a valid assignment"));
            }
            if self.adj[self.start[i]..self.start[i + 1]].binary_search(&j).is_err() {
                return Err(Error::invalid("cell0 is not among the candidate arcs"));
            }
            self.occ[j as usize] = i as i32;
            self.pcell[i] = j;
        }
        if m > n {
            self.dheld = huge(m, false);
            let mut held: Vec<u128> = Vec::with_capacity(n);
            let mut x = n;
            for j in 0..m {
                if self.occ[j] < 0 {
                    self.occ[j] = x as i32;
                    self.pcell[x] = j as i32;
                    x += 1;
                    self.dheld[j] = true;
                } else {
                    held.push(pack(self.v[j], j as i32));
                }
            }
            self.heap = BinaryHeap::from(held);
        }
        Ok(())
    }

    /// Best cell that no dummy holds.  Keys only go stale upwards (potentials only decrease),
    /// so a stale top is re-inserted with its true key.
    fn heap_top(&mut self) -> Entry {
        loop {
            let t = unpack(*self.heap.peek().expect("heap is not empty"));
            if t.0 == self.v[t.1 as usize] {
                return t;
            }
            self.heap.pop();
            self.heap.push(pack(self.v[t.1 as usize], t.1));
        }
    }

    /// Best and second-best reduced cost of point `i` over its candidates.
    #[inline(always)]
    fn scan(&self, i: usize) -> (f64, f64, i32) {
        let (mut best, mut second, mut arg) = (INF, INF, -1);
        let (px, py) = (self.p[2 * i], self.p[2 * i + 1]);
        let arcs = &self.adj[self.start[i]..self.start[i + 1]];
        let (c, v) = (&self.c[..2 * self.m], &self.v[..self.m]);
        macro_rules! take {
            ($j:expr, $r:expr) => {{
                // as `if r < best {..} else if r < second {..}`, but with selects: the outcome
                // is unpredictable
                let r = $r;
                let lt = r < best;
                let s2 = if r < second { r } else { second };
                second = if lt { best } else { s2 };
                arg = if lt { $j } else { arg };
                best = if lt { r } else { best };
            }};
        }
        // SAFETY: every arc is a cell below `m` (checked when arcs are built or added), and `c`
        // has `2 m` entries, `v` and `dheld` (when not empty) `m`.
        unsafe {
            if self.dheld.is_empty() {
                for &j in arcs {
                    let ju = j as usize;
                    let dx = px - *c.get_unchecked(2 * ju);
                    let dy = py - *c.get_unchecked(2 * ju + 1);
                    take!(j, dx * dx + dy * dy - *v.get_unchecked(ju));
                }
            } else {
                let dheld = &self.dheld[..self.m];
                let level = self.level;
                for &j in arcs {
                    let ju = j as usize;
                    let dx = px - *c.get_unchecked(2 * ju);
                    let dy = py - *c.get_unchecked(2 * ju + 1);
                    let vj = *v.get_unchecked(ju);
                    let pot = if *dheld.get_unchecked(ju) { vj.min(level) } else { vj };
                    take!(j, dx * dx + dy * dy - pot);
                }
            }
        }
        (best, second, arg)
    }

    /// An upper bound on how far person `x` is from its best candidate (exact for points).
    fn true_slack(&self, x: usize) -> f64 {
        let j = self.pcell[x] as usize;
        if x >= self.n {
            return (self.level - self.v[j]).max(0.0);
        }
        let (best, _, _) = self.scan(x);
        self.cost(x, j) - self.pot(j) - best
    }

    /// Largest slack over all persons, for choosing the first eps.
    pub fn max_slack(&mut self) -> f64 {
        let n = self.n;
        let chunks = Chunks::new(n as i64, 4096);
        let this: &Self = self;
        let parts = run_team(this.threads, |_| {
            let mut local = 0.0f64;
            while let Some((lo, hi)) = chunks.take() {
                for i in lo as usize..hi as usize {
                    if this.pcell[i] >= 0 {
                        local = local.max(this.true_slack(i));
                    }
                }
            }
            local
        });
        let mut mx = parts.into_iter().fold(0.0f64, f64::max);
        if self.m > self.n && !self.heap.is_empty() {
            let top = self.level.min(self.heap_top().0);
            for x in self.n..self.m {
                if self.pcell[x] >= 0 {
                    mx = mx.max(top - self.pot(self.pcell[x] as usize));
                }
            }
        }
        mx
    }

    /// Take person `x` off its cell.
    fn release(&mut self, x: usize) {
        let j = self.pcell[x] as usize;
        if x >= self.n {
            self.v[j] = self.pot(j);
            self.dheld[j] = false;
            self.heap.push(pack(self.v[j], j as i32));
        }
        self.occ[j] = -1;
        self.pcell[x] = -1;
    }

    /// One bid of person `x` at the given eps; returns the person it displaced, or -1.
    fn bid(&mut self, x: usize, eps: f64) -> i32 {
        let j1: usize;
        let mut nv: f64;
        if x < self.n {
            let (best, second, arg) = self.scan(x);
            j1 = arg as usize;
            let base = self.pot(j1);
            
            let incr = if second < INF {
                second - best + eps
            } else {
                // A single candidate: there is no second best to measure the bid against, and
                // bidding eps would let a rival take the cell back eps at a time.  Double the
                // step each time the point is outbid within a phase.
                if self.solo.is_empty() {
                    self.solo = vec![0.0; self.n];
                }
                self.solo[x] = eps.max(2.0 * self.solo[x]);
                self.solo[x]
            };
            nv = base - incr;
            if !(nv < base) {
                nv = next_down(base);
            }
            self.dirty[x] = true;
            if !self.dheld.is_empty() && self.dheld[j1] {
                // taken from a dummy: no dummy holds it any more
                self.dheld[j1] = false;
                self.heap.push(pack(nv, j1 as i32));
            }
        } else {
            let t1 = self.heap_top();
            self.heap.pop();
            j1 = t1.1 as usize;
            let v2 = if self.heap.is_empty() { t1.0 } else { self.heap_top().0 };
            self.level = self.level.min(v2);
            nv = v2 - eps;
            if !(nv < t1.0) {
                nv = next_down(t1.0);
            }
            self.dheld[j1] = true;
        }
        self.bids += 1;
        self.v[j1] = nv;
        let prev = self.occ[j1];
        self.occ[j1] = x as i32;
        self.pcell[x] = j1 as i32;
        self.slack[x] = eps;
        if prev >= 0 {
            self.pcell[prev as usize] = -1;
        }
        prev
    }

    /// Scaling phases at `eps0, eps0 / alpha, ..., eps_final`.  Returns false if `seconds`
    /// (>= 0) ran out first; the state then stays valid but some persons are unassigned.
    pub fn run(&mut self, eps0: f64, eps_final: f64, alpha: f64, seconds: f64) -> Result<bool> {
        if !(eps_final > 0.0) || !(eps0 > 0.0) || !(alpha > 1.0) {
            return Err(Error::invalid("need eps > 0 and alpha > 1"));
        }
        let t0 = Instant::now();
        let timed = seconds >= 0.0;
        let expired = || t0.elapsed().as_secs_f64() > seconds;
        let mut cur: Vec<i32> = Vec::new();
        let mut nxt: Vec<i32> = Vec::new();
        let mut eps = eps0.max(eps_final);
        loop {
            self.solo.fill(0.0);
            cur.clear();
            for x in 0..self.m {
                if self.pcell[x] < 0 {
                    cur.push(x as i32);
                } else if self.slack[x] > eps {
                    let s = self.true_slack(x);
                    if s > eps {
                        self.release(x);
                        cur.push(x as i32);
                    } else {
                        self.slack[x] = s;
                    }
                }
            }
            if timed && expired() {
                return Ok(false);
            }
            while !cur.is_empty() {
                nxt.clear();
                for t in 0..cur.len() {
                    let prev = self.bid(cur[t] as usize, eps);
                    if prev >= 0 {
                        nxt.push(prev);
                    }
                    // on expiry the persons still waiting stay unassigned; nothing else to undo
                    if timed && (self.bids & 8191) == 0 && expired() {
                        return Ok(false);
                    }
                }
                std::mem::swap(&mut cur, &mut nxt);
            }
            if eps <= eps_final {
                break;
            }
            eps = (eps / alpha).max(eps_final);
        }
        Ok(true)
    }

    /// Shortest augmenting path for the unassigned point `s`, with the potentials updated so
    /// that eps-complementary slackness survives.
    ///
    /// Arc weights are reduced costs: from a point `i` to a candidate cell `k`,
    /// `c(i, k) - pot(k) - min_j (c(i, j) - pot(j)) >= 0`, and 0 from a cell to its owner.
    /// Dijkstra runs over the cells until it pops a free one, at distance `D`.  Every cell `k`
    /// popped before that, at distance `d_k`, has its potential lowered by `D - d_k`.
    ///
    /// The dummies are one node, the hub.  It is entered at distance `d_hub` through the first
    /// dummy-held cell that is popped, and it reaches every cell `k` that no dummy holds at
    /// `d_hub + level - pot(k)`.  Those cells are offered one at a time, best first, from the
    /// heap.  Afterwards `level` drops by `D - d_hub`.
    fn augment(&mut self, s: i32) -> Result<()> {
        let mut dist = std::mem::take(&mut self.dist);
        let mut pred = std::mem::take(&mut self.pred);
        let mut done = std::mem::take(&mut self.done);
        // (distance, cell); cell -1 is the hub's next offer
        let mut pq: BinaryHeap<Reverse<u128>> = BinaryHeap::new();
        let mut seen: Vec<i32> = Vec::new();
        let mut popped: Vec<i32> = Vec::new();
        let mut offered: Vec<Entry> = Vec::new();
        let mut hub_cell: i32 = -1;
        let mut target: i32 = -1;
        let mut d_hub = INF;
        let mut big_d = INF;

        macro_rules! reach {
            ($k:expr, $nd:expr, $from:expr) => {{
                let (k, nd, from): (i32, f64, i32) = ($k, $nd, $from);
                if nd < dist[k as usize] {
                    if dist[k as usize] == INF {
                        seen.push(k);
                    }
                    dist[k as usize] = nd;
                    pred[k as usize] = from;
                    pq.push(Reverse(pack(nd, k)));
                }
            }};
        }
        macro_rules! relax {
            ($i:expr, $di:expr) => {{
                let (i, di): (usize, f64) = ($i, $di);
                let (best, _, _) = self.scan(i);
                for e in self.start[i]..self.start[i + 1] {
                    let k = self.adj[e];
                    if !done[k as usize] {
                        let nd = di + (self.cost(i, k as usize) - self.pot(k as usize) - best);
                        reach!(k, nd, i as i32);
                    }
                }
            }};
        }
        macro_rules! offer {
            () => {{
                if !self.heap.is_empty() {
                    let top = self.heap_top();
                    offered.push(top);
                    self.heap.pop();
                    pq.push(Reverse(pack(d_hub + (self.level - top.0), -1)));
                }
            }};
        }

        relax!(s as usize, 0.0);
        while let Some(Reverse(it)) = pq.pop() {
            let it = unpack(it);
            let k = it.1;
            if k < 0 {
                reach!(offered.last().unwrap().1, it.0, HUB);
                offer!();
                continue;
            }
            if done[k as usize] || it.0 > dist[k as usize] {
                continue;
            }
            done[k as usize] = true;
            popped.push(k);
            self.pops += 1;
            let x = self.occ[k as usize];
            if x < 0 {
                target = k;
                big_d = it.0;
                break;
            }
            if (x as usize) < self.n {
                relax!(x as usize, it.0);
            } else if hub_cell < 0 {
                hub_cell = k;
                d_hub = it.0;
                offer!();
            }
        }
        let result = if target < 0 {
            Err(Error::logic("no augmenting path (the candidate arcs admit no assignment)"))
        } else {
            for &j in &popped {
                self.v[j as usize] = self.pot(j as usize) - (big_d - dist[j as usize]);
                let o = self.occ[j as usize];
                if o >= 0 && (o as usize) < self.n {
                    self.dirty[o as usize] = true;
                }
            }
            if hub_cell >= 0 {
                self.level -= big_d - d_hub;
            }
            let mut k = target;
            loop {
                let p = pred[k as usize];
                if p == HUB {
                    // a dummy steps from the hub's entry cell to k
                    let x = self.occ[hub_cell as usize];
                    self.occ[k as usize] = x;
                    self.pcell[x as usize] = k;
                    self.dheld[k as usize] = true;
                    self.dheld[hub_cell as usize] = false;
                    self.heap.push(pack(self.v[hub_cell as usize], hub_cell));
                    k = hub_cell;
                    continue;
                }
                let from = self.pcell[p as usize];
                self.occ[k as usize] = p;
                self.pcell[p as usize] = k;
                self.slack[p as usize] = 0.0;
                self.dirty[p as usize] = true;
                if p == s {
                    break;
                }
                k = from;
            }
            for e in &offered {
                if !self.dheld[e.1 as usize] {
                    self.heap.push(pack(e.0, e.1));
                }
            }
            self.paths += 1;
            Ok(())
        };
        for &k in &seen {
            dist[k as usize] = INF;
            done[k as usize] = false;
        }
        self.dist = dist;
        self.pred = pred;
        self.done = done;
        result
    }

    /// After `add_arcs`: take every point that is more than `eps` from its best candidate off
    /// its cell and give it a shortest augmenting path.  Needs a complete assignment apart
    /// from unassigned points.  Returns false if `seconds` (>= 0) ran out first; some points
    /// are then unassigned.
    pub fn repair(&mut self, eps: f64, seconds: f64) -> Result<bool> {
        if !(eps > 0.0) {
            return Err(Error::invalid("need eps > 0"));
        }
        let t0 = Instant::now();
        if self.dist.is_empty() {
            self.dist = huge(self.m, INF);
            self.pred = huge(self.m, -1);
            self.done = huge(self.m, false);
        }
        for x in self.n..self.m {
            if self.pcell[x] < 0 {
                return Err(Error::logic("repair() needs every surplus cell assigned; call run() first"));
            }
        }
        let mut todo: Vec<i32> = Vec::new();
        for i in 0..self.n {
            if self.pcell[i] < 0 {
                todo.push(i as i32);
            } else if self.slack[i] > eps {
                let sl = self.true_slack(i);
                if sl > eps {
                    self.release(i);
                    todo.push(i as i32);
                } else {
                    self.slack[i] = sl;
                }
            }
        }
        for (t, &i) in todo.iter().enumerate() {
            if seconds >= 0.0 && (t & 15) == 0 && t0.elapsed().as_secs_f64() > seconds {
                return Ok(false);
            }
            self.augment(i)?;
        }
        Ok(true)
    }

    /// Points that moved, received arcs or had the potential of their cell changed since the
    /// last call (and clears the marks).
    pub fn take_dirty(&mut self) -> Vec<i32> {
        let mut out = Vec::new();
        for i in 0..self.n {
            if self.dirty[i] {
                out.push(self.perm[i]);
                self.dirty[i] = false;
            }
        }
        out
    }

    /// The cell of every point (-1 for a point that is unassigned).
    pub fn cells(&self) -> Vec<i32> {
        let mut out = vec![0i32; self.n];
        for (i, &e) in self.perm.iter().enumerate() {
            out[e as usize] = self.pcell[i];
        }
        out
    }

    /// The potentials as the bound should see them (dummy-held cells capped at `level`).
    pub fn potentials(&self) -> Vec<f64> {
        (0..self.m).map(|j| self.pot(j)).collect()
    }

    /// Number of candidate arcs.
    pub fn n_arcs(&self) -> i64 {
        self.adj.len() as i64
    }

    /// Add candidate arcs (point `vi[t]` -> cell `vj[t]`); returns how many were new.
    pub fn add_arcs(&mut self, vi: &[i32], vj: &[i32]) -> Result<i64> {
        if vi.len() != vj.len() {
            return Err(Error::invalid("arc arrays differ"));
        }
        let (n, m) = (self.n, self.m);
        let cnt_n = vi.len();
        for t in 0..cnt_n {
            if vi[t] < 0 || vi[t] as usize >= n || vj[t] < 0 || vj[t] as usize >= m {
                return Err(Error::invalid("arc out of range"));
            }
        }
        let vi: Vec<i32> = vi.iter().map(|&i| self.inv[i as usize]).collect();
        let mut cnt = vec![0usize; n + 1];
        for &i in &vi {
            cnt[i as usize + 1] += 1;
        }
        for i in 0..n {
            cnt[i + 1] += cnt[i];
        }
        let mut extra = vec![0i32; cnt_n];
        {
            let mut fill: Vec<usize> = cnt[..n].to_vec();
            for t in 0..cnt_n {
                extra[fill[vi[t] as usize]] = vj[t];
                fill[vi[t] as usize] += 1;
            }
        }
        let mut nstart = vec![0usize; n + 1];
        let mut nadj: Vec<i32> = huge_with_capacity(self.adj.len() + cnt_n);
        let mut added = 0i64;
        for i in 0..n {
            let row = nadj.len();
            nadj.extend_from_slice(&self.adj[self.start[i]..self.start[i + 1]]);
            if cnt[i + 1] > cnt[i] {
                let old = nadj.len() - row;
                nadj.extend_from_slice(&extra[cnt[i]..cnt[i + 1]]);
                nadj[row..].sort_unstable();
                // dedup of the tail
                let mut w = row;
                for r in row..nadj.len() {
                    if r == row || nadj[r] != nadj[w - 1] {
                        nadj[w] = nadj[r];
                        w += 1;
                    }
                }
                nadj.truncate(w);
                if nadj.len() - row > old {
                    added += (nadj.len() - row - old) as i64;
                    self.slack[i] = INF;
                    self.dirty[i] = true;
                }
            }
            nstart[i + 1] = nadj.len();
        }
        self.start = nstart;
        self.adj = nadj;
        Ok(added)
    }
}

/// The largest double below `x` (`std::nextafter(x, -inf)`).
fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(1);
    }
    let b = x.to_bits();
    f64::from_bits(if x > 0.0 { b - 1 } else { b + 1 })
}
