//! Starting assignments.

use crate::grid::Grid;
use crate::rng::Pcg64;
use crate::{Error, Result};

/// The starting assignment of [`crate::assign`].
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Init {
    /// A seeded random permutation (the default; identical to NumPy's
    /// `default_rng(seed).permutation(M)[:N]`).
    #[default]
    Random,
    /// Recursive bisection of cells and points.
    Bisect,
    /// Sort points into rows by y, then along each row by x.
    Rowsort,
    /// One cell per point.
    Explicit(Vec<i32>),
}

pub(crate) fn check_cells(pos: &[i32], m: usize) -> Result<()> {
    if pos.iter().any(|&c| c < 0 || c as usize >= m) {
        return Err(Error::invalid("cell index out of range"));
    }
    let mut seen = vec![false; m];
    for &c in pos {
        if std::mem::replace(&mut seen[c as usize], true) {
            return Err(Error::invalid("two points share a cell"));
        }
    }
    Ok(())
}

/// Start that sorts points into rows by y, then along each row by x.
fn rowsort(p: &[f64], grid: &Grid) -> Vec<i32> {
    let n = p.len() / 2;
    let m = grid.n_cells();
    let lat = grid.lattice();
    // rows of the lattice that hold cells, with their cell counts
    let mut rows: Vec<i32> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    for c in 0..m {
        let y = lat[2 * c + 1];
        if rows.last() != Some(&y) {
            rows.push(y);
            counts.push(0);
        }
        *counts.last_mut().unwrap() += 1;
    }
    let quota: Vec<usize> = if n == m {
        counts.clone()
    } else {
        let exact: Vec<f64> = counts.iter().map(|&c| c as f64 * (n as f64 / m as f64)).collect();
        let mut quota: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
        let rem = n - quota.iter().sum::<usize>();
        let mut order: Vec<usize> = (0..counts.len()).collect();
        order.sort_by(|&a, &b| (-(exact[a] - quota[a] as f64)).total_cmp(&(-(exact[b] - quota[b] as f64))));
        for &o in order.iter().take(rem) {
            quota[o] += 1;
        }
        quota
    };
    let mut order_y: Vec<usize> = (0..n).collect();
    order_y.sort_by(|&a, &b| p[2 * a + 1].total_cmp(&p[2 * b + 1]).then(p[2 * a].total_cmp(&p[2 * b])));
    let mut pos = vec![0i32; n];
    let mut start = 0usize;
    let mut cell_start = 0usize;
    for ((_, &cnt), &q) in rows.iter().zip(&counts).zip(&quota) {
        let cells: Vec<usize> = (cell_start..cell_start + cnt).collect(); // row-major => sorted by x
        cell_start += cnt;
        if q == 0 {
            continue;
        }
        let mut pts: Vec<usize> = order_y[start..start + q].to_vec();
        start += q;
        pts.sort_by(|&a, &b| p[2 * a].total_cmp(&p[2 * b]).then(p[2 * a + 1].total_cmp(&p[2 * b + 1])));
        for (t, &pt) in pts.iter().enumerate() {
            let c = if q < cnt {
                // round(linspace(0, cnt - 1, q))
                let v = if q == 1 { 0.0 } else if t == q - 1 { (cnt - 1) as f64 } else { t as f64 * ((cnt - 1) as f64 / (q - 1) as f64) };
                cells[v.round_ties_even() as usize]
            } else {
                cells[t]
            };
            pos[pt] = c as i32;
        }
    }
    pos
}

/// Starting cell of every point (injective).  `p` are the normalized points.
pub fn initial_assignment(p: &[f64], grid: &Grid, init: &Init, seed: u64) -> Result<Vec<i32>> {
    let n = p.len() / 2;
    let m = grid.n_cells();
    match init {
        Init::Explicit(pos) => {
            if pos.len() != n {
                return Err(Error::invalid("explicit init must have one cell per point"));
            }
            check_cells(pos, m)?;
            Ok(pos.clone())
        }
        Init::Random => {
            let mut perm = Pcg64::new(seed).permutation(m);
            perm.truncate(n);
            Ok(perm)
        }
        Init::Bisect => {
            let mut pos = vec![0i32; n];
            crate::kernels::init_bisect(p, grid.centers(), &mut pos)?;
            Ok(pos)
        }
        Init::Rowsort => Ok(rowsort(p, grid)),
    }
}
