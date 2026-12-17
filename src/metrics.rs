//! Validation and quality measures, independent of the kernels.

use crate::grid::Grid;
use crate::{Error, Result};

/// Fail unless `cell` gives every point its own usable cell.
pub fn validate_assignment(cell: &[i32], n_points: usize, grid: &Grid) -> Result<()> {
    if cell.len() != n_points {
        return Err(Error::invalid(format!("expected {n_points} cell ids, got {}", cell.len())));
    }
    if cell.iter().any(|&c| c < 0 || c as usize >= grid.n_cells()) {
        return Err(Error::invalid("cell id out of range"));
    }
    let mut seen = vec![false; grid.n_cells()];
    for &c in cell {
        if std::mem::replace(&mut seen[c as usize], true) {
            return Err(Error::invalid("two points share a cell"));
        }
    }
    let lat = grid.lattice();
    let w = grid.width();
    for &c in cell {
        let (x, y) = (lat[2 * c as usize] as usize, lat[2 * c as usize + 1] as usize);
        if !grid.mask()[y * w + x] {
            return Err(Error::invalid("a point was placed on a masked cell"));
        }
    }
    Ok(())
}

/// Total squared displacement between normalized points and their cell centers.
pub fn assignment_cost(points_normalized: &[f64], grid: &Grid, cell: &[i32]) -> f64 {
    let c = grid.centers();
    let mut s = 0.0;
    for (i, &q) in cell.iter().enumerate() {
        let dx = points_normalized[2 * i] - c[2 * q as usize];
        let dy = points_normalized[2 * i + 1] - c[2 * q as usize + 1];
        s += dx * dx + dy * dy;
    }
    s
}

/// Displacement statistics in grid units.
#[derive(Clone, Copy, Debug)]
pub struct DisplacementStats {
    pub mean_sq: f64,
    pub rms: f64,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

/// Linear-interpolation quantile of sorted data (NumPy's default).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

pub fn displacement_stats(points_normalized: &[f64], grid: &Grid, cell: &[i32]) -> DisplacementStats {
    let c = grid.centers();
    let mut r: Vec<f64> = cell
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            let dx = points_normalized[2 * i] - c[2 * q as usize];
            let dy = points_normalized[2 * i + 1] - c[2 * q as usize + 1];
            (dx * dx + dy * dy).sqrt()
        })
        .collect();
    let n = r.len() as f64;
    let mean_sq = r.iter().map(|x| x * x).sum::<f64>() / n;
    let mean = r.iter().sum::<f64>() / n;
    r.sort_by(|a, b| a.total_cmp(b));
    DisplacementStats {
        mean_sq,
        rms: mean_sq.sqrt(),
        mean,
        median: quantile(&r, 0.5),
        p95: quantile(&r, 0.95),
        p99: quantile(&r, 0.99),
        max: *r.last().unwrap(),
    }
}
