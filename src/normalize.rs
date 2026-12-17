//! Mapping input coordinates into the grid frame.
//!
//! All costs are measured in the grid frame, where neighbouring cell centers are one pitch
//! apart.  The mapping is part of the problem definition: every method compared in a benchmark
//! must receive the same normalized coordinates.

use crate::grid::Grid;
use crate::{Error, Result};

/// How points are mapped into the coordinate frame of the cell centers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Normalize {
    /// Per-axis affine map of the point bounding box onto the bounding box of the usable cell
    /// centers (stretches each axis independently).
    #[default]
    Bbox,
    /// Uniform scale preserving the aspect ratio, fitted inside the cell bounding box and centered.
    Fit,
    /// Points are already in grid units.
    None,
}

/// Return `points` (`(n, 2)` row-major) mapped into the coordinate frame of `grid.centers()`.
/// An axis on which all points coincide is mapped to the middle of the cell range.
pub fn normalize_points(points: &[f64], grid: &Grid, mode: Normalize) -> Result<Vec<f64>> {
    if !points.len().is_multiple_of(2) {
        return Err(Error::invalid("points must have shape (n, 2)"));
    }
    if points.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("points contain NaN or infinite values"));
    }
    if mode == Normalize::None {
        return Ok(points.to_vec());
    }
    let c = grid.centers();
    let mm = |a: &[f64], ax: usize| {
        a.chunks(2).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| (lo.min(r[ax]), hi.max(r[ax])))
    };
    let (pmin, pmax) = ([mm(points, 0).0, mm(points, 1).0], [mm(points, 0).1, mm(points, 1).1]);
    let (cmin, cmax) = ([mm(c, 0).0, mm(c, 1).0], [mm(c, 0).1, mm(c, 1).1]);
    let pext = [pmax[0] - pmin[0], pmax[1] - pmin[1]];
    let cext = [cmax[0] - cmin[0], cmax[1] - cmin[1]];
    let mut out = vec![0.0; points.len()];
    match mode {
        Normalize::Bbox => {
            for a in 0..2 {
                if pext[a] > 0.0 {
                    let s = cext[a] / pext[a];
                    for i in 0..points.len() / 2 {
                        out[2 * i + a] = cmin[a] + (points[2 * i + a] - pmin[a]) * s;
                    }
                } else {
                    let mid = 0.5 * (cmin[a] + cmax[a]);
                    for i in 0..points.len() / 2 {
                        out[2 * i + a] = mid;
                    }
                }
            }
        }
        _ => {
            let mut s = f64::INFINITY;
            for a in 0..2 {
                if pext[a] > 0.0 {
                    s = s.min(cext[a] / pext[a]);
                }
            }
            if !s.is_finite() {
                s = 1.0;
            }
            for a in 0..2 {
                let mid_p = 0.5 * (pmin[a] + pmax[a]);
                let mid_c = 0.5 * (cmin[a] + cmax[a]);
                for i in 0..points.len() / 2 {
                    out[2 * i + a] = mid_c + (points[2 * i + a] - mid_p) * s;
                }
            }
        }
    }
    Ok(out)
}
