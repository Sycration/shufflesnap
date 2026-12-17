//! ShuffleSnap written to be read: serial, unit cells.
//!
//! Without exact ties it returns the same cells as the compiled kernel, [`crate::assign`] with
//! `normalize = None` (tested).  [`snap`] is the default preset; `w = 5` and `w = 12` give the fast
//! and quality presets.

use crate::{Error, Result};
use crate::kernels::{Solver, solve_lap};
use std::collections::BTreeMap;

/// Strides on one axis: the first window spans it, then divide by ratio.
fn strides(length: usize, w: usize, ratio: f64) -> Vec<i64> {
    let mut s = 1usize;
    while w * s < length {
        s *= 2;
    }
    let mut out = Vec::new();
    let mut s = s as f64;
    while s > 1.0 + 1e-9 {
        out.push((s.round_ties_even() as i64).max(1));
        s /= ratio;
    }
    out
}

/// Stride pairs `(sx, sy)` before stride 1; the shorter axis waits at 1.
fn schedule(width: usize, height: usize, w: usize, ratio: f64) -> Vec<(i64, i64)> {
    let (sx, sy) = (strides(width, w, ratio), strides(height, w, ratio));
    let mut pairs: Vec<(i64, i64)> = Vec::new();
    for t in 0..sx.len().max(sy.len()) {
        let pair = (*sx.get(t).unwrap_or(&1), *sy.get(t).unwrap_or(&1));
        if pair != (1, 1) && pairs.last() != Some(&pair) {
            pairs.push(pair);
        }
    }
    pairs
}

/// One tiling: cells in the same residue class and the same tile.
fn windows(cx: &[i64], cy: &[i64], sx: i64, sy: i64, w: i64, ox: i64, oy: i64) -> Vec<Vec<usize>> {
    let mut groups: BTreeMap<(i64, i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for cell in 0..cx.len() {
        let tx = (cx[cell].div_euclid(sx) + w - ox).div_euclid(w); // tiles start at lattice column ox
        let ty = (cy[cell].div_euclid(sy) + w - oy).div_euclid(w);
        groups.entry((cx[cell].rem_euclid(sx), cy[cell].rem_euclid(sy), tx, ty)).or_default().push(cell);
    }
    groups.into_values().collect()
}

/// Reassign the window's points among its cells; keep it if better.
fn solve_window(p: &[f64], c: &[f64], cells: &[usize], occ: &mut [i32], pos: &mut [i32], tol: f64) -> Result<bool> {
    let pts: Vec<usize> = cells.iter().filter(|&&q| occ[q] >= 0).map(|&q| occ[q] as usize).collect();
    if pts.is_empty() {
        return Ok(false);
    }
    let m = cells.len();
    let mut cost = vec![0.0; pts.len() * m];
    for (r, &i) in pts.iter().enumerate() {
        for (q, &cell) in cells.iter().enumerate() {
            let dx = p[2 * i] - c[2 * cell];
            let dy = p[2 * i + 1] - c[2 * cell + 1];
            cost[r * m + q] = dx * dx + dy * dy;
        }
    }
    let (ans, _) = solve_lap(&cost, pts.len(), m, Solver::Hungarian)?;
    let new: Vec<usize> = ans.iter().map(|&a| cells[a as usize]).collect();
    let (mut old_cost, mut new_cost) = (0.0, 0.0);
    for (r, &i) in pts.iter().enumerate() {
        let o = pos[i] as usize;
        old_cost += (p[2 * i] - c[2 * o]).powi(2) + (p[2 * i + 1] - c[2 * o + 1]).powi(2);
        new_cost += (p[2 * i] - c[2 * new[r]]).powi(2) + (p[2 * i + 1] - c[2 * new[r] + 1]).powi(2);
    }
    if new_cost >= old_cost * (1.0 - tol) {
        return Ok(false); // strict improvements only
    }
    for &q in cells {
        occ[q] = -1;
    }
    for (r, &i) in pts.iter().enumerate() {
        occ[new[r]] = i as i32;
        pos[i] = new[r] as i32;
    }
    Ok(true)
}

/// Cell of each point; `p` is `(n, 2)` row-major in grid units, `mask` is the row-major
/// `(height, width)` mask, and cells are numbered row-major.  `start` is the starting cell of every
/// point (use [`crate::rng`]-compatible or any injective start).
pub fn snap(p: &[f64], mask: &[bool], width: usize, height: usize, w: usize, ratio: f64, start: &[i32], tol: f64) -> Result<Vec<i32>> {
    if mask.len() != width * height || !p.len().is_multiple_of(2) {
        return Err(Error::invalid("inconsistent array lengths"));
    }
    let (mut cx, mut cy) = (Vec::new(), Vec::new());
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] {
                cx.push(x as i64);
                cy.push(y as i64);
            }
        }
    }
    let c: Vec<f64> = cx.iter().zip(&cy).flat_map(|(&x, &y)| [x as f64, y as f64]).collect();
    let n = p.len() / 2;
    if start.len() != n {
        return Err(Error::invalid("start must have one cell per point"));
    }
    let mut pos = start.to_vec();
    let mut occ = vec![-1i32; cx.len()];
    for (i, &q) in pos.iter().enumerate() {
        occ[q as usize] = i as i32;
    }
    let wi = w as i64;
    let h = wi / 2;
    let one_round = |sx: i64, sy: i64, occ: &mut Vec<i32>, pos: &mut Vec<i32>| -> Result<i64> {
        let mut moved = 0;
        for (ox, oy) in [(0, 0), (0, h), (h, 0), (h, h)] {
            for cells in windows(&cx, &cy, sx, sy, wi, ox, oy) {
                moved += solve_window(p, &c, &cells, occ, pos, tol)? as i64;
            }
        }
        Ok(moved)
    };
    for (sx, sy) in schedule(width, height, w, ratio) {
        one_round(sx, sy, &mut occ, &mut pos)?;
    }
    while one_round(1, 1, &mut occ, &mut pos)? > 0 {}
    Ok(pos)
}
