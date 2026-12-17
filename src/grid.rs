//! Target cell sets: rectangles, partial rectangles, and arbitrary masks.
//!
//! A [`Grid`] is a boolean mask on a `width x height` lattice.  `true` marks a usable cell.
//! Lattice position `(x, y)` means column `x` and row `y`; cell ids enumerate the usable
//! positions in row-major order.  Cell centers default to the integer lattice coordinates, so
//! one grid unit equals one cell pitch.  A different `pitch` gives anisotropic cells (for
//! example 4:3 thumbnails) without changing the lattice topology used by the solver.  The
//! per-cell arrays are made when they are first read.

use crate::{Error, Result};
use std::sync::{Arc, OnceLock};

struct GridData {
    mask: Vec<bool>, // row-major (height, width)
    width: usize,
    height: usize,
    pitch: (f64, f64),
    n_cells: usize,
    index: OnceLock<Vec<i32>>,
    lattice: OnceLock<Vec<i32>>,
    centers: OnceLock<Vec<f64>>,
}

/// A set of usable cells on a lattice.  Cloning is cheap.
#[derive(Clone)]
pub struct Grid(Arc<GridData>);

impl std::fmt::Debug for Grid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Grid(width={}, height={}, n_cells={}, pitch={:?})",
            self.width(),
            self.height(),
            self.n_cells(),
            self.pitch()
        )
    }
}

/// How the cells beyond `n` in the last row of [`Grid::for_count`] are handled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Partial {
    /// The last row keeps `r` cells centered horizontally, so the grid has exactly `n` cells.
    Center,
    /// The last row keeps its first `r` cells (left-aligned).
    Start,
    /// The full rectangle is kept; the solver chooses which cells stay empty.
    Free,
}

impl Grid {
    /// A grid from a row-major `height x width` mask.
    pub fn new(mask: Vec<bool>, width: usize, height: usize, pitch: (f64, f64)) -> Result<Grid> {
        if width < 1 || height < 1 || mask.len() != width * height {
            return Err(Error::invalid("mask must be a non-empty 2D array (height, width)"));
        }
        let n_cells = mask.iter().filter(|&&b| b).count();
        if n_cells == 0 {
            return Err(Error::invalid("mask has no usable cells"));
        }
        if !(pitch.0 > 0.0 && pitch.1 > 0.0) {
            return Err(Error::invalid("pitch must be positive"));
        }
        Ok(Grid(Arc::new(GridData {
            mask,
            width,
            height,
            pitch,
            n_cells,
            index: OnceLock::new(),
            lattice: OnceLock::new(),
            centers: OnceLock::new(),
        })))
    }

    /// Full `width x height` rectangle.
    pub fn rectangle(width: usize, height: usize, pitch: (f64, f64)) -> Result<Grid> {
        Grid::new(vec![true; width * height], width, height, pitch)
    }

    /// Smallest `width x height` lattice with `width / height ~ aspect` holding `n` cells.
    pub fn for_count(n: usize, aspect: f64, partial: Partial, pitch: (f64, f64)) -> Result<Grid> {
        if n < 1 {
            return Err(Error::invalid("n must be positive"));
        }
        let width = ((n as f64 * aspect).sqrt().ceil() as usize).max(1);
        let height = n.div_ceil(width);
        let mut mask = vec![true; width * height];
        let extra = width * height - n;
        if extra > 0 && partial != Partial::Free {
            let r = width - extra;
            let last = (height - 1) * width;
            mask[last..].fill(false);
            let start = if partial == Partial::Center { (width - r) / 2 } else { 0 };
            mask[last + start..last + start + r].fill(true);
        }
        Grid::new(mask, width, height, pitch)
    }

    /// Arbitrary mask; `true` marks usable cells.
    pub fn from_mask(mask: &[bool], width: usize, height: usize, pitch: (f64, f64)) -> Result<Grid> {
        Grid::new(mask.to_vec(), width, height, pitch)
    }

    /// Disk-shaped mask with exactly `n` cells (outermost cells trimmed by angle).
    pub fn disk(n: usize, pitch: (f64, f64)) -> Result<Grid> {
        if n < 1 {
            return Err(Error::invalid("n must be positive"));
        }
        let r = (n as f64 / std::f64::consts::PI).sqrt() + 2.0;
        let size = (2.0 * r.ceil() + 1.0) as usize;
        let c = (size as f64 - 1.0) / 2.0;
        let mut d2 = vec![0.0f64; size * size];
        let mut ang = vec![0.0f64; size * size];
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as f64 - c, y as f64 - c);
                d2[y * size + x] = dx.powi(2) + dy.powi(2);
                ang[y * size + x] = dy.atan2(dx);
            }
        }
        let mut order: Vec<usize> = (0..size * size).collect();
        order.sort_by(|&a, &b| d2[a].total_cmp(&d2[b]).then(ang[a].total_cmp(&ang[b])));
        let mut mask = vec![false; size * size];
        for &i in order.iter().take(n) {
            mask[i] = true;
        }
        let (m, w, h) = trim(&mask, size, size);
        Grid::new(m, w, h, pitch)
    }

    /// Mask shaped like a grayscale image (dark = inside) with exactly `n` cells.
    ///
    /// `image` is row-major `(h0, w0, channels)`; with 3 or more channels the first three are
    /// averaged.  The image is resampled so that about `n` lattice cells fall inside the shape;
    /// the cells nearest the shape boundary are then added or removed (by distance to the
    /// thresholded shape, ties broken by position) to reach exactly `n`.
    pub fn from_image(
        image: &[f64], h0: usize, w0: usize, channels: usize, n: usize, threshold: f64, invert: bool,
        pitch: (f64, f64),
    ) -> Result<Grid> {
        if h0 < 1 || w0 < 1 || channels < 1 || image.len() != h0 * w0 * channels {
            return Err(Error::invalid("image must have h0 * w0 * channels entries"));
        }
        let mut img: Vec<f64> = if channels >= 3 {
            (0..h0 * w0)
                .map(|q| (image[q * channels] + image[q * channels + 1] + image[q * channels + 2]) / 3.0)
                .collect()
        } else {
            image.chunks(channels).map(|c| c[0]).collect()
        };
        if img.iter().cloned().fold(f64::NEG_INFINITY, f64::max) > 1.0 {
            img.iter_mut().for_each(|v| *v /= 255.0);
        }
        let inside_of = |v: f64| if invert { !(v < threshold) } else { v < threshold };
        let frac = img.iter().filter(|&&v| inside_of(v)).count() as f64 / (h0 * w0) as f64;
        if frac <= 0.0 {
            return Err(Error::invalid("image has no inside pixels"));
        }
        let mut scale = (n as f64 / (frac * (h0 * w0) as f64)).sqrt();
        let mut best = None;
        for _ in 0..40 {
            let hh = ((h0 as f64 * scale).round_ties_even() as usize).max(1);
            let ww = ((w0 as f64 * scale).round_ties_even() as usize).max(1);
            let yi: Vec<usize> = (0..hh).map(|i| (((i as f64 + 0.5) / hh as f64 * h0 as f64) as usize).min(h0 - 1)).collect();
            let xi: Vec<usize> = (0..ww).map(|i| (((i as f64 + 0.5) / ww as f64 * w0 as f64) as usize).min(w0 - 1)).collect();
            let mut sub = Vec::with_capacity(hh * ww);
            for &y in &yi {
                for &x in &xi {
                    sub.push(img[y * w0 + x]);
                }
            }
            let cnt = sub.iter().filter(|&&v| if invert { v >= threshold } else { v < threshold }).count();
            best = Some((sub, hh, ww));
            if cnt >= n {
                break;
            }
            scale *= 1.02;
        }
        let (sub, hh, ww) = best.unwrap();
        // signed "depth" score: gray value relative to threshold, used to trim/extend
        let score: Vec<f64> = sub.iter().map(|&v| if invert { v - threshold } else { threshold - v }).collect();
        let mut order: Vec<usize> = (0..hh * ww).collect();
        order.sort_by(|&a, &b| (-score[a]).total_cmp(&(-score[b])));
        if n > hh * ww {
            return Err(Error::invalid("image is too small for n cells"));
        }
        let mut mask = vec![false; hh * ww];
        for &i in order.iter().take(n) {
            mask[i] = true;
        }
        let (m, w, h) = trim(&mask, ww, hh);
        Grid::new(m, w, h, pitch)
    }

    pub fn width(&self) -> usize {
        self.0.width
    }
    pub fn height(&self) -> usize {
        self.0.height
    }
    pub fn pitch(&self) -> (f64, f64) {
        self.0.pitch
    }
    pub fn n_cells(&self) -> usize {
        self.0.n_cells
    }
    /// The row-major `(height, width)` mask.
    pub fn mask(&self) -> &[bool] {
        &self.0.mask
    }

    /// Cell id of every lattice position, `(height, width)` row-major, -1 where unusable.
    pub fn index(&self) -> &[i32] {
        self.0.index.get_or_init(|| {
            let mut next = 0i32;
            self.0
                .mask
                .iter()
                .map(|&b| {
                    if b {
                        next += 1;
                        next - 1
                    } else {
                        -1
                    }
                })
                .collect()
        })
    }

    /// Column and row of every cell, `(n_cells, 2)` row-major.
    pub fn lattice(&self) -> &[i32] {
        self.0.lattice.get_or_init(|| {
            let mut out = Vec::with_capacity(2 * self.0.n_cells);
            for y in 0..self.0.height {
                for x in 0..self.0.width {
                    if self.0.mask[y * self.0.width + x] {
                        out.push(x as i32);
                        out.push(y as i32);
                    }
                }
            }
            out
        })
    }

    /// Coordinates of every cell, `(n_cells, 2)` row-major.
    pub fn centers(&self) -> &[f64] {
        self.0.centers.get_or_init(|| {
            let (px, py) = self.0.pitch;
            self.lattice().chunks(2).flat_map(|c| [c[0] as f64 * px, c[1] as f64 * py]).collect()
        })
    }

    /// Column and row of the given cells, `(len, 2)` row-major.
    pub fn xy(&self, cell: &[i32]) -> Vec<i32> {
        let lat = self.lattice();
        cell.iter().flat_map(|&c| [lat[2 * c as usize], lat[2 * c as usize + 1]]).collect()
    }
}

/// Crop a row-major mask to the bounding box of its `true` cells.
fn trim(mask: &[bool], w: usize, h: usize) -> (Vec<bool>, usize, usize) {
    let rows: Vec<usize> = (0..h).filter(|&y| mask[y * w..(y + 1) * w].iter().any(|&b| b)).collect();
    let cols: Vec<usize> = (0..w).filter(|&x| (0..h).any(|y| mask[y * w + x])).collect();
    let (r0, r1) = (rows[0], *rows.last().unwrap());
    let (c0, c1) = (cols[0], *cols.last().unwrap());
    let mut out = Vec::with_capacity((r1 - r0 + 1) * (c1 - c0 + 1));
    for y in r0..=r1 {
        out.extend_from_slice(&mask[y * w + c0..y * w + c1 + 1]);
    }
    (out, c1 - c0 + 1, r1 - r0 + 1)
}
