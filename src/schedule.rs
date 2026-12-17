//! Presets and the stride schedule.

use crate::{Error, Result};

/// A bundle of `window` / `schedule` / `ratio` chosen on development instances with the geometric
/// window solver.  `Fast` and `Balanced` take about as long as BSP-OT with 16 and 64 plans (one
/// core, 1e5 points); `Quality` is one window step further.  Stride ratio sqrt 2 was best or close
/// to best at every window size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Preset {
    /// 5x5 windows.
    Fast,
    /// 8x8 windows (64-cell exact solves).
    #[default]
    Balanced,
    /// 12x12 windows (144-cell exact solves).
    Quality,
}

impl Preset {
    pub fn window(self) -> usize {
        match self {
            Preset::Fast => 5,
            Preset::Balanced => 8,
            Preset::Quality => 12,
        }
    }
    pub fn ratio(self) -> f64 {
        std::f64::consts::SQRT_2
    }
}

/// Which stride schedule to build.
#[derive(Clone, Debug, PartialEq)]
pub enum Schedule {
    /// Strides divided by `ratio` (rounded to integers, repeated values dropped).
    Geometric,
    /// Strides halved (`Geometric` with ratio 2).
    Halving,
    /// Stride 1 only.
    Flat,
    /// Rows `(sx, sy, max_rounds, stop_when_no_moves)` used verbatim.
    Custom(Vec<[i32; 4]>),
}

/// Smallest power of two `s` with `window * s >= length`.
fn start_stride_of(length: usize, window: usize) -> usize {
    let mut s = 1;
    while window * s < length {
        s *= 2;
    }
    s
}

/// The four tilings of one round: shifts `(0,0), (0,h), (h,0), (h,h)`, `h = window / 2`.
pub fn default_offsets(window: usize) -> Vec<[i32; 2]> {
    let h = (window / 2) as i32;
    if h == 0 { vec![[0, 0]] } else { vec![[0, 0], [0, h], [h, 0], [h, h]] }
}

fn stride_sequence(length: usize, window: usize, ratio: f64, start_stride: Option<usize>) -> Vec<i32> {
    let mut s0 = start_stride_of(length, window);
    if let Some(ss) = start_stride {
        s0 = s0.min(ss);
    }
    let mut out = Vec::new();
    let mut x = s0 as f64;
    while x > 1.0 + 1e-9 {
        out.push((x.round_ties_even() as i64).max(1) as i32);
        x /= ratio;
    }
    out
}

/// The stage table `(sx, sy, max_rounds, stop_when_no_moves)`.
///
/// `Halving`: per axis of length `L` start at the smallest power of two `s` with
/// `window * s >= L`; run `rounds_per_stride` rounds; halve each stride (never below 1) until both
/// are 1; then run stride-1 rounds until a full round makes no move (or `final_rounds` rounds, if
/// given).  `Geometric` divides the strides by `ratio` instead of 2.  `start_stride` caps the
/// starting stride on both axes.  `Flat` skips the coarse levels.
pub fn build_schedule(
    width: usize, height: usize, window: usize, schedule: &Schedule, start_stride: Option<usize>,
    rounds_per_stride: i32, final_rounds: Option<i32>, ratio: f64,
) -> Result<Vec<[i32; 4]>> {
    let fin = final_rounds.unwrap_or(-1);
    let ratio = match schedule {
        Schedule::Custom(rows) => return Ok(rows.clone()),
        Schedule::Flat => return Ok(vec![[1, 1, fin, 1]]),
        Schedule::Halving => 2.0,
        Schedule::Geometric => ratio,
    };
    if !(ratio > 1.0) {
        return Err(Error::invalid("ratio must be > 1"));
    }
    let mut sx = stride_sequence(width, window, ratio, start_stride);
    let mut sy = stride_sequence(height, window, ratio, start_stride);
    let n = sx.len().max(sy.len());
    sx.resize(n, 1);
    sy.resize(n, 1);
    let mut stages: Vec<[i32; 4]> = Vec::new();
    for (&a, &b) in sx.iter().zip(&sy) {
        if (a, b) != (1, 1) && stages.last().is_none_or(|l| (l[0], l[1]) != (a, b)) {
            stages.push([a, b, rounds_per_stride, 0]);
        }
    }
    stages.push([1, 1, fin, 1]);
    Ok(stages)
}
