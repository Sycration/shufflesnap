//! Starting potentials for the exact solver: one Poisson solve on the displacement field.
//!
//! The 4-neighbour graph Laplacian of an `H x W` lattice (Neumann boundary) is diagonalized by
//! the DCT-II along each axis; the DCT is computed with a complex FFT of the same length
//! (power-of-two lengths directly, other lengths by Bluestein's algorithm).

use crate::kernels::parallel::{Chunks, Shared, resolve_threads, run_team};
use crate::{Error, Result};

type C = [f64; 2];

#[inline(always)]
fn cmul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

struct Blue {
    chirp: Vec<C>, // e^{-i pi k^2 / n}
    bfft: Vec<C>,  // FFT of the conjugate chirp, extended symmetrically
}

/// Complex FFT of any length.
pub(crate) struct Fft {
    n: usize,
    m: usize, // power-of-two transform size
    tw: Vec<C>, // e^{-2 pi i k / m}, k < m / 2
    rev: Vec<u32>,
    blue: Option<Blue>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        let pow2 = n.is_power_of_two();
        let m = if pow2 { n } else { (2 * n - 1).next_power_of_two() };
        let tw = (0..m / 2)
            .map(|k| {
                let (s, c) = (-2.0 * std::f64::consts::PI * k as f64 / m as f64).sin_cos();
                [c, s]
            })
            .collect();
        let bits = m.trailing_zeros();
        let rev = (0..m as u32).map(|i| if bits == 0 { 0 } else { i.reverse_bits() >> (32 - bits) }).collect();
        let mut f = Fft { n, m, tw, rev, blue: None };
        if !pow2 {
            let chirp: Vec<C> = (0..n)
                .map(|k| {
                    // k^2 mod 2n keeps the angle small and exact
                    let k2 = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
                    let (s, c) = (-std::f64::consts::PI * k2 / n as f64).sin_cos();
                    [c, s]
                })
                .collect();
            let mut b = vec![[0.0; 2]; m];
            for k in 0..n {
                let cj = [chirp[k][0], -chirp[k][1]];
                b[k] = cj;
                if k > 0 {
                    b[m - k] = cj;
                }
            }
            f.radix2(&mut b, false);
            f.blue = Some(Blue { chirp, bfft: b });
        }
        f
    }

    fn radix2(&self, buf: &mut [C], inverse: bool) {
        let m = self.m;
        for i in 0..m {
            let j = self.rev[i] as usize;
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let step = m / len;
            for start in (0..m).step_by(len) {
                for k in 0..half {
                    let mut w = self.tw[k * step];
                    if inverse {
                        w[1] = -w[1];
                    }
                    let a = buf[start + k];
                    let b = cmul(buf[start + k + half], w);
                    buf[start + k] = [a[0] + b[0], a[1] + b[1]];
                    buf[start + k + half] = [a[0] - b[0], a[1] - b[1]];
                }
            }
            len *= 2;
        }
    }

    /// Unnormalized forward transform of `data[..n]` (`scratch` is work space).
    pub fn forward(&self, data: &mut [C], scratch: &mut Vec<C>) {
        match &self.blue {
            None => self.radix2(&mut data[..self.n], false),
            Some(bl) => {
                scratch.clear();
                scratch.resize(self.m, [0.0, 0.0]);
                for k in 0..self.n {
                    scratch[k] = cmul(data[k], bl.chirp[k]);
                }
                self.radix2(scratch, false);
                for k in 0..self.m {
                    scratch[k] = cmul(scratch[k], bl.bfft[k]);
                }
                self.radix2(scratch, true);
                let s = 1.0 / self.m as f64;
                for k in 0..self.n {
                    let t = cmul(scratch[k], bl.chirp[k]);
                    data[k] = [t[0] * s, t[1] * s];
                }
            }
        }
    }

    /// Unnormalized inverse transform (divide by `n` for the true inverse).
    pub fn inverse(&self, data: &mut [C], scratch: &mut Vec<C>) {
        for d in data[..self.n].iter_mut() {
            d[1] = -d[1];
        }
        self.forward(data, scratch);
        for d in data[..self.n].iter_mut() {
            d[1] = -d[1];
        }
    }
}

/// DCT-II along one line, and its exact inverse.
pub(crate) struct Dct {
    n: usize,
    fft: Fft,
    rot: Vec<C>, // e^{-i pi k / (2 n)}
}

pub(crate) struct DctWork {
    buf: Vec<C>,
    scratch: Vec<C>,
}

impl DctWork {
    pub fn new() -> Self {
        DctWork { buf: Vec::new(), scratch: Vec::new() }
    }
}

impl Dct {
    pub fn new(n: usize) -> Dct {
        let rot = (0..n)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / (2.0 * n as f64)).sin_cos();
                [c, s]
            })
            .collect();
        Dct { n, fft: Fft::new(n), rot }
    }

    /// `X_k = sum_i x_i cos(pi k (i + 1/2) / n)`, in place.
    pub fn forward(&self, x: &mut [f64], w: &mut DctWork) {
        let n = self.n;
        w.buf.clear();
        w.buf.resize(n, [0.0, 0.0]);
        for i in 0..n.div_ceil(2) {
            w.buf[i][0] = x[2 * i];
        }
        for i in 0..n / 2 {
            w.buf[n - 1 - i][0] = x[2 * i + 1];
        }
        self.fft.forward(&mut w.buf, &mut w.scratch);
        for k in 0..n {
            // Re(e^{-i theta} V_k)
            x[k] = w.buf[k][0] * self.rot[k][0] - w.buf[k][1] * self.rot[k][1];
        }
    }

    /// The inverse of `forward`, in place.
    pub fn inverse(&self, x: &mut [f64], w: &mut DctWork) {
        let n = self.n;
        w.buf.clear();
        w.buf.resize(n, [0.0, 0.0]);
        w.buf[0] = [x[0], 0.0];
        for k in 1..n {
            // V_k = e^{+i theta_k} (X_k - i X_{n-k})
            let y = [x[k], -x[n - k]];
            let r = [self.rot[k][0], -self.rot[k][1]];
            w.buf[k] = cmul(y, r);
        }
        self.fft.inverse(&mut w.buf, &mut w.scratch);
        let s = 1.0 / n as f64;
        for i in 0..n.div_ceil(2) {
            x[2 * i] = w.buf[i][0] * s;
        }
        for i in 0..n / 2 {
            x[2 * i + 1] = w.buf[n - 1 - i][0] * s;
        }
    }
}

/// Apply `f` to every row (`along_x`) or column of the `h x w` row-major array `a`.
fn lines(a: &mut [f64], h: usize, w: usize, along_x: bool, threads: usize, f: &(dyn Fn(&mut [f64], &mut DctWork) + Sync)) {
    let count = if along_x { h } else { w };
    let len = if along_x { w } else { h };
    let chunks = Chunks::new(count as i64, 16);
    let sh = Shared::new(a);
    let team = threads.min(count.div_ceil(16)).max(1);
    run_team(team, |_| {
        let mut work = DctWork::new();
        let mut line = vec![0.0f64; len];
        while let Some((lo, hi)) = chunks.take() {
            for q in lo as usize..hi as usize {
                // SAFETY: each row or column is handled by one thread; lines do not overlap.
                unsafe {
                    if along_x {
                        let row = std::slice::from_raw_parts_mut(sh.ptr().add(q * w), w);
                        f(row, &mut work);
                    } else {
                        for y in 0..h {
                            line[y] = *sh.at(y * w + q);
                        }
                        f(&mut line, &mut work);
                        for y in 0..h {
                            *sh.at(y * w + q) = line[y];
                        }
                    }
                }
            }
        }
    });
}

/// Solve `L phi = b` in place for the 4-neighbour graph Laplacian `L` of an `h x w` lattice
/// (zero-mean solution; the mean of `b` is ignored).
pub fn neumann_poisson(b: &mut [f64], h: usize, w: usize, threads: usize) -> Result<()> {
    if b.len() != h * w || h == 0 || w == 0 {
        return Err(Error::invalid("b must have height * width entries"));
    }
    let threads = resolve_threads(threads);
    let (dx, dy) = (Dct::new(w), Dct::new(h));
    lines(b, h, w, true, threads, &|r, wk| dx.forward(r, wk));
    lines(b, h, w, false, threads, &|r, wk| dy.forward(r, wk));
    let ly: Vec<f64> = (0..h).map(|k| 2.0 - 2.0 * (std::f64::consts::PI * k as f64 / h as f64).cos()).collect();
    let lx: Vec<f64> = (0..w).map(|k| 2.0 - 2.0 * (std::f64::consts::PI * k as f64 / w as f64).cos()).collect();
    for y in 0..h {
        for x in 0..w {
            b[y * w + x] /= ly[y] + lx[x];
        }
    }
    b[0] = 0.0;
    lines(b, h, w, false, threads, &|r, wk| dy.inverse(r, wk));
    lines(b, h, w, true, threads, &|r, wk| dx.inverse(r, wk));
    Ok(())
}

/// Cell potentials `v = -2 phi` where `grad phi` is the least-squares fit to the displacement
/// field `p_i - c_cell(i)` of an assignment.
///
/// Moving a point from its cell `c` to the neighbouring cell `c + d` changes its cost by
/// `|d|^2 - 2 d . (p - c)`, so these are the potentials that make one-cell moves cost nothing on
/// average.  Masked and empty cells count as zero displacement.
///
/// `grid` is the `(h, w)` cell-id array, `lattice` the `(M, 2)` column/row of every cell,
/// `centers` the `(M, 2)` cell coordinates, `pitch` the cell pitch and `cell` the assignment.
#[allow(clippy::too_many_arguments)]
pub fn displacement_potential(
    p: &[f64], grid: &[i32], w: usize, h: usize, lattice: &[i32], centers: &[f64], pitch: (f64, f64), cell: &[i32],
    threads: usize,
) -> Result<Vec<f64>> {
    let n = p.len() / 2;
    let m = centers.len() / 2;
    if cell.len() != n || grid.len() != w * h || lattice.len() != 2 * m {
        return Err(Error::invalid("inconsistent array lengths"));
    }
    if cell.iter().any(|&c| c < 0 || c as usize >= m) {
        return Err(Error::invalid("cell out of range"));
    }
    let mut rx = vec![0.0f64; h * w];
    let mut ry = vec![0.0f64; h * w];
    for i in 0..n {
        let c = cell[i] as usize;
        let at = lattice[2 * c + 1] as usize * w + lattice[2 * c] as usize;
        rx[at] = p[2 * i] - centers[2 * c];
        ry[at] = p[2 * i + 1] - centers[2 * c + 1];
    }
    let (px, py) = pitch;
    // div = (gx[x] - gx[x-1]) + (gy[y] - gy[y-1]) with gx = target for phi[x + 1] - phi[x]
    let mut b = vec![0.0f64; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut d = 0.0;
            if x + 1 < w {
                d += 0.5 * (rx[y * w + x] + rx[y * w + x + 1]) * px;
            }
            if x > 0 {
                d -= 0.5 * (rx[y * w + x - 1] + rx[y * w + x]) * px;
            }
            if y + 1 < h {
                d += 0.5 * (ry[y * w + x] + ry[(y + 1) * w + x]) * py;
            }
            if y > 0 {
                d -= 0.5 * (ry[(y - 1) * w + x] + ry[y * w + x]) * py;
            }
            b[y * w + x] = -d;
        }
    }
    neumann_poisson(&mut b, h, w, threads)?;
    let mut v = vec![0.0f64; m];
    for q in 0..w * h {
        if grid[q] >= 0 {
            v[grid[q] as usize] = -2.0 * b[q];
        }
    }
    Ok(v)
}
