//! Vector kernels for the window solver's hot loops.
//!
//! Each kernel exists for SSE2 (the x86-64 baseline), AVX (chosen at run time), NEON (the
//! aarch64 baseline) and plain scalar code (everything else).  All of them evaluate the same
//! expressions in the same order as the scalar code, without fused multiply-adds, and minima are
//! exact whatever the order, so every backend gives bit-identical results.

#![allow(clippy::missing_safety_doc, unsafe_op_in_unsafe_fn)]

const INF: f64 = f64::INFINITY;

#[inline(always)]
fn sel_min(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// The kernels, written once over a backend's primitives (`V`, `L`, `load`, `store`, `splat`,
/// `add`, `sub`, `min`, `key`, `eqm`, `ngtm`, `hmin`).  `$attr` is put on every kernel (the
/// target feature for AVX).
macro_rules! kernels {
    ($(#[$attr:meta])*) => {
        /// `spc[j] = min(min_val + r[j] - ui - v[j], spc[j])`; returns the minimum over `j` of
        /// `spc[j]`, with `-inf` (scanned columns) counted as `+inf`.
        $(#[$attr])*
        pub unsafe fn relax(min_val: f64, ui: f64, r: &[f64], v: &[f64], spc: &mut [f64], imp: &mut [u64]) -> f64 {
            unsafe {
                let n = spc.len();
                let (r, v) = (&r[..n], &v[..n]);
                let (mv, u) = (splat(min_val), splat(ui));
                let mut acc = splat(INF);
                for (wd, o) in imp.iter_mut().enumerate().take(n.div_ceil(64)) {
                    let lo = wd * 64;
                    let hi = (lo + 64).min(n);
                    let mut bits = 0u64;
                    let mut j = lo;
                    while j + L <= hi {
                        let rr = sub(sub(add(mv, load(r.as_ptr().add(j))), u), load(v.as_ptr().add(j)));
                        let old = load(spc.as_ptr().add(j));
                        bits |= (ltm(rr, old) as u64) << (j - lo);
                        let s = min(rr, old);
                        store(spc.as_mut_ptr().add(j), s);
                        acc = min(key(s), acc);
                        j += L;
                    }
                    while j < hi {
                        let rr = min_val + r[j] - ui - v[j];
                        bits |= ((rr < spc[j]) as u64) << (j - lo);
                        spc[j] = super::sel_min(rr, spc[j]);
                        let s = spc[j];
                        acc = min(key(splat(s)), acc);
                        j += 1;
                    }
                    *o = bits;
                }
                hmin(acc)
            }
        }

        /// The first `j` with `r[j] - v[j] == t`.
        $(#[$attr])*
        pub unsafe fn diff_eq_first(r: &[f64], v: &[f64], t: f64) -> Option<usize> {
            unsafe {
                let n = r.len();
                let v = &v[..n];
                let tv = splat(t);
                let mut j = 0;
                while j + L <= n {
                    let b = eqm(sub(load(r.as_ptr().add(j)), load(v.as_ptr().add(j))), tv);
                    if b != 0 {
                        return Some(j + b.trailing_zeros() as usize);
                    }
                    j += L;
                }
                (j..n).find(|&q| r[q] - v[q] == t)
            }
        }

        /// Bit `j` of `out` is set where `a[j] == t`.
        $(#[$attr])*
        pub unsafe fn eq_mask(a: &[f64], t: f64, out: &mut [u64]) {
            unsafe {
                let n = a.len();
                let tv = splat(t);
                for (wd, o) in out.iter_mut().enumerate().take(n.div_ceil(64)) {
                    let lo = wd * 64;
                    let hi = (lo + 64).min(n);
                    let mut bits = 0u64;
                    let mut j = lo;
                    while j + L <= hi {
                        bits |= (eqm(load(a.as_ptr().add(j)), tv) as u64) << (j - lo);
                        j += L;
                    }
                    while j < hi {
                        bits |= ((a[j] == t) as u64) << (j - lo);
                        j += 1;
                    }
                    *o = bits;
                }
            }
        }

        /// Bit `j` of `out` is set where `!(r[j] - ui - v[j] > 0)` (a tight edge).
        $(#[$attr])*
        pub unsafe fn tight_mask(r: &[f64], ui: f64, v: &[f64], out: &mut [u64]) {
            unsafe {
                let n = r.len();
                let v = &v[..n];
                let u = splat(ui);
                for (wd, o) in out.iter_mut().enumerate().take(n.div_ceil(64)) {
                    let lo = wd * 64;
                    let hi = (lo + 64).min(n);
                    let mut bits = 0u64;
                    let mut j = lo;
                    while j + L <= hi {
                        let x = sub(sub(load(r.as_ptr().add(j)), u), load(v.as_ptr().add(j)));
                        bits |= (ngtm(x) as u64) << (j - lo);
                        j += L;
                    }
                    while j < hi {
                        bits |= ((!(r[j] - ui - v[j] > 0.0)) as u64) << (j - lo);
                        j += 1;
                    }
                    *o = bits;
                }
            }
        }

        /// `min_j (r[j] - v[j])`.
        $(#[$attr])*
        pub unsafe fn diff_min(r: &[f64], v: &[f64]) -> f64 {
            unsafe {
                let n = r.len();
                let v = &v[..n];
                let mut acc = splat(INF);
                let mut j = 0;
                while j + L <= n {
                    acc = min(sub(load(r.as_ptr().add(j)), load(v.as_ptr().add(j))), acc);
                    j += L;
                }
                let mut lo = hmin(acc);
                while j < n {
                    lo = super::sel_min(r[j] - v[j], lo);
                    j += 1;
                }
                lo
            }
        }

        /// `v[j] = min(r[j] - ui, v[j])`.
        $(#[$attr])*
        pub unsafe fn col_reduce(r: &[f64], ui: f64, v: &mut [f64]) {
            unsafe {
                let n = v.len();
                let r = &r[..n];
                let u = splat(ui);
                let mut j = 0;
                while j + L <= n {
                    let x = sub(load(r.as_ptr().add(j)), u);
                    store(v.as_mut_ptr().add(j), min(x, load(v.as_ptr().add(j))));
                    j += L;
                }
                while j < n {
                    v[j] = super::sel_min(r[j] - ui, v[j]);
                    j += 1;
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::INF;
    use std::arch::x86_64::*;
    type V = __m128d;
    const L: usize = 2;
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V {
        unsafe { _mm_loadu_pd(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f64, x: V) {
        unsafe { _mm_storeu_pd(p, x) }
    }
    #[inline(always)]
    unsafe fn splat(x: f64) -> V {
        _mm_set1_pd(x)
    }
    #[inline(always)]
    unsafe fn add(a: V, b: V) -> V {
        _mm_add_pd(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: V, b: V) -> V {
        _mm_sub_pd(a, b)
    }
    /// `a < b ? a : b` per lane (the MINPD rule)
    #[inline(always)]
    unsafe fn min(a: V, b: V) -> V {
        _mm_min_pd(a, b)
    }
    /// `-inf` lanes become `+inf`
    #[inline(always)]
    unsafe fn key(s: V) -> V {
        let m = _mm_cmpeq_pd(s, _mm_set1_pd(f64::NEG_INFINITY));
        _mm_or_pd(_mm_and_pd(m, _mm_set1_pd(INF)), _mm_andnot_pd(m, s))
    }
    #[inline(always)]
    unsafe fn eqm(a: V, b: V) -> u32 {
        _mm_movemask_pd(_mm_cmpeq_pd(a, b)) as u32
    }
    #[inline(always)]
    unsafe fn ngtm(a: V) -> u32 {
        _mm_movemask_pd(_mm_cmpngt_pd(a, _mm_setzero_pd())) as u32
    }
    #[inline(always)]
    unsafe fn ltm(a: V, b: V) -> u32 {
        _mm_movemask_pd(_mm_cmplt_pd(a, b)) as u32
    }
    #[inline(always)]
    unsafe fn hmin(a: V) -> f64 {
        let mut t = [0.0f64; 2];
        unsafe { _mm_storeu_pd(t.as_mut_ptr(), a) };
        super::sel_min(t[0], t[1])
    }
    kernels!();
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::INF;
    use std::arch::x86_64::*;
    type V = __m256d;
    const L: usize = 4;
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn load(p: *const f64) -> V {
        unsafe { _mm256_loadu_pd(p) }
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn store(p: *mut f64, x: V) {
        unsafe { _mm256_storeu_pd(p, x) }
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn splat(x: f64) -> V {
        _mm256_set1_pd(x)
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn add(a: V, b: V) -> V {
        _mm256_add_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn sub(a: V, b: V) -> V {
        _mm256_sub_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn min(a: V, b: V) -> V {
        _mm256_min_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn key(s: V) -> V {
        let m = _mm256_cmp_pd::<_CMP_EQ_OQ>(s, _mm256_set1_pd(f64::NEG_INFINITY));
        _mm256_blendv_pd(s, _mm256_set1_pd(INF), m)
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn eqm(a: V, b: V) -> u32 {
        _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)) as u32
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn ngtm(a: V) -> u32 {
        _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NGT_UQ>(a, _mm256_setzero_pd())) as u32
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn ltm(a: V, b: V) -> u32 {
        _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(a, b)) as u32
    }
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn hmin(a: V) -> f64 {
        let mut t = [0.0f64; 4];
        unsafe { _mm256_storeu_pd(t.as_mut_ptr(), a) };
        super::sel_min(super::sel_min(t[0], t[1]), super::sel_min(t[2], t[3]))
    }
    kernels!(#[target_feature(enable = "avx")]);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::INF;
    use std::arch::aarch64::*;
    type V = float64x2_t;
    const L: usize = 2;
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V {
        unsafe { vld1q_f64(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f64, x: V) {
        unsafe { vst1q_f64(p, x) }
    }
    #[inline(always)]
    unsafe fn splat(x: f64) -> V {
        unsafe { vdupq_n_f64(x) }
    }
    #[inline(always)]
    unsafe fn add(a: V, b: V) -> V {
        unsafe { vaddq_f64(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: V, b: V) -> V {
        unsafe { vsubq_f64(a, b) }
    }
    /// `a < b ? a : b` per lane, as a select (FMIN differs on signed zeros)
    #[inline(always)]
    unsafe fn min(a: V, b: V) -> V {
        unsafe { vbslq_f64(vcltq_f64(a, b), a, b) }
    }
    #[inline(always)]
    unsafe fn key(s: V) -> V {
        unsafe { vbslq_f64(vceqq_f64(s, vdupq_n_f64(f64::NEG_INFINITY)), vdupq_n_f64(INF), s) }
    }
    #[inline(always)]
    unsafe fn bits(m: uint64x2_t) -> u32 {
        unsafe { ((vgetq_lane_u64::<0>(m) & 1) | ((vgetq_lane_u64::<1>(m) & 1) << 1)) as u32 }
    }
    #[inline(always)]
    unsafe fn eqm(a: V, b: V) -> u32 {
        unsafe { bits(vceqq_f64(a, b)) }
    }
    #[inline(always)]
    unsafe fn ngtm(a: V) -> u32 {
        // NaN compares false, so it counts as not greater, as in the scalar code
        unsafe { bits(vcgtq_f64(a, vdupq_n_f64(0.0))) ^ 3 }
    }
    #[inline(always)]
    unsafe fn ltm(a: V, b: V) -> u32 {
        unsafe { bits(vcltq_f64(a, b)) }
    }
    #[inline(always)]
    unsafe fn hmin(a: V) -> f64 {
        unsafe { super::sel_min(vgetq_lane_f64::<0>(a), vgetq_lane_f64::<1>(a)) }
    }
    kernels!();
}

#[allow(dead_code)]
mod scalar {
    use super::INF;
    type V = f64;
    const L: usize = 1;
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V {
        unsafe { *p }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f64, x: V) {
        unsafe { *p = x }
    }
    #[inline(always)]
    unsafe fn splat(x: f64) -> V {
        x
    }
    #[inline(always)]
    unsafe fn add(a: V, b: V) -> V {
        a + b
    }
    #[inline(always)]
    unsafe fn sub(a: V, b: V) -> V {
        a - b
    }
    #[inline(always)]
    unsafe fn min(a: V, b: V) -> V {
        super::sel_min(a, b)
    }
    #[inline(always)]
    unsafe fn key(s: V) -> V {
        if s == f64::NEG_INFINITY { INF } else { s }
    }
    #[inline(always)]
    unsafe fn eqm(a: V, b: V) -> u32 {
        (a == b) as u32
    }
    #[inline(always)]
    unsafe fn ngtm(a: V) -> u32 {
        (!(a > 0.0)) as u32
    }
    #[inline(always)]
    unsafe fn ltm(a: V, b: V) -> u32 {
        (a < b) as u32
    }
    #[inline(always)]
    unsafe fn hmin(a: V) -> f64 {
        a
    }
    kernels!();
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx() -> bool {
    std::arch::is_x86_feature_detected!("avx")
}

/// Calls the kernel `$f` of the best backend for this machine.
macro_rules! dispatch {
    ($f:ident($($a:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: AVX is used only where the CPU has it; SSE2 is part of x86-64.
            if has_avx() { unsafe { avx::$f($($a),*) } } else { unsafe { sse2::$f($($a),*) } }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of aarch64.
            unsafe { neon::$f($($a),*) }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            unsafe { scalar::$f($($a),*) }
        }
    }};
}

/// See the kernel of the same name.
#[inline]
pub(crate) fn relax(min_val: f64, ui: f64, r: &[f64], v: &[f64], spc: &mut [f64], imp: &mut [u64]) -> f64 {
    assert!(r.len() >= spc.len() && v.len() >= spc.len() && imp.len() >= spc.len().div_ceil(64));
    dispatch!(relax(min_val, ui, r, v, spc, imp))
}
#[inline]
pub(crate) fn diff_eq_first(r: &[f64], v: &[f64], t: f64) -> Option<usize> {
    assert!(v.len() >= r.len());
    dispatch!(diff_eq_first(r, v, t))
}
#[inline]
pub(crate) fn eq_mask(a: &[f64], t: f64, out: &mut [u64]) {
    assert!(out.len() >= a.len().div_ceil(64));
    dispatch!(eq_mask(a, t, out))
}
#[inline]
pub(crate) fn tight_mask(r: &[f64], ui: f64, v: &[f64], out: &mut [u64]) {
    assert!(v.len() >= r.len() && out.len() >= r.len().div_ceil(64));
    dispatch!(tight_mask(r, ui, v, out))
}
#[inline]
pub(crate) fn diff_min(r: &[f64], v: &[f64]) -> f64 {
    assert!(v.len() >= r.len());
    dispatch!(diff_min(r, v))
}
#[inline]
pub(crate) fn col_reduce(r: &[f64], ui: f64, v: &mut [f64]) {
    assert!(r.len() >= v.len());
    dispatch!(col_reduce(r, ui, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f64 / (1u64 << 53) as f64 * 8.0).floor() / 4.0 - 1.0 // many ties
            })
            .collect()
    }

    #[test]
    fn backends_agree_with_scalar() {
        for n in [1usize, 2, 3, 5, 8, 31, 64, 65, 130, 1024] {
            let (r, v) = (data(n, 1), data(n, 2));
            let mut spc0 = data(n, 3);
            for j in (0..n).step_by(3) {
                spc0[j] = f64::NEG_INFINITY;
            }
            let (mut s1, mut s2) = (spc0.clone(), spc0.clone());
            let w = n.div_ceil(64);
            let (mut i1, mut i2) = (vec![0u64; w], vec![0u64; w]);
            let a = relax(0.25, 0.5, &r, &v, &mut s1, &mut i1);
            let b = unsafe { scalar::relax(0.25, 0.5, &r, &v, &mut s2, &mut i2) };
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(i1, i2);
            let t = r[n / 2] - v[n / 2];
            assert_eq!(diff_eq_first(&r, &v, t), unsafe { scalar::diff_eq_first(&r, &v, t) });
            assert_eq!(s1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), s2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            let (mut m1, mut m2) = (vec![0u64; w], vec![0u64; w]);
            eq_mask(&s1, a, &mut m1);
            unsafe { scalar::eq_mask(&s1, a, &mut m2) };
            assert_eq!(m1, m2);
            tight_mask(&r, -0.25, &v, &mut m1);
            unsafe { scalar::tight_mask(&r, -0.25, &v, &mut m2) };
            assert_eq!(m1, m2);
            assert_eq!(diff_min(&r, &v).to_bits(), unsafe { scalar::diff_min(&r, &v) }.to_bits());
            let (mut c1, mut c2) = (data(n, 4), data(n, 4));
            col_reduce(&r, 0.75, &mut c1);
            unsafe { scalar::col_reduce(&r, 0.75, &mut c2) };
            assert_eq!(c1, c2);
        }
    }
}
