//! Large working arrays backed by transparent huge pages where the OS offers them.
//!
//! The exact solver reads its arrays at random positions; with 4 KiB pages most of those reads
//! also miss the TLB.  On Linux and Android a large allocation is marked `MADV_HUGEPAGE` before
//! it is first written, so the kernel can back it with 2 MiB pages (with THP in `madvise` mode,
//! the default of many distributions, only marked memory gets them).  Elsewhere this is a plain
//! `Vec`.

#[cfg(any(target_os = "linux", target_os = "android"))]
const HUGE: usize = 2 << 20;

#[cfg(any(target_os = "linux", target_os = "android"))]
fn advise(p: *const u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    if len < 2 * HUGE {
        return;
    }
    let start = (p as usize).next_multiple_of(HUGE);
    let end = (p as usize + len) / HUGE * HUGE;
    if end > start {
        // SAFETY: the range lies inside an allocation owned by the caller; the advice only
        // changes how pages are backed, never their contents.  Failure is harmless.
        unsafe {
            madvise(start as *mut std::ffi::c_void, end - start, MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn advise(_p: *const u8, _len: usize) {}

/// An empty `Vec` with room for `n` elements, marked for huge pages.
pub(crate) fn huge_with_capacity<T>(n: usize) -> Vec<T> {
    let v = Vec::with_capacity(n);
    advise(v.as_ptr() as *const u8, n * std::mem::size_of::<T>());
    v
}

/// `vec![x; n]`, marked for huge pages before it is filled.
pub(crate) fn huge<T: Clone>(n: usize, x: T) -> Vec<T> {
    let mut v = huge_with_capacity(n);
    v.resize(n, x);
    v
}

/// A copy of `s`, marked for huge pages.
pub(crate) fn huge_copy<T: Copy>(s: &[T]) -> Vec<T> {
    let mut v = huge_with_capacity(s.len());
    v.extend_from_slice(s);
    v
}
