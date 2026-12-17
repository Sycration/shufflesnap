//! Threads for the kernels: scoped `std::thread`s, no dependencies.

use std::sync::atomic::{AtomicI64, Ordering};

/// Number of worker threads: `threads` if positive, else `$OMP_NUM_THREADS`, else all cores.
/// WebAssembly runs on one thread.
pub fn resolve_threads(threads: usize) -> usize {
    if threads > 0 {
        return threads;
    }
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(n) = std::env::var("OMP_NUM_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            return n;
        }
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// Team that keeps at most `useful` threads busy: starting a thread costs about as much as
/// the windows of 1,700 cells, so small loops get fewer of them.
pub(crate) fn team_size(nthreads: usize, useful: i64) -> usize {
    (useful.max(1) as usize).min(nthreads.max(1))
}

/// `f(t)` for `t` in `0..n` at the same time (if there are enough cores); the results are
/// returned in order of `t`.  Member 0 runs on the calling thread, the others on the
/// persistent worker pool (or, if the pool is busy with another caller, on new scoped threads).
pub(crate) fn run_team<R: Send, F: Fn(usize) -> R + Sync>(n: usize, f: F) -> Vec<R> {
    let n = n.max(1);
    if n == 1 {
        return vec![f(0)];
    }
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let slots = Shared::new(&mut out);
    let g = |t: usize| {
        let r = f(t);
        // SAFETY: every member writes only its own slot.
        unsafe { *slots.at(t) = Some(r) };
    };
    #[cfg(not(target_arch = "wasm32"))]
    pool::run(n, &g);
    #[cfg(target_arch = "wasm32")]
    for t in 0..n {
        g(t);
    }
    out.into_iter().map(|r| r.expect("team member did not finish")).collect()
}

#[cfg(not(target_arch = "wasm32"))]
mod pool {
    //! A pool of worker threads that live as long as the process.  Starting threads for every
    //! phase costs more than the work of a small phase; the workers instead wait for the next
    //! job, spinning for a moment first because phases follow each other closely.
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    type Job = dyn Fn(usize) + Sync;

    struct State {
        job: Option<(*const Job, usize)>,
        next_tid: usize,
        workers: usize,
    }
    // SAFETY: the job pointer is only dereferenced while `run` keeps the job alive.
    unsafe impl Send for State {}

    struct Pool {
        st: Mutex<State>,
        wake: Condvar,
        done: Condvar,
        epoch: AtomicU64,
        remaining: AtomicUsize,
        panicked: AtomicBool,
    }

    const SPIN: Duration = Duration::from_micros(200);

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| Pool {
            st: Mutex::new(State { job: None, next_tid: 0, workers: 0 }),
            wake: Condvar::new(),
            done: Condvar::new(),
            epoch: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        })
    }

    /// `seen` is the epoch before the job the worker is started for: a worker that read the
    /// epoch itself might read it after that job was posted, and then wait for the next one.
    fn worker(p: &'static Pool, mut seen: u64) {
        loop {
            let t0 = Instant::now();
            while p.epoch.load(Ordering::Acquire) == seen && t0.elapsed() < SPIN {
                std::hint::spin_loop();
            }
            let mut st = p.st.lock().unwrap();
            while p.epoch.load(Ordering::Acquire) == seen {
                st = p.wake.wait(st).unwrap();
            }
            seen = p.epoch.load(Ordering::Acquire);
            let Some((f, n)) = st.job else { continue };
            if st.next_tid >= n {
                continue; // this job needs fewer members
            }
            let tid = st.next_tid;
            st.next_tid += 1;
            drop(st);
            // SAFETY: `run` does not return (and so keeps the job alive) until `remaining` is 0.
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*f)(tid) })).is_ok();
            if !ok {
                p.panicked.store(true, Ordering::Relaxed);
            }
            if p.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = p.st.lock().unwrap();
                p.done.notify_all();
            }
        }
    }

    pub(super) fn run<'a>(n: usize, f: &'a (dyn Fn(usize) + Sync + 'a)) {
        static BUSY: Mutex<()> = Mutex::new(());
        let Ok(_busy) = BUSY.try_lock() else {
            // another caller (or a nested team) has the pool: use scoped threads
            std::thread::scope(|s| {
                for t in 1..n {
                    s.spawn(move || f(t));
                }
                f(0);
            });
            return;
        };
        let p = pool();
        // SAFETY: the lifetime is erased only for the duration of this call (see `worker`).
        let fp: *const Job = unsafe { std::mem::transmute::<&'a (dyn Fn(usize) + Sync + 'a), &'static Job>(f) };
        {
            let mut st = p.st.lock().unwrap();
            let before = p.epoch.load(Ordering::Acquire);
            while st.workers < n - 1 {
                std::thread::Builder::new()
                    .name("shufflesnap".into())
                    .spawn(move || worker(p, before))
                    .expect("failed to start a worker thread");
                st.workers += 1;
            }
            st.job = Some((fp, n));
            st.next_tid = 1;
            p.remaining.store(n - 1, Ordering::Release);
            p.panicked.store(false, Ordering::Relaxed);
            p.epoch.fetch_add(1, Ordering::AcqRel);
            p.wake.notify_all();
        }
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        let t0 = Instant::now();
        while p.remaining.load(Ordering::Acquire) > 0 && t0.elapsed() < SPIN {
            std::hint::spin_loop();
        }
        let mut st = p.st.lock().unwrap();
        while p.remaining.load(Ordering::Acquire) > 0 {
            st = p.done.wait(st).unwrap();
        }
        st.job = None;
        drop(st);
        if let Err(e) = mine {
            std::panic::resume_unwind(e);
        }
        if p.panicked.load(Ordering::Relaxed) {
            panic!("a worker thread panicked");
        }
    }
}

/// Hands out `[0, n)` in chunks to the members of a team; the order of the results must not matter.
pub(crate) struct Chunks {
    next: AtomicI64,
    n: i64,
    chunk: i64,
}

impl Chunks {
    pub fn new(n: i64, chunk: i64) -> Self {
        Chunks { next: AtomicI64::new(0), n, chunk: chunk.max(1) }
    }
    #[inline]
    pub fn take(&self) -> Option<(i64, i64)> {
        let begin = self.next.fetch_add(self.chunk, Ordering::Relaxed);
        if begin < self.n { Some((begin, (begin + self.chunk).min(self.n))) } else { None }
    }
}

/// A raw pointer that may be shared between the members of a team that write to disjoint
/// elements.
pub(crate) struct Shared<T>(pub *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Shared<T> {}
impl<T> Shared<T> {
    pub fn new(s: &mut [T]) -> Self {
        Shared(s.as_mut_ptr())
    }
    #[inline]
    pub fn ptr(&self) -> *mut T {
        self.0
    }
    /// # Safety
    /// `i` must be in bounds and no other thread may access element `i` at the same time.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn at(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}
