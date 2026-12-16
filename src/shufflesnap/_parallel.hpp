// Threads for the kernels: OpenMP where the compiler has it (Linux, Windows), Grand Central Dispatch
// on macOS.  Apple's compiler has no OpenMP, and a copy of libomp in the wheels would clash with the
// ones that PyTorch or scikit-learn bring along.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <pthread.h>

#include <cstdlib>
#include <thread>
#endif

namespace shufflesnap {

#if !defined(_OPENMP) && defined(__APPLE__)
// Dispatch does not work in a process that was forked without exec (multiprocessing's "fork"
// start method); such a process runs on one thread.  Called when the module is loaded, to register.
inline std::atomic<bool>& in_forked_child() {
    static std::atomic<bool> forked{false};
    static const int registered = pthread_atfork(nullptr, nullptr, [] { in_forked_child() = true; });
    (void)registered;
    return forked;
}
#endif

inline int resolve_threads(int threads) {
#if defined(_OPENMP)
    return threads > 0 ? threads : omp_get_max_threads();
#elif defined(__APPLE__)
    if (in_forked_child()) return 1;
    if (threads > 0) return threads;
    if (const char* e = std::getenv("OMP_NUM_THREADS"))
        if (const int n = std::atoi(e); n > 0) return n;
    return std::max(1, (int)std::thread::hardware_concurrency());
#else
    (void)threads;
    return 1;
#endif
}

// Team for a loop that keeps at most `useful` threads busy.  Waking a thread through Dispatch has a
// cost, so small loops get fewer of them.  OpenMP keeps its threads spinning between loops, and would
// have to create them again after a smaller team.
inline int team_size(int nthreads, int64_t useful) {
#if !defined(_OPENMP) && defined(__APPLE__)
    return (int)std::clamp<int64_t>(useful, 1, nthreads);
#else
    (void)useful;
    return nthreads;
#endif
}

// f(t) for t in [0, nthreads), at the same time if there are enough cores.
template <class F>
void run_team(int nthreads, F&& f) {
#if defined(_OPENMP)
#pragma omp parallel num_threads(nthreads)
    f(omp_get_thread_num());
#elif defined(__APPLE__)
    if (nthreads > 1) {
        using Fn = std::remove_reference_t<F>;
        dispatch_apply_f((size_t)nthreads, DISPATCH_APPLY_AUTO, (void*)&f, [](void* p, size_t t) { (*static_cast<Fn*>(p))((int)t); });
    } else {
        f(0);
    }
#else
    for (int t = 0; t < nthreads; ++t) f(t);
#endif
}

// Hands out [0, n) in chunks to the members of a team; the order of the results must not matter.
class Chunks {
public:
    Chunks(int64_t n, int64_t chunk) : n_(n), chunk_(std::max<int64_t>(1, chunk)) {}
    bool take(int64_t& begin, int64_t& end) {
        begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
        end = std::min(n_, begin + chunk_);
        return begin < n_;
    }

private:
    std::atomic<int64_t> next_{0};
    const int64_t n_, chunk_;
};

}  // namespace shufflesnap
