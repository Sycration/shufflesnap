// ShuffleSnap on the GPU: every step (normalization, random start, strided window solves,
// change tracking, output) runs on the device; the host only enqueues kernels.
//
// Storage is per lattice position, in row-major order:
//   xy[q]  fixed-point coordinates of the point in cell q (times the cell pitch, see below)
//   id[q]  index of that point, EMPTY, or MASKED
// so a window reads its 64 points directly, without going through point indices.
//
// Units.  Costs are |p - q|^2 with q = pitch * lattice.  Up to constants that is -2 p.q, so the
// engine stores p' = p * pitch per axis in fixed point with F fractional bits: the gain of any
// exchange is then an exact 64-bit integer, the total cost strictly decreases with every
// accepted window, and the result does not depend on the order in which warps run.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.h"
#include "lap_core.cuh"
#include "lap_tables.hpp"

using namespace sslap;

namespace {

constexpr int EMPTY = -1, MASKED = -2, MAX_PHASES = 65536, MAX_ROUNDS = 1 << 14;

struct CudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct OutOfMemory : CudaError { using CudaError::CudaError; };
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw CudaError(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

// One tiling of the lattice: residue subgrids of stride (sx, sy), windows shifted by (ox, oy).
// Along an axis of length L, residues a < L % s have q + 1 positions and the others q.
struct Axis {
    int s, shift, w, r, q, n1, n2;  // n1, n2: windows per residue of either kind
    int count;
    static Axis make(int L, int s, int o, int w) {
        Axis x{};
        x.s = s, x.w = w, x.shift = (w - o % w) % w, x.q = L / s, x.r = L % s;
        x.n1 = (x.q + 1 + x.shift + w - 1) / w;
        x.n2 = x.q ? (x.q + x.shift + w - 1) / w : 0;
        x.count = x.r * x.n1 + (s - x.r) * x.n2;
        return x;
    }
    // window t -> first lattice coordinate and number of positions
    SS_INL void get(int t, int& first, int& n) const {
        int a, k, len;
        if (t < r * n1) a = t / n1, k = t % n1, len = q + 1;
        else t -= r * n1, a = r + t / n2, k = t % n2, len = q;
        const int lo = k * w - shift, i0 = max(lo, 0), i1 = min(lo + w, len);
        first = a + i0 * s, n = i1 - i0;
    }
};

// Numbering of the half-window blocks of one stage.
struct Blocks {
    int sx, sy, nx, ny;  // strides; blocks per residue subgrid and axis
    int base;            // first entry of the stage in ver[]
    static Blocks make(int W, int H, int sx, int sy, int w, int base) { return {sx, sy, 2 * (W / sx / w) + 2, 2 * (H / sy / w) + 2, base}; }
    int count() const { return sx * nx * sy * ny; }
    SS_INL int of(int x, int y, int w) const {
        const int i = x / sx, a = x - i * sx, j = y / sy, b = y - j * sy, h = w / 2;
        return base + (b * ny + 2 * (j / w) + (j % w >= h)) * (sx * nx) + a * nx + 2 * (i / w) + (i % w >= h);
    }
};

struct Counters { unsigned head, count; unsigned long long moved, solved, improved, steps; };

struct Phase {
    Axis x, y;
    int W, H;             // lattice
    int index;            // global phase number
    Start start;
    bool keep;            // store duals for the next phase
    bool listed, track;   // take windows from the dirty list; record changed blocks
    long long c2x, c2y;   // pitch^2 in fixed point
    // dataflow only: this stage's and the previous stage's blocks, and the number of finished
    // phases to wait for on them (local: phase number within the stage)
    Blocks now, before;
    int local, need_before;
};

struct Dev {  // device pointers
    int2* xy; int* id; float* v; int* ver; int* stamp; int* list; Counters* ctr; const Tables* tab;
};

// 64-bit sum over the warp's lanes
SS_INL long long warp_sum(long long v) {
    const unsigned a = radd((unsigned)(v & 0x3ffffff));
    const unsigned b = radd((unsigned)((v >> 26) & 0x3ffffff));
    const int c = radd((int)(v >> 52));
    return (long long)a + ((long long)b << 26) + ((long long)c << 52);
}

struct StepCount { int n = 0; SS_INL void step() { ++n; } SS_INL void search() {} SS_INL void hop() {} };

// What a window reads, loaded in one go: the cells' positions, occupants, points and duals.
template <int W> struct Cells {
    static constexpr int C = Dim<W>::C;
    long long at[C]; bool in[C];
    int id[C]; int2 xy[C]; float v[C];
    SS_INL void place(const Phase& ph, int x0, int y0, int nx, int ny) {
        unroll<C>([&](auto c) {
            const int j = laneid() + 32 * c, a = j % W, b = j / W;
            in[c] = j < W * W && a < nx && b < ny;
            at[c] = (long long)(y0 + b * ph.y.s) * ph.W + x0 + a * ph.x.s;
        });
    }
    SS_INL void load(const Dev& d) {
        unroll<C>([&](auto c) {
            id[c] = MASKED, xy[c] = make_int2(0, 0), v[c] = 0;
            if (in[c]) id[c] = d.id[at[c]], xy[c] = d.xy[at[c]], v[c] = d.v[at[c]];
        });
    }
    SS_INL bool full(int nx, int ny) const {
        bool ok = nx == W && ny == W;
        unroll<C>([&](auto c) { ok &= !in[c] || id[c] >= 0; });
        return __all_sync(ALL, ok);
    }
};

// Solve the window at lattice position (x0, y0) with nx * ny positions.  Returns points moved.
template <int W, bool GEN, class Cnt>
SS_INL int window(const Dev& d, const Phase& ph, Shared<W>* s, const Cells<W>& g, int x0, int y0, int nx, int ny, int cx, int cy, int& steps) {
    using D = Dim<W>;
    Lap<W, GEN, Cnt> L;
    L.init(s, d.tab);
    const int l = L.l;
    int px[D::C], py[D::C];
    int kind[D::C];  // 1 point, 0 empty cell, 2 not a cell
    const int far = 0x7fffffff;
    EACH(c)
        kind[c] = !GEN || g.id[c] >= 0 ? 1 : g.id[c] == EMPTY ? 0 : 2;
        px[c] = far, py[c] = far;
        if (g.in[c] && kind[c] == 1) px[c] = g.xy[c].x, py[c] = g.xy[c].y;
    END
    int xl = far, yl = far, xh = -far, yh = -far;
    EACH(c)
        if (!GEN && D::S == D::N) { xl = min(xl, px[c]), yl = min(yl, py[c]), xh = max(xh, px[c]), yh = max(yh, py[c]); }
        else if (kind[c] == 1 && px[c] != far) { xl = min(xl, px[c]), yl = min(yl, py[c]), xh = max(xh, px[c]), yh = max(yh, py[c]); }
    END
    xl = rmin(xl), yl = rmin(yl), xh = rmax(xh), yh = rmax(yh);
    const int ox = (int)(x0 * ph.c2x), oy = (int)(y0 * ph.c2y);  // window origin as a point
    bool holes = false, empties = false;
    if constexpr (GEN) {
        int cells = 0, pts = 0;
        EACH(c)
            L.act[c] = kind[c] != 2;
            cells += __popc(__ballot_sync(ALL, L.act[c])), pts += __popc(__ballot_sync(ALL, kind[c] == 1));
            holes |= __any_sync(ALL, g.in[c] && kind[c] == 2);
        END
        if (cells < 2 || pts == 0) return 0;
        empties = pts < cells;
        if (empties) {  // empty cells act as points spread over the window
            xl = min(xl, ox), yl = min(yl, oy);
            xh = max(xh, (int)(ox + (long long)(nx - 1) * ph.x.s * ph.c2x)), yh = max(yh, (int)(oy + (long long)(ny - 1) * ph.y.s * ph.c2y));
        }
        L.nx = nx, L.ny = ny;
    }
    const float sx = ph.x.s, sy = ph.y.s;
    const float sc = D::Bmax / fmaxf(fmaxf((float)(unsigned)(xh - xl) * sx, (float)(unsigned)(yh - yl) * sy), 1.f);
    const float fx = sx * sc, fy = sy * sc;
    auto quant = [&](int v, int lo, float f) { return -(min(__float2int_rn((float)(unsigned)(v - lo) * f), D::Bmax) << D::SH); };
    EACH(c)
        L.gx[c] = quant(px[c], xl, fx), L.gy[c] = quant(py[c], yl, fy);
    END
    if constexpr (GEN) {
        if (empties) {
            L.zx = -(__float2int_rn(0.5f * sx * fx * (float)ph.c2x) << D::SH), L.zy = -(__float2int_rn(0.5f * sy * fy * (float)ph.c2y) << D::SH);
            EACH(c)
                L.z[c] = L.zx * L.a[c] * L.a[c] + L.zy * L.b[c] * L.b[c];
                if (kind[c] == 0) L.gx[c] = quant(ox, xl, fx), L.gy[c] = quant(oy, yl, fy) | 1;
            END
        }
        EACH(c) if (kind[c] == 2) L.gx[c] = L.gy[c] = 0; END
        if (holes) {  // only for the starting potential: holes move with the window's mean
            float mx = 0, my = 0; int n = 0;
            EACH(c) if (kind[c] == 1) mx += L.gx[c] * 1.f, my += L.gy[c] * 1.f, ++n; END
            for (int o = 16; o; o >>= 1) mx += __shfl_xor_sync(ALL, mx, o), my += __shfl_xor_sync(ALL, my, o), n += __shfl_xor_sync(ALL, n, o);
            EACH(c) if (kind[c] == 2) L.gx[c] = __float2int_rn(mx / n), L.gy[c] = __float2int_rn(my / n) & ~1; END
        }
    }
    // Stored duals are those of the cost |p - q|^2 / 2 (small numbers, independent of the window's
    // reference point); the solver's cost is -(p - lo).(s a), so v = sc (V - (o - lo).s a - |s a|^2 / 2).
    const float ux = __fmul_rn(sx, (float)(ox - xl)), uy = __fmul_rn(sy, (float)(oy - yl));
    const float qx = __fmul_rn(0.5f * sx * sx, (float)ph.c2x), qy = __fmul_rn(0.5f * sy * sy, (float)ph.c2y);
    float base[D::C];
    // explicit roundings: both kernels must compute the same bits whatever the compiler would fuse
    EACH(c) base[c] = __fmaf_rn(L.b[c], __fmaf_rn(qy, L.b[c], uy), __fmul_rn(L.a[c], __fmaf_rn(qx, L.a[c], ux))); END
    if (ph.start == STITCH && !holes) {
        // each block relative to its own first cell: blocks differ by large arbitrary constants
        int v[D::C];
        EACH(c) s->f[L.col(c)] = L.act[c] ? __fadd_rn(g.v[c], -base[c]) : 0.f; END
        __syncwarp();
        EACH(c)
            const float ref = s->f[(L.b[c] >= cy ? cy * W : 0) + (L.a[c] >= cx ? cx : 0)];
            v[c] = L.act[c] ? max(min(__float2int_rn(__fmul_rn(__fadd_rn(s->f[L.col(c)], -ref), sc)), 1 << 26), -(1 << 26)) : 0;
        END
        __syncwarp();
        L.solve(STITCH, &v, cx, cy);
    } else if (holes) {
        L.solve(ph.start == STITCH ? POISSON : ph.start);
    } else {
        L.solve(ph.start);
    }
    if (ph.keep) {
        const float inv = 1.f / sc;
        EACH(c) if (L.act[c]) d.v[g.at[c]] = __fmaf_rn((float)(-(L.w[c] >> D::SH)), inv, base[c]); END
    }
    if constexpr (!std::is_same_v<Cnt, NoCount>) steps += L.count.n;

    bool moved[D::C];
    int nmoved = 0;
    bool any = false;
    EACH(c)
        moved[c] = (D::S == D::N && !GEN ? true : (bool)L.act[c]) && L.id[c] != L.col(c);
        any |= moved[c];
    END
    if (!__any_sync(ALL, any)) return 0;

    // exact gain in fixed point, from the unquantized coordinates
    EACH(c) s->x[L.col(c)] = px[c], s->y[L.col(c)] = py[c]; END
    __syncwarp();
    long long gain = 0;
    EACH(c)
        if (moved[c]) {
            const int i = L.id[c], da = L.a[c] - i % W, db = L.b[c] - i / W;
            const int X = s->x[i], Y = s->y[i];
            if (!GEN || X != far) {
                gain += 2 * ((long long)(unsigned)(X - xl) * (da * ph.x.s) + (long long)(unsigned)(Y - yl) * (db * ph.y.s));
                px[c] = X, py[c] = Y;
            } else {  // empty cell: cost 0 wherever it goes; relative to |q|^2 for points
                const long long ca = (long long)L.a[c] * ph.x.s, cb = (long long)L.b[c] * ph.y.s, ia = (long long)(i % W) * ph.x.s, ib = (long long)(i / W) * ph.y.s;
                gain += 2 * ((long long)(ox - xl) * (ca - ia) + (long long)(oy - yl) * (cb - ib)) + (ca * ca - ia * ia) * ph.c2x + (cb * cb - ib * ib) * ph.c2y;
                px[c] = far;
            }
        }
    END
    if (warp_sum(gain) <= 0) return 0;

    EACH(c) if (GEN ? (bool)L.act[c] : L.col(c) < D::N) s->u[L.col(c)] = g.id[c]; END
    __syncwarp();
    const int h = W / 2;
    EACH(c)
        if (moved[c]) {
            const int o = s->u[L.id[c]];
            d.id[g.at[c]] = o;
            if (o >= 0) d.xy[g.at[c]] = make_int2(px[c], py[c]);
            nmoved += o >= 0;
        }
    END
    if (ph.track) {  // stamp the half-window blocks that changed (stride 1 only)
        EACH(c)
            if (moved[c]) {
                const int X = x0 + L.a[c], Y = y0 + L.b[c];
                const int bx = 2 * (X / W) + (X % W >= h), by = 2 * (Y / W) + (Y % W >= h);
                d.stamp[by * (2 * (ph.W / W) + 2) + bx] = ph.index;
            }
        END
    }
    return radd(nmoved);
}

template <int W, class Cnt>
__global__ void solve_phase(Dev d, Phase ph) {
    __shared__ Shared<W> sm[4];
    Shared<W>* s = &sm[threadIdx.x >> 5];
    const int l = laneid();
    const int total = ph.listed ? (int)d.ctr[ph.index].count : ph.x.count * ph.y.count;
    unsigned moved = 0, improved = 0, solved = 0;
    int steps = 0;
    for (;;) {
        int t = 0;
        if (l == 0) t = atomicAdd(&d.ctr[ph.index].head, 1);
        t = bcast(t, 0);
        if (t >= total) break;
        if (ph.listed) t = d.list[t];
        int x0, y0, nx, ny;
        ph.x.get(t % ph.x.count, x0, nx), ph.y.get(t / ph.x.count, y0, ny);
        if (nx <= 0 || ny <= 0) continue;
        // blocks of stored duals meet at 0 and W / 2 (mod W): local index of the inner boundary
        const int ix = (x0 / ph.x.s) % W, iy = (y0 / ph.y.s) % W, h = W / 2;
        const int cx = ix < h ? h - ix : W - ix, cy = iy < h ? h - iy : W - iy;
        Cells<W> g;
        g.place(ph, x0, y0, nx, ny), g.load(d);
        const int m = g.full(nx, ny) ? window<W, false, Cnt>(d, ph, s, g, x0, y0, nx, ny, cx, cy, steps) : window<W, true, Cnt>(d, ph, s, g, x0, y0, nx, ny, cx, cy, steps);
        moved += m, improved += m > 0, ++solved;
    }
    if (l == 0 && solved) {
        Counters& c = d.ctr[ph.index];
        atomicAdd(&c.solved, (unsigned long long)solved);
        if (moved) atomicAdd(&c.moved, (unsigned long long)moved), atomicAdd(&c.improved, (unsigned long long)improved);
        if (steps) atomicAdd(&c.steps, (unsigned long long)steps);
    }
}

// ------------------------------------------------------------------ barrier-free execution
//
// All phases in one launch.  A window may start as soon as the previous phase is finished on its
// own cells; it never waits for the rest of that phase.  Progress is tracked per block: all
// tilings of a stage cut its subgrids at multiples of half a window, so each window is made of
// (up to) four blocks, and ver[block] counts the stage's phases finished on it.  The first phase
// of a stage looks up the blocks its cells belonged to in the stage before.
// Windows are handed out in phase order, hence a waiting window only depends on windows already
// running and the oldest one can always proceed.  The windows see exactly the data they would
// see with barriers, so the result is the same bit for bit.

struct Flow {
    const Phase* ph;         // fixed phases, then the K phases of a repeated round
    const long long* first;  // tickets issued before each of them
    int fixed, K, rounds;    // fixed phases; tilings per round; limit on repeated rounds (< 0: none)
    long long tickets, per_round;  // in the fixed part; in one repeated round
    int head_round;          // phases at the end of the fixed part that form round 0
};
struct FlowState { unsigned long long ticket; int stop; int pad; unsigned long long done[MAX_ROUNDS]; };

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#define SS_HAS_FLOW 1  // acquire/release memory operations and fair scheduling of waiting warps: Volta and later
#else
#define SS_HAS_FLOW 0
#endif
#if SS_HAS_FLOW
SS_INL int load_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
SS_INL int load_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
SS_INL void store_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
SS_INL void fence() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

#endif

template <int W, class Cnt>
__global__ void solve_flow(Dev d, Flow f, FlowState* fs) {
#if SS_HAS_FLOW  // older GPUs run one launch per phase instead, with the same result
    using D = Dim<W>;
    __shared__ Shared<W> sm[4];
    __shared__ Phase cur[4];
    Shared<W>* s = &sm[threadIdx.x >> 5];
    Phase& ph = cur[threadIdx.x >> 5];
    const int l = laneid();
    int entry = -1, p = 0;  // loaded table entry, phase
    long long round = -1;
    for (;;) {
        unsigned long long t = 0;
        if (l == 0) t = atomicAdd(&fs->ticket, 1ull);
        t = bcast(t, 0);
        int e;
        if ((long long)t < f.tickets) {
            e = entry < 0 ? 0 : min(entry, f.fixed - 1);
            while (e + 1 < f.fixed && (long long)t >= f.first[e + 1]) ++e;
            t -= f.first[e], p = e, round = e >= f.fixed - f.head_round ? 0 : -1;
        } else {
            if (!f.per_round || __any_sync(ALL, load_relaxed(&fs->stop) != 0)) break;
            t -= f.tickets;
            const long long r = t / f.per_round;
            if (f.rounds >= 0 && r >= f.rounds) break;
            t -= r * f.per_round, e = f.fixed;
            while (e + 1 < f.fixed + f.K && (long long)t >= f.first[e + 1] - f.tickets) ++e;
            t -= f.first[e] - f.tickets, p = f.fixed + (int)r * f.K + e - f.fixed, round = r + 1;
        }
        if (e != entry) {
            static_assert(sizeof(Phase) % 4 == 0 && sizeof(Phase) <= 256);
            __syncwarp();
            if (l < (int)(sizeof(Phase) / 4)) ((int*)&ph)[l] = ((const int*)&f.ph[e])[l];
            if (l + 32 < (int)(sizeof(Phase) / 4)) ((int*)&ph)[l + 32] = ((const int*)&f.ph[e])[l + 32];
            __syncwarp();
            entry = e;
        }
        __syncwarp();
        if (l == 0) ph.index = p;
        __syncwarp();
        int x0, y0, nx, ny;
        ph.x.get((int)(t % ph.x.count), x0, nx), ph.y.get((int)(t / ph.x.count), y0, ny);
        if (nx > 0 && ny > 0) {
            Cells<W> g;
            g.place(ph, x0, y0, nx, ny);
            // the blocks at my corner of the window; clipped windows name some of them twice
            const int X = l & 1 ? x0 + (nx - 1) * ph.x.s : x0, Y = l & 2 ? y0 + (ny - 1) * ph.y.s : y0;
            const int local = round > 0 ? p - (f.fixed - f.head_round) : ph.local;
            int* mine = l < 4 ? &d.ver[ph.now.of(X, Y, W)] : nullptr;
            bool quit = false;
            auto wait = [&](auto ready) {
                for (int spin = 0;; ++spin) {
                    if (__all_sync(ALL, ready())) return;
                    if (__any_sync(ALL, load_relaxed(&fs->stop) != 0)) { quit = true; return; }
                    __nanosleep(spin < 8 ? 64 : 256);
                }
            };
            if (local > 0) {
                wait([&] { return l >= 4 || load_acquire(mine) == local; });
            } else if (ph.need_before) {
                const int* of[D::C];
                EACH(c)
                    const int j = l + 32 * c;
                    of[c] = g.in[c] ? &d.ver[ph.before.of(x0 + j % W * ph.x.s, y0 + j / W * ph.y.s, W)] : nullptr;
                END
                wait([&] {
                    bool ok = true;
                    EACH(c) if (g.in[c]) ok &= load_acquire(of[c]) == ph.need_before; END
                    return ok;
                });
            }
            if (quit) return;
            __syncwarp();
            bool dirty = true;
            if (ph.listed) {  // a repeated round: solve only if a block changed since p - K
                const int h = W / 2, bw = 2 * (ph.W / W) + 2;
                dirty = l < 4 && d.stamp[(2 * (Y / W) + (Y % W >= h)) * bw + 2 * (X / W) + (X % W >= h)] > p - f.K;
                dirty = __any_sync(ALL, dirty);
            }
            if (dirty) {
                const int ix = (x0 / ph.x.s) % W, iy = (y0 / ph.y.s) % W, h = W / 2;
                const int cx = ix < h ? h - ix : W - ix, cy = iy < h ? h - iy : W - iy;
                int steps = 0;
                g.load(d);
                const int m = g.full(nx, ny) ? window<W, false, Cnt>(d, ph, s, g, x0, y0, nx, ny, cx, cy, steps) : window<W, true, Cnt>(d, ph, s, g, x0, y0, nx, ny, cx, cy, steps);
                if (l == 0) {
                    Counters& c = d.ctr[min(p, MAX_PHASES - 1)];
                    atomicAdd(&c.solved, 1ull);
                    if (m) atomicAdd(&c.moved, (unsigned long long)m), atomicAdd(&c.improved, 1ull);
                    if (steps) atomicAdd(&c.steps, (unsigned long long)steps);
                    if (m && round >= 0) atomicExch(&d.ctr[min(p, MAX_PHASES - 1)].head, 1u);
                }
            }
            // publish the cells before their versions
            __syncwarp();
            if (dirty) fence();
            if (l < 4) store_relaxed(mine, local + 1);
        }
        if (round >= 0) {  // the last window of a round without moves ends the run
            __syncwarp();
            if (l == 0) {
                fence();
                const long long total = round ? f.per_round : f.tickets - f.first[f.fixed - f.head_round];
                if ((long long)atomicAdd(&fs->done[round], 1ull) + 1 == total) {
                    fence();
                    bool still = true;
                    const long long p0 = f.fixed - f.head_round + round * f.K;
                    for (int k = 0; k < f.K; ++k) still &= load_relaxed((const int*)&d.ctr[min(p0 + k, (long long)MAX_PHASES - 1)].head) == 0;
                    if (still) store_relaxed(&fs->stop, 1);
                }
            }
            __syncwarp();
        }
    }
#endif
}

// List the windows with a block that changed since their tiling was last visited.
__global__ void list_dirty(Dev d, Phase ph, int since, int W) {
    const int n = ph.x.count * ph.y.count, h = W / 2, bw = 2 * (ph.W / W) + 2;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; ; t += gridDim.x * blockDim.x) {
        bool dirty = false;
        if (t < n) {
            int x0, y0, nx, ny;
            ph.x.get(t % ph.x.count, x0, nx), ph.y.get(t / ph.x.count, y0, ny);
            if (nx > 0 && ny > 0) {
                const int x1 = x0 + nx - 1, y1 = y0 + ny - 1;
                const int a0 = 2 * (x0 / W) + (x0 % W >= h), a1 = 2 * (x1 / W) + (x1 % W >= h);
                const int b0 = 2 * (y0 / W) + (y0 % W >= h), b1 = 2 * (y1 / W) + (y1 % W >= h);
                dirty = max(max(d.stamp[b0 * bw + a0], d.stamp[b0 * bw + a1]), max(d.stamp[b1 * bw + a0], d.stamp[b1 * bw + a1])) > since;
            }
        }
        const unsigned m = __ballot_sync(ALL, dirty);
        if (m) {
            unsigned base = 0;
            const int l = laneid();
            if (l == 0) base = atomicAdd(&d.ctr[ph.index].count, __popc(m));
            base = bcast(base, 0);
            if (dirty) d.list[base + __popc(m & ((1u << l) - 1))] = t;
        }
        if (!__any_sync(ALL, t < n)) break;
    }
}

// ------------------------------------------------------------------ setup and output

// Seeded bijection of [0, n): a 6-round Feistel network on the next even power of two,
// iterated until it lands inside (cycle walking).  A random start without sorting.
struct Perm {
    unsigned n, half, mask, key[6];
    static Perm make(uint64_t n, uint64_t seed) {
        Perm p{};
        int bits = 2;
        while ((1ull << bits) < n) bits += 2;
        p.n = (unsigned)n, p.half = bits / 2, p.mask = (1u << p.half) - 1;
        uint64_t z = seed;
        for (auto& k : p.key) {  // splitmix64
            z += 0x9e3779b97f4a7c15ull;
            uint64_t y = z;
            y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ull, y = (y ^ (y >> 27)) * 0x94d049bb133111ebull;
            k = (unsigned)(y ^ (y >> 31));
        }
        return p;
    }
    SS_INL unsigned operator()(unsigned x) const {
        do {
            unsigned a = x >> half, b = x & mask;
            for (int r = 0; r < 6; ++r) {
                unsigned f = (b ^ key[r]) * 0xcc9e2d51u;
                f = (f ^ (f >> 15)) * 0x85ebca6bu, f ^= f >> 13;
                const unsigned t = a ^ (f & mask);
                a = b, b = t;
            }
            x = a << half | b;
        } while (x >= n);
        return x;
    }
};

struct Box { double x0, y0, x1, y1; };

template <class T> __global__ void bbox_block(const T* P, long long n, Box* out, int* bad) {
    __shared__ Box sm[8];
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    bool nonfinite = false;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const double x = P[2 * i], y = P[2 * i + 1];
        nonfinite |= !isfinite(x) || !isfinite(y);
        x0 = fmin(x0, x), y0 = fmin(y0, y), x1 = fmax(x1, x), y1 = fmax(y1, y);
    }
    for (int o = 16; o; o >>= 1) x0 = fmin(x0, __shfl_xor_sync(ALL, x0, o)), y0 = fmin(y0, __shfl_xor_sync(ALL, y0, o)), x1 = fmax(x1, __shfl_xor_sync(ALL, x1, o)), y1 = fmax(y1, __shfl_xor_sync(ALL, y1, o));
    if (laneid() == 0) sm[threadIdx.x >> 5] = {x0, y0, x1, y1};
    if (nonfinite) *bad = 1;
    __syncthreads();
    if (threadIdx.x == 0) {
        Box b = sm[0];
        for (int k = 1; k < (int)blockDim.x / 32; ++k) b = {fmin(b.x0, sm[k].x0), fmin(b.y0, sm[k].y0), fmax(b.x1, sm[k].x1), fmax(b.y1, sm[k].y1)};
        out[blockIdx.x] = b;
    }
}

struct Map { double ax, bx, ay, by; };  // normalized = a * p + b (grid units, before the pitch)

struct Setup {
    Map m; double px, py, scale;  // pitch, fixed-point scale
    long long M, N; int W, H, mode;  // mode 0: random start, 1: explicit cells
    Perm perm;
};

// rank[q]: id of lattice position q among the usable cells, or -1 (null: all usable)
template <class T> __global__ void place_random(Setup u, const T* P, const int* rank, int2* xy, int* id) {
    const long long n = (long long)u.W * u.H;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < n; q += (long long)gridDim.x * blockDim.x) {
        const int c = rank ? rank[q] : (int)q;
        if (c < 0) { id[q] = MASKED; continue; }
        const unsigned i = u.perm(c);
        if (i >= u.N) { id[q] = EMPTY; continue; }
        id[q] = i;
        xy[q] = make_int2((int)rint((P[2ll * i] * u.m.ax + u.m.bx) * u.px * u.scale), (int)rint((P[2ll * i + 1] * u.m.ay + u.m.by) * u.py * u.scale));
    }
}
__global__ void clear_cells(const int* rank, long long n, int* id, int* where) {
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < n; q += (long long)gridDim.x * blockDim.x) {
        const int c = rank ? rank[q] : (int)q;
        id[q] = c < 0 ? MASKED : EMPTY;
        if (c >= 0) where[c] = (int)q;
    }
}
template <class T> __global__ void place_given(Setup u, const T* P, const int* pos, const int* where, int2* xy, int* id) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < u.N; i += (long long)gridDim.x * blockDim.x) {
        const int q = where[pos[i]];
        id[q] = (int)i;
        xy[q] = make_int2((int)rint((P[2 * i] * u.m.ax + u.m.bx) * u.px * u.scale), (int)rint((P[2 * i + 1] * u.m.ay + u.m.by) * u.py * u.scale));
    }
}
// final assignment per point and its cost in double precision from the original coordinates
template <class T> __global__ void finish(Setup u, const T* P, const int* rank, const int* id, int* pos, double* cost) {
    double s = 0;
    const long long n = (long long)u.W * u.H;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < n; q += (long long)gridDim.x * blockDim.x) {
        const int i = id[q];
        if (i < 0) continue;
        pos[i] = rank ? rank[q] : (int)q;
        const double dx = P[2ll * i] * u.m.ax + u.m.bx - u.px * (q % u.W), dy = P[2ll * i + 1] * u.m.ay + u.m.by - u.py * (q / u.W);
        s += dx * dx + dy * dy;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(ALL, s, o);
    if (laneid() == 0) atomicAdd(&cost[blockIdx.x], s);
}

using PhaseFn = void (*)(Dev, Phase);
template <class Cnt> PhaseFn pick_kernel(int w) {
    switch (w) {
        case 5: return solve_phase<5, Cnt>;
        case 8: return solve_phase<8, Cnt>;
        case 12: return solve_phase<12, Cnt>;
        case 16: return solve_phase<16, Cnt>;
    }
    return nullptr;
}

// which of the compiled variants the driver picked for this GPU: 60, 70, 80, ...
__global__ void probe(int* arch) {
#ifdef __CUDA_ARCH__
    *arch = __CUDA_ARCH__ / 10;
#endif
}

using FlowFn = void (*)(Dev, Flow, FlowState*);
template <class Cnt> FlowFn pick_flow(int w) {
    switch (w) {
        case 5: return solve_flow<5, Cnt>;
        case 8: return solve_flow<8, Cnt>;
        case 12: return solve_flow<12, Cnt>;
        case 16: return solve_flow<16, Cnt>;
    }
    return nullptr;
}

}  // namespace

// Device buffers are kept between calls and grow on demand.
struct ssgpu_context {
    int sms = 0, major = 0, minor = 0, arch = 0;
    long long memory = 0;
    char name[256] = {};
    cudaStream_t st{};
    Tables* tab = nullptr;
    struct Buf { void* p = nullptr; size_t n = 0; };
    Buf buf[17], pin[8];
    std::vector<cudaEvent_t> chunk_ev;

    template <class T> T* get(int k, size_t n) {
        n = std::max<size_t>(n, 1) * sizeof(T);
        if (buf[k].n < n) {
            if (buf[k].p) CK(cudaFree(buf[k].p));
            buf[k] = {};
            const cudaError_t e = cudaMalloc(&buf[k].p, n);
            if (e == cudaErrorMemoryAllocation) {
                buf[k].p = nullptr;
                size_t unused = 0, total = 0;
                cudaMemGetInfo(&unused, &total);
                char msg[200];
                snprintf(msg, sizeof msg, "out of GPU memory: %.1f GB more needed, %.1f of %.1f GB free", n * 1e-9, unused * 1e-9, total * 1e-9);
                throw OutOfMemory(msg);
            }
            CK(e);
            buf[k].n = n;
        }
        return (T*)buf[k].p;
    }
    template <class T> T* pinned(int k, size_t n) {
        n = std::max<size_t>(n, 1) * sizeof(T);
        if (pin[k].n < n) {
            if (pin[k].p) CK(cudaFreeHost(pin[k].p));
            pin[k] = {};
            CK(cudaMallocHost(&pin[k].p, n));
            pin[k].n = n;
        }
        return (T*)pin[k].p;
    }
    void release() {
        if (st) cudaStreamSynchronize(st);
        for (auto& b : buf) { if (b.p) cudaFree(b.p); b = {}; }
        for (auto& b : pin) { if (b.p) cudaFreeHost(b.p); b = {}; }
    }
    ~ssgpu_context() {
        release();
        for (auto& e : chunk_ev) cudaEventDestroy(e);
        if (tab) cudaFree(tab);
        if (st) cudaStreamDestroy(st);
    }
};

// Host <-> device copies of pageable memory through a pinned staging buffer, with the CPU side
// split over threads and overlapped with the bus.  Pinned user memory is copied directly.
static bool is_pinned(const void* p) {
    cudaPointerAttributes a{};
    return cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeHost;
}
// The staging buffer is limited to SEGMENT bytes; longer arrays pass through it piece by piece,
// so a billion points do not pin gigabytes of host memory.
constexpr size_t CHUNK = 1 << 20, SEGMENT = 256 * CHUNK;
static int copy_threads(size_t bytes) { return (int)std::clamp<size_t>(bytes / (CHUNK / 2), 1, std::min(8, omp_get_max_threads())); }

static void upload(ssgpu_context& g, void* dst, const void* src, size_t bytes, int slot) {
    if (bytes > SEGMENT && !is_pinned(src)) {
        for (size_t o = 0; o < bytes; o += SEGMENT) {
            upload(g, (char*)dst + o, (const char*)src + o, std::min(SEGMENT, bytes - o), slot);
            CK(cudaStreamSynchronize(g.st));
        }
        return;
    }
    if (is_pinned(src)) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g.st)); return; }
    char* stage = g.pinned<char>(slot, bytes);
    const long long n = (bytes + CHUNK - 1) / CHUNK;
    cudaError_t bad = cudaSuccess;
#pragma omp parallel for schedule(static, 1) num_threads(copy_threads(bytes))
    for (long long i = 0; i < n; ++i) {
        const size_t o = i * CHUNK, m = std::min(CHUNK, bytes - o);
        memcpy(stage + o, (const char*)src + o, m);
        const cudaError_t e = cudaMemcpyAsync((char*)dst + o, stage + o, m, cudaMemcpyHostToDevice, g.st);
#pragma omp critical
        if (e != cudaSuccess) bad = e;
    }
    CK(bad);
}
static void download(ssgpu_context& g, void* dst, const void* src, size_t bytes, int slot) {
    if (bytes > SEGMENT && !is_pinned(dst)) {
        for (size_t o = 0; o < bytes; o += SEGMENT) download(g, (char*)dst + o, (const char*)src + o, std::min(SEGMENT, bytes - o), slot);
        return;
    }
    if (is_pinned(dst)) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g.st)); CK(cudaStreamSynchronize(g.st)); return; }
    char* stage = g.pinned<char>(slot, bytes);
    const long long n = (bytes + CHUNK - 1) / CHUNK;
    while ((long long)g.chunk_ev.size() < n) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); g.chunk_ev.push_back(e); }
    for (long long i = 0; i < n; ++i) {
        const size_t o = i * CHUNK;
        CK(cudaMemcpyAsync(stage + o, (const char*)src + o, std::min(CHUNK, bytes - o), cudaMemcpyDeviceToHost, g.st));
        CK(cudaEventRecord(g.chunk_ev[i], g.st));
    }
    cudaError_t bad = cudaSuccess;
#pragma omp parallel for schedule(static, 1) num_threads(copy_threads(bytes))
    for (long long i = 0; i < n; ++i) {
        const size_t o = i * CHUNK;
        const cudaError_t e = cudaEventSynchronize(g.chunk_ev[i]);
        memcpy((char*)dst + o, stage + o, std::min(CHUNK, bytes - o));
#pragma omp critical
        if (e != cudaSuccess) bad = e;
    }
    CK(bad);
}

// Host float64 points cross the bus as 31-bit fixed point over their bounding box: half the
// bytes, and finer than the engine's own fixed point.  Computes the box on the way.
static Box upload_quantized(ssgpu_context& g, int2* dst, const double* P, long long n, int slot) {
    constexpr long long BL = CHUNK / sizeof(int2);
    const long long nb = (n + BL - 1) / BL;
    const int T = copy_threads(n * sizeof(int2) * 2);
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY, bad = 0;
#pragma omp parallel for schedule(static) num_threads(T) reduction(min : x0, y0) reduction(max : x1, y1) reduction(+ : bad)
    for (long long b = 0; b < nb; ++b) {
        const long long e = std::min(n, (b + 1) * BL);
        double a0 = INFINITY, b0 = INFINITY, a1 = -INFINITY, b1 = -INFINITY, z = 0;
#pragma omp simd reduction(min : a0, b0) reduction(max : a1, b1) reduction(+ : z)
        for (long long i = b * BL; i < e; ++i) {
            const double x = P[2 * i], y = P[2 * i + 1];
            a0 = x < a0 ? x : a0, a1 = x > a1 ? x : a1, b0 = y < b0 ? y : b0, b1 = y > b1 ? y : b1;
            z += x * 0.0 + y * 0.0;  // NaN if any value is not finite
        }
        x0 = std::min(x0, a0), y0 = std::min(y0, b0), x1 = std::max(x1, a1), y1 = std::max(y1, b1), bad += z;
    }
    if (bad != 0 || !std::isfinite(x1 - x0) || !std::isfinite(y1 - y0)) throw std::invalid_argument("points contain NaN or infinite values");
    const double kx = x1 > x0 ? 2147483646.0 / (x1 - x0) : 0, ky = y1 > y0 ? 2147483646.0 / (y1 - y0) : 0;
    constexpr long long SB = SEGMENT / CHUNK;  // chunks per segment
    int* stage = g.pinned<int>(slot, 2 * std::min(n, SB * BL));
    cudaError_t err = cudaSuccess;
    for (long long b0 = 0; b0 < nb; b0 += SB) {
        if (b0) CK(cudaStreamSynchronize(g.st));
#pragma omp parallel for schedule(static, 1) num_threads(T)
        for (long long b = b0; b < std::min(nb, b0 + SB); ++b) {
            const long long o = b * BL, e = std::min(n, o + BL);
            int* q = stage + 2 * (b - b0) * BL;
#pragma omp simd
            for (long long i = o; i < e; ++i) {
                q[2 * (i - o)] = (int)((P[2 * i] - x0) * kx + 0.5);
                q[2 * (i - o) + 1] = (int)((P[2 * i + 1] - y0) * ky + 0.5);
            }
            const cudaError_t r = cudaMemcpyAsync(dst + o, q, (e - o) * sizeof(int2), cudaMemcpyHostToDevice, g.st);
#pragma omp critical
            if (r != cudaSuccess) err = r;
        }
        CK(err);
    }
    return {x0, y0, x1, y1};
}

template <class T> static void run(ssgpu_context& g, const ssgpu_problem& pb, ssgpu_result& out) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto since = [&] { return std::chrono::duration<double>(clk::now() - t0).count(); };
    const long long N = pb.n, Q = (long long)pb.width * pb.height, M = pb.cells;
    if (N < 1 || N > M || M > Q || Q > 0x7fffffffll) throw std::invalid_argument("need 1 <= points <= cells <= 2^31 - 1");
    const PhaseFn fn = pb.count_steps ? pick_kernel<StepCount>(pb.window) : pick_kernel<NoCount>(pb.window);
    if (!fn) throw std::invalid_argument("window must be 5, 8, 12 or 16");
    if ((pb.mask == nullptr) != (M == Q)) throw std::invalid_argument("mask and cell count disagree");
    cudaStream_t st = g.st;
    const int TB = 256;
    auto grid = [&](long long items) { return (unsigned)std::clamp<long long>((items + TB - 1) / TB, 1, (long long)g.sms * 8); };

    // inputs
    // T = int: host float64 points, quantized during the upload
    constexpr bool QUANT = std::is_same_v<T, int>;
    Box b{};
    const T* P = (const T*)pb.points;
    if constexpr (QUANT) {
        int2* dP = g.get<int2>(0, N);
        b = upload_quantized(g, dP, (const double*)pb.points, N, 4);
        P = (const int*)dP;
    } else if (!pb.points_on_device) {
        T* dP = g.get<T>(0, 2 * N);
        upload(g, dP, P, 2 * N * sizeof(T), 4);
        P = dP;
    }
    const int* rank = nullptr;
    if (pb.mask) {
        int* r = g.get<int>(1, Q);
        upload(g, r, pb.mask, Q * sizeof(int), 5);
        rank = r;
    }
    Dev d{};
    d.xy = g.get<int2>(2, Q), d.id = g.get<int>(3, Q), d.tab = g.tab;
    const int bw = 2 * (pb.width / pb.window) + 2, bh = 2 * (pb.height / pb.window) + 2;
    d.v = g.get<float>(12, Q), d.stamp = g.get<int>(4, (size_t)bw * bh);
    d.list = g.get<int>(5, (size_t)(pb.width / pb.window + 2) * (pb.height / pb.window + 2));
    const int MAXP = MAX_PHASES;
    d.ctr = g.get<Counters>(6, MAXP);
    Counters* hc = g.pinned<Counters>(0, MAXP);
    CK(cudaMemsetAsync(d.ctr, 0, MAXP * sizeof(Counters), st));
    CK(cudaMemsetAsync(d.stamp, 0xff, (size_t)bw * bh * sizeof(int), st));

    CK(cudaMemsetAsync(d.v, 0, Q * sizeof(float), st));  // windows without moves to make never write theirs

    // bounding box and fixed-point scale
    const unsigned gp = grid(N), gq = grid(Q);
    if constexpr (!QUANT) {
        Box* dbox = g.get<Box>(7, gp);
        int* dbad = g.get<int>(8, 1);
        Box* hbox = g.pinned<Box>(1, gp + 1);
        CK(cudaMemsetAsync(dbad, 0, sizeof(int), st));
        bbox_block<T><<<gp, TB, 0, st>>>(P, N, dbox, dbad);
        CK(cudaMemcpyAsync(hbox, dbox, gp * sizeof(Box), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hbox + gp, dbad, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (*(int*)(hbox + gp)) throw std::invalid_argument("points contain NaN or infinite values");
        b = hbox[0];
        for (unsigned k = 1; k < gp; ++k) b = {std::min(b.x0, hbox[k].x0), std::min(b.y0, hbox[k].y0), std::max(b.x1, hbox[k].x1), std::max(b.y1, hbox[k].y1)};
    }
    out.setup_s = since();
    Setup u{};
    const double cx0 = pb.cell_box[0] * pb.pitch[0], cx1 = pb.cell_box[2] * pb.pitch[0], cy0 = pb.cell_box[1] * pb.pitch[1], cy1 = pb.cell_box[3] * pb.pitch[1];
    const double ex = b.x1 - b.x0, ey = b.y1 - b.y0;
    if (pb.normalize == 0) u.m = {1, 0, 1, 0};
    else if (pb.normalize == 1) {
        u.m.ax = ex > 0 ? (cx1 - cx0) / ex : 0, u.m.ay = ey > 0 ? (cy1 - cy0) / ey : 0;
        u.m.bx = ex > 0 ? cx0 - b.x0 * u.m.ax : 0.5 * (cx0 + cx1), u.m.by = ey > 0 ? cy0 - b.y0 * u.m.ay : 0.5 * (cy0 + cy1);
    } else {
        double s = INFINITY;
        if (ex > 0) s = std::min(s, (cx1 - cx0) / ex);
        if (ey > 0) s = std::min(s, (cy1 - cy0) / ey);
        if (!std::isfinite(s)) s = 1;
        u.m = {s, 0.5 * (cx0 + cx1) - 0.5 * (b.x0 + b.x1) * s, s, 0.5 * (cy0 + cy1) - 0.5 * (b.y0 + b.y1) * s};
    }
    const Map orig = u.m;
    u.px = pb.pitch[0], u.py = pb.pitch[1];
    double reach = std::max({(pb.width + pb.window) * u.px * u.px, (pb.height + pb.window) * u.py * u.py, 1e-300});
    for (double v : {b.x0 * u.m.ax + u.m.bx, b.x1 * u.m.ax + u.m.bx}) reach = std::max(reach, std::abs(v) * u.px);
    for (double v : {b.y0 * u.m.ay + u.m.by, b.y1 * u.m.ay + u.m.by}) reach = std::max(reach, std::abs(v) * u.py);
    u.scale = std::exp2(std::floor(std::log2(1073741823.0 / reach)));
    if constexpr (QUANT) {
        u.m.bx += u.m.ax * b.x0, u.m.by += u.m.ay * b.y0;
        u.m.ax *= ex / 2147483646.0, u.m.ay *= ey / 2147483646.0;
    }
    u.M = M, u.N = N, u.W = pb.width, u.H = pb.height;

    // start
    if (pb.init) {
        int* pos = g.get<int>(9, N);
        int* where = g.get<int>(10, M);
        upload(g, pos, pb.init, N * sizeof(int), 6);
        clear_cells<<<gq, TB, 0, st>>>(rank, Q, d.id, where);
        place_given<T><<<gp, TB, 0, st>>>(u, P, pos, where, d.xy, d.id);
    } else {
        u.perm = Perm::make(M, pb.seed);
        place_random<T><<<gq, TB, 0, st>>>(u, P, rank, d.xy, d.id);
    }
    CK(cudaGetLastError());

    // schedule: coarse stages are enqueued blindly, unlimited stages a few rounds ahead
    int phase = 0, stage_phases = 0, flow_first_round = 0, flow_stage = 0, flow_end = 0;
    bool finished = true;
    const int K = pb.n_offsets;
    cudaEvent_t tev[2];
    if (pb.phase_times) { CK(cudaEventCreate(&tev[0])); CK(cudaEventCreate(&tev[1])); }
    const int bps = pb.window <= 8 ? 8 : pb.window <= 12 ? 4 : 2;  // blocks of 4 warps per SM
    auto note = [&](int s, int r, int k) {
        if (phase >= pb.max_trace || !pb.trace) return;
        int32_t* tr = pb.trace + 8 * phase;
        tr[0] = s, tr[1] = r, tr[2] = k, tr[3] = pb.stages[4 * s], tr[4] = pb.stages[4 * s + 1];
    };
    auto make_phase = [&](int s, int r, int k) {
        Phase ph{};
        const int sx = pb.stages[4 * s], sy = pb.stages[4 * s + 1], w = pb.window;
        ph.x = Axis::make(pb.width, sx, pb.offsets[2 * k], w), ph.y = Axis::make(pb.height, sy, pb.offsets[2 * k + 1], w);
        ph.W = pb.width, ph.H = pb.height, ph.index = phase;
        ph.start = phase == 0 && !pb.init ? QUANTILE : pb.start_kind == 1 ? QUANTILE : POISSON;
        if (pb.start_kind == 2 && stage_phases > 0) ph.start = STITCH;
        ++stage_phases;
        ph.keep = pb.start_kind == 2;
        ph.track = sx == 1 && sy == 1 && pb.skip_clean, ph.listed = ph.track && r > 0;
        ph.c2x = std::llrint(u.px * u.px * u.scale), ph.c2y = std::llrint(u.py * u.py * u.scale);
        return ph;
    };
    auto launch = [&](int s, int r, int k) {
        const Phase ph = make_phase(s, r, k);
        const long long nw = (long long)ph.x.count * ph.y.count;
        if (pb.phase_times) CK(cudaEventRecord(tev[0], st));
        if (ph.listed) list_dirty<<<(unsigned)std::clamp<long long>((nw + 127) / 128, 1, g.sms * 8), 128, 0, st>>>(d, ph, phase - K, pb.window);
        fn<<<(unsigned)std::clamp<long long>((nw + 3) / 4, 1, g.sms * bps), 128, 0, st>>>(d, ph);
        if (pb.phase_times) {
            CK(cudaEventRecord(tev[1], st));
            CK(cudaEventSynchronize(tev[1]));
            float ms;
            CK(cudaEventElapsedTime(&ms, tev[0], tev[1]));
            if (phase < pb.max_trace) pb.phase_times[phase] = ms * 1e-3;
        }
        note(s, r, k);
        ++phase;
    };
    // the tilings a stage runs in a round of fixed length
    auto runs = [&](int s, int k) {
        const int32_t* g_ = pb.stages + 4 * s;
        const int tilings = g_[3] >> 1;  // bit set of offsets to run, 0 = all
        if (tilings) return (bool)(tilings >> k & 1);
        // when the first window already covers its whole subgrid, the other tilings only cut up
        // a solved window
        return k == 0 || !(pb.width <= pb.window * g_[0] && pb.height <= pb.window * g_[1] && pb.offsets[0] % pb.window == 0 && pb.offsets[1] % pb.window == 0);
    };
    // One launch without barriers, if only the last stage has an open end and the tilings are
    // the default ones (whose windows are made of whole blocks).
    // Not waiting for stragglers pays until every phase has plenty of windows to keep the GPU busy;
    // beyond that the bookkeeping costs more.  Measured crossovers, in cells:
    // on a GPU with 170 SMs (RTX 5090).  A smaller GPU is busy with proportionally fewer windows.
    const long long crossover = (pb.window <= 5 ? 180000ll : pb.window <= 8 ? 1400000ll : pb.window <= 12 ? 5000000ll : 20000000ll) * g.sms / 170;
    bool flow = g.arch >= 70 && !pb.phase_times && pb.default_offsets && (pb.barriers == 2 || (pb.barriers == 0 && Q <= crossover));
    for (int s = 0; s + 1 < pb.n_stages; ++s) flow &= !(pb.stages[4 * s + 3] & 1);
    if (flow) {
        std::vector<Phase> table;
        std::vector<long long> first;
        long long tickets = 0;
        Flow f{};
        f.K = K, f.rounds = 0;
        auto add = [&](const Phase& ph) { table.push_back(ph), first.push_back(tickets), tickets += (long long)ph.x.count * ph.y.count; };
        Blocks before{};
        int need_before = 0, n_blocks = 0;
        for (int s = 0; s < pb.n_stages; ++s) {
            const Blocks now = Blocks::make(pb.width, pb.height, pb.stages[4 * s], pb.stages[4 * s + 1], pb.window, n_blocks);
            int local = 0;
            auto with_blocks = [&](Phase ph) { ph.now = now, ph.before = before, ph.need_before = need_before, ph.local = local++; return ph; };
            const int maxr = pb.stages[4 * s + 2];
            const bool open = pb.stages[4 * s + 3] & 1;
            stage_phases = 0;
            for (int r = 0; r < (open ? (maxr == 0 ? 0 : 1) : maxr); ++r)
                for (int k = 0; k < K; ++k)
                    if (open || runs(s, k)) add(with_blocks(make_phase(s, r, k))), note(s, r, k), ++phase;
            f.fixed = (int)table.size(), f.tickets = tickets;
            if (open && maxr != 0) {
                f.head_round = K, f.rounds = maxr < 0 ? MAX_ROUNDS - 1 : std::min(maxr - 1, MAX_ROUNDS - 1);
                for (int k = 0; k < K; ++k) add(with_blocks(make_phase(s, 1, k)));
                f.per_round = tickets - f.tickets;
            }
            if (local) before = now, need_before = local, n_blocks += now.count();
        }
        Phase* dph = g.get<Phase>(13, table.size());
        long long* df = g.get<long long>(14, first.size());
        FlowState* fs = g.get<FlowState>(15, 1);
        Phase* hph = g.pinned<Phase>(3, table.size() * 2);  // phases, then first tickets
        std::copy(table.begin(), table.end(), hph);
        std::copy(first.begin(), first.end(), (long long*)(hph + table.size()));
        CK(cudaMemcpyAsync(dph, hph, table.size() * sizeof(Phase), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(df, hph + table.size(), first.size() * sizeof(long long), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(fs, 0, sizeof(FlowState), st));
        d.ver = g.get<int>(16, n_blocks);
        CK(cudaMemsetAsync(d.ver, 0, (size_t)n_blocks * sizeof(int), st));
        f.ph = dph, f.first = df;
        long long widest = 1;
        for (auto& ph : table) widest = std::max(widest, (long long)ph.x.count * ph.y.count);
        const FlowFn ff = pb.count_steps ? pick_flow<StepCount>(pb.window) : pick_flow<NoCount>(pb.window);
        if (tickets) ff<<<(unsigned)std::clamp<long long>((widest * 2 + 3) / 4, 1, g.sms * bps), 128, 0, st>>>(d, f, fs);
        CK(cudaGetLastError());
        phase = -1;  // known once the counters are back
        if (f.per_round) out.phases = f.fixed; else phase = f.fixed;
        flow_first_round = f.fixed - f.head_round, flow_stage = pb.n_stages - 1;
        const int maxr = pb.stages[4 * flow_stage + 2];
        flow_end = maxr < 0 ? MAXP : (int)std::min<long long>(MAXP, flow_first_round + (long long)maxr * K);
    }
    cudaEvent_t ev[4];
    for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (int s = 0; s < pb.n_stages && !flow; ++s) {
        stage_phases = 0;
        const int maxr = pb.stages[4 * s + 2];
        const bool stop = pb.stages[4 * s + 3] & 1;
        if (!stop) {
            for (int r = 0; r < maxr; ++r) for (int k = 0; k < K; ++k) if (runs(s, k)) launch(s, r, k);
            continue;
        }
        // rounds in flight: enough to keep the device busy while the host looks at the counts
        const int ahead = pb.phase_times ? 1 : 2;
        int issued = 0, checked = 0;
        const int first = phase;
        for (;;) {
            while (issued < checked + ahead && (maxr < 0 || issued < maxr) && phase + K <= MAXP) {
                for (int k = 0; k < K; ++k) launch(s, issued, k);
                CK(cudaMemcpyAsync(hc + phase - K, d.ctr + phase - K, K * sizeof(Counters), cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev[issued % 4], st));
                ++issued;
            }
            if (checked == issued) break;
            CK(cudaEventSynchronize(ev[checked % 4]));
            unsigned long long mv = 0;
            for (int k = 0; k < K; ++k) mv += hc[first + checked * K + k].moved;
            ++checked;
            if (mv == 0) break;
            if (phase + K > MAXP) { finished = false; break; }
        }
    }
    for (auto& e : ev) CK(cudaEventDestroy(e));

    // output
    int* pos = pb.out_on_device ? pb.out_cell : g.get<int>(9, N);
    double* dcost = g.get<double>(11, gq);
    double* hcost = g.pinned<double>(2, gq);
    CK(cudaMemsetAsync(dcost, 0, gq * sizeof(double), st));
    finish<T><<<gq, TB, 0, st>>>(u, P, rank, d.id, pos, dcost);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(hcost, dcost, gq * sizeof(double), cudaMemcpyDeviceToHost, st));
    int back = phase < 0 ? std::min(flow_first_round + 4096, MAXP) : phase;
    CK(cudaMemcpyAsync(hc, d.ctr, back * sizeof(Counters), cudaMemcpyDeviceToHost, st));
    if (!pb.out_on_device) download(g, pb.out_cell, pos, N * sizeof(int), 7);
    CK(cudaStreamSynchronize(st));
    out.solve_s = since() - out.setup_s;
    if (phase < 0) {  // rounds run until the first one without moves
        for (phase = flow_first_round;; ) {
            bool moved = false;
            for (int k = 0; k < K; ++k) {
                note(flow_stage, (phase - flow_first_round) / K, k);
                moved |= hc[phase++].moved > 0;
            }
            if (!moved || phase >= flow_end) break;
            if (phase + K > back) {
                if (back == MAXP) { finished = false; break; }
                CK(cudaMemcpyAsync(hc + back, d.ctr + back, (MAXP - back) * sizeof(Counters), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                back = MAXP;
            }
        }
    }
    out.cost = 0;
    for (unsigned k = 0; k < gq; ++k) out.cost += hcost[k];
    out.phases = phase, out.finished = finished, out.solved = out.moved = 0;
    for (int k = 0; k < phase; ++k) {
        out.solved += hc[k].solved, out.moved += hc[k].moved;
        if (pb.trace && k < pb.max_trace) { int32_t* tr = pb.trace + 8 * k; tr[5] = (int)hc[k].solved, tr[6] = (int)hc[k].improved, tr[7] = (int)hc[k].moved; if (pb.steps) pb.steps[k] = hc[k].steps; }
    }
    out.map[0] = orig.ax, out.map[1] = orig.bx, out.map[2] = orig.ay, out.map[3] = orig.by;
    out.total_s = since();
}

void lap_release();  // lap_batch.cu

extern "C" {
ssgpu_context* ssgpu_create(char* err, int errlen) {
    auto* g = new ssgpu_context;
    try {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, 0));
        g->sms = p.multiProcessorCount, g->major = p.major, g->minor = p.minor, g->memory = (long long)p.totalGlobalMem;
        snprintf(g->name, sizeof g->name, "%s", p.name);
        if (p.major < 6) throw CudaError(std::string(p.name) + " is too old: a Pascal GPU (GTX 10 series, 2016) or newer is needed");
        CK(cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking));
        int* a;
        CK(cudaMalloc(&a, sizeof(int)));
        probe<<<1, 1, 0, g->st>>>(a);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(&g->arch, a, sizeof(int), cudaMemcpyDeviceToHost, g->st));
        CK(cudaStreamSynchronize(g->st));
        CK(cudaFree(a));
        const Tables t = make_tables();
        CK(cudaMalloc(&g->tab, sizeof t));
        CK(cudaMemcpy(g->tab, &t, sizeof t, cudaMemcpyHostToDevice));
    } catch (const std::exception& e) {
        snprintf(err, errlen, "%s", e.what());
        delete g;
        return nullptr;
    }
    return g;
}
void ssgpu_destroy(ssgpu_context* g) { delete g; }
void ssgpu_release(ssgpu_context* g) { g->release(), lap_release(); }
void ssgpu_info(const ssgpu_context* g, char* name, int len, int32_t* major, int32_t* minor, int32_t* arch, int32_t* sms, int64_t* memory) {
    snprintf(name, len, "%s", g->name);
    *major = g->major, *minor = g->minor, *arch = g->arch, *sms = g->sms, *memory = g->memory;
}
int ssgpu_solve(ssgpu_context* g, const ssgpu_problem* pb, ssgpu_result* out, char* err, int errlen) {
    auto solve = [&] {
        cudaGetLastError();  // a failed allocation stays the "last error" until someone asks, and is not this solve's
        // the caller's stream may still be writing a device array
        if (pb->points_on_device || pb->out_on_device) CK(cudaDeviceSynchronize());
        if (pb->is_float32) run<float>(*g, *pb, *out);
        else if (pb->points_on_device) run<double>(*g, *pb, *out);
        else run<int>(*g, *pb, *out);
    };
    try {
        try {
            solve();
        } catch (const OutOfMemory&) {  // maybe only because of buffers kept from other problem sizes
            g->release();
            try { solve(); } catch (...) { g->release(); throw; }
        }
        return 0;
    } catch (const std::invalid_argument& e) {
        snprintf(err, errlen, "%s", e.what());
        return 2;
    } catch (const std::exception& e) {
        snprintf(err, errlen, "%s", e.what());
        return 1;
    }
}
}
