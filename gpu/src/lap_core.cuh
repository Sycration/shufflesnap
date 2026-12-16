// Exact linear assignment of n <= W*W points to the cells of a W x W window on squared
// Euclidean cost, one problem per warp, all state in registers.
//
// Cost model.  With every column used exactly once, |p - q|^2 = -2 p.q + (row and column
// constants), so the solver works on c(i, j) = gx_i a_j + gy_i b_j, where (a_j, b_j) are small
// integer cell offsets and g = -(p - pmin) is a B-bit integer.  No cost matrix is stored and
// all arithmetic is exact in 32 bits.
//
// Keys.  A column's tentative distance is kept as one unsigned word
//     [ scanned : 1 | distance | matched : 1 | column : T ]
// so a single hardware warp reduction returns the nearest unscanned column, prefers free
// columns on ties, and says whether it is free.  g, duals and distances are stored already
// shifted by T + 1, and each column's constant w_j = tag_j - v_j carries its tag, so relaxing
// a column is   key = min(key, h + gx a_j + gy b_j + w_j).
// Scanning a column adds 2^31 to its key and to w_j: reduced costs are never negative, so a
// scanned column cannot be relaxed again, and its distance stays readable for the dual update.
#pragma once
#include <cstdint>
#include <utility>

namespace sslap {

constexpr unsigned ALL = 0xffffffffu, TOP = 0x80000000u;
#define SS_INL __device__ __forceinline__

// volatile: if the compiler knows that the lane number never changes, it can make two versions of the main
// loop, for lanes with and without a cell (windows 5 and 12).  The warp then runs split and has to meet
// again at every reduction; CUDA 12.8 did so for window 5 on Volta to Ada, at 1.5 times the run time.
SS_INL int laneid() { int l; asm volatile("mov.u32 %0, %%laneid;" : "=r"(l)); return l; }
// Reductions over the warp, every lane gets the result.  Ampere and later have an instruction for
// this; before that it takes five shuffles.  The results are the same.
#if __CUDA_ARCH__ >= 800
SS_INL int rmin(int x) { return __reduce_min_sync(ALL, x); }
SS_INL int rmax(int x) { return __reduce_max_sync(ALL, x); }
SS_INL unsigned rmin(unsigned x) { return __reduce_min_sync(ALL, x); }
SS_INL int radd(int x) { return __reduce_add_sync(ALL, x); }
SS_INL unsigned radd(unsigned x) { return __reduce_add_sync(ALL, x); }
#else
template <class T, class Op> SS_INL T rany(T x, Op op) { for (int o = 16; o; o >>= 1) x = op(x, __shfl_xor_sync(ALL, x, o)); return x; }
SS_INL int rmin(int x) { return rany(x, [](int a, int b) { return min(a, b); }); }
SS_INL int rmax(int x) { return rany(x, [](int a, int b) { return max(a, b); }); }
SS_INL unsigned rmin(unsigned x) { return rany(x, [](unsigned a, unsigned b) { return min(a, b); }); }
SS_INL int radd(int x) { return rany(x, [](int a, int b) { return a + b; }); }
SS_INL unsigned radd(unsigned x) { return rany(x, [](unsigned a, unsigned b) { return a + b; }); }
#endif
template <class T> SS_INL T bcast(T x, int l) { return __shfl_sync(ALL, x, l); }

constexpr int clog2(int x) { int b = 0; while ((1 << b) < x) ++b; return b; }

template <int W_> struct Dim {
    static constexpr int W = W_, N = W * W, C = (N + 31) / 32, S = 32 * C;  // S: padded columns
    static constexpr int T = clog2(S), SH = T + 1;                          // tag bits, shift
    // distances are at most range(c_i) + range(v) <= 4 (W - 1) 2^B and must fit 31 - SH bits
    static constexpr int B = 31 - SH - clog2(4 * (W - 1));
    static constexpr int Bmax = (1 << B) - 1;
    static constexpr bool SHARED_A = 32 % W == 0;  // all my columns have the same a
};

// Shared memory of one warp.
template <int W> struct alignas(16) Shared {
    using D = Dim<W>;
    int x[D::S], y[D::S];       // g of every row, shifted
    union { int w[D::S]; float f[D::S]; };
    union { int u[D::S]; float t[D::S]; int claim[D::S]; };
};


template <int I> struct Ic { __host__ __device__ constexpr operator int() const { return I; } };
template <int X, class F> SS_INL void unroll(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) { (f(Ic<I>{}), ...); }(std::make_integer_sequence<int, X>{});
}
#define EACH(c) unroll<D::C>([&](auto c) {
#define END });

// Orthonormal DCT-II bases for the Poisson start, in global memory (L1 resident):
// fwd[n][k][x], inv[n][x][k] = fwd[n][k][x], and the Laplacian's eigenvalues lam[n][k].
struct Tables { float fwd[17][16][16], inv[17][16][16], lam[17][16]; };

template <int C, class T> SS_INL T pick(const T (&x)[C], int slot) {
    T r = x[0];
    unroll<C>([&](auto c) { if constexpr (c > 0) r = slot == c ? x[c] : r; });
    return r;
}

enum Start { POISSON, QUANTILE, STITCH };

struct NoCount { SS_INL void step() {} SS_INL void search() {} SS_INL void hop() {} };

// GEN = false: every column of the window is a cell and every row is a point.
// GEN = true:  columns may be missing (act = false; their rows are ghosts that stay put) and
//              rows may be empty cells (bit 0 of gy set), which cost z_j extra on column j.
template <int W, bool GEN, class Count = NoCount> struct Lap {
    using D = Dim<W>;
    static constexpr int C = D::C, N = D::N, S = D::S, T = D::T, SH = D::SH;
    static constexpr bool PART = GEN || N != S;  // some of the padded columns are inactive
    static constexpr int M = 1 << T, LOW = (1 << SH) - 1, SRC = S;

    Shared<W>* __restrict__ s;
    const Tables* __restrict__ tab;
    int l, a[C], b[C];
    // row currently matched to my columns; on entry the row that occupies the cell
    int gx[C], gy[C], id[C];
    bool act[C];
    int z[C], zx, zy;  // extra cost of an empty cell's row: z_j = zx a^2 + zy b^2
    int w[C];          // tag - dual
    int nx, ny;        // extent of the active cells
    Count count;

    SS_INL void init(Shared<W>* sh, const Tables* t) {
        s = sh, tab = t, l = laneid(), nx = ny = W;
        EACH(c) a[c] = (l + 32 * c) % W, b[c] = (l + 32 * c) / W, act[c] = l + 32 * c < N, z[c] = 0; END
        zx = zy = 0;
    }
    SS_INL int col(int c) const { return l + 32 * c; }
    SS_INL int cost(int X, int Y, int c) const {
        if constexpr (GEN) return X * a[c] + (Y & ~1) * b[c] + ((Y & 1) ? z[c] : 0);
        else return X * a[c] + Y * b[c];
    }

    // Any starting duals give the optimum, but keys only hold distances up to 4 (W - 1) 2^B and
    // a bit: limit the spread of the duals to 2 (W - 1) 2^B plus that bit.  Reasonable starts are
    // never clamped, stale or meaningless ones must not overflow.
    SS_INL int safe(int v) const { return max(min(v, 2 << D::B), -((2 * W) << D::B)); }

    // -------------------------------------------------------------- starting duals
    // Least-squares potential whose gradient is the displacement field of the current
    // assignment: a dual solution requires g_i'.(q'-q) <= v(q') - v(q) <= g_i.(q'-q) for rows
    // i, i' on neighbouring cells q, q'.  Poisson problem with natural boundaries, two DCTs.
    SS_INL void start_poisson() {
        EACH(c)
            float d = 0;
            if (a[c] < nx && b[c] < ny) {
                const int j = col(c);
                const float x = s->x[j], y = s->y[j];
                if (a[c] < nx - 1) d += x + (float)s->x[j + 1];
                if (a[c] > 0) d -= x + (float)s->x[j - 1];
                if (b[c] < ny - 1) d += y + (float)s->y[j + W];
                if (b[c] > 0) d -= y + (float)s->y[j - W];
            }
            s->t[col(c)] = d;
        END
        __syncwarp();
        float r[C];
        // one pass: r(p, line) = sum_k basis[p][k] in[line * W + k]
        auto pass = [&](const float* in, const float (*basis)[16], bool alongx) {
            EACH(c)
                const bool cell = N == S || col(c) < N;  // padded columns must not read past the arrays
                const int p = alongx ? a[c] : b[c], line = !cell ? 0 : alongx ? b[c] : a[c];
                float acc = 0;
                if constexpr (W % 4 == 0) {
                    unroll<W / 4>([&](auto q) {
                        const float4 v = *(const float4*)&in[line * W + 4 * q], m = *(const float4*)&basis[p][4 * q];
                        acc += v.x * m.x + v.y * m.y + v.z * m.z + v.w * m.w;
                    });
                } else {
                    unroll<W>([&](auto q) { acc += in[line * W + q] * basis[p][q]; });
                }
                r[c] = acc;
            END
            __syncwarp();
        };
        auto put = [&](float* out, bool transpose) {
            EACH(c) if (col(c) < N) out[transpose ? a[c] * W + b[c] : b[c] * W + a[c]] = r[c]; END
            __syncwarp();
        };
        pass(s->t, tab->fwd[nx], true), put(s->f, true);
        pass(s->f, tab->fwd[ny], false);
        EACH(c)
            const float lam = tab->lam[nx][a[c]] + tab->lam[ny][b[c]];
            r[c] = lam > 0 ? r[c] * (-0.5f / (1 << SH)) / lam : 0.f;
        END
        put(s->t, false);
        pass(s->t, tab->inv[nx], true), put(s->f, true);
        pass(s->f, tab->inv[ny], false);
        const float ref = bcast(r[0], 0);  // value at the window's first cell
        EACH(c) w[c] = col(c) - (safe(__float2int_rn(r[c] - ref)) << SH); END
    }

    // Separable potential from the per-axis optimal transport of the rows to the cells:
    // ignores the current assignment, for random starts.
    SS_INL void start_quantile() {
        EACH(c) w[c] = col(c); END
        for (int ax = 0; ax < 2; ++ax) {
            const int* g = ax ? s->y : s->x;
            const int n = ax ? ny : nx;
            int mine[C], rk[C], k = 0;
            bool real[C];
            EACH(c) mine[c] = g[col(c)], rk[c] = 0, real[c] = act[c] && !(GEN && (s->y[col(c)] & 1)); END
            EACH(c) s->u[col(c)] = real[c] ? mine[c] : 0x7fffffff; END
            __syncwarp();
            for (int i = 0; i < N; ++i) {
                const int x = s->u[i];
                EACH(c) rk[c] += (x < mine[c]) | ((x == mine[c]) & (i < col(c))); END
                k += x != 0x7fffffff;
            }
            __syncwarp();
            EACH(c) if (real[c]) s->claim[rk[c]] = mine[c]; END
            __syncwarp();
            for (int t = 1; t < n; ++t) {  // g descending = p ascending
                const int pos = 2 * k - 2 * t * k / n;  // twice the rank from the top
                const int hi = min(max(pos >> 1, 0), k - 1), lo = min(max((pos - 1) >> 1, 0), k - 1);
                const int q = (s->claim[hi] >> 1) + (s->claim[lo] >> 1);
                EACH(c) if ((ax ? b[c] : a[c]) >= t) w[c] -= q & ~LOW; END
            }
            __syncwarp();
        }
    }

    // Duals carried over from earlier solves.  The window splits at column bx and row by into
    // (up to) four blocks, each with optimal duals of its own up to one constant.  Neighbours
    // q, q' across a seam need g_i'.(q'-q) <= v(q') - v(q) <= g_i.(q'-q), which bounds the
    // difference of the two blocks' constants: keep it if it is within the bounds, otherwise
    // take their middle.  In: v[c], the stored duals (unshifted, zero
    // at each block's first cell, at most 2^26 in magnitude).
    SS_INL void start_stitch(const int (&v)[C], int bx, int by) {
        EACH(c) s->w[col(c)] = v[c]; END
        __syncwarp();
        constexpr int INF = 0x3fffffff;
        int lo[4] = {-INF, -INF, -INF, -INF}, hi[4] = {INF, INF, INF, INF};  // x seam (top, bottom), y seam (left, right)
        EACH(c)
            const int j = col(c);
            if (act[c] && a[c] == bx && a[c] > 0) {
                const int dv = v[c] - s->w[j - 1], L = (s->x[j] >> SH) - dv, U = (s->x[j - 1] >> SH) - dv;
                const int h = b[c] >= by;
                if (h) lo[1] = max(lo[1], L), hi[1] = min(hi[1], U); else lo[0] = max(lo[0], L), hi[0] = min(hi[0], U);
            }
            if (act[c] && b[c] == by && b[c] > 0) {
                const int dv = v[c] - s->w[j - W], L = (s->y[j] >> SH) - dv, U = (s->y[j - W] >> SH) - dv;
                const int h = a[c] >= bx;
                if (h) lo[3] = max(lo[3], L), hi[3] = min(hi[3], U); else lo[2] = max(lo[2], L), hi[2] = min(hi[2], U);
            }
        END
        int t[4]; bool known[4];
        unroll<4>([&](auto q) {
            const int l_ = rmax(lo[q]), h_ = rmin(hi[q]);
            known[q] = l_ > -INF;
            t[q] = !known[q] || (l_ <= 0 && h_ >= 0) ? 0 : (l_ >> 1) + (h_ >> 1);
        });
        // constants of blocks 10, 01, 11 relative to 00; the cycle's mismatch is split evenly
        const int mis = known[0] && known[1] && known[2] && known[3] ? (t[0] + t[3] - t[1] - t[2]) >> 2 : 0;
        const int k10 = t[0] - mis, k01 = t[2] + mis, k11 = k10 + t[3] - mis;
        EACH(c)
            const bool r = a[c] >= bx, d = b[c] >= by;
            w[c] = col(c) - (safe(v[c] + (r ? (d ? k11 : k10) : (d ? k01 : 0))) << SH);
        END
        __syncwarp();
    }

    // -------------------------------------------------------------- exact solve
    // On return id[c] is the row assigned to my column c.
    SS_INL void solve(Start start, const int (*v)[C] = nullptr, int bx = 0, int by = 0) {
        constexpr int NONE = 0x80000000;
        EACH(c) s->x[col(c)] = gx[c], s->y[col(c)] = gy[c]; END
        if (GEN && start == POISSON) {  // an empty cell's row acts like a point on that cell
            EACH(c) if (act[c] && (gy[c] & 1)) s->x[col(c)] = gx[c] + 2 * zx * a[c], s->y[col(c)] = gy[c] + 2 * zy * b[c]; END
        }
        __syncwarp();
        if (start == POISSON) start_poisson();
        else if (start == STITCH) start_stitch(*v, bx, by);
        else start_quantile();
        if (GEN && start == POISSON) { EACH(c) s->x[col(c)] = gx[c], s->y[col(c)] = gy[c]; END }

        // every row finds its best column at these duals; rows already there stay
        EACH(c) s->w[col(c)] = act[c] ? w[c] : NONE; END
        __syncwarp();
        int best[C];
        EACH(c) best[c] = 0x7fffffff; END
        {
            int base[C];
            EACH(c) base[c] = 0; END
            for (int bb = 0; bb < W; ++bb) {
                auto eval = [&](int aa, int wj) {
                    EACH(c)
                        int k = base[c] + gx[c] * aa + wj;
                        if constexpr (GEN) {
                            if (gy[c] & 1) k += zx * aa * aa + zy * bb * bb;
                            if (wj != NONE) best[c] = min(best[c], k);
                        } else best[c] = min(best[c], k);
                    END
                };
                if constexpr (W % 4 == 0) {
                    unroll<W / 4>([&](auto q) {
                        const int4 v = *(const int4*)&s->w[bb * W + 4 * q];
                        eval(4 * q, v.x), eval(4 * q + 1, v.y), eval(4 * q + 2, v.z), eval(4 * q + 3, v.w);
                    });
                } else {
                    unroll<W>([&](auto q) { eval(q, s->w[bb * W + q]); });
                }
                EACH(c) base[c] += GEN ? gy[c] & ~1 : gy[c]; END
            }
        }
        bool has[C], all = true;
        unsigned kept[C], todo[C];
        EACH(c)
            id[c] = col(c);
            has[c] = !act[c] || (cost(gx[c], gy[c], c) + w[c]) >> SH == best[c] >> SH;
            all &= has[c];
        END
        if (__all_sync(ALL, all)) return;  // the current assignment is optimal

        // raise every dual to the cheapest reduced cost, v_j = min_i (c_ij - u_i); u_i carries
        // the row's number in its low bits so that the minimum names the row
        EACH(c) s->u[col(c)] = act[c] ? (best[c] & ~LOW) - col(c) : NONE; END
        __syncwarp();
        int mn[C];
        {
            EACH(c) mn[c] = 0x7fffffff; END
            auto eval = [&](int X, int Y, int U) {
                if (GEN && U == NONE) return;
                if constexpr (D::SHARED_A && !GEN) {
                    const int k = X * a[0] + Y * b[0] - U;
                    EACH(c) mn[c] = min(mn[c], k + (Y * (32 / W)) * c); END
                } else {
                    EACH(c) mn[c] = min(mn[c], cost(X, Y, c) - U); END
                }
            };
            for (int i = 0; i + 4 <= N; i += 4) {
                const int4 X = *(const int4*)&s->x[i], Y = *(const int4*)&s->y[i], U = *(const int4*)&s->u[i];
                eval(X.x, Y.x, U.x), eval(X.y, Y.y, U.y), eval(X.z, Y.z, U.z), eval(X.w, Y.w, U.w);
            }
            if constexpr (N % 4) for (int i = N & ~3; i < N; ++i) eval(s->x[i], s->y[i], s->u[i]);
            EACH(c) w[c] = col(c) - (mn[c] & ~LOW); END
        }

        // rows that are tight on their own column at the new duals stay
        all = true;
        EACH(c)
            has[c] = !act[c] || cost(gx[c], gy[c], c) - (mn[c] & ~LOW) == (best[c] & ~LOW);
            kept[c] = __ballot_sync(ALL, has[c]);
            all &= kept[c] == ALL;
        END
        if (all) return;
        // the others claim their best column if it is free ...
        EACH(c) s->claim[col(c)] = has[c] ? col(c) : -1; END
        __syncwarp();
        EACH(c)
            const int j = best[c] & (M - 1);
            if (!has[c] && !(pick(kept, j >> 5) >> (j & 31) & 1)) s->claim[j] = col(c);
        END
        __syncwarp();
        EACH(c)
            if (!has[c]) has[c] = s->claim[best[c] & (M - 1)] == col(c);
            id[c] = s->claim[col(c)];
        END
        __syncwarp();
        // ... and the columns still free claim their cheapest row if it is free
        EACH(c) s->claim[col(c)] = has[c] ? -2 : -1; END
        __syncwarp();
        EACH(c) if (id[c] < 0 && s->claim[mn[c] & LOW] != -2) s->claim[mn[c] & LOW] = col(c); END
        __syncwarp();
        EACH(c)
            if (id[c] < 0 && s->claim[mn[c] & LOW] == col(c)) id[c] = mn[c] & LOW;
            todo[c] = __ballot_sync(ALL, s->claim[col(c)] == -1);
        END
        __syncwarp();

        int r[C];  // w_j + c(row of j, j): what a scan of column j subtracts
        EACH(c)
            if (id[c] >= 0) gx[c] = s->x[id[c]], gy[c] = s->y[id[c]], w[c] += M;
            r[c] = w[c] + cost(gx[c], gy[c], c);
        END
        unroll<C>([&](auto q) {
            for (unsigned m = todo[q]; m; m &= m - 1) {
                const int f = 32 * q + __ffs(m) - 1;
                augment_from(f, s->x[f], s->y[f], r);
            }
        });
    }

    // Shortest augmenting path from free row f (Dijkstra over columns), dual update, augment.
    SS_INL void augment_from(int f, int fx, int fy, int (&r)[C]) {
        unsigned key[C];
        int pred[C];
        count.search();
        EACH(c)
            key[c] = cost(fx, fy, c) + w[c], pred[c] = SRC;
            if (PART && !act[c]) key[c] = 0x7fffffff;
        END
        int mn = key[0];
        unroll<C>([&](auto c) { if constexpr (c > 0) mn = min(mn, (int)key[c]); });
        const int k0 = rmin(mn);
        unsigned k = k0 & LOW;
        EACH(c) key[c] = PART && !act[c] ? ~0u : key[c] - (unsigned)(k0 & ~LOW); END
        while (k & M) {
            count.step();
            const int j = k & (M - 1), lj = k & 31, sj = j >> 5;
            int X = bcast(pick(gx, sj), lj), Y = bcast(pick(gy, sj), lj);
            const unsigned h = k - bcast(pick(r, sj), lj);
            unsigned nk[C];
            if constexpr (D::SHARED_A && !GEN) {
                const unsigned t = h + X * a[0] + Y * b[0];
                EACH(c) nk[c] = t + (Y * (32 / W)) * c; END
            } else {
                EACH(c) nk[c] = h + cost(X, Y, c); END
            }
            unsigned lo = ~0u;
            EACH(c)
                const unsigned mark = j == col(c) ? TOP : 0u;
                w[c] ^= mark, key[c] ^= mark;
                nk[c] += w[c];
                if (PART ? (act[c] && nk[c] < key[c]) : nk[c] < key[c]) pred[c] = j, key[c] = nk[c];
                lo = min(lo, key[c]);
            END
            k = rmin(lo);
        }
        const int dist = k & ~LOW;
        EACH(c)
            if ((key[c] & TOP) && !(PART && !act[c])) {
                const int up = dist - (int)(key[c] & ~TOP & ~LOW);
                w[c] = (w[c] ^ TOP) + up, r[c] += up;
            }
        END
        int j = k & (M - 1);
        EACH(c) if (j == col(c)) w[c] += M; END
        for (;;) {
            count.hop();
            const int lj = j & 31, p = bcast(pick(pred, j >> 5), lj);
            int X = fx, Y = fy, I = f;
            if (p != SRC) {
                const int lp = p & 31, sp = p >> 5;
                X = bcast(pick(gx, sp), lp), Y = bcast(pick(gy, sp), lp), I = bcast(pick(id, sp), lp);
            }
            EACH(c) if (j == col(c)) gx[c] = X, gy[c] = Y, id[c] = I, r[c] = w[c] + cost(X, Y, c); END
            if (p == SRC) break;
            j = p;
        }
    }
};

}  // namespace sslap
