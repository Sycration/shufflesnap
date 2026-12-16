// Exact linear assignment of n <= W*W points to the cells of a W x W window on squared Euclidean
// cost, one problem per SIMD-group of 32 threads, all state in registers.  This is ../lap_core.cuh
// for Metal; the method and the key layout are explained there.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant bool COUNT [[function_constant(0)]];  // count search steps

constant constexpr uint TOP = 0x80000000u;
constexpr int clog2(int x) { int b = 0; while ((1 << b) < x) ++b; return b; }

#define EACH(c) _Pragma("clang loop unroll(full)") for (int c = 0; c < C; ++c) {
#define END }
#define UNROLL _Pragma("clang loop unroll(full)")
#define SYNC simdgroup_barrier(mem_flags::mem_threadgroup)

template <class T> inline T bcast(T x, int l) { return simd_shuffle(x, (ushort)l); }
inline uint ballot(bool b) { return (uint)(ulong)(simd_vote::vote_t)simd_ballot(b); }
inline int round_int(float x) { return (int)rint(x); }

template <int C, class T> inline T pick(thread const T (&x)[C], int slot) {
    T r = x[0];
    UNROLL for (int c = 1; c < C; ++c) r = select(r, x[c], slot == c);
    return r;
}

template <int W> struct Dim {
    enum : int {
        N = W * W, C = (N + 31) / 32, S = 32 * C, T = clog2(S), SH = T + 1,
        B = 31 - SH - clog2(4 * (W - 1)), Bmax = (1 << B) - 1, SHARED_A = 32 % W == 0
    };
};

template <int W> struct Shared { int4 x[Dim<W>::S / 4], y[Dim<W>::S / 4], w[Dim<W>::S / 4], u[Dim<W>::S / 4]; };

// GEN = false: every column of the window is a cell and every row is a point.
// GEN = true:  columns may be missing (act = false; their rows are ghosts that stay put) and
//              rows may be empty cells (bit 0 of gy set), which cost z_j extra on column j.
template <int W, bool GEN> struct Lap {
    typedef Dim<W> D;
    enum : int { C = D::C, N = D::N, S = D::S, T = D::T, SH = D::SH, PART = GEN || N != S, M = 1 << T, LOW = (1 << SH) - 1, SRC = S };

    threadgroup int* sx; threadgroup int* sy; threadgroup int* sw; threadgroup int* su;  // Shared
    constant Tables* tab;
    int l, a[C], b[C];
    int gx[C], gy[C], id[C];  // row currently matched to my columns; on entry the row that occupies the cell
    bool act[C];
    int z[C], zx, zy;         // extra cost of an empty cell's row: z_j = zx a^2 + zy b^2
    int w[C];                 // tag - dual
    int nx, ny;               // extent of the active cells
    uint steps;

    void init(threadgroup Shared<W>* s, constant Tables* t, int lane) {
        sx = (threadgroup int*)s->x, sy = (threadgroup int*)s->y, sw = (threadgroup int*)s->w, su = (threadgroup int*)s->u;
        tab = t, l = lane, nx = ny = W, zx = zy = 0, steps = 0;
        EACH(c) a[c] = (l + 32 * c) % W, b[c] = (l + 32 * c) / W, act[c] = l + 32 * c < N, z[c] = 0; END
    }
    int col(int c) const { return l + 32 * c; }
    int cost(int X, int Y, int c) const {
        if (GEN) return X * a[c] + (Y & ~1) * b[c] + ((Y & 1) ? z[c] : 0);
        return X * a[c] + Y * b[c];
    }
    int safe(int v) const { return clamp(v, -((2 * W) << D::B), 2 << D::B); }

    // r(p, line) = sum_k basis[p][k] in[line * W + k]
    void pass(threadgroup const float* in, constant float (*basis)[16], bool alongx, thread float (&r)[C]) const {
        EACH(c)
            const bool cell = N == S || col(c) < N;  // padded columns must not read past the arrays
            const int p = alongx ? a[c] : b[c], line = !cell ? 0 : alongx ? b[c] : a[c];
            float acc = 0;
            if (W % 4 == 0) {
                UNROLL for (int q = 0; q < W / 4; ++q)
                    acc += dot(*(threadgroup const float4*)(in + line * W + 4 * q), *(constant float4*)(basis[p] + 4 * q));
            } else {
                UNROLL for (int q = 0; q < W; ++q) acc += in[line * W + q] * basis[p][q];
            }
            r[c] = acc;
        END
        SYNC;
    }
    void put(threadgroup float* out, bool transpose, thread const float (&r)[C]) const {
        EACH(c) if (col(c) < N) out[transpose ? a[c] * W + b[c] : b[c] * W + a[c]] = r[c]; END
        SYNC;
    }
    // Least-squares potential whose gradient is the displacement field of the current assignment:
    // a Poisson problem with natural boundaries, two DCTs.
    void start_poisson() {
        threadgroup float* t = (threadgroup float*)su; threadgroup float* f = (threadgroup float*)sw;
        EACH(c)
            float d = 0;
            if (a[c] < nx && b[c] < ny) {
                const int j = col(c);
                const float x = sx[j], y = sy[j];
                if (a[c] < nx - 1) d += x + (float)sx[j + 1];
                if (a[c] > 0) d -= x + (float)sx[j - 1];
                if (b[c] < ny - 1) d += y + (float)sy[j + W];
                if (b[c] > 0) d -= y + (float)sy[j - W];
            }
            t[col(c)] = d;
        END
        SYNC;
        float r[C];
        pass(t, tab->fwd[nx], true, r), put(f, true, r);
        pass(f, tab->fwd[ny], false, r);
        EACH(c)
            const float lam = tab->lam[nx][a[c]] + tab->lam[ny][b[c]];
            r[c] = lam > 0 ? r[c] * (-0.5f / (1 << SH)) / lam : 0.f;
        END
        put(t, false, r);
        pass(t, tab->inv[nx], true, r), put(f, true, r);
        pass(f, tab->inv[ny], false, r);
        const float ref = bcast(r[0], 0);
        EACH(c) w[c] = col(c) - (safe(round_int(r[c] - ref)) << SH); END
    }

    // Separable potential from the per-axis optimal transport of the rows to the cells: ignores
    // the current assignment, for random starts.
    void start_quantile() {
        EACH(c) w[c] = col(c); END
        for (int ax = 0; ax < 2; ++ax) {
            threadgroup const int* g = ax ? sy : sx;
            const int n = ax ? ny : nx;
            int mine[C], rk[C], k = 0;
            bool real[C];
            EACH(c) mine[c] = g[col(c)], rk[c] = 0, real[c] = act[c] && !(GEN && (sy[col(c)] & 1)); END
            EACH(c) su[col(c)] = real[c] ? mine[c] : 0x7fffffff; END
            SYNC;
            for (int i = 0; i < N; ++i) {
                const int x = su[i];
                EACH(c) rk[c] += (int)(x < mine[c]) | ((int)(x == mine[c]) & (int)(i < col(c))); END
                k += x != 0x7fffffff;
            }
            SYNC;
            EACH(c) if (real[c]) su[rk[c]] = mine[c]; END
            SYNC;
            for (int t = 1; t < n; ++t) {  // g descending = p ascending
                const int pos = 2 * k - 2 * t * k / n;  // twice the rank from the top
                const int hi = min(max(pos >> 1, 0), k - 1), lo = min(max((pos - 1) >> 1, 0), k - 1);
                const int q = (su[hi] >> 1) + (su[lo] >> 1);
                EACH(c) if ((ax ? b[c] : a[c]) >= t) w[c] -= q & ~LOW; END
            }
            SYNC;
        }
    }

    // Duals carried over from earlier solves: four blocks, stitched along the seams bx and by.
    void start_stitch(thread const int (&v)[C], int bx, int by) {
        EACH(c) sw[col(c)] = v[c]; END
        SYNC;
        const int INF = 0x3fffffff;
        int4 lo = -INF, hi = INF;  // x seam (top, bottom), y seam (left, right)
        EACH(c)
            const int j = col(c);
            if (act[c] && a[c] == bx && a[c] > 0) {
                const int dv = v[c] - sw[j - 1], L = (sx[j] >> SH) - dv, U = (sx[j - 1] >> SH) - dv;
                if (b[c] >= by) lo.y = max(lo.y, L), hi.y = min(hi.y, U); else lo.x = max(lo.x, L), hi.x = min(hi.x, U);
            }
            if (act[c] && b[c] == by && b[c] > 0) {
                const int dv = v[c] - sw[j - W], L = (sy[j] >> SH) - dv, U = (sy[j - W] >> SH) - dv;
                if (a[c] >= bx) lo.w = max(lo.w, L), hi.w = min(hi.w, U); else lo.z = max(lo.z, L), hi.z = min(hi.z, U);
            }
        END
        lo = simd_max(lo), hi = simd_min(hi);
        const bool4 known = lo > -INF;
        const int4 t = select((lo >> 1) + (hi >> 1), int4(0), !known || (lo <= 0 && hi >= 0));
        // constants of blocks 10, 01, 11 relative to 00; the cycle's mismatch is split evenly
        const int mis = all(known) ? (t.x + t.w - t.y - t.z) >> 2 : 0;
        const int k10 = t.x - mis, k01 = t.z + mis, k11 = k10 + t.w - mis;
        EACH(c)
            const bool r = a[c] >= bx, d = b[c] >= by;
            w[c] = col(c) - (safe(v[c] + (r ? (d ? k11 : k10) : (d ? k01 : 0))) << SH);
        END
        SYNC;
    }

    void best_of(int aa, int bb, int wj, thread const int (&base)[C], thread int (&best)[C]) const {
        EACH(c)
            int k = base[c] + gx[c] * aa + wj;
            if (GEN) {
                if (gy[c] & 1) k += zx * aa * aa + zy * bb * bb;
                if (wj != (int)TOP) best[c] = min(best[c], k);
            } else best[c] = min(best[c], k);
        END
    }
    void cheapest(int X, int Y, int U, thread int (&mn)[C]) const {
        if (GEN && U == (int)TOP) return;
        if (D::SHARED_A && !GEN) {
            const int k = X * a[0] + Y * b[0] - U;
            EACH(c) mn[c] = min(mn[c], k + (Y * (32 / W)) * c); END
        } else {
            EACH(c) mn[c] = min(mn[c], cost(X, Y, c) - U); END
        }
    }

    // On return id[c] is the row assigned to my column c.
    void solve(int start, thread const int (&v)[C], int bx, int by) {
        const int NONE = TOP;
        EACH(c) sx[col(c)] = gx[c], sy[col(c)] = gy[c]; END
        if (GEN && start == POISSON) {  // an empty cell's row acts like a point on that cell
            EACH(c) if (act[c] && (gy[c] & 1)) sx[col(c)] = gx[c] + 2 * zx * a[c], sy[col(c)] = gy[c] + 2 * zy * b[c]; END
        }
        SYNC;
        if (start == POISSON) start_poisson();
        else if (start == STITCH) start_stitch(v, bx, by);
        else start_quantile();
        if (GEN && start == POISSON) { EACH(c) sx[col(c)] = gx[c], sy[col(c)] = gy[c]; END }

        // every row finds its best column at these duals; rows already there stay
        EACH(c) sw[col(c)] = act[c] ? w[c] : NONE; END
        SYNC;
        int best[C];
        EACH(c) best[c] = 0x7fffffff; END
        {
            int base[C];
            EACH(c) base[c] = 0; END
            for (int bb = 0; bb < W; ++bb) {
                if (W % 4 == 0) {
                    UNROLL for (int q = 0; q < W / 4; ++q) {
                        const int4 e = *(threadgroup const int4*)(sw + bb * W + 4 * q);
                        best_of(4 * q, bb, e.x, base, best), best_of(4 * q + 1, bb, e.y, base, best);
                        best_of(4 * q + 2, bb, e.z, base, best), best_of(4 * q + 3, bb, e.w, base, best);
                    }
                } else {
                    UNROLL for (int q = 0; q < W; ++q) best_of(q, bb, sw[bb * W + q], base, best);
                }
                EACH(c) base[c] += GEN ? gy[c] & ~1 : gy[c]; END
            }
        }
        bool has[C], fine = true;
        EACH(c)
            id[c] = col(c);
            has[c] = !act[c] || (cost(gx[c], gy[c], c) + w[c]) >> SH == best[c] >> SH;
            fine = fine && has[c];
        END
        if (simd_all(fine)) return;  // the current assignment is optimal

        // raise every dual to the cheapest reduced cost; u_i carries the row's number in its low bits
        EACH(c) su[col(c)] = act[c] ? (best[c] & ~LOW) - col(c) : NONE; END
        SYNC;
        int mn[C];
        EACH(c) mn[c] = 0x7fffffff; END
        for (int i = 0; i + 4 <= N; i += 4) {
            const int4 X = *(threadgroup const int4*)(sx + i), Y = *(threadgroup const int4*)(sy + i), U = *(threadgroup const int4*)(su + i);
            cheapest(X.x, Y.x, U.x, mn), cheapest(X.y, Y.y, U.y, mn), cheapest(X.z, Y.z, U.z, mn), cheapest(X.w, Y.w, U.w, mn);
        }
        for (int i = N & ~3; i < N; ++i) cheapest(sx[i], sy[i], su[i], mn);
        EACH(c) w[c] = col(c) - (mn[c] & ~LOW); END

        // rows that are tight on their own column at the new duals stay
        uint kept[C], todo[C], every = ~0u;
        EACH(c)
            has[c] = !act[c] || cost(gx[c], gy[c], c) - (mn[c] & ~LOW) == (best[c] & ~LOW);
            kept[c] = ballot(has[c]), every &= kept[c];
        END
        if (every == ~0u) return;
        // the others claim their best column if it is free ...
        EACH(c) su[col(c)] = has[c] ? col(c) : -1; END
        SYNC;
        EACH(c)
            const int j = best[c] & (M - 1);
            if (!has[c] && !(pick(kept, j >> 5) >> (j & 31) & 1)) su[j] = col(c);
        END
        SYNC;
        EACH(c)
            if (!has[c]) has[c] = su[best[c] & (M - 1)] == col(c);
            id[c] = su[col(c)];
        END
        SYNC;
        // ... and the columns still free claim their cheapest row if it is free
        EACH(c) su[col(c)] = has[c] ? -2 : -1; END
        SYNC;
        EACH(c) if (id[c] < 0 && su[mn[c] & LOW] != -2) su[mn[c] & LOW] = col(c); END
        SYNC;
        EACH(c)
            if (id[c] < 0 && su[mn[c] & LOW] == col(c)) id[c] = mn[c] & LOW;
            todo[c] = ballot(su[col(c)] == -1);
        END
        SYNC;

        int r[C];  // w_j + c(row of j, j): what a scan of column j subtracts
        EACH(c)
            if (id[c] >= 0) gx[c] = sx[id[c]], gy[c] = sy[id[c]], w[c] += M;
            r[c] = w[c] + cost(gx[c], gy[c], c);
        END
        for (int q = 0; q < C; ++q)
            for (uint m = todo[q]; m; m &= m - 1) {
                const int f = 32 * q + ctz(m);
                augment_from(f, sx[f], sy[f], r);
            }
    }

    // Shortest augmenting path from free row f (Dijkstra over columns), dual update, augment.
    void augment_from(int f, int fx, int fy, thread int (&r)[C]) {
        uint key[C];
        int pred[C], mn = 0x7fffffff;
        EACH(c)
            key[c] = cost(fx, fy, c) + w[c], pred[c] = SRC;
            if (PART && !act[c]) key[c] = 0x7fffffff;
            mn = min(mn, (int)key[c]);
        END
        const int k0 = simd_min(mn);
        uint k = k0 & LOW;
        EACH(c) key[c] = PART && !act[c] ? ~0u : key[c] - (uint)(k0 & ~LOW); END
        while (k & M) {
            if (COUNT) ++steps;
            const int j = k & (M - 1), lj = k & 31, sj = j >> 5;
            const int3 g = bcast(int3(pick(gx, sj), pick(gy, sj), pick(r, sj)), lj);
            const uint h = k - g.z;
            uint nk[C];
            if (D::SHARED_A && !GEN) {
                const uint t = h + g.x * a[0] + g.y * b[0];
                EACH(c) nk[c] = t + (g.y * (32 / W)) * c; END
            } else {
                EACH(c) nk[c] = h + cost(g.x, g.y, c); END
            }
            uint lo = ~0u;
            EACH(c)
                const uint mark = j == col(c) ? TOP : 0u;
                w[c] ^= mark, key[c] ^= mark;
                nk[c] += w[c];
                const bool nearer = nk[c] < key[c] && (!PART || act[c]);
                pred[c] = select(pred[c], j, nearer), key[c] = select(key[c], nk[c], nearer);
                lo = min(lo, key[c]);
            END
            k = simd_min(lo);
        }
        const int dist = k & ~LOW;
        int j = k & (M - 1);
        EACH(c)
            if ((key[c] & TOP) && !(PART && !act[c])) {
                const int up = dist - (int)(key[c] & ~TOP & ~LOW);
                w[c] = (w[c] ^ TOP) + up, r[c] += up;
            }
            if (j == col(c)) w[c] += M;
        END
        for (;;) {
            const int p = bcast(pick(pred, j >> 5), j & 31);
            int3 g = int3(fx, fy, f);
            if (p != SRC) g = bcast(int3(pick(gx, p >> 5), pick(gy, p >> 5), pick(id, p >> 5)), p & 31);
            EACH(c) if (j == col(c)) gx[c] = g.x, gy[c] = g.y, id[c] = g.z, r[c] = w[c] + cost(g.x, g.y, c); END
            if (p == SRC) break;
            j = p;
        }
    }
};
