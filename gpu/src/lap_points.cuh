// Exact assignment of n points to n arbitrary 2D points on squared Euclidean cost, one problem
// per warp.  Same algorithm and key layout as lap_core.cuh (read that first); only the cost
// differs, since targets are no longer small integers:
//     c(i, j) = round(X_i qx_j + Y_i qy_j),   (X, Y) = -scale p
// computed by two FMAs into 1.5 * 2^23, which leaves the integer in the low mantissa bits.  The
// rounding depends on i and j alone, so this is an integer cost matrix like any other and the
// solver is exact for it; each entry is within one unit of the true cost (scale: see CB).
#pragma once
#include "lap_core.cuh"

namespace sslap {

template <int C> struct alignas(16) SharedPts {
    static constexpr int S = 32 * C;
    float x[S], y[S], qx[S], qy[S];
    union { int w[S]; float f[S]; };
    union { int u[S]; float t[S]; int claim[S]; };
};

template <int C_, class Count = NoCount> struct LapPts {
    static constexpr int C = C_, S = 32 * C, T = clog2(S), SH = T + 1, M = 1 << T, LOW = (1 << SH) - 1, SRC = S;
    static constexpr int CB = 31 - SH - 3;  // |c| <= 2^CB, |v| <= 2^(CB + 1): distances fit with a bit to spare
    static constexpr int NONE = 0x80000000;
    static constexpr float MAGIC = 12582912.f;
    static constexpr unsigned K = 0x4B400000u << SH;  // what the bits of MAGIC contribute after the shift

    SharedPts<C>* __restrict__ s;
    int l, n;
    float gx[C], gy[C], qx[C], qy[C];  // in: X, Y of row l + 32 c and the targets; gx, gy then follow the matching
    int id[C], w[C];
    bool act[C];
    Count count;

    SS_INL int col(int c) const { return l + 32 * c; }
    static SS_INL int raw(float X, float Y, float a, float b) { return __float_as_int(__fmaf_rn(X, a, __fmaf_rn(Y, b, MAGIC))) << SH; }
    static SS_INL int cost(float X, float Y, float a, float b) { return raw(X, Y, a, b) - (int)K; }

    SS_INL void init(SharedPts<C>* sh, int n_) {
        s = sh, l = laneid(), n = n_;
        unroll<C>([&](auto c) { act[c] = col(c) < n; });
    }

    // Separable potential from the optimal transport of each axis on its own: dv/dq is the X of
    // the point that 1D matching sends to q.
    SS_INL void start_quantile() {
        float v[C];
        unroll<C>([&](auto c) { v[c] = 0; });
        for (int ax = 0; ax < 2; ++ax) {
            const float* g = ax ? s->y : s->x, * q = ax ? s->qy : s->qx;
            int rg[C], rq[C];
            float mg[C], mq[C];
            unroll<C>([&](auto c) { rg[c] = rq[c] = 0, mg[c] = ax ? gy[c] : gx[c], mq[c] = ax ? qy[c] : qx[c]; });
            for (int i = 0; i < n; ++i) {
                const float G = g[i], Q = q[i];
                unroll<C>([&](auto c) {
                    rg[c] += (G > mg[c]) | ((G == mg[c]) & (i < col(c)));  // descending
                    rq[c] += (Q < mq[c]) | ((Q == mq[c]) & (i < col(c)));  // ascending
                });
            }
            unroll<C>([&](auto c) { if (act[c]) s->f[rg[c]] = mg[c], s->t[rq[c]] = mq[c]; });
            __syncwarp();
            float d[C];
            unroll<C>([&](auto c) { d[c] = col(c) + 1 < n ? 0.5f * (s->f[col(c)] + s->f[col(c) + 1]) * (s->t[col(c) + 1] - s->t[col(c)]) : 0.f; });
            __syncwarp();
            unroll<C>([&](auto c) { s->t[col(c)] = d[c]; });
            __syncwarp();
            for (int i = 0; i < n; ++i) {
                const float e = s->t[i];
                unroll<C>([&](auto c) { if (i < rq[c]) v[c] += e; });
            }
            __syncwarp();
        }
        const float ref = bcast(v[0], 0);
        unroll<C>([&](auto c) {
            const int lim = 2 << CB;
            w[c] = col(c) - (max(min(__float2int_rn(v[c] - ref), lim), -lim) << SH);
        });
    }

    SS_INL void solve() {
        unroll<C>([&](auto c) { s->x[col(c)] = gx[c], s->y[col(c)] = gy[c], s->qx[col(c)] = qx[c], s->qy[col(c)] = qy[c]; });
        __syncwarp();
        start_quantile();
        unroll<C>([&](auto c) { s->w[col(c)] = act[c] ? w[c] : NONE; });
        __syncwarp();
        int best[C], mn[C];
        unroll<C>([&](auto c) { best[c] = mn[c] = 0x7fffffff; });
        for (int j = 0; j < n; j += 4) {  // every row's best column
            const float4 A = *(const float4*)&s->qx[j], B = *(const float4*)&s->qy[j];
            const int4 V = *(const int4*)&s->w[j];
            auto eval = [&](float a, float b, int wj) { if (wj != NONE) unroll<C>([&](auto c) { best[c] = min(best[c], cost(gx[c], gy[c], a, b) + wj); }); };
            eval(A.x, B.x, V.x), eval(A.y, B.y, V.y), eval(A.z, B.z, V.z), eval(A.w, B.w, V.w);
        }
        __syncwarp();
        unroll<C>([&](auto c) { s->u[col(c)] = act[c] ? (best[c] & ~LOW) - col(c) : NONE; });
        __syncwarp();
        for (int i = 0; i < n; i += 4) {  // column reduction: every column's cheapest row
            const float4 X = *(const float4*)&s->x[i], Y = *(const float4*)&s->y[i];
            const int4 U = *(const int4*)&s->u[i];
            auto eval = [&](float x, float y, int u) { if (u != NONE) unroll<C>([&](auto c) { mn[c] = min(mn[c], cost(x, y, qx[c], qy[c]) - u); }); };
            eval(X.x, Y.x, U.x), eval(X.y, Y.y, U.y), eval(X.z, Y.z, U.z), eval(X.w, Y.w, U.w);
        }
        __syncwarp();
        unroll<C>([&](auto c) { w[c] = col(c) - (mn[c] & ~LOW); });

        // rows claim their best column, then free columns claim their cheapest row if it is free
        bool has[C];
        unsigned todo[C];
        unroll<C>([&](auto c) { s->claim[col(c)] = -1; });
        __syncwarp();
        unroll<C>([&](auto c) { if (act[c]) s->claim[best[c] & (M - 1)] = col(c); });
        __syncwarp();
        unroll<C>([&](auto c) { has[c] = !act[c] || s->claim[best[c] & (M - 1)] == col(c), id[c] = act[c] ? s->claim[col(c)] : col(c); });
        __syncwarp();
        unroll<C>([&](auto c) { s->claim[col(c)] = has[c] ? -2 : -1; });
        __syncwarp();
        unroll<C>([&](auto c) { if (id[c] < 0 && s->claim[mn[c] & LOW] != -2) s->claim[mn[c] & LOW] = col(c); });
        __syncwarp();
        unroll<C>([&](auto c) {
            if (id[c] < 0 && s->claim[mn[c] & LOW] == col(c)) id[c] = mn[c] & LOW;
            todo[c] = __ballot_sync(ALL, s->claim[col(c)] == -1);
        });
        __syncwarp();
        int r[C];
        unroll<C>([&](auto c) {
            r[c] = 0;
            if (act[c] && id[c] >= 0) gx[c] = s->x[id[c]], gy[c] = s->y[id[c]], w[c] += M, r[c] = w[c] + raw(gx[c], gy[c], qx[c], qy[c]);
        });
        unroll<C>([&](auto q) {
            for (unsigned m = todo[q]; m; m &= m - 1) {
                const int f = 32 * q + __ffs(m) - 1;
                augment_from(f, s->x[f], s->y[f], r);
            }
        });
    }

    SS_INL void augment_from(int f, float fx, float fy, int (&r)[C]) {
        unsigned key[C];
        int pred[C], mn = 0x7fffffff;
        count.search();
        unroll<C>([&](auto c) {
            key[c] = act[c] ? cost(fx, fy, qx[c], qy[c]) + w[c] : 0x7fffffff, pred[c] = SRC;
            mn = min(mn, (int)key[c]);
        });
        const int k0 = rmin(mn);
        unsigned k = k0 & LOW;
        unroll<C>([&](auto c) { key[c] = act[c] ? key[c] - (unsigned)(k0 & ~LOW) : ~0u; });
        while (k & M) {
            count.step();
            const int j = k & (M - 1), lj = k & 31, sj = j >> 5;
            const float X = bcast(pick(gx, sj), lj), Y = bcast(pick(gy, sj), lj);
            const unsigned h = k - bcast(pick(r, sj), lj);
            unsigned lo = ~0u;
            unroll<C>([&](auto c) {
                const unsigned mark = j == col(c) ? TOP : 0u;
                w[c] ^= mark, key[c] ^= mark;
                const unsigned nk = h + raw(X, Y, qx[c], qy[c]) + w[c];
                if (act[c] && nk < key[c]) pred[c] = j, key[c] = nk;
                lo = min(lo, key[c]);
            });
            k = rmin(lo);
        }
        const int dist = k & ~LOW;
        int j = k & (M - 1);
        unroll<C>([&](auto c) {
            if (act[c] && (key[c] & TOP)) {
                const int up = dist - (int)(key[c] & ~TOP & ~LOW);
                w[c] = (w[c] ^ TOP) + up, r[c] += up;
            }
            if (j == col(c)) w[c] += M;
        });
        for (;;) {
            count.hop();
            const int lj = j & 31, p = bcast(pick(pred, j >> 5), lj);
            float X = fx, Y = fy;
            int I = f;
            if (p != SRC) {
                const int lp = p & 31, sp = p >> 5;
                X = bcast(pick(gx, sp), lp), Y = bcast(pick(gy, sp), lp), I = bcast(pick(id, sp), lp);
            }
            unroll<C>([&](auto c) { if (j == col(c)) gx[c] = X, gy[c] = Y, id[c] = I, r[c] = w[c] + raw(X, Y, qx[c], qy[c]); });
            if (p == SRC) break;
            j = p;
        }
    }
};

}  // namespace sslap
