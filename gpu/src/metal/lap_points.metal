// Exact assignment of n points to n arbitrary 2D points, one problem per SIMD-group: see
// ../lap_points.cuh.  c(i, j) = round(X_i qx_j + Y_i qy_j), an integer from the low mantissa bits.
template <int C> struct SharedPts { float4 x[8 * C], y[8 * C], qx[8 * C], qy[8 * C]; int4 w[8 * C], u[8 * C]; };

template <int C_> struct LapPts {
    enum : int { C = C_, S = 32 * C, T = clog2(S), SH = T + 1, M = 1 << T, LOW = (1 << SH) - 1, SRC = S, CB = 31 - SH - 3 };

    threadgroup float* sx; threadgroup float* sy; threadgroup float* sqx; threadgroup float* sqy;
    threadgroup int* sw; threadgroup int* su;
    int l, n;
    float gx[C], gy[C], qx[C], qy[C];  // in: X, Y of row l + 32 c and the targets; gx, gy then follow the matching
    int id[C], w[C];
    bool act[C];

    int col(int c) const { return l + 32 * c; }
    static int raw(float X, float Y, float a, float b) { return as_type<int>(fma(X, a, fma(Y, b, 12582912.f))) << SH; }
    static int cost(float X, float Y, float a, float b) { return raw(X, Y, a, b) - (int)(0x4B400000u << SH); }

    void init(threadgroup SharedPts<C>* s, int n_, int lane) {
        sx = (threadgroup float*)s->x, sy = (threadgroup float*)s->y, sqx = (threadgroup float*)s->qx, sqy = (threadgroup float*)s->qy;
        sw = (threadgroup int*)s->w, su = (threadgroup int*)s->u, l = lane, n = n_;
        EACH(c) act[c] = col(c) < n; END
    }

    // Separable potential from the optimal transport of each axis on its own: dv/dq is the X of
    // the point that 1D matching sends to q.
    void start_quantile() {
        threadgroup float* f = (threadgroup float*)sw; threadgroup float* t = (threadgroup float*)su;
        float v[C];
        EACH(c) v[c] = 0; END
        for (int ax = 0; ax < 2; ++ax) {
            threadgroup const float* g = ax ? sy : sx; threadgroup const float* q = ax ? sqy : sqx;
            int rg[C], rq[C];
            float mg[C], mq[C];
            EACH(c) rg[c] = rq[c] = 0, mg[c] = ax ? gy[c] : gx[c], mq[c] = ax ? qy[c] : qx[c]; END
            for (int i = 0; i < n; ++i) {
                const float G = g[i], Q = q[i];
                EACH(c)
                    rg[c] += (int)(G > mg[c]) | ((int)(G == mg[c]) & (int)(i < col(c)));  // descending
                    rq[c] += (int)(Q < mq[c]) | ((int)(Q == mq[c]) & (int)(i < col(c)));  // ascending
                END
            }
            EACH(c) if (act[c]) f[rg[c]] = mg[c], t[rq[c]] = mq[c]; END
            SYNC;
            float d[C];
            EACH(c) d[c] = col(c) + 1 < n ? 0.5f * (f[col(c)] + f[col(c) + 1]) * (t[col(c) + 1] - t[col(c)]) : 0.f; END
            SYNC;
            EACH(c) t[col(c)] = d[c]; END
            SYNC;
            for (int i = 0; i < n; ++i) {
                const float e = t[i];
                EACH(c) if (i < rq[c]) v[c] += e; END
            }
            SYNC;
        }
        const float ref = bcast(v[0], 0);
        EACH(c)
            const int lim = 2 << CB;
            w[c] = col(c) - (clamp(round_int(v[c] - ref), -lim, lim) << SH);
        END
    }

    void best_of(float a, float b, int wj, thread int (&best)[C]) const {
        if (wj != (int)TOP) { EACH(c) best[c] = min(best[c], cost(gx[c], gy[c], a, b) + wj); END }
    }
    void cheapest(float x, float y, int u, thread int (&mn)[C]) const {
        if (u != (int)TOP) { EACH(c) mn[c] = min(mn[c], cost(x, y, qx[c], qy[c]) - u); END }
    }

    void solve() {
        const int NONE = TOP;
        EACH(c) sx[col(c)] = gx[c], sy[col(c)] = gy[c], sqx[col(c)] = qx[c], sqy[col(c)] = qy[c]; END
        SYNC;
        start_quantile();
        EACH(c) sw[col(c)] = act[c] ? w[c] : NONE; END
        SYNC;
        int best[C], mn[C];
        EACH(c) best[c] = mn[c] = 0x7fffffff; END
        for (int j = 0; j < n; j += 4) {  // every row's best column
            const float4 A = *(threadgroup const float4*)(sqx + j), B = *(threadgroup const float4*)(sqy + j);
            const int4 V = *(threadgroup const int4*)(sw + j);
            best_of(A.x, B.x, V.x, best), best_of(A.y, B.y, V.y, best), best_of(A.z, B.z, V.z, best), best_of(A.w, B.w, V.w, best);
        }
        SYNC;
        EACH(c) su[col(c)] = act[c] ? (best[c] & ~LOW) - col(c) : NONE; END
        SYNC;
        for (int i = 0; i < n; i += 4) {  // column reduction: every column's cheapest row
            const float4 X = *(threadgroup const float4*)(sx + i), Y = *(threadgroup const float4*)(sy + i);
            const int4 U = *(threadgroup const int4*)(su + i);
            cheapest(X.x, Y.x, U.x, mn), cheapest(X.y, Y.y, U.y, mn), cheapest(X.z, Y.z, U.z, mn), cheapest(X.w, Y.w, U.w, mn);
        }
        SYNC;
        EACH(c) w[c] = col(c) - (mn[c] & ~LOW); END

        // rows claim their best column, then free columns claim their cheapest row if it is free
        bool has[C];
        uint todo[C];
        EACH(c) su[col(c)] = -1; END
        SYNC;
        EACH(c) if (act[c]) su[best[c] & (M - 1)] = col(c); END
        SYNC;
        EACH(c) has[c] = !act[c] || su[best[c] & (M - 1)] == col(c), id[c] = act[c] ? su[col(c)] : col(c); END
        SYNC;
        EACH(c) su[col(c)] = has[c] ? -2 : -1; END
        SYNC;
        EACH(c) if (id[c] < 0 && su[mn[c] & LOW] != -2) su[mn[c] & LOW] = col(c); END
        SYNC;
        EACH(c)
            if (id[c] < 0 && su[mn[c] & LOW] == col(c)) id[c] = mn[c] & LOW;
            todo[c] = ballot(su[col(c)] == -1);
        END
        SYNC;
        int r[C];
        EACH(c)
            r[c] = 0;
            if (act[c] && id[c] >= 0) gx[c] = sx[id[c]], gy[c] = sy[id[c]], w[c] += M, r[c] = w[c] + raw(gx[c], gy[c], qx[c], qy[c]);
        END
        for (int q = 0; q < C; ++q)
            for (uint m = todo[q]; m; m &= m - 1) {
                const int f = 32 * q + ctz(m);
                augment_from(f, sx[f], sy[f], r);
            }
    }

    void augment_from(int f, float fx, float fy, thread int (&r)[C]) {
        uint key[C];
        int pred[C], mn = 0x7fffffff;
        EACH(c)
            key[c] = act[c] ? cost(fx, fy, qx[c], qy[c]) + w[c] : 0x7fffffff, pred[c] = SRC;
            mn = min(mn, (int)key[c]);
        END
        const int k0 = simd_min(mn);
        uint k = k0 & LOW;
        EACH(c) key[c] = act[c] ? key[c] - (uint)(k0 & ~LOW) : ~0u; END
        while (k & M) {
            const int j = k & (M - 1), lj = k & 31, sj = j >> 5;
            const float2 g = bcast(float2(pick(gx, sj), pick(gy, sj)), lj);
            const uint h = k - bcast(pick(r, sj), lj);
            uint lo = ~0u;
            EACH(c)
                const uint mark = j == col(c) ? TOP : 0u;
                w[c] ^= mark, key[c] ^= mark;
                const uint nk = h + raw(g.x, g.y, qx[c], qy[c]) + w[c];
                const bool nearer = act[c] && nk < key[c];
                pred[c] = select(pred[c], j, nearer), key[c] = select(key[c], nk, nearer);
                lo = min(lo, key[c]);
            END
            k = simd_min(lo);
        }
        const int dist = k & ~LOW;
        int j = k & (M - 1);
        EACH(c)
            if (act[c] && (key[c] & TOP)) {
                const int up = dist - (int)(key[c] & ~TOP & ~LOW);
                w[c] = (w[c] ^ TOP) + up, r[c] += up;
            }
            if (j == col(c)) w[c] += M;
        END
        for (;;) {
            const int p = bcast(pick(pred, j >> 5), j & 31);
            float2 g = float2(fx, fy);
            int I = f;
            if (p != SRC) g = bcast(float2(pick(gx, p >> 5), pick(gy, p >> 5)), p & 31), I = bcast(pick(id, p >> 5), p & 31);
            EACH(c) if (j == col(c)) gx[c] = g.x, gy[c] = g.y, id[c] = I, r[c] = w[c] + raw(g.x, g.y, qx[c], qy[c]); END
            if (p == SRC) break;
            j = p;
        }
    }
};
