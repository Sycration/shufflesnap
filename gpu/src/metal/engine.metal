// ShuffleSnap's kernels for Metal.  The method is described in ../engine.cu; differences:
//   - one launch per tiling (Metal has no acquire/release memory operations for the dataflow mode),
//     each window a threadgroup of one SIMD-group
//   - no 64-bit floats on the GPU: the host converts the points to fixed point and adds up the cost,
//     in the memory it shares with the GPU
constant constexpr int EMPTY = -1, MASKED = -2, FAR = 0x7fffffff;

// window t -> first lattice coordinate and number of positions
inline int2 axis(constant Axis& x, int t) {
    int a, k, len;
    if (t < x.r * x.n1) a = t / x.n1, k = t % x.n1, len = x.q + 1;
    else t -= x.r * x.n1, a = x.r + t / x.n2, k = t % x.n2, len = x.q;
    const int lo = k * x.w - x.shift, i0 = max(lo, 0), i1 = min(lo + x.w, len);
    return int2(a + i0 * x.s, i1 - i0);
}

inline long sum64(long v) {
    const uint a = simd_sum((uint)(v & 0x3ffffff)), b = simd_sum((uint)((v >> 26) & 0x3ffffff));
    return (long)a + ((long)b << 26) + ((long)simd_sum((int)(v >> 52)) << 52);
}

struct Dev { device int2* xy; device int* id; device float* v; device int* stamp; };

template <int W> struct Cells {
    enum : int { C = Dim<W>::C };
    int at[C]; bool in[C];
    int id[C]; int2 xy[C]; float v[C];
};

// Solve the window at lattice position p0 with n positions.  Returns points moved.
template <int W, bool GEN>
int window(Dev d, constant Phase& ph, threadgroup Shared<W>* s, constant Tables* tab, thread const Cells<W>& g, int2 p0, int2 n, int lane, thread uint& steps) {
    typedef Dim<W> D;
    enum : int { C = D::C };
    const int x0 = p0.x, y0 = p0.y, nx = n.x, ny = n.y;
    // blocks of stored duals meet at 0 and W / 2 (mod W): local index of the inner boundary
    const int ix = (x0 / ph.x.s) % W, iy = (y0 / ph.y.s) % W, h = W / 2;
    const int cx = ix < h ? h - ix : W - ix, cy = iy < h ? h - iy : W - iy;
    Lap<W, GEN> L;
    L.init(s, tab, lane);
    int px[C], py[C];
    int kind[C];  // 1 point, 0 empty cell, 2 not a cell
    int2 lo = FAR, hi = -FAR;
    EACH(c)
        kind[c] = !GEN || g.id[c] >= 0 ? 1 : g.id[c] == EMPTY ? 0 : 2;
        px[c] = py[c] = FAR;
        if (g.in[c] && kind[c] == 1) px[c] = g.xy[c].x, py[c] = g.xy[c].y, lo = min(lo, g.xy[c]), hi = max(hi, g.xy[c]);
    END
    lo = simd_min(lo), hi = simd_max(hi);
    const int ox = (int)(x0 * ph.c2x), oy = (int)(y0 * ph.c2y);  // window origin as a point
    bool holes = false, empties = false;
    if (GEN) {
        int cells = 0, pts = 0;
        EACH(c)
            L.act[c] = kind[c] != 2;
            cells += popcount(ballot(L.act[c])), pts += popcount(ballot(kind[c] == 1));
            holes = simd_any(g.in[c] && kind[c] == 2) || holes;
        END
        if (cells < 2 || pts == 0) return 0;
        empties = pts < cells;
        if (empties) {  // empty cells act as points spread over the window
            lo = min(lo, int2(ox, oy));
            hi = max(hi, int2((int)(ox + (long)(nx - 1) * ph.x.s * ph.c2x), (int)(oy + (long)(ny - 1) * ph.y.s * ph.c2y)));
        }
        L.nx = nx, L.ny = ny;
    }
    const float sx = ph.x.s, sy = ph.y.s;
    const float sc = D::Bmax / max(max((float)(uint)(hi.x - lo.x) * sx, (float)(uint)(hi.y - lo.y) * sy), 1.f);
    const float fx = sx * sc, fy = sy * sc;
#define QUANT(v, lo, f) (-(min(round_int((float)(uint)((v) - (lo)) * (f)), (int)D::Bmax) << D::SH))
    EACH(c) L.gx[c] = QUANT(px[c], lo.x, fx), L.gy[c] = QUANT(py[c], lo.y, fy); END
    if (GEN) {
        if (empties) {
            L.zx = -(round_int(0.5f * sx * fx * (float)ph.c2x) << D::SH), L.zy = -(round_int(0.5f * sy * fy * (float)ph.c2y) << D::SH);
            EACH(c)
                L.z[c] = L.zx * L.a[c] * L.a[c] + L.zy * L.b[c] * L.b[c];
                if (kind[c] == 0) L.gx[c] = QUANT(ox, lo.x, fx), L.gy[c] = QUANT(oy, lo.y, fy) | 1;
            END
        }
        EACH(c) if (kind[c] == 2) L.gx[c] = L.gy[c] = 0; END
        if (holes) {  // only for the starting potential: holes move with the window's mean
            float3 m = 0;
            EACH(c) if (kind[c] == 1) m += float3(L.gx[c], L.gy[c], 1); END
            m = simd_sum(m);
            EACH(c) if (kind[c] == 2) L.gx[c] = round_int(m.x / m.z), L.gy[c] = round_int(m.y / m.z) & ~1; END
        }
    }
    // Stored duals are those of the cost |p - q|^2 / 2, see ../engine.cu
    const float ux = sx * (float)(ox - lo.x), uy = sy * (float)(oy - lo.y);
    const float qx = 0.5f * sx * sx * (float)ph.c2x, qy = 0.5f * sy * sy * (float)ph.c2y;
    float base[C];
    int v[C];
    EACH(c) base[c] = fma((float)L.b[c], fma(qy, (float)L.b[c], uy), (float)L.a[c] * fma(qx, (float)L.a[c], ux)), v[c] = 0; END
    int start = ph.start;
    if (start == STITCH && holes) start = POISSON;
    if (start == STITCH) {
        // each block relative to its own first cell: blocks differ by large arbitrary constants
        threadgroup float* f = (threadgroup float*)s->w;
        EACH(c) f[L.col(c)] = L.act[c] ? g.v[c] - base[c] : 0.f; END
        SYNC;
        EACH(c)
            const float ref = f[(L.b[c] >= cy ? cy * W : 0) + (L.a[c] >= cx ? cx : 0)];
            v[c] = L.act[c] ? clamp(round_int((f[L.col(c)] - ref) * sc), -(1 << 26), 1 << 26) : 0;
        END
        SYNC;
    }
    L.solve(start, v, cx, cy);
    if (ph.keep) {
        const float inv = 1.f / sc;
        EACH(c) if (L.act[c]) d.v[g.at[c]] = fma((float)(-(L.w[c] >> D::SH)), inv, base[c]); END
    }
    if (COUNT) steps += L.steps;

    bool moved[C], any = false;
    EACH(c) moved[c] = L.act[c] && L.id[c] != L.col(c), any = any || moved[c]; END
    if (!simd_any(any)) return 0;

    // exact gain in fixed point, from the unquantized coordinates
    EACH(c) L.sx[L.col(c)] = px[c], L.sy[L.col(c)] = py[c], L.su[L.col(c)] = g.id[c]; END
    SYNC;
    long gain = 0;
    EACH(c)
        if (moved[c]) {
            const int i = L.id[c], da = L.a[c] - i % W, db = L.b[c] - i / W;
            const int X = L.sx[i], Y = L.sy[i];
            if (!GEN || X != FAR) {
                gain += 2 * ((long)(uint)(X - lo.x) * (da * ph.x.s) + (long)(uint)(Y - lo.y) * (db * ph.y.s));
                px[c] = X, py[c] = Y;
            } else {  // empty cell: cost 0 wherever it goes; relative to |q|^2 for points
                const long ca = (long)L.a[c] * ph.x.s, cb = (long)L.b[c] * ph.y.s, ia = (long)(i % W) * ph.x.s, ib = (long)(i / W) * ph.y.s;
                gain += 2 * ((long)(ox - lo.x) * (ca - ia) + (long)(oy - lo.y) * (cb - ib)) + (ca * ca - ia * ia) * ph.c2x + (cb * cb - ib * ib) * ph.c2y;
                px[c] = FAR;
            }
        }
    END
    if (sum64(gain) <= 0) return 0;

    int nmoved = 0;
    EACH(c)
        if (moved[c]) {
            const int o = L.su[L.id[c]];
            d.id[g.at[c]] = o;
            if (o >= 0) d.xy[g.at[c]] = int2(px[c], py[c]), ++nmoved;
            if (ph.track) {  // stamp the half-window blocks that changed (stride 1 only)
                const int X = x0 + L.a[c], Y = y0 + L.b[c];
                d.stamp[(2 * (Y / W) + (Y % W >= h)) * (2 * (ph.W / W) + 2) + 2 * (X / W) + (X % W >= h)] = ph.index;
            }
        }
    END
    return simd_sum(nmoved);
}

enum { C_COUNT, C_MOVED, C_SOLVED, C_IMPROVED, C_STEPS, C_ARGS, C_SIZE = 8 };
#define ADD(field, x) atomic_fetch_add_explicit(&ctr[ph.index * C_SIZE + field], (uint)(x), memory_order_relaxed)

// One window per threadgroup: handing several to each was no faster at any size on an M4 Max.
template <int W>
kernel void solve_phase(device int2* xy [[buffer(0)]], device int* id [[buffer(1)]], device float* dual [[buffer(2)]], device int* stamp [[buffer(3)]],
                        device const int* list [[buffer(4)]], device atomic_uint* ctr [[buffer(5)]], constant Tables* tab [[buffer(6)]], constant Phase& ph [[buffer(7)]],
                        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    enum : int { C = Dim<W>::C };
    threadgroup Shared<W> sm;
    Dev d = {xy, id, dual, stamp};
    int t = ph.first + group;
    if (ph.listed) {
        if (t >= (int)atomic_load_explicit(&ctr[ph.index * C_SIZE + C_COUNT], memory_order_relaxed)) return;
        t = list[t];
    }
    const int2 X = axis(ph.x, t % ph.x.count), Y = axis(ph.y, t / ph.x.count);
    const int2 p0 = int2(X.x, Y.x), n = int2(X.y, Y.y);
    if (n.x <= 0 || n.y <= 0) return;
    Cells<W> g;
    bool full = n.x == W && n.y == W;
    EACH(c)
        const int j = lane + 32 * c, a = j % W, b = j / W;
        g.in[c] = j < W * W && a < n.x && b < n.y;
        g.at[c] = g.in[c] ? (p0.y + b * ph.y.s) * ph.W + p0.x + a * ph.x.s : 0;
        g.id[c] = MASKED, g.xy[c] = 0, g.v[c] = 0;
        if (g.in[c]) g.id[c] = id[g.at[c]], g.xy[c] = xy[g.at[c]], g.v[c] = dual[g.at[c]];
        full = full && (!g.in[c] || g.id[c] >= 0);
    END
    uint steps = 0;
    int m = 0;
    if (simd_all(full)) m = window<W, false>(d, ph, &sm, tab, g, p0, n, lane, steps);
    else m = window<W, true>(d, ph, &sm, tab, g, p0, n, lane, steps);
    if (lane == 0) {
        ADD(C_SOLVED, 1);
        if (m) ADD(C_MOVED, m), ADD(C_IMPROVED, 1);
        if (COUNT) ADD(C_STEPS, steps);
    }
}
#define PHASE(W) template [[host_name("phase_" #W)]] kernel void solve_phase<W>(device int2*, device int*, device float*, device int*, device const int*, device atomic_uint*, constant Tables*, constant Phase&, uint, uint);
PHASE(5) PHASE(8) PHASE(12) PHASE(16)

// List the windows with a block that changed since their tiling was last visited.
kernel void list_dirty(device const int* stamp [[buffer(3)]], device int* list [[buffer(4)]], device atomic_uint* ctr [[buffer(5)]], constant Phase& ph [[buffer(7)]],
                       uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int W = ph.x.w, h = W / 2, bw = 2 * (ph.W / W) + 2;
    const int2 X = axis(ph.x, t % ph.x.count), Y = axis(ph.y, t / ph.x.count);
    bool dirty = false;
    if (X.y > 0 && Y.y > 0) {
        const int4 p = int4(X.x, X.x + X.y - 1, Y.x, Y.x + Y.y - 1), b = 2 * (p / W) + int4(p % W >= h);
        dirty = max(max(stamp[b.z * bw + b.x], stamp[b.z * bw + b.y]), max(stamp[b.w * bw + b.x], stamp[b.w * bw + b.y])) > ph.since;
    }
    const uint m = ballot(dirty);
    if (!m) return;
    uint base = 0;
    if (simd_is_first()) base = ADD(C_COUNT, popcount(m));
    base = simd_broadcast_first(base);
    if (dirty) list[base + popcount(m & ((1u << lane) - 1))] = t;
}
kernel void list_args(device Counters* ctr [[buffer(5)]], constant Phase& ph [[buffer(7)]]) {
    device Counters& c = ctr[ph.index];
    c.args[0] = c.count, c.args[1] = c.args[2] = 1;
}

// ------------------------------------------------------------------ setup
inline uint permute(constant Perm& p, uint x) {
    do {
        uint a = x >> p.half_, b = x & p.mask;
        for (int r = 0; r < 6; ++r) {
            uint f = (b ^ p.key[r]) * 0xcc9e2d51u;
            f = (f ^ (f >> 15)) * 0x85ebca6bu, f ^= f >> 13;
            const uint t = a ^ (f & p.mask);
            a = b, b = t;
        }
        x = a << p.half_ | b;
    } while (x >= p.n);
    return x;
}
// rank[q]: id of lattice position q among the usable cells, or -1 (read only if masked)
kernel void place_random(device int2* xy [[buffer(0)]], device int* id [[buffer(1)]], device const int2* P [[buffer(2)]], device const int* rank [[buffer(3)]], constant Setup& u [[buffer(7)]],
                         uint q [[thread_position_in_grid]]) {
    const int c = u.masked ? rank[q] : (int)q;
    if (c < 0) { id[q] = MASKED; return; }
    const uint i = permute(u.perm, c);
    if (i >= u.N) { id[q] = EMPTY; return; }
    id[q] = i, xy[q] = P[i];
}

// ------------------------------------------------------------------ batches of small assignments
template <int W>
kernel void lap_grid(device const float2* P [[buffer(0)]], device int* out [[buffer(2)]], constant Tables* tab [[buffer(6)]], constant Batch& u [[buffer(7)]],
                     uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    typedef Dim<W> D;
    enum : int { C = D::C };
    threadgroup Shared<W> sm;
    const ulong at = (ulong)(u.first + group) * D::N;
    Lap<W, false> L;
    L.init(&sm, tab, lane);
    float2 p[C], lo = INFINITY, hi = -INFINITY;
    int none[C];
    EACH(c)
        p[c] = 0, none[c] = 0;
        if (L.act[c]) p[c] = P[at + L.col(c)], lo = min(lo, p[c]), hi = max(hi, p[c]);
    END
    lo = simd_min(lo), hi = simd_max(hi);
    const float sc = D::Bmax / max(max(hi.x - lo.x, hi.y - lo.y), 1e-30f);
    EACH(c)
        L.gx[c] = L.act[c] ? -(min(round_int((p[c].x - lo.x) * sc), (int)D::Bmax) << D::SH) : 0;
        L.gy[c] = L.act[c] ? -(min(round_int((p[c].y - lo.y) * sc), (int)D::Bmax) << D::SH) : 0;
    END
    L.solve(u.start, none, 0, 0);
    EACH(c) if (L.act[c]) out[at + L.id[c]] = L.col(c); END
}
#define GRID(W) template [[host_name("grid_" #W)]] kernel void lap_grid<W>(device const float2*, device int*, constant Tables*, constant Batch&, uint, uint);
GRID(5) GRID(8) GRID(12) GRID(16)

template <int C_>
kernel void lap_points(device const float2* P [[buffer(0)]], device const float2* Q [[buffer(1)]], device int* out [[buffer(2)]], constant Batch& u [[buffer(7)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    enum : int { C = C_ };
    threadgroup SharedPts<C> sm;
    const ulong at = (ulong)(u.first + group) * u.n;
    LapPts<C> L;
    L.init(&sm, u.n, lane);
    float4 lo = INFINITY, hi = -INFINITY;
    EACH(c)
        L.gx[c] = L.gy[c] = L.qx[c] = L.qy[c] = 0;
        if (L.act[c]) {
            const float4 e = float4(P[at + L.col(c)], Q[(u.one_q ? 0 : at) + L.col(c)]);
            L.gx[c] = e.x, L.gy[c] = e.y, L.qx[c] = e.z, L.qy[c] = e.w, lo = min(lo, e), hi = max(hi, e);
        }
    END
    lo = simd_min(lo), hi = simd_max(hi);
    // center both sets and scale so that |c| <= 2^CB
    const float4 ext = hi - lo, mid = 0.5f * (lo + hi);
    const float ip = 1.f / max(max(ext.x, ext.y), 1e-30f), iq = 1.f / max(max(ext.z, ext.w), 1e-30f);  // to [-1/2, 1/2]
    const float top = 0.25f * (ext.x * ip * (ext.z * iq) + ext.y * ip * (ext.w * iq));
    const float sc = -ip * ((1 << LapPts<C>::CB) - 2) / max(top, 1e-12f);
    EACH(c)
        if (L.act[c]) L.gx[c] = (L.gx[c] - mid.x) * sc, L.gy[c] = (L.gy[c] - mid.y) * sc, L.qx[c] = (L.qx[c] - mid.z) * iq, L.qy[c] = (L.qy[c] - mid.w) * iq;
    END
    L.solve();
    EACH(c) if (L.act[c]) out[at + L.id[c]] = L.col(c); END
}
#define POINTS(C) template [[host_name("points_" #C)]] kernel void lap_points<C>(device const float2*, device const float2*, device int*, constant Batch&, uint, uint);
POINTS(1) POINTS(2) POINTS(4) POINTS(8)
