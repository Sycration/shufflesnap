// ShuffleSnap on the GPU: one dispatch per tiling, one window per workgroup.  The method is the
// one of the CUDA engine (engine.cu).  Storage is per lattice position, in row-major order:
//   xyb[q]  fixed-point coordinates of the point in cell q (times the cell pitch)
//   idb[q]  index of that point, EMPTY, or MASKED
// The gain of any exchange is an exact 64-bit integer, so the total cost strictly decreases with
// every accepted window and the result does not depend on the order in which workgroups run.

struct Phase {
    xs: i32, xshift: i32, xw: i32, xr: i32, xq: i32, xn1: i32, xn2: i32, xcount: i32,
    ys: i32, yshift: i32, yw: i32, yr: i32, yq: i32, yn1: i32, yn2: i32, ycount: i32,
    lw: i32, lh: i32, index: i32, start: i32, keep: i32, listed: i32, track: i32, since: i32,
    c2x: i32, c2y: i32, total: i32, pad: i32,
}

@group(0) @binding(0) var<storage, read_write> xyb: array<vec2<i32>>;
@group(0) @binding(1) var<storage, read_write> idb: array<i32>;
@group(0) @binding(2) var<storage, read_write> dual: array<f32>;
@group(0) @binding(3) var<storage, read_write> stamp: array<i32>;
@group(0) @binding(4) var<storage, read> list: array<i32>;
@group(0) @binding(5) var<storage, read_write> ctr: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> tab: array<f32>;
@group(0) @binding(7) var<uniform> ph: Phase;

const EMPTY: i32 = -1;
const MASKED: i32 = -2;
const FAR: i32 = 0x7fffffff;
const C_COUNT: i32 = 0;
const C_MOVED: i32 = 1;
const C_SOLVED: i32 = 2;
const C_IMPROVED: i32 = 3;
const C_STEPS: i32 = 4;

// what a window reads: the cells' positions, occupants, points and duals
var<private> cat: array<i32, C>;
var<private> cin: array<bool, C>;
var<private> cid: array<i32, C>;
var<private> cxy: array<vec2<i32>, C>;
var<private> cv: array<f32, C>;

fn quant(v: i32, lo: i32, f: f32) -> i32 { return -(min(i32(round(f32(u32(v - lo)) * f)), BMAX) << SH); }

// 64-bit integers as (low, high) words, two's complement
fn i64(x: i32) -> vec2<u32> { return vec2<u32>(bitcast<u32>(x), select(0u, 0xffffffffu, x < 0)); }
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + u32(lo < a.x));
}
fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return add64(a, add64(~b, vec2<u32>(1u, 0u))); }
fn mulw(a: u32, b: u32) -> vec2<u32> {  // full product of two words
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((p00 & 0xffffu) | (mid << 16u), a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {  // low 64 bits of the product
    var p = mulw(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return p;
}
// sum over the 32 invocations, in pieces of 26, 26 and 12 bits that cannot overflow
fn rsum64(v: vec2<u32>) -> vec2<u32> {
    let s = radd_u4(vec4<u32>(v.x & 0x3ffffffu, ((v.x >> 26u) | (v.y << 6u)) & 0x3ffffffu, bitcast<u32>(bitcast<i32>(v.y) >> 20u), 0u));
    return add64(add64(vec2<u32>(s.x, 0u), vec2<u32>(s.y << 26u, s.y >> 6u)), vec2<u32>(0u, s.z << 20u));
}

// window t of an axis -> first lattice coordinate and number of positions.  Residues a < r have
// q + 1 positions and n1 windows, the others q and n2.
fn axis_get(s: i32, shift: i32, wd: i32, r: i32, q: i32, n1: i32, n2: i32, t0: i32) -> vec2<i32> {
    var t = t0;
    var a: i32;
    var k: i32;
    var len: i32;
    if (t < r * n1) {
        a = t / n1;
        k = t % n1;
        len = q + 1;
    } else {
        t -= r * n1;
        a = r + t / n2;
        k = t % n2;
        len = q;
    }
    let lo = k * wd - shift;
    let i0 = max(lo, 0);
    let i1 = min(lo + wd, len);
    return vec2<i32>(a + i0 * s, i1 - i0);
}

@compute @workgroup_size(32)
fn solve_phase(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
               @builtin(local_invocation_index) li: u32) {
    l = i32(li);
    red_init();
    var t = i32(wid.x + wid.y * nwg.x);
    if (ph.listed != 0) {
        if (t >= i32(atomicLoad(&ctr[ph.index * 8 + C_COUNT]))) { return; }
        t = list[t];
    } else if (t >= ph.total) {
        return;
    }
    let ax = axis_get(ph.xs, ph.xshift, ph.xw, ph.xr, ph.xq, ph.xn1, ph.xn2, t % ph.xcount);
    let ay = axis_get(ph.ys, ph.yshift, ph.yw, ph.yr, ph.yq, ph.yn1, ph.yn2, t / ph.xcount);
    if (ax.y <= 0 || ay.y <= 0) { return; }
    let x0 = ax.x;
    let y0 = ay.x;
    // blocks of stored duals meet at 0 and W / 2 (mod W): local index of the inner boundary
    let ix = (x0 / ph.xs) % W;
    let iy = (y0 / ph.ys) % W;
    let h = W / 2;
    let cx = select(W - ix, h - ix, ix < h);
    let cy = select(W - iy, h - iy, iy < h);
    var full = ax.y == W && ay.y == W;
    //EACH
    {
        let j = col(@c);
        let a = j % W;
        let b = j / W;
        cin[@c] = j < N && a < ax.y && b < ay.y;
        cat[@c] = select(0, (y0 + b * ph.ys) * ph.lw + x0 + a * ph.xs, cin[@c]);
        cid[@c] = MASKED; cxy[@c] = vec2<i32>(0); cv[@c] = 0.0;
        if (cin[@c]) { cid[@c] = idb[cat[@c]]; cxy[@c] = xyb[cat[@c]]; cv[@c] = dual[cat[@c]]; }
        full = full && (!cin[@c] || cid[@c] >= 0);
    }
    //END
    var m = 0;
    if (all_(full)) {
        m = window_f(x0, y0, ax.y, ay.y, cx, cy);
    } else {
        m = window_g(x0, y0, ax.y, ay.y, cx, cy);
    }
    if (l == 0) {
        let b = ph.index * 8;
        atomicAdd(&ctr[b + C_SOLVED], 1u);
        if (m != 0) {
            atomicAdd(&ctr[b + C_MOVED], u32(m));
            atomicAdd(&ctr[b + C_IMPROVED], 1u);
        }
        if (COUNT) { atomicAdd(&ctr[b + C_STEPS], steps); }
    }
}
