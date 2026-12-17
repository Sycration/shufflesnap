// Exact linear assignment of n <= W*W points to the cells of a W x W window on squared Euclidean
// cost, one problem per workgroup of 32 invocations, all state in registers.  The method is the
// one of the CUDA engine (lap_core.cuh); see there for the cost model and the key layout:
//     key = [ scanned : 1 | distance | matched : 1 | column : T ]
// Lane l holds columns l + 32 c, c < C.  Differently from the CUDA engine, the row of every column
// (its coordinates, id and r) is also kept in workgroup memory, so that a step of the shortest-path
// search reads it there instead of from another invocation's registers.

// rows (by number) and scratch, four to an element: the hot loops read them four at a time
// (a[i] is written for a[i >> 2][i & 3], a4[q] for a whole element)
var<workgroup> sx: array<vec4<i32>, S / 4>;
var<workgroup> sy: array<vec4<i32>, S / 4>;
var<workgroup> sw: array<vec4<i32>, S / 4>;
var<workgroup> su: array<vec4<i32>, S / 4>;
// the row of every column
var<workgroup> scx: array<i32, S>;
var<workgroup> scy: array<i32, S>;
var<workgroup> scr: array<i32, S>;
var<workgroup> sid: array<i32, S>;
var<workgroup> spred: array<i32, S>;

var<private> ca: array<i32, C>;    // cell of my columns: (ca, cb) in the window
var<private> cb: array<i32, C>;
var<private> gx: array<i32, C>;    // row matched to my columns; on entry the row that occupies the cell
var<private> gy: array<i32, C>;
var<private> id: array<i32, C>;
var<private> act: array<bool, C>;
var<private> z: array<i32, C>;     // extra cost of an empty cell's row: z_j = zx a^2 + zy b^2
var<private> zx: i32;
var<private> zy: i32;
var<private> w: array<i32, C>;     // tag - dual
var<private> rr: array<i32, C>;    // w_j + c(row of j, j): what a scan of column j subtracts
var<private> vst: array<i32, C>;   // stored duals for the stitched start
var<private> nx: i32;              // extent of the active cells
var<private> ny: i32;
var<private> steps: u32;
var<private> mn: array<i32, C>;    // every column's cheapest reduced cost, with the row in the low bits

fn col(c: i32) -> i32 { return l + 32 * c; }

fn lap_init() {
    nx = W;
    ny = W;
    zx = 0;
    zy = 0;
    steps = 0u;
    //EACH
    ca[@c] = col(@c) % W; cb[@c] = col(@c) / W; act[@c] = col(@c) < N; z[@c] = 0; vst[@c] = 0;
    //END
}

// Keys hold distances up to 4 (W - 1) 2^B and a bit: limit the spread of the duals.
fn safe(v: i32) -> i32 { return max(min(v, 2 << B), -((2 * W) << B)); }

// -------------------------------------------------------------- starting duals
// r(p, line) = sum_k basis[p][k] in[line * W + k], from su (from_u) or sw
fn pass_(from_u: bool, base: i32, alongx: bool) -> array<f32, C> {
    var r: array<f32, C>;
    //EACH
    {
        let cell = N == S || col(@c) < N;
        let p = select(cb[@c], ca[@c], alongx);
        let line = select(select(ca[@c], cb[@c], alongx), 0, !cell);
        let o = line * W;
        let bo = base + p * 16;
        var acc = 0.0;
        if (W % 4 == 0) {
            for (var q = 0; q < W / 4; q++) {
                let t = vec4<f32>(tab[bo + 4 * q], tab[bo + 4 * q + 1], tab[bo + 4 * q + 2], tab[bo + 4 * q + 3]);
                if (from_u) { acc += dot(bitcast<vec4<f32>>(su4[o / 4 + q]), t); } else { acc += dot(bitcast<vec4<f32>>(sw4[o / 4 + q]), t); }
            }
        } else if (from_u) {
            for (var q = 0; q < W; q++) { acc += bitcast<f32>(su[o + q]) * tab[bo + q]; }
        } else {
            for (var q = 0; q < W; q++) { acc += bitcast<f32>(sw[o + q]) * tab[bo + q]; }
        }
        r[@c] = acc;
    }
    //END
    wsync();
    return r;
}

fn put_(to_u: bool, transpose: bool, r: array<f32, C>) {
    //EACH
    if (col(@c) < N) {
        let k = select(cb[@c] * W + ca[@c], ca[@c] * W + cb[@c], transpose);
        if (to_u) { su[k] = bitcast<i32>(r[@c]); } else { sw[k] = bitcast<i32>(r[@c]); }
    }
    //END
    wsync();
}

// Least-squares potential whose gradient is the displacement field of the current assignment:
// a Poisson problem with natural boundaries, two DCTs.
fn start_poisson() {
    //EACH
    {
        var d = 0.0;
        if (ca[@c] < nx && cb[@c] < ny) {
            let j = col(@c);
            let x = f32(sx[j]);
            let y = f32(sy[j]);
            if (ca[@c] < nx - 1) { d += x + f32(sx[j + 1]); }
            if (ca[@c] > 0) { d -= x + f32(sx[j - 1]); }
            if (cb[@c] < ny - 1) { d += y + f32(sy[j + W]); }
            if (cb[@c] > 0) { d -= y + f32(sy[j - W]); }
        }
        su[col(@c)] = bitcast<i32>(d);
    }
    //END
    wsync();
    var r = pass_(true, FWD + nx * 256, true);
    put_(false, true, r);
    r = pass_(false, FWD + ny * 256, false);
    //EACH
    {
        let lam = tab[LAM + nx * 16 + ca[@c]] + tab[LAM + ny * 16 + cb[@c]];
        r[@c] = select(0.0, r[@c] * PSCALE / lam, lam > 0.0);
    }
    //END
    put_(true, false, r);
    r = pass_(true, INV + nx * 256, true);
    put_(false, true, r);
    r = pass_(false, INV + ny * 256, false);
    let rf = bcast_f(r[0], 0);  // value at the window's first cell
    //EACH
    w[@c] = col(@c) - (safe(i32(round(r[@c] - rf))) << SH);
    //END
}

// Duals carried over from earlier solves (vst, zero at each block's first cell).  The window
// splits at column bx and row by into (up to) four blocks, each with optimal duals of its own up
// to one constant: keep the difference of two blocks' constants if it is within the bounds the
// rows on their seam give, otherwise take the middle of the bounds.
const INF: i32 = 0x3fffffff;
fn start_stitch(bx: i32, by: i32) {
    //EACH
    sw[col(@c)] = vst[@c];
    //END
    wsync();
    var lo = vec4<i32>(-INF);  // x seam (top, bottom), y seam (left, right)
    var hi = vec4<i32>(INF);
    //EACH
    {
        let j = col(@c);
        if (act[@c] && ca[@c] == bx && ca[@c] > 0) {
            let dv = vst[@c] - sw[j - 1];
            let lw = (sx[j] >> SH) - dv;
            let up = (sx[j - 1] >> SH) - dv;
            if (cb[@c] >= by) { lo.y = max(lo.y, lw); hi.y = min(hi.y, up); } else { lo.x = max(lo.x, lw); hi.x = min(hi.x, up); }
        }
        if (act[@c] && cb[@c] == by && cb[@c] > 0) {
            let dv = vst[@c] - sw[j - W];
            let lw = (sy[j] >> SH) - dv;
            let up = (sy[j - W] >> SH) - dv;
            if (ca[@c] >= bx) { lo.w = max(lo.w, lw); hi.w = min(hi.w, up); } else { lo.z = max(lo.z, lw); hi.z = min(hi.z, up); }
        }
    }
    //END
    lo = rmax_i4(lo);
    hi = rmin_i4(hi);
    let known = lo > vec4<i32>(-INF);
    let inside = (lo <= vec4<i32>(0)) & (hi >= vec4<i32>(0));
    let t = select((lo >> vec4<u32>(1u)) + (hi >> vec4<u32>(1u)), vec4<i32>(0), !known | inside);
    // constants of blocks 10, 01, 11 relative to 00; the cycle's mismatch is split evenly
    let mis = select(0, (t.x + t.w - t.y - t.z) >> 2u, all(known));
    let k10 = t.x - mis;
    let k01 = t.z + mis;
    let k11 = k10 + t.w - mis;
    //EACH
    {
        let right = ca[@c] >= bx;
        let down = cb[@c] >= by;
        w[@c] = col(@c) - (safe(vst[@c] + select(select(0, k01, down), select(k10, k11, down), right)) << SH);
    }
    //END
    wsync();
}
