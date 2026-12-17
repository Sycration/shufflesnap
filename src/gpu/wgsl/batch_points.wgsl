// Exact assignment of n <= S points to n arbitrary 2D points on squared Euclidean cost, one problem
// per workgroup.  Same algorithm and key layout as the window solver; only the cost differs:
//     c(i, j) = round(X_i qx_j + Y_i qy_j),   (X, Y) = -scale p
// computed by two fused multiply-adds into 1.5 * 2^23, which leaves the integer in the low mantissa
// bits.  The rounding depends on i and j alone, so this is an integer cost matrix like any other
// and the solver is exact for it; each entry is within one unit of the true cost.
struct Batch { batch: u32, n: u32, one_q: u32, start: i32 }

@group(0) @binding(0) var<storage, read> pin: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> qin: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> outb: array<i32>;
@group(0) @binding(7) var<uniform> bt: Batch;

const CB: u32 = 31u - SH - 3u;  // |c| <= 2^CB, |v| <= 2^(CB + 1): distances fit with a bit to spare
const MAGIC: f32 = 12582912.0;
// KM (generated): what the bits of MAGIC contribute after the shift, 0x4B400000 << SH in 32 bits

// four to an element (a[i] is written for a[i >> 2][i & 3], a4[q] for a whole element)
var<workgroup> sx: array<vec4<f32>, S / 4>;
var<workgroup> sy: array<vec4<f32>, S / 4>;
var<workgroup> sqx: array<vec4<f32>, S / 4>;
var<workgroup> sqy: array<vec4<f32>, S / 4>;
var<workgroup> sw: array<vec4<i32>, S / 4>;
var<workgroup> su: array<vec4<i32>, S / 4>;
var<workgroup> scx: array<f32, S>;
var<workgroup> scy: array<f32, S>;
var<workgroup> scr: array<i32, S>;
var<workgroup> sid: array<i32, S>;
var<workgroup> spred: array<i32, S>;

var<private> n: i32;
var<private> gx: array<f32, C>;  // in: X, Y of row l + 32 c and the targets; gx, gy then follow the matching
var<private> gy: array<f32, C>;
var<private> qx: array<f32, C>;
var<private> qy: array<f32, C>;
var<private> id: array<i32, C>;
var<private> w: array<i32, C>;
var<private> rr: array<i32, C>;
var<private> act: array<bool, C>;

fn col(c: i32) -> i32 { return l + 32 * c; }
fn raw(x: f32, y: f32, a: f32, b: f32) -> i32 { return bitcast<i32>(fma(x, a, fma(y, b, MAGIC))) << SH; }
fn cost(x: f32, y: f32, a: f32, b: f32) -> i32 { return raw(x, y, a, b) - bitcast<i32>(KM); }

// Separable potential from the optimal transport of each axis on its own: dv/dq is the X of the
// point that 1D matching sends to q.
fn start_quantile() {
    var v: array<f32, C>;
    //EACH
    v[@c] = 0.0;
    //END
    for (var ax = 0; ax < 2; ax++) {
        var rg: array<i32, C>;
        var rq: array<i32, C>;
        var mg: array<f32, C>;
        var mq: array<f32, C>;
        //EACH
        rg[@c] = 0; rq[@c] = 0; mg[@c] = select(gx[@c], gy[@c], ax == 1); mq[@c] = select(qx[@c], qy[@c], ax == 1);
        //END
        for (var i4 = 0; i4 < n / 4; i4++) {
            let g = select(sx4[i4], sy4[i4], ax == 1);
            let q = select(sqx4[i4], sqy4[i4], ax == 1);
            let i = 4 * i4;
            //EACH
            rg[@c] += i32(g.x > mg[@c]) | (i32(g.x == mg[@c]) & i32(i < col(@c)));
            rg[@c] += i32(g.y > mg[@c]) | (i32(g.y == mg[@c]) & i32(i + 1 < col(@c)));
            rg[@c] += i32(g.z > mg[@c]) | (i32(g.z == mg[@c]) & i32(i + 2 < col(@c)));
            rg[@c] += i32(g.w > mg[@c]) | (i32(g.w == mg[@c]) & i32(i + 3 < col(@c)));
            rq[@c] += i32(q.x < mq[@c]) | (i32(q.x == mq[@c]) & i32(i < col(@c)));
            rq[@c] += i32(q.y < mq[@c]) | (i32(q.y == mq[@c]) & i32(i + 1 < col(@c)));
            rq[@c] += i32(q.z < mq[@c]) | (i32(q.z == mq[@c]) & i32(i + 2 < col(@c)));
            rq[@c] += i32(q.w < mq[@c]) | (i32(q.w == mq[@c]) & i32(i + 3 < col(@c)));
            //END
        }
        for (var i = n & ~3; i < n; i++) {
            let g = select(sx[i], sy[i], ax == 1);
            let q = select(sqx[i], sqy[i], ax == 1);
            //EACH
            rg[@c] += i32(g > mg[@c]) | (i32(g == mg[@c]) & i32(i < col(@c)));  // descending
            rq[@c] += i32(q < mq[@c]) | (i32(q == mq[@c]) & i32(i < col(@c)));  // ascending
            //END
        }
        //EACH
        if (act[@c]) { sw[rg[@c]] = bitcast<i32>(mg[@c]); su[rq[@c]] = bitcast<i32>(mq[@c]); }
        //END
        wsync();
        var d: array<f32, C>;
        //EACH
        d[@c] = 0.0;
        if (col(@c) + 1 < n) { d[@c] = 0.5 * (bitcast<f32>(sw[col(@c)]) + bitcast<f32>(sw[col(@c) + 1])) * (bitcast<f32>(su[col(@c) + 1]) - bitcast<f32>(su[col(@c)])); }
        //END
        wsync();
        //EACH
        su[col(@c)] = bitcast<i32>(d[@c]);
        //END
        wsync();
        for (var i = 0; i < n; i++) {
            let e = bitcast<f32>(su[i]);
            //EACH
            if (i < rq[@c]) { v[@c] += e; }
            //END
        }
        wsync();
    }
    let rf = bcast_f(v[0], 0);
    let lim = 2 << CB;
    //EACH
    w[@c] = col(@c) - (clamp(i32(round(v[@c] - rf)), -lim, lim) << SH);
    //END
}

fn solve() {
    //EACH
    sx[col(@c)] = gx[@c]; sy[col(@c)] = gy[@c]; sqx[col(@c)] = qx[@c]; sqy[col(@c)] = qy[@c];
    //END
    wsync();
    start_quantile();
    //EACH
    sw[col(@c)] = select(NONE, w[@c], act[@c]);
    //END
    wsync();
    var best: array<i32, C>;
    var mn: array<i32, C>;
    //EACH
    best[@c] = 0x7fffffff; mn[@c] = 0x7fffffff;
    //END
    for (var j4 = 0; j4 < n / 4; j4++) {  // every row's best column
        let a = sqx4[j4];
        let b = sqy4[j4];
        let v = sw4[j4];
        //EACH
        best[@c] = min(best[@c], min(min(cost(gx[@c], gy[@c], a.x, b.x) + v.x, cost(gx[@c], gy[@c], a.y, b.y) + v.y), min(cost(gx[@c], gy[@c], a.z, b.z) + v.z, cost(gx[@c], gy[@c], a.w, b.w) + v.w)));
        //END
    }
    for (var j = n & ~3; j < n; j++) {
        let a = sqx[j];
        let b = sqy[j];
        let v = sw[j];
        //EACH
        best[@c] = min(best[@c], cost(gx[@c], gy[@c], a, b) + v);
        //END
    }
    wsync();
    //EACH
    su[col(@c)] = select(NONE, (best[@c] & ~LOW) - col(@c), act[@c]);
    //END
    wsync();
    for (var i4 = 0; i4 < n / 4; i4++) {  // column reduction: every column's cheapest row
        let x = sx4[i4];
        let y = sy4[i4];
        let u = su4[i4];
        //EACH
        mn[@c] = min(mn[@c], min(min(cost(x.x, y.x, qx[@c], qy[@c]) - u.x, cost(x.y, y.y, qx[@c], qy[@c]) - u.y), min(cost(x.z, y.z, qx[@c], qy[@c]) - u.z, cost(x.w, y.w, qx[@c], qy[@c]) - u.w)));
        //END
    }
    for (var i = n & ~3; i < n; i++) {
        let x = sx[i];
        let y = sy[i];
        let u = su[i];
        //EACH
        mn[@c] = min(mn[@c], cost(x, y, qx[@c], qy[@c]) - u);
        //END
    }
    wsync();
    //EACH
    w[@c] = col(@c) - (mn[@c] & ~LOW);
    //END

    // rows claim their best column, then free columns claim their cheapest row if it is free
    var has: array<bool, C>;
    //EACH
    su[col(@c)] = -1;
    //END
    wsync();
    //EACH
    if (act[@c]) { su[best[@c] & (M - 1)] = col(@c); }
    //END
    wsync();
    //EACH
    has[@c] = !act[@c] || su[best[@c] & (M - 1)] == col(@c);
    id[@c] = select(col(@c), su[col(@c)], act[@c]);
    //END
    wsync();
    //EACH
    su[col(@c)] = select(-1, -2, has[@c]);
    //END
    wsync();
    //EACH
    if (id[@c] < 0 && su[mn[@c] & LOW] != -2) { su[mn[@c] & LOW] = col(@c); }
    //END
    wsync();
    var todo: array<u32, C>;
    //EACH
    if (id[@c] < 0 && su[mn[@c] & LOW] == col(@c)) { id[@c] = mn[@c] & LOW; }
    //END
    //EACH
    todo[@c] = ballot(su[col(@c)] == -1);
    //END
    wsync();
    //EACH
    rr[@c] = 0;
    if (act[@c] && id[@c] >= 0) { gx[@c] = sx[id[@c]]; gy[@c] = sy[id[@c]]; w[@c] += M; rr[@c] = w[@c] + raw(gx[@c], gy[@c], qx[@c], qy[@c]); }
    scx[col(@c)] = gx[@c]; scy[col(@c)] = gy[@c]; scr[col(@c)] = rr[@c]; sid[col(@c)] = id[@c];
    //END
    wsync();
    //EACH
    {
        var m = todo[@c];
        while (m != 0u) {
            augment_from(32 * @c + i32(countTrailingZeros(m)));
            m &= m - 1u;
        }
    }
    //END
}

fn augment_from(f: i32) {
    let fx = sx[f];
    let fy = sy[f];
    var key: array<u32, C>;
    var pred: array<i32, C>;
    var mn0 = 0x7fffffff;
    //EACH
    key[@c] = select(0x7fffffffu, u32(cost(fx, fy, qx[@c], qy[@c]) + w[@c]), act[@c]);
    pred[@c] = SRC;
    mn0 = min(mn0, i32(key[@c]));
    //END
    let k0 = rmin_i(mn0);
    var k = u32(k0 & LOW);
    //EACH
    key[@c] = select(0xffffffffu, key[@c] - u32(k0 & ~LOW), act[@c]);
    //END
    loop {
        if ((k & u32(M)) == 0u) { break; }
        let j = i32(k & u32(M - 1));
        let x = scx[j];
        let y = scy[j];
        let h = k - u32(scr[j]);
        var lo = 0xffffffffu;
        //EACH
        {
            let mark = select(0u, TOP, j == col(@c));
            w[@c] = w[@c] ^ bitcast<i32>(mark);
            key[@c] = key[@c] ^ mark;
            let v = h + u32(raw(x, y, qx[@c], qy[@c])) + u32(w[@c]);
            if (act[@c] && v < key[@c]) { pred[@c] = j; key[@c] = v; }
            lo = min(lo, key[@c]);
        }
        //END
        k = rmin_u(lo);
    }
    let dist = bitcast<i32>(k) & ~LOW;
    let j0 = i32(k & u32(M - 1));
    //EACH
    if (act[@c] && (key[@c] & TOP) != 0u) {
        let up = dist - bitcast<i32>(key[@c] & ~TOP & ~u32(LOW));
        w[@c] = (w[@c] ^ bitcast<i32>(TOP)) + up;
        rr[@c] += up;
    }
    if (j0 == col(@c)) { w[@c] += M; }
    spred[col(@c)] = pred[@c];
    //END
    wsync();
    var j = j0;
    loop {
        let p = spred[j];
        var x = fx;
        var y = fy;
        var r = f;
        if (p != SRC) {
            x = scx[p];
            y = scy[p];
            r = sid[p];
        }
        //EACH
        if (j == col(@c)) { gx[@c] = x; gy[@c] = y; id[@c] = r; rr[@c] = w[@c] + raw(x, y, qx[@c], qy[@c]); }
        //END
        if (p == SRC) { break; }
        j = p;
    }
    wsync();
    //EACH
    scx[col(@c)] = gx[@c]; scy[col(@c)] = gy[@c]; scr[col(@c)] = rr[@c]; sid[col(@c)] = id[@c];
    //END
    wsync();
}

fn ordered(f: f32) -> i32 {
    let k = bitcast<i32>(f);
    return k ^ ((k >> 31u) & 0x7fffffff);
}
fn unordered(k: i32) -> f32 { return bitcast<f32>(k ^ ((k >> 31u) & 0x7fffffff)); }

@compute @workgroup_size(32)
fn lap_points(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) li: u32) {
    l = i32(li);
    red_init();
    let g = wid.x + wid.y * nwg.x;
    if (g >= bt.batch) { return; }
    n = i32(bt.n);
    let at = g * bt.n;
    var lo = vec4<i32>(0x7fffffff);
    var hi = vec4<i32>(0x7fffffff);  // complemented
    //EACH
    act[@c] = col(@c) < n;
    gx[@c] = 0.0; gy[@c] = 0.0; qx[@c] = 0.0; qy[@c] = 0.0;
    if (act[@c]) {
        let p = pin[at + u32(col(@c))];
        let q = qin[select(at, 0u, bt.one_q != 0u) + u32(col(@c))];
        gx[@c] = p.x; gy[@c] = p.y; qx[@c] = q.x; qy[@c] = q.y;
        let o = vec4<i32>(ordered(p.x), ordered(p.y), ordered(q.x), ordered(q.y));
        lo = min(lo, o);
        hi = min(hi, ~o);
    }
    //END
    lo = rmin_i4(lo);
    hi = ~rmin_i4(hi);
    let a0 = unordered(lo.x);
    let b0 = unordered(lo.y);
    let u0 = unordered(lo.z);
    let v0 = unordered(lo.w);
    let a1 = unordered(hi.x);
    let b1 = unordered(hi.y);
    let u1 = unordered(hi.z);
    let v1 = unordered(hi.w);
    // center both sets and scale so that |c| <= 2^CB
    let pe = max(max(a1 - a0, b1 - b0), 1e-30);
    let qe = max(max(u1 - u0, v1 - v0), 1e-30);
    let ip = 1.0 / pe;  // to [-1/2, 1/2]
    let iq = 1.0 / qe;
    let top = 0.25 * ((a1 - a0) * ip * ((u1 - u0) * iq) + (b1 - b0) * ip * ((v1 - v0) * iq));
    let sc = -ip * f32((1 << CB) - 2) / max(top, 1e-12);
    let am = 0.5 * (a0 + a1);
    let bm = 0.5 * (b0 + b1);
    let um = 0.5 * (u0 + u1);
    let vm = 0.5 * (v0 + v1);
    //EACH
    if (act[@c]) { gx[@c] = (gx[@c] - am) * sc; gy[@c] = (gy[@c] - bm) * sc; qx[@c] = (qx[@c] - um) * iq; qy[@c] = (qy[@c] - vm) * iq; }
    //END
    solve();
    //EACH
    if (act[@c]) { outb[at + u32(id[@c])] = col(@c); }
    //END
}
