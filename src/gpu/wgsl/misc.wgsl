// Small kernels around the window solves: the random start and the list of windows to solve again.

struct Phase {
    xs: i32, xshift: i32, xw: i32, xr: i32, xq: i32, xn1: i32, xn2: i32, xcount: i32,
    ys: i32, yshift: i32, yw: i32, yr: i32, yq: i32, yn1: i32, yn2: i32, ycount: i32,
    lw: i32, lh: i32, index: i32, start: i32, keep: i32, listed: i32, track: i32, since: i32,
    c2x: i32, c2y: i32, total: i32, pad: i32,
}

// Seeded bijection of [0, n): a 6-round Feistel network on the next even power of two, iterated
// until it lands inside (cycle walking).
struct Setup {
    n: u32, hbits: u32, mask: u32, points: u32,
    cells: u32, masked: u32, pad0: u32, pad1: u32,
    key: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<storage, read_write> xyb: array<vec2<i32>>;
@group(0) @binding(1) var<storage, read_write> idb: array<i32>;
@group(0) @binding(2) var<storage, read> pts: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read> rank: array<i32>;
@group(0) @binding(4) var<storage, read> stamp: array<i32>;
@group(0) @binding(5) var<storage, read_write> list: array<i32>;
@group(0) @binding(6) var<storage, read_write> ctr: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> args: array<u32>;
@group(0) @binding(8) var<uniform> ph: Phase;
@group(0) @binding(9) var<uniform> su: Setup;
@group(0) @binding(10) var<storage, read_write> pos: array<u32>;

const EMPTY: i32 = -1;
const MASKED: i32 = -2;

fn permute(x0: u32) -> u32 {
    var x = x0;
    loop {
        var a = x >> su.hbits;
        var b = x & su.mask;
        for (var r = 0u; r < 6u; r++) {
            var f = (b ^ su.key[r / 4u][r % 4u]) * 0xcc9e2d51u;
            f = (f ^ (f >> 15u)) * 0x85ebca6bu;
            f ^= f >> 13u;
            let t = a ^ (f & su.mask);
            a = b;
            b = t;
        }
        x = (a << su.hbits) | b;
        if (x < su.n) { break; }
    }
    return x;
}

// rank[q]: id of lattice position q among the usable cells, or -1 (read only if masked)
@compute @workgroup_size(256)
fn place_random(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
                @builtin(local_invocation_index) li: u32) {
    let q = (wid.x + wid.y * nwg.x) * 256u + li;
    if (q >= su.cells) { return; }
    let c = select(i32(q), rank[q], su.masked != 0u);
    if (c < 0) {
        idb[q] = MASKED;
        return;
    }
    let i = permute(u32(c));
    if (i >= su.points) {
        idb[q] = EMPTY;
        return;
    }
    idb[q] = i32(i);
    xyb[q] = pts[i];
}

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

// List the windows with a half-window block that changed since their tiling was last visited.
@compute @workgroup_size(64)
fn list_dirty(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) li: u32) {
    let t = i32((wid.x + wid.y * nwg.x) * 64u + li);
    if (t >= ph.total) { return; }
    let ax = axis_get(ph.xs, ph.xshift, ph.xw, ph.xr, ph.xq, ph.xn1, ph.xn2, t % ph.xcount);
    let ay = axis_get(ph.ys, ph.yshift, ph.yw, ph.yr, ph.yq, ph.yn1, ph.yn2, t / ph.xcount);
    if (ax.y <= 0 || ay.y <= 0) { return; }
    let w = ph.xw;
    let h = w / 2;
    let bw = 2 * (ph.lw / w) + 2;
    let p = vec4<i32>(ax.x, ax.x + ax.y - 1, ay.x, ay.x + ay.y - 1);
    let b = 2 * (p / w) + vec4<i32>(p % w >= vec4<i32>(h));
    let d = max(max(stamp[b.z * bw + b.x], stamp[b.z * bw + b.y]), max(stamp[b.w * bw + b.x], stamp[b.w * bw + b.y]));
    if (d > ph.since) {
        let k = atomicAdd(&ctr[ph.index * 8], 1u);
        list[k] = t;
    }
}

// Workgroups for the solves of the listed windows (indirect dispatch).
@compute @workgroup_size(1)
fn list_args() {
    let n = atomicLoad(&ctr[ph.index * 8]);
    let a = u32(ph.index) * 3u;
    args[a] = min(n, 65535u);
    args[a + 1u] = (n + 65534u) / 65535u;
    args[a + 2u] = 1u;
}

// The lattice position of every point (the inverse of idb), so that the points are read in order on the host.
@compute @workgroup_size(256)
fn invert(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_index) li: u32) {
    let q = (wid.x + wid.y * nwg.x) * 256u + li;
    if (q >= su.cells) { return; }
    let i = idb[q];
    if (i >= 0) { pos[i] = q; }
}
