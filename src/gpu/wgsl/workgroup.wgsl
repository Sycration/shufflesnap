// Operations over the 32 invocations that solve one problem, through workgroup memory, for GPUs
// without suitable subgroups.  Every operation is reached by all 32 invocations in the same order.
//
// Minima and sums are atomic operations on one of three slots, used in turn.  Invocation 0 resets
// the next slot while the current one fills: that slot was last read before the barrier of the
// previous operation of the same kind, and it is next written after the barrier of this one.
var<private> l: i32;  // lane: number of the invocation, 0 to 31

var<workgroup> red_m: array<atomic<u32>, 12>;
var<workgroup> red_a: array<atomic<u32>, 12>;
var<workgroup> red_b: array<u32, 2>;
var<workgroup> red_f: array<vec4<f32>, 64>;
var<private> rs_m: u32;
var<private> rs_a: u32;
var<private> rs_b: u32;
var<private> rs_f: u32;

fn wsync() { workgroupBarrier(); }

fn red_init() {
    rs_m = 0u;
    rs_a = 0u;
    rs_b = 0u;
    rs_f = 0u;
    if (l < 12) {
        atomicStore(&red_m[l], 0xffffffffu);
        atomicStore(&red_a[l], 0u);
    }
    workgroupBarrier();
}

fn rmin_u4(x: vec4<u32>) -> vec4<u32> {
    let s = (rs_m % 3u) * 4u;
    let n = ((rs_m + 1u) % 3u) * 4u;
    rs_m += 1u;
    if (l < 4) { atomicStore(&red_m[n + u32(l)], 0xffffffffu); }
    atomicMin(&red_m[s], x.x);
    atomicMin(&red_m[s + 1u], x.y);
    atomicMin(&red_m[s + 2u], x.z);
    atomicMin(&red_m[s + 3u], x.w);
    workgroupBarrier();
    return vec4<u32>(atomicLoad(&red_m[s]), atomicLoad(&red_m[s + 1u]), atomicLoad(&red_m[s + 2u]), atomicLoad(&red_m[s + 3u]));
}

fn rmin_u(x: u32) -> u32 {
    let s = (rs_m % 3u) * 4u;
    let n = ((rs_m + 1u) % 3u) * 4u;
    rs_m += 1u;
    if (l < 4) { atomicStore(&red_m[n + u32(l)], 0xffffffffu); }
    atomicMin(&red_m[s], x);
    workgroupBarrier();
    return atomicLoad(&red_m[s]);
}

fn radd_u4(x: vec4<u32>) -> vec4<u32> {
    let s = (rs_a % 3u) * 4u;
    let n = ((rs_a + 1u) % 3u) * 4u;
    rs_a += 1u;
    if (l < 4) { atomicStore(&red_a[n + u32(l)], 0u); }
    atomicAdd(&red_a[s], x.x);
    atomicAdd(&red_a[s + 1u], x.y);
    atomicAdd(&red_a[s + 2u], x.z);
    atomicAdd(&red_a[s + 3u], x.w);
    workgroupBarrier();
    return vec4<u32>(atomicLoad(&red_a[s]), atomicLoad(&red_a[s + 1u]), atomicLoad(&red_a[s + 2u]), atomicLoad(&red_a[s + 3u]));
}

fn radd_u(x: u32) -> u32 {
    let s = (rs_a % 3u) * 4u;
    let n = ((rs_a + 1u) % 3u) * 4u;
    rs_a += 1u;
    if (l < 4) { atomicStore(&red_a[n + u32(l)], 0u); }
    atomicAdd(&red_a[s], x);
    workgroupBarrier();
    return atomicLoad(&red_a[s]);
}

// signed order <-> unsigned order
fn sgn(x: i32) -> u32 { return bitcast<u32>(x) ^ 0x80000000u; }
fn usg(x: u32) -> i32 { return bitcast<i32>(x ^ 0x80000000u); }

fn rmin_i(x: i32) -> i32 { return usg(rmin_u(sgn(x))); }
fn rmax_i(x: i32) -> i32 { return ~rmin_i(~x); }
fn rmin_i4(x: vec4<i32>) -> vec4<i32> {
    let m = rmin_u4(vec4<u32>(sgn(x.x), sgn(x.y), sgn(x.z), sgn(x.w)));
    return vec4<i32>(usg(m.x), usg(m.y), usg(m.z), usg(m.w));
}
fn rmax_i4(x: vec4<i32>) -> vec4<i32> { return ~rmin_i4(~x); }
fn radd_i(x: i32) -> i32 { return bitcast<i32>(radd_u(bitcast<u32>(x))); }
fn radd_i4(x: vec4<i32>) -> vec4<i32> { return bitcast<vec4<i32>>(radd_u4(bitcast<vec4<u32>>(x))); }
fn ballot(b: bool) -> u32 { return radd_u(select(0u, 1u << u32(l), b)); }
fn all_(b: bool) -> bool { return rmin_u(u32(b)) == 1u; }
fn any_(b: bool) -> bool { return radd_u(u32(b)) != 0u; }

// Two slots in turn suffice when only one invocation writes.
fn bcast_f(x: f32, src: i32) -> f32 {
    let s = rs_b & 1u;
    rs_b += 1u;
    if (l == src) { red_b[s] = bitcast<u32>(x); }
    workgroupBarrier();
    return bitcast<f32>(red_b[s]);
}

// Floating-point sums in a fixed order: the same on every run.
fn radd_f4(x: vec4<f32>) -> vec4<f32> {
    let s = (rs_f & 1u) * 32u;
    rs_f += 1u;
    red_f[s + u32(l)] = x;
    workgroupBarrier();
    var t = vec4<f32>(0.0);
    for (var i = 0u; i < 32u; i++) { t += red_f[s + i]; }
    return t;
}
