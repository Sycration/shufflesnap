// Operations over the 32 invocations that solve one problem, for GPUs whose subgroups hold a
// whole workgroup of 32: one instruction each.
var<private> l: i32;  // lane: number of the invocation, 0 to 31

fn wsync() { workgroupBarrier(); }
fn red_init() {}

fn rmin_u(x: u32) -> u32 { return subgroupMin(x); }
fn rmin_i(x: i32) -> i32 { return subgroupMin(x); }
fn rmax_i(x: i32) -> i32 { return subgroupMax(x); }
fn rmin_i4(x: vec4<i32>) -> vec4<i32> { return subgroupMin(x); }
fn rmax_i4(x: vec4<i32>) -> vec4<i32> { return subgroupMax(x); }
fn radd_i(x: i32) -> i32 { return subgroupAdd(x); }
fn radd_i4(x: vec4<i32>) -> vec4<i32> { return subgroupAdd(x); }
fn radd_u4(x: vec4<u32>) -> vec4<u32> { return subgroupAdd(x); }
fn radd_f4(x: vec4<f32>) -> vec4<f32> { return subgroupAdd(x); }
fn ballot(b: bool) -> u32 { return subgroupBallot(b).x; }
fn all_(b: bool) -> bool { return subgroupAll(b); }
fn any_(b: bool) -> bool { return subgroupAny(b); }
fn bcast_f(x: f32, src: i32) -> f32 { return subgroupShuffle(x, u32(src)); }
