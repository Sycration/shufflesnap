// Batches of small exact assignments: points to the cells (x, y), 0 <= x, y < W, numbered y W + x.
struct Batch { batch: u32, n: u32, one_q: u32, start: i32 }

@group(0) @binding(0) var<storage, read> pin: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> outb: array<i32>;
@group(0) @binding(6) var<storage, read> tab: array<f32>;
@group(0) @binding(7) var<uniform> bt: Batch;

// min / max of floats through integer reductions
fn ordered(f: f32) -> i32 {
    let k = bitcast<i32>(f);
    return k ^ ((k >> 31u) & 0x7fffffff);
}
fn unordered(k: i32) -> f32 { return bitcast<f32>(k ^ ((k >> 31u) & 0x7fffffff)); }

@compute @workgroup_size(32)
fn lap_grid(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_index) li: u32) {
    l = i32(li);
    red_init();
    let g = wid.x + wid.y * nwg.x;
    if (g >= bt.batch) { return; }
    let at = g * u32(N);
    lap_init();
    var p: array<vec2<f32>, C>;
    var ext = vec4<i32>(0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff);
    //EACH
    p[@c] = vec2<f32>(0.0);
    if (act[@c]) { p[@c] = pin[at + u32(col(@c))]; ext = min(ext, vec4<i32>(ordered(p[@c].x), ordered(p[@c].y), ~ordered(p[@c].x), ~ordered(p[@c].y))); }
    //END
    ext = rmin_i4(ext);
    let x0 = unordered(ext.x);
    let y0 = unordered(ext.y);
    let x1 = unordered(~ext.z);
    let y1 = unordered(~ext.w);
    let sc = f32(BMAX) / max(max(x1 - x0, y1 - y0), 1e-30);
    //EACH
    gx[@c] = select(0, -(min(i32(round((p[@c].x - x0) * sc)), BMAX) << SH), act[@c]);
    gy[@c] = select(0, -(min(i32(round((p[@c].y - y0) * sc)), BMAX) << SH), act[@c]);
    //END
    solve_f(bt.start, 0, 0);
    //EACH
    if (act[@c]) { outb[at + u32(id[@c])] = col(@c); }
    //END
}
