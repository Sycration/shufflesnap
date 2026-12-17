// Solve the window at lattice position (x0, y0) with wnx * wny positions.  Returns points moved.
// Instantiated for full windows (f) and for windows with holes or empty cells (g).
fn window_$G(x0: i32, y0: i32, wnx: i32, wny: i32, cx: i32, cy: i32) -> i32 {
    lap_init();
    var px: array<i32, C>;
    var py: array<i32, C>;
    var kind: array<i32, C>;  // 1 point, 0 empty cell, 2 not a cell
    //EACH
    kind[@c] = select(select(2, 0, cid[@c] == EMPTY), 1, !GEN_$G || cid[@c] >= 0);
    px[@c] = FAR; py[@c] = FAR;
    if (cin[@c] && kind[@c] == 1) { px[@c] = cxy[@c].x; py[@c] = cxy[@c].y; }
    //END
    var ext = vec4<i32>(FAR, FAR, -FAR, -FAR);
    //EACH
    if ((!GEN_$G && S == N) || (kind[@c] == 1 && px[@c] != FAR)) { ext = vec4<i32>(min(ext.x, px[@c]), min(ext.y, py[@c]), max(ext.z, px[@c]), max(ext.w, py[@c])); }
    //END
    let mm = rmin_i4(vec4<i32>(ext.x, ext.y, ~ext.z, ~ext.w));
    var xl = mm.x;
    var yl = mm.y;
    var xh = ~mm.z;
    var yh = ~mm.w;
    let ox = x0 * ph.c2x;  // window origin as a point
    let oy = y0 * ph.c2y;
    var holes = false;
    var empties = false;
    if (GEN_$G) {
        var cnt = vec4<i32>(0);
        //EACH
        act[@c] = kind[@c] != 2;
        cnt += vec4<i32>(i32(act[@c]), i32(kind[@c] == 1), i32(cin[@c] && kind[@c] == 2), 0);
        //END
        cnt = radd_i4(cnt);
        holes = cnt.z > 0;
        if (cnt.x < 2 || cnt.y == 0) { return 0; }
        empties = cnt.y < cnt.x;
        if (empties) {  // empty cells act as points spread over the window
            xl = min(xl, ox);
            yl = min(yl, oy);
            xh = max(xh, ox + (wnx - 1) * ph.xs * ph.c2x);
            yh = max(yh, oy + (wny - 1) * ph.ys * ph.c2y);
        }
        nx = wnx;
        ny = wny;
    }
    let sxf = f32(ph.xs);
    let syf = f32(ph.ys);
    let sc = f32(BMAX) / max(max(f32(u32(xh - xl)) * sxf, f32(u32(yh - yl)) * syf), 1.0);
    let fx = sxf * sc;
    let fy = syf * sc;
    //EACH
    gx[@c] = quant(px[@c], xl, fx); gy[@c] = quant(py[@c], yl, fy);
    //END
    if (GEN_$G) {
        if (empties) {
            zx = -(i32(round(0.5 * sxf * fx * f32(ph.c2x))) << SH);
            zy = -(i32(round(0.5 * syf * fy * f32(ph.c2y))) << SH);
            //EACH
            z[@c] = zx * ca[@c] * ca[@c] + zy * cb[@c] * cb[@c];
            if (kind[@c] == 0) { gx[@c] = quant(ox, xl, fx); gy[@c] = quant(oy, yl, fy) | 1; }
            //END
        }
        //EACH
        if (kind[@c] == 2) { gx[@c] = 0; gy[@c] = 0; }
        //END
        if (holes) {  // only for the starting potential: holes move with the window's mean
            var m = vec4<f32>(0.0);
            //EACH
            if (kind[@c] == 1) { m += vec4<f32>(f32(gx[@c]), f32(gy[@c]), 1.0, 0.0); }
            //END
            m = radd_f4(m);
            //EACH
            if (kind[@c] == 2) { gx[@c] = i32(round(m.x / m.z)); gy[@c] = i32(round(m.y / m.z)) & ~1; }
            //END
        }
    }
    // Stored duals are those of the cost |p - q|^2 / 2 (small numbers, independent of the window's
    // reference point); the solver's cost is -(p - lo).(s a), so v = sc (V - (o - lo).s a - |s a|^2 / 2).
    let ux = sxf * f32(ox - xl);
    let uy = syf * f32(oy - yl);
    let qx = 0.5 * sxf * sxf * f32(ph.c2x);
    let qy = 0.5 * syf * syf * f32(ph.c2y);
    var base: array<f32, C>;
    //EACH
    base[@c] = fma(f32(cb[@c]), fma(qy, f32(cb[@c]), uy), f32(ca[@c]) * fma(qx, f32(ca[@c]), ux));
    //END
    var start = ph.start;
    if (start == STITCH && holes) { start = POISSON; }
    if (start == STITCH) {
        // each block relative to its own first cell: blocks differ by large arbitrary constants
        //EACH
        sw[col(@c)] = bitcast<i32>(select(0.0, cv[@c] - base[@c], act[@c]));
        //END
        wsync();
        //EACH
        {
            let rf = bitcast<f32>(sw[select(0, cy * W, cb[@c] >= cy) + select(0, cx, ca[@c] >= cx)]);
            vst[@c] = select(0, clamp(i32(round((bitcast<f32>(sw[col(@c)]) - rf) * sc)), -(1 << 26), 1 << 26), act[@c]);
        }
        //END
        wsync();
    }
    solve_$G(start, cx, cy);
    if (ph.keep != 0) {
        let inv = 1.0 / sc;
        //EACH
        if (act[@c]) { dual[cat[@c]] = fma(f32(-(w[@c] >> SH)), inv, base[@c]); }
        //END
    }

    var moved: array<bool, C>;
    var some = false;
    //EACH
    moved[@c] = (act[@c] || (S == N && !GEN_$G)) && id[@c] != col(@c);
    some = some || moved[@c];
    //END
    if (!any_(some)) { return 0; }

    // exact gain in fixed point, from the coordinates before quantization
    wsync();
    //EACH
    sx[col(@c)] = px[@c]; sy[col(@c)] = py[@c];
    //END
    wsync();
    var g2 = vec2<u32>(0u);  // doubled at the end
    var g1 = vec2<u32>(0u);
    //EACH
    if (moved[@c]) {
        let i = id[@c];
        let x = sx[i];
        let y = sy[i];
        if (!GEN_$G || x != FAR) {
            g2 = add64(g2, mul64(vec2<u32>(u32(x - xl), 0u), i64(((ca[@c] - i % W) * ph.xs))));
            g2 = add64(g2, mul64(vec2<u32>(u32(y - yl), 0u), i64(((cb[@c] - i / W) * ph.ys))));
            px[@c] = x; py[@c] = y;
        } else {  // empty cell: cost 0 wherever it goes; relative to |q|^2 for points
            let qa = ca[@c] * ph.xs;
            let qb = cb[@c] * ph.ys;
            let ia = (i % W) * ph.xs;
            let ib = (i / W) * ph.ys;
            g2 = add64(g2, mul64(i64(ox - xl), i64(qa - ia)));
            g2 = add64(g2, mul64(i64(oy - yl), i64(qb - ib)));
            g1 = add64(g1, mul64(sub64(mul64(i64(qa), i64(qa)), mul64(i64(ia), i64(ia))), i64(ph.c2x)));
            g1 = add64(g1, mul64(sub64(mul64(i64(qb), i64(qb)), mul64(i64(ib), i64(ib))), i64(ph.c2y)));
            px[@c] = FAR;
        }
    }
    //END
    let gain = rsum64(add64(add64(g2, g2), g1));
    if (bitcast<i32>(gain.y) < 0 || (gain.x == 0u && gain.y == 0u)) { return 0; }

    wsync();
    //EACH
    if (select(col(@c) < N, act[@c], GEN_$G)) { su[col(@c)] = cid[@c]; }
    //END
    wsync();
    let h = W / 2;
    var nmoved = 0;
    //EACH
    if (moved[@c]) {
        let o = su[id[@c]];
        idb[cat[@c]] = o;
        if (o >= 0) { xyb[cat[@c]] = vec2<i32>(px[@c], py[@c]); nmoved += 1; }
        if (ph.track != 0) {  // stamp the half-window blocks that changed (stride 1 only)
            let xx = x0 + ca[@c];
            let yy = y0 + cb[@c];
            stamp[(2 * (yy / W) + i32(yy % W >= h)) * (2 * (ph.lw / W) + 2) + 2 * (xx / W) + i32(xx % W >= h)] = ph.index;
        }
    }
    //END
    return radd_i(nmoved);
}
