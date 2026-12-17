// Instantiated twice:
// GEN_f = false: every column of the window is a cell and every row is a point.
// GEN_g = true:  columns may be missing (act = false; their rows are ghosts that stay put) and
//                rows may be empty cells (bit 0 of gy set), which cost z_j extra on column j.

fn cost_$G(x: i32, y: i32, a: i32, b: i32, zc: i32) -> i32 {
    if (GEN_$G) { return x * a + (y & ~1) * b + select(0, zc, (y & 1) != 0); }
    return x * a + y * b;
}

// Separable potential from the per-axis optimal transport of the rows to the cells: ignores the
// current assignment, for random starts.
fn start_quantile_$G() {
    //EACH
    w[@c] = col(@c);
    //END
    for (var ax = 0; ax < 2; ax++) {
        let n = select(nx, ny, ax == 1);
        var mine: array<i32, C>;
        var rk: array<i32, C>;
        var real: array<bool, C>;
        var k = 0;
        //EACH
        mine[@c] = select(sx[col(@c)], sy[col(@c)], ax == 1);
        rk[@c] = 0;
        real[@c] = act[@c] && !(GEN_$G && (sy[col(@c)] & 1) != 0);
        //END
        //EACH
        su[col(@c)] = select(0x7fffffff, mine[@c], real[@c]);
        //END
        wsync();
        for (var i4 = 0; i4 < N / 4; i4++) {
            let x4 = su4[i4];
            let i = 4 * i4;
            //EACH
            rk[@c] += i32(x4.x < mine[@c]) | (i32(x4.x == mine[@c]) & i32(i < col(@c)));
            rk[@c] += i32(x4.y < mine[@c]) | (i32(x4.y == mine[@c]) & i32(i + 1 < col(@c)));
            rk[@c] += i32(x4.z < mine[@c]) | (i32(x4.z == mine[@c]) & i32(i + 2 < col(@c)));
            rk[@c] += i32(x4.w < mine[@c]) | (i32(x4.w == mine[@c]) & i32(i + 3 < col(@c)));
            //END
            k += i32(x4.x != 0x7fffffff) + i32(x4.y != 0x7fffffff) + i32(x4.z != 0x7fffffff) + i32(x4.w != 0x7fffffff);
        }
        for (var i = N & ~3; i < N; i++) {
            let x = su[i];
            //EACH
            rk[@c] += i32(x < mine[@c]) | (i32(x == mine[@c]) & i32(i < col(@c)));
            //END
            k += i32(x != 0x7fffffff);
        }
        wsync();
        //EACH
        if (real[@c]) { su[rk[@c]] = mine[@c]; }
        //END
        wsync();
        for (var t = 1; t < n; t++) {  // g descending = p ascending
            let pos = 2 * k - 2 * t * k / n;  // twice the rank from the top
            let hi = min(max(pos >> 1u, 0), k - 1);
            let lo = min(max((pos - 1) >> 1u, 0), k - 1);
            let q = (su[hi] >> 1u) + (su[lo] >> 1u);
            //EACH
            if (select(ca[@c], cb[@c], ax == 1) >= t) { w[@c] -= q & ~LOW; }
            //END
        }
        wsync();
    }
}

// row (x, y) on column (aa, bb) of the dual wj, against the best so far
fn best_$G(bst: i32, bs: i32, x: i32, y: i32, aa: i32, bb: i32, wj: i32) -> i32 {
    var k = bs + x * aa + wj;
    if (GEN_$G) {
        if ((y & 1) != 0) { k += zx * aa * aa + zy * bb * bb; }
        if (wj == NONE) { return bst; }
    }
    return min(bst, k);
}

// row (x, y) with dual u on all my columns
fn cheapest_$G(x: i32, y: i32, u: i32) {
    if (GEN_$G && u == NONE) { return; }
    if (SHARED_A && !GEN_$G) {  // all my columns have the same a
        let k = x * ca[0] + y * cb[0] - u;
        //EACH
        mn[@c] = min(mn[@c], k + (y * (32 / W)) * @c);
        //END
    } else {
        //EACH
        mn[@c] = min(mn[@c], COST(x, y) - u);
        //END
    }
}

// On return id[c] is the row assigned to my column c.
fn solve_$G(start: i32, bx: i32, by: i32) {
    //EACH
    sx[col(@c)] = gx[@c]; sy[col(@c)] = gy[@c];
    //END
    if (GEN_$G && start == POISSON) {  // an empty cell's row acts like a point on that cell
        //EACH
        if (act[@c] && (gy[@c] & 1) != 0) { sx[col(@c)] = gx[@c] + 2 * zx * ca[@c]; sy[col(@c)] = gy[@c] + 2 * zy * cb[@c]; }
        //END
    }
    wsync();
    if (start == POISSON) {
        start_poisson();
    } else if (start == STITCH) {
        start_stitch(bx, by);
    } else {
        start_quantile_$G();
    }
    if (GEN_$G && start == POISSON) {
        //EACH
        sx[col(@c)] = gx[@c]; sy[col(@c)] = gy[@c];
        //END
    }

    // every row finds its best column at these duals; rows already there stay
    //EACH
    sw[col(@c)] = select(NONE, w[@c], act[@c]);
    //END
    wsync();
    var best: array<i32, C>;
    var base: array<i32, C>;
    //EACH
    best[@c] = 0x7fffffff; base[@c] = 0;
    //END
    for (var bb = 0; bb < W; bb++) {
        if (W % 4 == 0) {
            for (var q = 0; q < W / 4; q++) {
                let w4 = sw4[(bb * W) / 4 + q];
                let aa = 4 * q;
                //EACH
                best[@c] = best_$G(best[@c], base[@c], gx[@c], gy[@c], aa, bb, w4.x);
                best[@c] = best_$G(best[@c], base[@c], gx[@c], gy[@c], aa + 1, bb, w4.y);
                best[@c] = best_$G(best[@c], base[@c], gx[@c], gy[@c], aa + 2, bb, w4.z);
                best[@c] = best_$G(best[@c], base[@c], gx[@c], gy[@c], aa + 3, bb, w4.w);
                //END
            }
        } else {
            for (var aa = 0; aa < W; aa++) {
                let wj = sw[bb * W + aa];
                //EACH
                best[@c] = best_$G(best[@c], base[@c], gx[@c], gy[@c], aa, bb, wj);
                //END
            }
        }
        //EACH
        base[@c] += select(gy[@c], gy[@c] & ~1, GEN_$G);
        //END
    }
    var has: array<bool, C>;
    var fine = true;
    //EACH
    id[@c] = col(@c);
    has[@c] = !act[@c] || ((COST(gx[@c], gy[@c]) + w[@c]) >> SH) == (best[@c] >> SH);
    fine = fine && has[@c];
    //END
    if (all_(fine)) { return; }  // the current assignment is optimal

    // raise every dual to the cheapest reduced cost, v_j = min_i (c_ij - u_i); u_i carries the
    // row's number in its low bits so that the minimum names the row
    //EACH
    su[col(@c)] = select(NONE, (best[@c] & ~LOW) - col(@c), act[@c]);
    //END
    wsync();
    //EACH
    mn[@c] = 0x7fffffff;
    //END
    for (var i4 = 0; i4 < N / 4; i4++) {
        let x4 = sx4[i4];
        let y4 = sy4[i4];
        let u4 = su4[i4];
        cheapest_$G(x4.x, y4.x, u4.x);
        cheapest_$G(x4.y, y4.y, u4.y);
        cheapest_$G(x4.z, y4.z, u4.z);
        cheapest_$G(x4.w, y4.w, u4.w);
    }
    for (var i = N & ~3; i < N; i++) { cheapest_$G(sx[i], sy[i], su[i]); }
    //EACH
    w[@c] = col(@c) - (mn[@c] & ~LOW);
    //END

    // rows that are tight on their own column at the new duals stay
    var kept: array<u32, C>;
    var every = true;
    //EACH
    has[@c] = !act[@c] || COST(gx[@c], gy[@c]) - (mn[@c] & ~LOW) == (best[@c] & ~LOW);
    kept[@c] = ballot(has[@c]);
    every = every && kept[@c] == 0xffffffffu;
    //END
    if (every) { return; }
    // the others claim their best column if it is free ...
    //EACH
    su[col(@c)] = select(-1, col(@c), has[@c]);
    //END
    wsync();
    //EACH
    {
        let j = best[@c] & (M - 1);
        if (!has[@c] && ((PICK(kept, j >> 5u) >> u32(j & 31)) & 1u) == 0u) { su[j] = col(@c); }
    }
    //END
    wsync();
    //EACH
    if (!has[@c]) { has[@c] = su[best[@c] & (M - 1)] == col(@c); }
    id[@c] = su[col(@c)];
    //END
    wsync();
    // ... and the columns still free claim their cheapest row if it is free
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
    if (id[@c] >= 0) { gx[@c] = sx[id[@c]]; gy[@c] = sy[id[@c]]; w[@c] += M; }
    rr[@c] = w[@c] + COST(gx[@c], gy[@c]);
    scx[col(@c)] = gx[@c]; scy[col(@c)] = gy[@c]; scr[col(@c)] = rr[@c]; sid[col(@c)] = id[@c];
    //END
    wsync();
    //EACH
    {
        var m = todo[@c];
        while (m != 0u) {
            augment_from_$G(32 * @c + i32(countTrailingZeros(m)));
            m &= m - 1u;
        }
    }
    //END
}

// Shortest augmenting path from free row f (Dijkstra over columns), dual update, augment.
fn augment_from_$G(f: i32) {
    let fx = sx[f];
    let fy = sy[f];
    var key: array<u32, C>;
    var pred: array<i32, C>;
    var mn0 = 0x7fffffff;
    //EACH
    key[@c] = u32(COST(fx, fy) + w[@c]);
    pred[@c] = SRC;
    if (PART_$G && !act[@c]) { key[@c] = 0x7fffffffu; }
    mn0 = min(mn0, i32(key[@c]));
    //END
    let k0 = rmin_i(mn0);
    var k = u32(k0 & LOW);
    //EACH
    key[@c] = select(key[@c] - u32(k0 & ~LOW), 0xffffffffu, PART_$G && !act[@c]);
    //END
    loop {
        if ((k & u32(M)) == 0u) { break; }
        if (COUNT) { steps += 1u; }
        let j = i32(k & u32(M - 1));
        let x = scx[j];
        let y = scy[j];
        let h = k - u32(scr[j]);
        var nk: array<u32, C>;
        if (SHARED_A && !GEN_$G) {
            let t = h + u32(x * ca[0] + y * cb[0]);
            //EACH
            nk[@c] = t + u32((y * (32 / W)) * @c);
            //END
        } else {
            //EACH
            nk[@c] = h + u32(COST(x, y));
            //END
        }
        var lo = 0xffffffffu;
        //EACH
        {
            let mark = select(0u, TOP, j == col(@c));
            w[@c] = w[@c] ^ bitcast<i32>(mark);
            key[@c] = key[@c] ^ mark;
            let v = nk[@c] + u32(w[@c]);
            if (v < key[@c] && (!PART_$G || act[@c])) { pred[@c] = j; key[@c] = v; }
            lo = min(lo, key[@c]);
        }
        //END
        k = rmin_u(lo);
    }
    let dist = bitcast<i32>(k) & ~LOW;
    let j0 = i32(k & u32(M - 1));
    //EACH
    if ((key[@c] & TOP) != 0u && !(PART_$G && !act[@c])) {
        let up = dist - bitcast<i32>(key[@c] & ~TOP & ~u32(LOW));
        w[@c] = (w[@c] ^ bitcast<i32>(TOP)) + up;
        rr[@c] += up;
    }
    if (j0 == col(@c)) { w[@c] += M; }
    spred[col(@c)] = pred[@c];
    //END
    wsync();
    // every column on the path takes the row of its predecessor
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
        if (j == col(@c)) { gx[@c] = x; gy[@c] = y; id[@c] = r; rr[@c] = w[@c] + COST(x, y); }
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
