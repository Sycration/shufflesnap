// Duality tools used to certify assignments.
//
// For cell potentials v (any real vector) the Lagrangian dual of the assignment LP
//     min sum_ij c_ij x_ij,  sum_j x_ij = 1 (points),  sum_i x_ij <= 1 (cells)
// gives the lower bound
//     LB(v) = sum_i min_j (c_ij - v_j) + sum_j v_j - (M - N) * max_j v_j
// on the optimal total cost (the last term makes the potentials feasible, v <= 0 after a
// shift, when there are more cells than points).  With c_ij the squared distance between
// point i and cell j the inner minimum is found exactly by branch and bound on a quadtree
// of the lattice: c_ij - v_j >= dist^2(p_i, box(T)) - max_{j in T} v_j for every node T.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace shufflesnap {

// Quadtree over the lattice.  Level 0 has one node per leaf x leaf block of positions;
// each higher level merges 2 x 2 nodes, up to a single root.  A node stores two lower
// bounds on c - v over its usable cells (none: vmax = -inf, and the node is never opened):
//
// * the box of the cell centers and their largest potential,
//       c_ij - v_j >= dist^2(p, box) - vmax;
// * a plane under w_j = |c_j|^2 - v_j, that is w_j >= a + g . c_j on the node, which with
//   c_ij - v_j = |p|^2 - 2 p . c_j + w_j gives
//       c_ij - v_j >= |p|^2 + a + min_{c in box} (g - 2 p) . c.
//   Good potentials are steep but smooth (v = -2 phi with grad phi the displacement), so
//   the box bound is loose by (gradient x node size) while the plane is loose only by the
//   curvature.  On clustered data that is what keeps the search near the point's cell.
//
// The box bound is monotone in floating point, so it never exceeds the value the scan
// computes for a cell.  The plane bound is a different expression, so `a` is lowered by a
// margin that covers the rounding of both.
struct PriceTree {
    int W = 0, H = 0, leaf = 8;
    std::vector<int> nx, ny;                           // per level: nodes along x and y
    std::vector<int64_t> off;                          // per level: index of its first node
    std::vector<double> xmin, xmax, ymin, ymax, vmax;  // per node
    std::vector<double> a, gx, gy;                     // per node: the plane
};

// pmax2 is the largest |p|^2 of the points that will be priced (for the rounding margin).
inline PriceTree build_price_tree(const int32_t* grid, int W, int H, const double* C, const double* v, int leaf,
                                  double pmax2) {
    const double INF = std::numeric_limits<double>::infinity();
    PriceTree t;
    t.W = W;
    t.H = H;
    t.leaf = leaf;
    int64_t total = 0;
    for (int nx = (W + leaf - 1) / leaf, ny = (H + leaf - 1) / leaf;; nx = (nx + 1) / 2, ny = (ny + 1) / 2) {
        t.nx.push_back(nx);
        t.ny.push_back(ny);
        t.off.push_back(total);
        total += (int64_t)nx * ny;
        if (nx == 1 && ny == 1) break;
    }
    const int L = (int)t.nx.size();
    t.xmin.assign(total, INF);
    t.xmax.assign(total, -INF);
    t.ymin.assign(total, INF);
    t.ymax.assign(total, -INF);
    t.vmax.assign(total, -INF);
    t.a.assign(total, INF);
    t.gx.assign(total, 0.0);
    t.gy.assign(total, 0.0);
    // moments of (x, y, w) per node, for a least-squares plane; x and y relative to the lattice centre
    struct Mom {
        double n = 0, x = 0, y = 0, w = 0, xx = 0, xy = 0, yy = 0, xw = 0, yw = 0;
    };
    std::vector<Mom> mom(total);
    double x0 = 0.0, y0 = 0.0, c2max = 0.0, vabs = 0.0;
    {
        double xlo = INF, xhi = -INF, ylo = INF, yhi = -INF;
        for (int64_t q = 0; q < (int64_t)W * H; ++q) {
            const int64_t id = grid[q];
            if (id < 0) continue;
            xlo = std::min(xlo, C[2 * id]);
            xhi = std::max(xhi, C[2 * id]);
            ylo = std::min(ylo, C[2 * id + 1]);
            yhi = std::max(yhi, C[2 * id + 1]);
            c2max = std::max(c2max, C[2 * id] * C[2 * id] + C[2 * id + 1] * C[2 * id + 1]);
            vabs = std::max(vabs, std::fabs(v[id]));
        }
        x0 = 0.5 * (xlo + xhi);
        y0 = 0.5 * (ylo + yhi);
    }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int64_t id = grid[(int64_t)y * W + x];
            if (id < 0) continue;
            const double cx = C[2 * id], cy = C[2 * id + 1];
            const int64_t n = (int64_t)(y / leaf) * t.nx[0] + x / leaf;
            t.xmin[n] = std::min(t.xmin[n], cx);
            t.xmax[n] = std::max(t.xmax[n], cx);
            t.ymin[n] = std::min(t.ymin[n], cy);
            t.ymax[n] = std::max(t.ymax[n], cy);
            t.vmax[n] = std::max(t.vmax[n], v[id]);
            const double rx = cx - x0, ry = cy - y0, w = cx * cx + cy * cy - v[id];
            Mom& m = mom[n];
            m.n += 1;
            m.x += rx;
            m.y += ry;
            m.w += w;
            m.xx += rx * rx;
            m.xy += rx * ry;
            m.yy += ry * ry;
            m.xw += rx * w;
            m.yw += ry * w;
        }
    for (int l = 1; l < L; ++l)
        for (int y = 0; y < t.ny[l - 1]; ++y)
            for (int x = 0; x < t.nx[l - 1]; ++x) {
                const int64_t c = t.off[l - 1] + (int64_t)y * t.nx[l - 1] + x;
                if (t.vmax[c] == -INF) continue;
                const int64_t n = t.off[l] + (int64_t)(y / 2) * t.nx[l] + x / 2;
                t.xmin[n] = std::min(t.xmin[n], t.xmin[c]);
                t.xmax[n] = std::max(t.xmax[n], t.xmax[c]);
                t.ymin[n] = std::min(t.ymin[n], t.ymin[c]);
                t.ymax[n] = std::max(t.ymax[n], t.ymax[c]);
                t.vmax[n] = std::max(t.vmax[n], t.vmax[c]);
                Mom& m = mom[n];
                const Mom& k = mom[c];
                m.n += k.n;
                m.x += k.x;
                m.y += k.y;
                m.w += k.w;
                m.xx += k.xx;
                m.xy += k.xy;
                m.yy += k.yy;
                m.xw += k.xw;
                m.yw += k.yw;
            }
    // Slopes from the moments.  Any slope gives a valid plane (the offset below takes care of
    // that), so a degenerate fit just falls back to the axes it can resolve.
    for (int64_t n = 0; n < total; ++n) {
        const Mom& m = mom[n];
        if (m.n < 2) continue;
        const double sxx = m.xx - m.x * m.x / m.n, syy = m.yy - m.y * m.y / m.n, sxy = m.xy - m.x * m.y / m.n;
        const double sxw = m.xw - m.x * m.w / m.n, syw = m.yw - m.y * m.w / m.n;
        const double det = sxx * syy - sxy * sxy;
        double gx = 0.0, gy = 0.0;
        if (det > 1e-9 * sxx * syy && det > 0) {
            gx = (sxw * syy - syw * sxy) / det;
            gy = (syw * sxx - sxw * sxy) / det;
        } else {
            if (sxx > 0) gx = sxw / sxx;
            if (syy > 0 && !(sxx > 0)) gy = syw / syy;
        }
        if (std::isfinite(gx) && std::isfinite(gy)) {
            t.gx[n] = gx;
            t.gy[n] = gy;
        }
    }
    // Offsets: the largest a with w >= a + g . c on every cell of the node, at every level.
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int64_t id = grid[(int64_t)y * W + x];
            if (id < 0) continue;
            const double cx = C[2 * id], cy = C[2 * id + 1], w = cx * cx + cy * cy - v[id];
            int nxl = x / leaf, nyl = y / leaf;
            for (int l = 0; l < L; ++l, nxl >>= 1, nyl >>= 1) {
                const int64_t n = t.off[l] + (int64_t)nyl * t.nx[l] + nxl;
                t.a[n] = std::min(t.a[n], w - t.gx[n] * cx - t.gy[n] * cy);
            }
        }
    const double ulp = 64.0 * std::numeric_limits<double>::epsilon();
    for (int64_t n = 0; n < total; ++n) {
        if (t.vmax[n] == -INF) continue;
        const double xa = std::max(std::fabs(t.xmin[n]), std::fabs(t.xmax[n]));
        const double ya = std::max(std::fabs(t.ymin[n]), std::fabs(t.ymax[n]));
        t.a[n] -= ulp * (pmax2 + c2max + vabs + std::fabs(t.a[n]) + (std::fabs(t.gx[n]) + 2.0 * std::sqrt(pmax2)) * xa +
                         (std::fabs(t.gy[n]) + 2.0 * std::sqrt(pmax2)) * ya);
    }
    return t;
}

// For each point: u[i] = min_j (c_ij - v_j) and argmin j; optionally collect up to
// max_viol cells j with c_ij - v_j < (c_i,own - v_own) - eps (the most violated first).
struct PointDual {
    double u;
    int32_t arg;
};

struct PriceNode {
    double lb;  // lower bound on c - v over the node's cells
    int32_t level, x, y;
};

// Depth-first branch and bound from the root, nearest child first.  best_init/arg_init are
// an incumbent (the point's own cell), so for most points only the nodes around the point
// and around its cell are opened.  `stack` is scratch space.
inline void point_min_reduced(const PriceTree& t, const int32_t* grid, const double* C, const double* v, double px,
                              double py, double best_init, int32_t arg_init, PointDual& out, double thresh,
                              int max_viol, std::vector<std::pair<double, int32_t>>& viol,
                              std::vector<PriceNode>& stack) {
    double best = best_init;
    int32_t arg = arg_init;
    const double lim_v = max_viol > 0 ? thresh : -std::numeric_limits<double>::infinity();
    const double p2 = px * px + py * py;
    auto bound = [&](int level, int x, int y) {
        const int64_t a = t.off[level] + (int64_t)y * t.nx[level] + x;
        if (t.vmax[a] == -std::numeric_limits<double>::infinity()) return std::numeric_limits<double>::infinity();
        const double dx = px < t.xmin[a] ? t.xmin[a] - px : (px > t.xmax[a] ? px - t.xmax[a] : 0.0);
        const double dy = py < t.ymin[a] ? t.ymin[a] - py : (py > t.ymax[a] ? py - t.ymax[a] : 0.0);
        const double hx = t.gx[a] - 2.0 * px, hy = t.gy[a] - 2.0 * py;
        const double plane = p2 + t.a[a] + std::min(hx * t.xmin[a], hx * t.xmax[a]) +
                             std::min(hy * t.ymin[a], hy * t.ymax[a]);
        return std::max(dx * dx + dy * dy - t.vmax[a], plane);
    };
    stack.clear();
    const int top = (int)t.nx.size() - 1;
    stack.push_back({bound(top, 0, 0), top, 0, 0});
    while (!stack.empty()) {
        const PriceNode n = stack.back();
        stack.pop_back();
        if (!(n.lb < std::max(best, lim_v))) continue;
        if (n.level == 0) {
            const int x1 = std::min((n.x + 1) * t.leaf, t.W), y1 = std::min((n.y + 1) * t.leaf, t.H);
            for (int y = n.y * t.leaf; y < y1; ++y)
                for (int x = n.x * t.leaf; x < x1; ++x) {
                    const int64_t j = grid[(int64_t)y * t.W + x];
                    if (j < 0) continue;
                    const double dx = px - C[2 * j], dy = py - C[2 * j + 1];
                    const double r = dx * dx + dy * dy - v[j];
                    if (r < best) {
                        best = r;
                        arg = (int32_t)j;
                    }
                    if (max_viol > 0 && r < thresh) viol.push_back({r, (int32_t)j});
                }
            continue;
        }
        // open the children, pushing the most promising last so that it is popped first
        PriceNode kids[4];
        int nk = 0;
        const int l = n.level - 1;
        const double cut = std::max(best, lim_v);
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                const int x = 2 * n.x + dx, y = 2 * n.y + dy;
                if (x >= t.nx[l] || y >= t.ny[l]) continue;
                const double lb = bound(l, x, y);
                if (lb < cut) kids[nk++] = {lb, l, x, y};
            }
        std::sort(kids, kids + nk, [](const PriceNode& a, const PriceNode& b) { return a.lb > b.lb; });
        for (int q = 0; q < nk; ++q) stack.push_back(kids[q]);
    }
    out.u = best;
    out.arg = arg;
    if ((int)viol.size() > max_viol) {
        std::partial_sort(viol.begin(), viol.begin() + max_viol, viol.end());
        viol.resize(max_viol);
    }
}

}  // namespace shufflesnap
