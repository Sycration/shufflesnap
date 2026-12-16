// Sparse epsilon-scaling auction for the point-to-cell assignment (used by shufflesnap.exact).
//
// Persons 0..N-1 are the points; each has an explicit sorted list of candidate cells and
// pays c(i, j) = |p_i - c_j|^2.  Persons N..M-1 are dummies that stand for the surplus
// cells: a dummy pays 0 on every cell.  With the dummies the problem is square.
//
// A person prefers the cell j that minimizes c(i, j) - v[j].  A bid takes the best cell j1
// and lowers v[j1] by (second best - best) + eps, which displaces the previous owner.
// Potentials only ever decrease.  The invariant is eps-complementary slackness: every
// assigned person is within eps of its best candidate.  When all persons are assigned,
//     cost <= sum_i min_j (c_ij - v_j) + sum_j v_j + M * eps,
// the candidate-arc version of the bound in _dual.hpp.
//
// run() lowers eps geometrically.  At each new eps it keeps every assignment that is
// still within eps and reopens the rest.  slack[x] is an upper bound on how far person x
// is from its best candidate; it stays valid while x keeps its cell, because the other
// cells only get less attractive.
//
// After add_arcs() a few points have a better cell than their own.  Bidding is the wrong
// tool there: a displaced point displaces the next, and the chain wanders until it finds
// the one free cell, so nearly every point ends up bidding.  repair() instead gives each
// such point a shortest augmenting path (see augment()), which only touches the cells
// closer than the free cell it ends at.  It keeps the same invariant and also only
// lowers potentials.
//
// The dummies bid as one.  A dummy's best cell is the one with the largest potential, so
// together they want the M - N largest; bidding against each other would only lower
// those cells in steps of eps.  Instead `level` caps the potential of every dummy-held
// cell (its potential is min(v[j], level), see pot()), a dummy takes the best cell that no
// dummy holds, and `level` drops to the best potential left among the other cells.
// That keeps every cell at or below `level` and every dummy within eps of it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include "_parallel.hpp"

namespace shufflesnap {

// Candidate cells of point i: the usable cells of the (2 radius + 1)^2 lattice block around
// its cell in cell0 (so cell0 itself is always a candidate) and the k nearest usable cells
// in the 5 x 5 block around the point.  Sorted and unique, written to buf.
inline void candidate_row(int64_t i, int W, int H, const double* P, const double* C, const int32_t* grid,
                          const int32_t* cell0, double px, double py, int k, int radius, std::vector<int32_t>& buf,
                          std::vector<std::pair<double, int32_t>>& nearest) {
    buf.clear();
    const int64_t b = cell0[i];
    const int bx = (int)std::lround(C[2 * b] / px), by = (int)std::lround(C[2 * b + 1] / py);
    for (int y = std::max(by - radius, 0); y <= std::min(by + radius, H - 1); ++y)
        for (int x = std::max(bx - radius, 0); x <= std::min(bx + radius, W - 1); ++x) {
            const int32_t j = grid[(int64_t)y * W + x];
            if (j >= 0) buf.push_back(j);
        }
    if (k > 0) {
        nearest.clear();
        const double fx = std::min(std::max(P[2 * i] / px, 0.0), (double)(W - 1));
        const double fy = std::min(std::max(P[2 * i + 1] / py, 0.0), (double)(H - 1));
        const int qx = (int)std::lround(fx), qy = (int)std::lround(fy);
        for (int y = std::max(qy - 2, 0); y <= std::min(qy + 2, H - 1); ++y)
            for (int x = std::max(qx - 2, 0); x <= std::min(qx + 2, W - 1); ++x) {
                const int32_t j = grid[(int64_t)y * W + x];
                if (j < 0) continue;
                const double ex = P[2 * i] - C[2 * (int64_t)j], ey = P[2 * i + 1] - C[2 * (int64_t)j + 1];
                nearest.emplace_back(ex * ex + ey * ey, j);
            }
        if ((int)nearest.size() > k) {
            std::partial_sort(nearest.begin(), nearest.begin() + k, nearest.end());
            nearest.resize(k);
        }
        for (auto& q : nearest) buf.push_back(q.second);
    }
    std::sort(buf.begin(), buf.end());
    buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
}

struct SparseAuction {
    using Entry = std::pair<double, int32_t>;
    static constexpr double INF = std::numeric_limits<double>::infinity();

    int64_t N = 0, M = 0;
    const double* P = nullptr;
    const double* C = nullptr;
    std::vector<int64_t> start;   // CSR of candidate cells per point
    std::vector<int32_t> adj;
    std::vector<double> v;        // cell potentials; read them through pot()
    std::vector<int32_t> pcell;   // person -> cell or -1 (M persons)
    std::vector<int32_t> occ;     // cell -> person or -1
    std::vector<double> slack;    // per person, see above
    std::vector<uint8_t> dirty;   // per point: moved, got arcs or had its cell's potential changed since take_dirty()
    std::vector<double> solo;     // per point with a single candidate: its last step (allocated on first use)
    // Surplus cells only (M > N):
    std::vector<uint8_t> dheld;   // per cell: held by a dummy
    double level = INF;           // cap on the potential of dummy-held cells
    std::priority_queue<Entry> heap;  // lazy max-heap of (v[j], j), one entry per cell no dummy holds
    int64_t bids = 0, paths = 0, pops = 0;  // work counters: auction bids, augmenting paths, cells they popped
    // Search state of augment(), per cell (allocated by the first repair()):
    std::vector<double> dist;     // shortest known distance from the source, INF if not reached
    std::vector<int32_t> pred;    // the point whose arc reached the cell, or HUB
    std::vector<uint8_t> done;    // popped with its final distance
    static constexpr int32_t HUB = -2;

    inline double cost(int64_t i, int64_t j) const {
        const double dx = P[2 * i] - C[2 * j], dy = P[2 * i + 1] - C[2 * j + 1];
        return dx * dx + dy * dy;
    }

    inline double pot(int64_t j) const { return !dheld.empty() && dheld[j] ? std::min(v[j], level) : v[j]; }

    // Start from the assignment cell0 (the dummies take the cells it leaves empty) with
    // potentials v0.  start/adj must already hold the candidate arcs.
    void init(const int32_t* cell0, const double* v0) {
        v.assign(v0, v0 + M);
        pcell.assign(M, -1);
        occ.assign(M, -1);
        slack.assign(M, INF);
        dirty.assign(N, 1);
        for (int64_t i = 0; i < N; ++i) {
            const int32_t j = cell0[i];
            if (j < 0 || j >= M || occ[j] >= 0) throw std::invalid_argument("cell0 is not a valid assignment");
            if (!std::binary_search(adj.begin() + start[i], adj.begin() + start[i + 1], j))
                throw std::invalid_argument("cell0 is not among the candidate arcs");
            occ[j] = (int32_t)i;
            pcell[i] = j;
        }
        if (M > N) {
            dheld.assign(M, 0);
            std::vector<Entry> held;
            held.reserve(N);
            int64_t x = N;
            for (int64_t j = 0; j < M; ++j)
                if (occ[j] < 0) {
                    occ[j] = (int32_t)x;
                    pcell[x++] = (int32_t)j;
                    dheld[j] = 1;
                } else {
                    held.emplace_back(v[j], (int32_t)j);
                }
            heap = std::priority_queue<Entry>(std::less<Entry>(), std::move(held));
        }
    }

    // Best cell that no dummy holds.  Keys only go stale upwards (potentials only
    // decrease), so a stale top is re-inserted with its true key.
    inline Entry heap_top() {
        for (;;) {
            const Entry t = heap.top();
            if (t.first == v[t.second]) return t;
            heap.pop();
            heap.emplace(v[t.second], t.second);
        }
    }

    // Best and second-best reduced cost of point i over its candidates.
    inline void scan(int64_t i, double& best, double& second, int32_t& arg) const {
        best = second = INF;
        arg = -1;
        for (int64_t e = start[i]; e < start[i + 1]; ++e) {
            const int32_t j = adj[e];
            const double r = cost(i, j) - pot(j);
            if (r < best) {
                second = best;
                best = r;
                arg = j;
            } else if (r < second) {
                second = r;
            }
        }
    }

    // An upper bound on how far person x is from its best candidate (exact for points).
    inline double true_slack(int64_t x) const {
        const int32_t j = pcell[x];
        if (x >= N) return std::max(level - v[j], 0.0);
        double best, second;
        int32_t arg;
        scan(x, best, second, arg);
        return cost(x, j) - pot(j) - best;
    }

    // Largest slack over all persons, for choosing the first eps.  Before the first run()
    // `level` is not set yet, and a dummy's slack is how far its cell is below the best
    // cell that no dummy holds: the dummies will move by that much, and push points.
    double max_slack(int threads) {
        std::vector<double> part(threads, 0.0);
        Chunks chunks(N, 4096);
        run_team(threads, [&](int t) {
            double local = 0.0;
            for (int64_t i, end; chunks.take(i, end);)
                for (; i < end; ++i)
                    if (pcell[i] >= 0) local = std::max(local, true_slack(i));
            part[t] = local;
        });
        double m = *std::max_element(part.begin(), part.end());
        if (M > N && !heap.empty()) {
            const double top = std::min(level, heap_top().first);
            for (int64_t x = N; x < M; ++x)
                if (pcell[x] >= 0) m = std::max(m, top - pot(pcell[x]));
        }
        return m;
    }

    // Take person x off its cell.
    inline void release(int64_t x) {
        const int32_t j = pcell[x];
        if (x >= N) {
            v[j] = pot(j);
            dheld[j] = 0;
            heap.emplace(v[j], j);
        }
        occ[j] = -1;
        pcell[x] = -1;
    }

    // One bid of person x at the given eps; returns the person it displaced, or -1.
    inline int32_t bid(int32_t x, double eps) {
        int32_t j1;
        double nv;
        if (x < N) {
            double best, second;
            scan(x, best, second, j1);
            const double base = pot(j1);
            double incr;
            if (second < INF) {
                incr = second - best + eps;
            } else {
                // A single candidate: there is no second best to measure the bid against, and
                // bidding eps would let a rival take the cell back eps at a time.  Double the
                // step each time the point is outbid within a phase.  Its cell stays its best
                // whatever the potential, so this costs no accuracy.
                if (solo.empty()) solo.assign(N, 0.0);
                incr = solo[x] = std::max(eps, 2.0 * solo[x]);
            }
            nv = base - incr;
            if (!(nv < base)) nv = std::nextafter(base, -INF);
            dirty[x] = 1;
            if (!dheld.empty() && dheld[j1]) {  // taken from a dummy: no dummy holds it any more
                dheld[j1] = 0;
                heap.emplace(nv, j1);
            }
        } else {
            const Entry t1 = heap_top();
            heap.pop();
            j1 = t1.second;
            const double v2 = heap.empty() ? t1.first : heap_top().first;
            level = std::min(level, v2);
            nv = v2 - eps;
            if (!(nv < t1.first)) nv = std::nextafter(t1.first, -INF);
            dheld[j1] = 1;
        }
        ++bids;
        v[j1] = nv;
        const int32_t prev = occ[j1];
        occ[j1] = x;
        pcell[x] = j1;
        slack[x] = eps;
        if (prev >= 0) pcell[prev] = -1;
        return prev;
    }

    // Scaling phases at eps0, eps0 / alpha, ..., eps_final.  Returns false if `seconds`
    // (>= 0) ran out first; the state then stays valid but some persons are unassigned.
    bool run(double eps0, double eps_final, double alpha, double seconds) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        const bool timed = seconds >= 0.0;
        auto expired = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count() > seconds; };
        std::vector<int32_t> cur, nxt;
        double eps = std::max(eps0, eps_final);
        for (;;) {
            std::fill(solo.begin(), solo.end(), 0.0);
            cur.clear();
            for (int64_t x = 0; x < M; ++x) {
                if (pcell[x] < 0) {
                    cur.push_back((int32_t)x);
                } else if (slack[x] > eps) {
                    const double s = true_slack(x);
                    if (s > eps) {
                        release(x);
                        cur.push_back((int32_t)x);
                    } else {
                        slack[x] = s;
                    }
                }
            }
            if (timed && expired()) return false;
            while (!cur.empty()) {
                nxt.clear();
                for (size_t t = 0; t < cur.size(); ++t) {
                    const int32_t prev = bid(cur[t], eps);
                    if (prev >= 0) nxt.push_back(prev);
                    // on expiry the persons still waiting stay unassigned; nothing else to undo
                    if (timed && (bids & 8191) == 0 && expired()) return false;
                }
                cur.swap(nxt);
            }
            if (eps <= eps_final) break;
            eps = std::max(eps / alpha, eps_final);
        }
        return true;
    }

    // Shortest augmenting path for the unassigned point s, with the potentials updated so
    // that eps-complementary slackness survives.
    //
    // Arc weights are reduced costs: from a point i to a candidate cell k,
    // c(i, k) - pot(k) - min_j (c(i, j) - pot(j)) >= 0, and 0 from a cell to its owner.
    // Dijkstra runs over the cells until it pops a free one, at distance D.  Every cell k
    // popped before that, at distance d_k, has its potential lowered by D - d_k.  For a
    // point whose cell was popped, every candidate then costs at least D - d more than
    // its old best while its own cell costs exactly D - d more, so its slack does not
    // grow; a point that moves along the path gets its best cell.
    //
    // The dummies are one node, the hub.  It is entered at distance d_hub through the first
    // dummy-held cell that is popped, and it reaches every cell k that no dummy holds at
    // d_hub + level - pot(k).  Those cells are offered one at a time, best first, from the
    // heap.  Afterwards `level` drops by D - d_hub, which lowers the dummy-held cells that
    // were not popped.
    void augment(int32_t s) {
        using Item = std::pair<double, int32_t>;  // (distance, cell); cell -1 is the hub's next offer
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        std::vector<int32_t> seen, popped;
        std::vector<Entry> offered;  // heap entries taken out for the hub
        int32_t hub_cell = -1, target = -1;
        double d_hub = INF, D = INF;
        auto reach = [&](int32_t k, double nd, int32_t from) {
            if (nd < dist[k]) {
                if (dist[k] == INF) seen.push_back(k);
                dist[k] = nd;
                pred[k] = from;
                pq.emplace(nd, k);
            }
        };
        auto relax = [&](int32_t i, double di) {
            double best, second;
            int32_t arg;
            scan(i, best, second, arg);
            for (int64_t e = start[i]; e < start[i + 1]; ++e) {
                const int32_t k = adj[e];
                if (!done[k]) reach(k, di + (cost(i, k) - pot(k) - best), i);
            }
        };
        auto offer = [&]() {
            if (heap.empty()) return;
            offered.push_back(heap_top());
            heap.pop();
            pq.emplace(d_hub + (level - offered.back().first), -1);
        };
        relax(s, 0.0);
        while (!pq.empty()) {
            const Item it = pq.top();
            pq.pop();
            const int32_t k = it.second;
            if (k < 0) {
                reach(offered.back().second, it.first, HUB);
                offer();
                continue;
            }
            if (done[k] || it.first > dist[k]) continue;
            done[k] = 1;
            popped.push_back(k);
            ++pops;
            const int32_t x = occ[k];
            if (x < 0) {
                target = k;
                D = it.first;
                break;
            }
            if (x < N) {
                relax(x, it.first);
            } else if (hub_cell < 0) {
                hub_cell = k;
                d_hub = it.first;
                offer();
            }
        }
        if (target < 0) throw std::logic_error("no augmenting path (the candidate arcs admit no assignment)");
        for (int32_t j : popped) {
            v[j] = pot(j) - (D - dist[j]);
            if (occ[j] >= 0 && occ[j] < N) dirty[occ[j]] = 1;
        }
        if (hub_cell >= 0) level -= D - d_hub;
        for (int32_t k = target;;) {
            const int32_t p = pred[k];
            if (p == HUB) {  // a dummy steps from the hub's entry cell to k
                const int32_t x = occ[hub_cell];
                occ[k] = x;
                pcell[x] = k;
                dheld[k] = 1;
                dheld[hub_cell] = 0;
                heap.emplace(v[hub_cell], hub_cell);
                k = hub_cell;
                continue;
            }
            const int32_t from = pcell[p];
            occ[k] = p;
            pcell[p] = k;
            slack[p] = 0.0;
            dirty[p] = 1;
            if (p == s) break;
            k = from;
        }
        for (const Entry& e : offered)
            if (!dheld[e.second]) heap.push(e);
        for (int32_t k : seen) {
            dist[k] = INF;
            done[k] = 0;
        }
        ++paths;
    }

    // After add_arcs(): take every point that is more than eps from its best candidate off
    // its cell and give it a shortest augmenting path.  Needs a complete assignment apart
    // from unassigned points.  Returns false if `seconds` (>= 0) ran out first; some points
    // are then unassigned.
    bool repair(double eps, double seconds) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (dist.empty()) {
            dist.assign(M, INF);
            pred.assign(M, -1);
            done.assign(M, 0);
        }
        for (int64_t x = N; x < M; ++x)
            if (pcell[x] < 0) throw std::logic_error("repair() needs every surplus cell assigned; call run() first");
        std::vector<int32_t> todo;
        for (int64_t i = 0; i < N; ++i) {
            if (pcell[i] < 0) {
                todo.push_back((int32_t)i);
            } else if (slack[i] > eps) {
                const double sl = true_slack(i);
                if (sl > eps) {
                    release(i);
                    todo.push_back((int32_t)i);
                } else {
                    slack[i] = sl;
                }
            }
        }
        for (size_t t = 0; t < todo.size(); ++t) {
            if (seconds >= 0.0 && (t & 15) == 0 &&
                std::chrono::duration<double>(Clock::now() - t0).count() > seconds)
                return false;
            augment(todo[t]);
        }
        return true;
    }

    // Points that moved, received arcs or had the potential of their cell changed since the
    // last call (and clears the marks).  Only these can have new violating arcs: for every
    // other point its own reduced cost is unchanged and all others can only have grown.
    std::vector<int32_t> take_dirty() {
        std::vector<int32_t> out;
        for (int64_t i = 0; i < N; ++i)
            if (dirty[i]) {
                out.push_back((int32_t)i);
                dirty[i] = 0;
            }
        return out;
    }

    // The potentials as the bound should see them (dummy-held cells capped at `level`).
    std::vector<double> potentials() const {
        std::vector<double> out(M);
        for (int64_t j = 0; j < M; ++j) out[j] = pot(j);
        return out;
    }

    // Add candidate arcs (point vi[t] -> cell vj[t]); returns how many were new.
    int64_t add_arcs(const int32_t* vi, const int32_t* vj, int64_t n) {
        std::vector<int64_t> cnt(N + 1, 0);
        for (int64_t t = 0; t < n; ++t) {
            if (vi[t] < 0 || vi[t] >= N || vj[t] < 0 || vj[t] >= M) throw std::invalid_argument("arc out of range");
            cnt[vi[t] + 1]++;
        }
        for (int64_t i = 0; i < N; ++i) cnt[i + 1] += cnt[i];
        std::vector<int32_t> extra(n);
        {
            std::vector<int64_t> fill(cnt.begin(), cnt.end() - 1);
            for (int64_t t = 0; t < n; ++t) extra[fill[vi[t]]++] = vj[t];
        }
        std::vector<int64_t> nstart(N + 1, 0);
        std::vector<int32_t> nadj;
        nadj.reserve(adj.size() + n);
        int64_t added = 0;
        for (int64_t i = 0; i < N; ++i) {
            const size_t row = nadj.size();
            nadj.insert(nadj.end(), adj.begin() + start[i], adj.begin() + start[i + 1]);
            if (cnt[i + 1] > cnt[i]) {
                const size_t old = nadj.size() - row;
                nadj.insert(nadj.end(), extra.begin() + cnt[i], extra.begin() + cnt[i + 1]);
                std::sort(nadj.begin() + row, nadj.end());
                nadj.erase(std::unique(nadj.begin() + row, nadj.end()), nadj.end());
                if (nadj.size() - row > old) {
                    added += (int64_t)(nadj.size() - row - old);
                    slack[i] = INF;
                    dirty[i] = 1;
                }
            }
            nstart[i + 1] = (int64_t)nadj.size();
        }
        start.swap(nstart);
        adj.swap(nadj);
        return added;
    }
};

}  // namespace shufflesnap
