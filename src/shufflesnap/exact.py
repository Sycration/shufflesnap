"""Certified exact point-to-grid assignment.

The solver never forms the dense N x M cost matrix.  It needs a feasible starting
assignment, in practice a ShuffleSnap result, and uses it twice:

* for candidate arcs: every point may go to the cells around its starting cell and to the
  cells nearest to itself (about 30 cells per point);
* for starting potentials: an optimal assignment moves every point along the gradient of a
  potential, so the least-squares integral of the starting displacement field
  (:func:`displacement_potential`, one Poisson solve) is already close to optimal cell
  potentials.

Then

1. an epsilon-scaling auction on the candidate arcs (compiled, in real arithmetic) ends
   with an assignment and cell potentials ``v`` that are within ``M * eps`` of optimal on
   those arcs;
2. a global pricing pass over *all* usable cells computes the Lagrangian lower bound
   ``LB(v) = sum_i min_j (c_ij - v_j) + sum_j v_j - (M - N) max_j v_j`` and every arc
   whose reduced cost undercuts the point's current cell.  The minimum is exact: a branch
   and bound over a quadtree of the lattice, which for good potentials opens only the
   nodes around each point's cell;
3. the violating arcs are added, and each point that now has a better cell gets a
   shortest augmenting path (the Hungarian step), which only touches its neighbourhood;

and steps 2 and 3 repeat, pricing only the points that step 3 touched, until the gap
closes.  The lower bound is valid for any potentials, so ``cost - lower_bound`` is a
certified optimality gap whatever the auction did; ``certified`` means it is at most
``rel_gap * cost`` (or the floating-point rounding error of the bound, if that is larger).
"""

from __future__ import annotations

import time

import numpy as np

from . import _core
from .grid import Grid

__all__ = ["solve_certified", "lower_bound", "displacement_potential", "solve_dense"]

# The auction divides eps by this factor between phases.
_ALPHA = 5.0


def lower_bound(P: np.ndarray, grid: Grid, v: np.ndarray, cell: np.ndarray, eps: float = 0.0, max_viol: int = 0,
                block: int = 8, threads: int = 0):
    """Global Lagrangian bound for potentials ``v`` (see module docstring)."""
    return _core.dual_bound(np.ascontiguousarray(P, dtype=np.float64), grid.index, grid.centers,
                            np.ascontiguousarray(v, dtype=np.float64), np.ascontiguousarray(cell, dtype=np.int32),
                            float(eps), int(max_viol), int(block), int(threads))


def _neumann_poisson(b: np.ndarray) -> np.ndarray:
    """Solve ``L phi = b`` for the 4-neighbour graph Laplacian of an H x W lattice (zero-mean
    solution; the mean of ``b`` is ignored).  The mirrored lattice is periodic, so one FFT
    diagonalizes it."""
    H, W = b.shape
    ext = np.empty((2 * H, 2 * W))
    ext[:H, :W] = b
    ext[:H, W:] = b[:, ::-1]
    ext[H:] = ext[H - 1::-1]
    F = np.fft.rfft2(ext)
    ly = 2.0 - 2.0 * np.cos(np.pi * np.arange(2 * H) / H)
    lx = 2.0 - 2.0 * np.cos(np.pi * np.arange(W + 1) / W)
    den = ly[:, None] + lx[None, :]
    den[0, 0] = 1.0
    F /= den
    F[0, 0] = 0.0
    return np.fft.irfft2(F, s=ext.shape)[:H, :W]


def displacement_potential(P: np.ndarray, grid: Grid, cell: np.ndarray) -> np.ndarray:
    """Cell potentials ``v = -2 phi`` where ``grad phi`` is the least-squares fit to the
    displacement field ``p_i - c_cell(i)`` of an assignment.

    Moving a point from its cell ``c`` to the neighbouring cell ``c + d`` changes its cost
    by ``|d|^2 - 2 d . (p - c)``, so these are the potentials that make one-cell moves
    cost nothing on average.  Masked and empty cells count as zero displacement.
    """
    H, W = grid.mask.shape
    lat = grid.lattice[cell]
    r = P - grid.centers[cell]
    rx = np.zeros((H, W))
    ry = np.zeros((H, W))
    rx[lat[:, 1], lat[:, 0]] = r[:, 0]
    ry[lat[:, 1], lat[:, 0]] = r[:, 1]
    px, py = grid.pitch
    gx = 0.5 * (rx[:, :-1] + rx[:, 1:]) * px  # target for phi[x + 1] - phi[x]
    gy = 0.5 * (ry[:-1, :] + ry[1:, :]) * py
    div = np.zeros((H, W))
    div[:, :-1] += gx
    div[:, 1:] -= gx
    div[:-1, :] += gy
    div[1:, :] -= gy
    phi = _neumann_poisson(-div)
    v = np.zeros(grid.n_cells)
    ok = grid.index >= 0
    v[grid.index[ok]] = -2.0 * phi[ok]
    return v


def _rounding(u, v, surplus_term):
    """Allowance for the rounding error of the bound ``sum(u) + sum(v) - surplus_term`` in
    floating point (it only matters when the cost is tiny next to the potentials)."""
    return 8.0 * np.finfo(np.float64).eps * float(np.abs(u).sum() + np.abs(v).sum() + abs(surplus_term))


def _neighborhood_arcs(grid: Grid, rows: np.ndarray, cells: np.ndarray, radius: int):
    """Arcs from each point in `rows` to the lattice neighbourhood of the matching cell."""
    lat = grid.lattice[cells]
    H, W = grid.mask.shape
    rr, cc = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x = lat[:, 0] + dx
            y = lat[:, 1] + dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            ids = np.full(len(rows), -1, dtype=np.int64)
            ids[ok] = grid.index[y[ok], x[ok]]
            ok &= ids >= 0
            rr.append(rows[ok])
            cc.append(ids[ok])
    return np.concatenate(rr), np.concatenate(cc)


def solve_certified(P: np.ndarray, grid: Grid, cell0: np.ndarray, k: int = 12, radius: int = 2, max_viol: int = 8,
                    max_rounds: int = 200, rel_gap: float = 1e-9, threads: int = 0, block: int = 8,
                    verbose: bool = False, time_limit: float | None = None, expand: int = 1) -> dict:
    """Exact assignment of normalized points ``P`` to ``grid`` with an optimality certificate.

    ``cell0`` is any feasible starting assignment.  It seeds the candidate arcs (the
    ``(2 radius + 1)^2`` cells around each point's starting cell, plus the ``k`` cells
    nearest to the point) and the starting potentials, so the closer it is to optimal the
    less work is left; a ShuffleSnap result is the intended start.  After each pricing
    pass, the violating arcs are added together with the ``expand``-radius lattice
    neighbourhood of every violating point's best-priced cell.  The auction and the
    augmenting paths run on one thread; ``threads`` applies to the pricing pass, whose
    quadtree has leaves of ``block`` x ``block`` lattice positions.

    Returns a dict with ``cell``, ``cost``, ``lower_bound``, ``gap`` (= cost - bound),
    ``certified`` (gap <= ``tolerance``, which is ``rel_gap * cost`` unless the rounding
    error of the bound is larger), per-round statistics (``rounds``) and ``time_s``.  If
    ``time_limit`` (seconds) runs out, the last complete assignment is returned with its
    bound, or ``cell0`` if no round finished.
    """
    t0 = time.perf_counter()
    P = np.ascontiguousarray(P, dtype=np.float64)
    C = grid.centers
    N, M = len(P), grid.n_cells
    cell0 = np.ascontiguousarray(cell0, dtype=np.int32)

    def left():
        return -1.0 if time_limit is None else max(time_limit - (time.perf_counter() - t0), 0.0)

    v0 = displacement_potential(P, grid, cell0)
    cost0 = float(_core.assignment_cost(P, C, cell0, threads))
    px, py = grid.pitch
    auction = _core.Auction(P, grid.index, C, cell0, v0, float(px), float(py), int(k), int(radius), int(threads))

    def eps_for(cost, v):
        # M persons (points and surplus cells) may each be eps away from their best cell;
        # eps below the resolution of the potentials would do nothing
        return max(0.25 * rel_gap * cost / M, 2.0 * float(np.spacing(np.abs(v).max())))

    u, arg = np.empty(N), np.empty(N, dtype=np.int32)  # per point: min_j (c_ij - v_j) over all cells, and that cell

    def price(sub, cell, v, eps):
        """Update u and arg for the points in `sub`; return their violating arcs, the bound and the tolerance."""
        u[sub], arg[sub], vi, vj = _core.dual_prices(P, grid.index, C, v, cell, sub, 2.0 * eps, int(max_viol),
                                                     int(block), int(threads))  # 2 eps: rounding in the slacks
        surplus = (M - N) * float(v.max()) if M > N else 0.0
        lb = max(float(u.sum() + v.sum() - surplus), 0.0)  # squared distances are not negative
        return vi, vj, lb, _rounding(u, v, surplus)

    eps_final = eps_for(cost0, v0)
    stats = []
    result = None
    if cost0 > 0.0:
        step, tr, bids, paths, pops = "auction", time.perf_counter(), auction.bids, auction.paths, auction.pops
        ok = auction.run(max(auction.max_slack() / _ALPHA, eps_final), eps_final, _ALPHA, left())
        for rnd in range(max_rounds):
            if not ok:
                break  # out of time
            t_solve = time.perf_counter() - tr
            cell, v = auction.cell(), auction.potentials()
            cost = float(_core.assignment_cost(P, C, cell, threads))
            # Price the points that moved, had their cell's potential changed or got arcs since
            # they were last priced.  The others keep their old u: potentials only decrease, so it
            # is still a lower bound on their true u (the bound stays valid) and they cannot have
            # new violating arcs.
            sub = auction.take_dirty()
            vi, vj, lb, fp = price(sub, cell, v, eps_final)
            tol = max(rel_gap * cost, fp)
            if cost - lb > tol and len(vi) == 0 and len(sub) < N:
                # ... except arcs beyond max_viol per point that an earlier pass left out
                sub = np.arange(N, dtype=np.int32)
                vi, vj, lb, fp = price(sub, cell, v, eps_final)
                tol = max(rel_gap * cost, fp)
            lb = min(lb, cost)  # rounding can put the bound a hair above the cost
            gap = cost - lb
            st = dict(round=rnd, step=step, edges=int(auction.n_arcs), cost=cost, lower_bound=lb, gap=gap,
                      violations=int(len(vi)), bids=int(auction.bids - bids), paths=int(auction.paths - paths),
                      pops=int(auction.pops - pops),
                      priced=int(len(sub)), eps=eps_final, t_solve=t_solve,
                      t_bound=time.perf_counter() - tr - t_solve, t_round=time.perf_counter() - tr)
            stats.append(st)
            if verbose:
                print(st, flush=True)
            result = dict(cell=cell, cost=cost, lower_bound=lb, gap=gap, certified=bool(gap <= tol), tolerance=tol)
            if gap <= tol or (time_limit is not None and left() <= 0.0):
                break
            tr, bids, paths, pops = time.perf_counter(), auction.bids, auction.paths, auction.pops
            if len(vi):
                add_r, add_c = vi.astype(np.int64), vj.astype(np.int64)
                if expand > 0:
                    # also offer each violating point the neighbourhood of its best-priced cell
                    vp = np.unique(add_r)
                    er, ec = _neighborhood_arcs(grid, vp, arg[vp], expand)
                    add_r = np.concatenate([add_r, er])
                    add_c = np.concatenate([add_c, ec])
                auction.add_arcs(add_r.astype(np.int32), add_c.astype(np.int32))
                step, ok = "repair", auction.repair(eps_final, left())
            else:
                # No arc violates, so what is left of the gap is eps: the start was far from the
                # cost found.  Match eps to that cost, down to the resolution of the potentials.
                target = eps_for(cost, v)
                if eps_final <= target:
                    break
                step, ok = "auction", auction.run(eps_final / _ALPHA, target, _ALPHA, left())
                eps_final = target
    if result is None:
        # nothing to do (zero cost) or out of time in the first round: return the start with a bound
        v = auction.potentials()
        _, _, lb, fp = price(np.arange(N, dtype=np.int32), cell0, v, 0.0)
        lb = min(lb, cost0)
        tol = max(rel_gap * cost0, fp)
        result = dict(cell=cell0.copy(), cost=cost0, lower_bound=lb, gap=cost0 - lb, certified=bool(cost0 - lb <= tol),
                      tolerance=tol)
    result["rounds"] = stats
    result["time_s"] = time.perf_counter() - t0
    return result


def solve_dense(P: np.ndarray, grid: Grid, method: str = "scipy") -> np.ndarray:
    """Exact assignment through a dense N x M cost matrix (memory ~ 8 N M bytes)."""
    C = grid.centers
    D = ((P[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    if method == "scipy":
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(D)
        cell = np.empty(len(P), dtype=np.int32)
        cell[r] = c
        return cell
    if method == "lap":
        import lap

        _, x, _ = lap.lapjv(D, extend_cost=D.shape[0] != D.shape[1])
        return x.astype(np.int32)
    raise ValueError("method must be 'scipy' or 'lap'")
