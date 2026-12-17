"""The compute kernels (the C library's lower level): window solvers, window lists, the schedule
on raw arrays, pricing for the dual bound, the sparse auction and the Poisson solve.  The functions
take the same arguments as the ``_core`` module of the original package."""
from __future__ import annotations

import ctypes as C

import numpy as np

from . import _native as N

__all__ = ["reference_snap", "init_bisect", "solve_lap", "solve_window", "assignment_cost", "list_windows", "max_threads",
           "run_schedule", "dual_bound", "dual_prices", "neumann_poisson", "Auction"]

_lib = N.lib
_V = C.POINTER(C.c_void_p)
for _name, _res, _args in [
    ("ss_max_threads", N.i32, []),
    ("ss_init_bisect", N.i32, [N.P_f64, N.sz, N.P_f64, N.sz, N.P_i32]),
    ("ss_solve_lap", N.i32, [N.P_f64, N.sz, N.sz, N.i32, N.P_i32, N.P_f64]),
    ("ss_solve_window", N.i32, [N.P_f64, N.sz, N.P_f64, N.sz, N.i32, N.P_i32, N.P_f64]),
    ("ss_assignment_cost", N.f64, [N.P_f64, N.sz, N.P_f64, N.sz, N.P_i32, N.sz]),
    ("ss_list_windows", N.i32, [N.P_i32, N.sz, N.sz, N.i32, N.i32, N.i32, N.i32, N.i32, _V]),
    ("ss_run_schedule", N.i32, [N.P_f64, N.sz, N.P_i32, N.sz, N.sz, N.P_f64, N.sz, N.P_i32, N.P_i32, N.P_i32, N.sz,
                                N.P_i32, N.sz, N.sz, N.f64, N.sz, N.f64, N.i32, N.i32, _V, N.P_i32]),
    ("ss_dual_bound", N.i32, [N.P_f64, N.sz, N.P_i32, N.sz, N.sz, N.P_f64, N.sz, N.P_f64, N.P_i32, N.f64, N.sz, N.sz,
                              N.sz, N.P_f64, N.P_f64, N.P_i32, _V, _V]),
    ("ss_dual_prices", N.i32, [N.P_f64, N.sz, N.P_i32, N.sz, N.sz, N.P_f64, N.sz, N.P_f64, N.P_i32, N.P_i32, N.sz,
                               N.f64, N.sz, N.sz, N.sz, N.P_f64, N.P_i32, _V, _V]),
    ("ss_neumann_poisson", N.i32, [N.P_f64, N.sz, N.sz, N.sz]),
    ("ss_auction_new", N.i32, [N.P_f64, N.sz, N.P_i32, N.sz, N.sz, N.P_f64, N.sz, N.P_i32, N.P_f64, N.f64, N.f64, N.sz,
                               N.i32, N.sz, _V]),
    ("ss_auction_free", None, [C.c_void_p]),
    ("ss_auction_run", N.i32, [C.c_void_p, N.f64, N.f64, N.f64, N.f64, N.P_i32]),
    ("ss_auction_repair", N.i32, [C.c_void_p, N.f64, N.f64, N.P_i32]),
    ("ss_auction_take_dirty", N.i32, [C.c_void_p, _V]),
    ("ss_auction_add_arcs", N.i32, [C.c_void_p, N.P_i32, N.P_i32, N.sz, C.POINTER(N.i64)]),
    ("ss_auction_max_slack", N.f64, [C.c_void_p]),
    ("ss_auction_cells", N.i32, [C.c_void_p, _V]),
    ("ss_auction_potentials", N.i32, [C.c_void_p, _V]),
    ("ss_auction_stats", N.i32, [C.c_void_p, C.POINTER(N.i64)]),
]:
    _f = getattr(_lib, _name)
    _f.restype, _f.argtypes = _res, _args


def _pts(a, name="P"):
    a = N.f64s(a)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2)")
    return a


def _grid(g):
    g = N.i32s(g)
    if g.ndim != 2:
        raise ValueError("grid must be a 2D array (height, width)")
    return g


def max_threads() -> int:
    return int(_lib.ss_max_threads())


def init_bisect(P, C_, pos) -> None:
    """Bisection start into ``pos`` (int32, one entry per point)."""
    P, C_ = _pts(P), _pts(C_, "C")
    if not (isinstance(pos, np.ndarray) and pos.dtype == np.int32 and pos.flags.c_contiguous and pos.shape == (len(P),)):
        raise TypeError("pos must be a C-contiguous int32 array with one entry per point")
    N.check(_lib.ss_init_bisect(N.ptr(P, N.P_f64), len(P), N.ptr(C_, N.P_f64), len(C_), N.ptr(pos, N.P_i32)))


def solve_lap(cost, solver: int = 0):
    """Exact assignment of a ``k x m`` cost matrix (``k <= m``): (column of every row, total)."""
    A = N.f64s(cost)
    if A.ndim != 2:
        raise ValueError("cost must be a 2D array")
    k, m = A.shape
    ans, tot = np.empty(k, np.int32), N.f64()
    N.check(_lib.ss_solve_lap(N.ptr(A, N.P_f64), k, m, int(solver), N.ptr(ans, N.P_i32), C.byref(tot)))
    return ans, float(tot.value)


def solve_window(P, C_, solver: int = 0):
    """One window as the schedule solves it: points ``P`` to cells ``C``."""
    P, C_ = _pts(P), _pts(C_, "C")
    ans, tot = np.empty(len(P), np.int32), N.f64()
    N.check(_lib.ss_solve_window(N.ptr(P, N.P_f64), len(P), N.ptr(C_, N.P_f64), len(C_), int(solver),
                                 N.ptr(ans, N.P_i32), C.byref(tot)))
    return ans, float(tot.value)


def assignment_cost(P, C_, pos, threads: int = 0) -> float:
    P, C_, pos = _pts(P), _pts(C_, "C"), N.i32s(pos)
    r = _lib.ss_assignment_cost(N.ptr(P, N.P_f64), len(pos), N.ptr(C_, N.P_f64), len(C_), N.ptr(pos, N.P_i32), int(threads))
    if np.isnan(r):
        raise ValueError("cell index out of range")
    return float(r)


def list_windows(grid, sx, sy, window, ox, oy):
    """The windows of a phase: rows ``[a, b, i0, i1, j0, j1]``."""
    g = _grid(grid)
    h = C.c_void_p()
    N.check(_lib.ss_list_windows(N.ptr(g, N.P_i32), g.shape[1], g.shape[0], int(sx), int(sy), int(window), int(ox),
                                 int(oy), C.byref(h)))
    return N.take_i32(h).reshape(-1, 6).tolist()


def run_schedule(P, grid, C_, occ, pos, stages, offsets, window, time_budget, threads, tol_rel, skip_clean, solver):
    """The schedule in place on ``occ`` and ``pos`` (raw arrays); ``time_budget`` < 0: none.
    Returns (flat trace, finished)."""
    P, g, C_ = _pts(P), _grid(grid), _pts(C_, "C")
    st, of = N.i32s(np.asarray(stages).reshape(-1, 4)), N.i32s(np.asarray(offsets).reshape(-1, 2))
    tr, fin = C.c_void_p(), N.i32()
    N.check(_lib.ss_run_schedule(N.ptr(P, N.P_f64), len(P), N.ptr(g, N.P_i32), g.shape[1], g.shape[0],
                                 N.ptr(C_, N.P_f64), len(C_), N.ptr(occ, N.P_i32), N.ptr(pos, N.P_i32),
                                 N.ptr(st, N.P_i32), len(st), N.ptr(of, N.P_i32), len(of), int(window),
                                 float("nan") if time_budget is None or time_budget < 0 else float(time_budget),
                                 int(threads), float(tol_rel), int(bool(skip_clean)), int(solver), C.byref(tr),
                                 C.byref(fin)))
    return N.take_f64(tr), bool(fin.value)


def dual_bound(P, grid, C_, v, pos, eps=0.0, max_viol=0, block=8, threads=0):
    """Lagrangian bound: ``(lb, u, arg, viol_i, viol_j)``."""
    P, g, C_, v, pos = _pts(P), _grid(grid), _pts(C_, "C"), N.f64s(v), N.i32s(pos)
    lb, u, arg = N.f64(), np.empty(len(P)), np.empty(len(P), np.int32)
    vi, vj = C.c_void_p(), C.c_void_p()
    N.check(_lib.ss_dual_bound(N.ptr(P, N.P_f64), len(P), N.ptr(g, N.P_i32), g.shape[1], g.shape[0], N.ptr(C_, N.P_f64),
                               len(C_), N.ptr(v, N.P_f64), N.ptr(pos, N.P_i32), float(eps), int(max_viol), int(block),
                               int(threads), C.byref(lb), N.ptr(u, N.P_f64), N.ptr(arg, N.P_i32), C.byref(vi),
                               C.byref(vj)))
    return float(lb.value), u, arg, N.take_i32(vi), N.take_i32(vj)


def dual_prices(P, grid, C_, v, pos, subset, eps=0.0, max_viol=0, block=8, threads=0):
    """Pricing of the points in ``subset``: ``(u, arg, viol_i, viol_j)``."""
    P, g, C_, v, pos, sub = _pts(P), _grid(grid), _pts(C_, "C"), N.f64s(v), N.i32s(pos), N.i32s(subset)
    u, arg = np.empty(len(sub)), np.empty(len(sub), np.int32)
    vi, vj = C.c_void_p(), C.c_void_p()
    N.check(_lib.ss_dual_prices(N.ptr(P, N.P_f64), len(P), N.ptr(g, N.P_i32), g.shape[1], g.shape[0],
                                N.ptr(C_, N.P_f64), len(C_), N.ptr(v, N.P_f64), N.ptr(pos, N.P_i32),
                                N.ptr(sub, N.P_i32), len(sub), float(eps), int(max_viol), int(block), int(threads),
                                N.ptr(u, N.P_f64), N.ptr(arg, N.P_i32), C.byref(vi), C.byref(vj)))
    return u, arg, N.take_i32(vi), N.take_i32(vj)


def neumann_poisson(b) -> np.ndarray:
    """Solution of ``L phi = b`` for the graph Laplacian of the lattice of ``b`` (h, w)."""
    a = np.array(b, dtype=np.float64, order="C")
    if a.ndim != 2:
        raise ValueError("b must be a 2D array")
    N.check(_lib.ss_neumann_poisson(N.ptr(a, N.P_f64), a.shape[0], a.shape[1], 0))
    return a


class Auction:
    """The sparse epsilon-scaling auction of the exact solver."""

    def __init__(self, P, grid, C_, cell0, v0, pitch_x, pitch_y, k=12, radius=2, threads=0):
        P, g, C_, c0, v0 = _pts(P), _grid(grid), _pts(C_, "C"), N.i32s(cell0), N.f64s(v0)
        if c0.shape != (len(P),):
            raise ValueError("cell0 must have one cell per point")
        if v0.shape != (len(C_),):
            raise ValueError("v0 must have one value per cell")
        h = C.c_void_p()
        N.check(_lib.ss_auction_new(N.ptr(P, N.P_f64), len(P), N.ptr(g, N.P_i32), g.shape[1], g.shape[0],
                                    N.ptr(C_, N.P_f64), len(C_), N.ptr(c0, N.P_i32), N.ptr(v0, N.P_f64),
                                    float(pitch_x), float(pitch_y), int(k), int(radius), int(threads), C.byref(h)))
        self._h = h

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.ss_auction_free(self._h)
            self._h = None

    def run(self, eps0, eps_final, alpha=5.0, time_limit=-1.0) -> bool:
        ok = N.i32()
        N.check(_lib.ss_auction_run(self._h, float(eps0), float(eps_final), float(alpha), float(time_limit), C.byref(ok)))
        return bool(ok.value)

    def repair(self, eps, time_limit=-1.0) -> bool:
        ok = N.i32()
        N.check(_lib.ss_auction_repair(self._h, float(eps), float(time_limit), C.byref(ok)))
        return bool(ok.value)

    def take_dirty(self) -> np.ndarray:
        h = C.c_void_p()
        N.check(_lib.ss_auction_take_dirty(self._h, C.byref(h)))
        return N.take_i32(h)

    def add_arcs(self, vi, vj) -> int:
        vi, vj = N.i32s(vi), N.i32s(vj)
        if vi.shape != vj.shape:
            raise ValueError("vi and vj must have the same length")
        added = N.i64()
        N.check(_lib.ss_auction_add_arcs(self._h, N.ptr(vi, N.P_i32), N.ptr(vj, N.P_i32), len(vi), C.byref(added)))
        return int(added.value)

    def max_slack(self) -> float:
        return float(_lib.ss_auction_max_slack(self._h))

    def cell(self) -> np.ndarray:
        h = C.c_void_p()
        N.check(_lib.ss_auction_cells(self._h, C.byref(h)))
        return N.take_i32(h)

    def potentials(self) -> np.ndarray:
        h = C.c_void_p()
        N.check(_lib.ss_auction_potentials(self._h, C.byref(h)))
        return N.take_f64(h)

    def _stats(self):
        s = (N.i64 * 4)()
        N.check(_lib.ss_auction_stats(self._h, s))
        return list(s)

    @property
    def bids(self) -> int:
        return int(self._stats()[0])

    @property
    def paths(self) -> int:
        return int(self._stats()[1])

    @property
    def pops(self) -> int:
        return int(self._stats()[2])

    @property
    def n_arcs(self) -> int:
        return int(self._stats()[3])


def reference_snap(P, mask, w=8, ratio=2 ** 0.5, start=None, tol=1e-12) -> np.ndarray:
    """The library's serial reference implementation (``shufflesnap.reference.snap`` is the
    independent one in Python); ``start`` the starting cell of every point."""
    P = _pts(P)
    m = np.ascontiguousarray(np.asarray(mask, dtype=bool), dtype=np.uint8)
    s = N.i32s(start)
    h = C.c_void_p()
    N.check(_lib.ss_reference_snap(N.ptr(P, N.P_f64), len(P), N.ptr(m, N.P_u8), m.shape[1], m.shape[0], int(w),
                                   float(ratio), N.ptr(s, N.P_i32), float(tol), C.byref(h)))
    return N.take_i32(h)
