"""Certified exact solver: the optimal assignment with a proven lower bound.

A sparse epsilon-scaling auction on candidate arcs, started from a displacement potential, with a
Lagrangian lower bound priced over all cells by a quadtree; violating arcs are added until the gap
is within the tolerance.
"""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

from . import _native as N

__all__ = ["solve_certified", "lower_bound", "displacement_potential", "solve_dense"]


def lower_bound(P, grid, v, cell, eps: float = 0.0, max_viol: int = 0, block: int = 8, threads: int = 0):
    """Global Lagrangian bound for cell potentials ``v``: ``(lb, u, arg, viol_i, viol_j)``."""
    P, v, c = N.f64s(P), N.f64s(v), N.i32s(cell)
    lb = N.f64()
    u, arg, vi, vj = C.c_void_p(), C.c_void_p(), C.c_void_p(), C.c_void_p()
    N.check(N.lib.ss_lower_bound(N.ptr(P, N.P_f64), len(P), grid._h, N.ptr(v, N.P_f64), N.ptr(c, N.P_i32), float(eps),
                                 int(max_viol), int(block), int(threads), C.byref(lb), C.byref(u), C.byref(arg),
                                 C.byref(vi), C.byref(vj)))
    return float(lb.value), N.take_f64(u), N.take_i32(arg), N.take_i32(vi), N.take_i32(vj)


def displacement_potential(P, grid, cell, threads: int = 0) -> np.ndarray:
    """Cell potentials ``v = -2 phi`` where ``grad phi`` is the least-squares fit to the
    displacement field of an assignment."""
    P, c = N.f64s(P), N.i32s(cell)
    h = C.c_void_p()
    N.check(N.lib.ss_grid_displacement_potential(N.ptr(P, N.P_f64), len(P), grid._h, N.ptr(c, N.P_i32), int(threads),
                                                 C.byref(h)))
    return N.take_f64(h)


def solve_certified(P, grid, cell0, k: int = 12, radius: int = 2, max_viol: int = 8, max_rounds: int = 200,
                    rel_gap: float = 1e-9, threads: int = 0, block: int = 8, verbose: bool = False, time_limit=None,
                    expand: int = 1) -> dict:
    """The optimal assignment of the normalized points ``P``, started from ``cell0``.

    Returns a dict: cell, cost, lower_bound, gap, certified, tolerance, rounds (one dict per
    round), time_s.  With ``time_limit`` the last complete assignment is returned with a valid
    bound when it runs out.
    """
    P, c0 = N.f64s(P), N.i32s(cell0)
    if time_limit is not None and (math.isnan(float(time_limit)) or float(time_limit) < 0):
        raise ValueError("time_limit must be None or a non-negative number of seconds")
    o = N.ExactOptions()
    N.lib.ss_exact_options_default(C.byref(o))
    o.k, o.radius, o.max_viol, o.max_rounds, o.rel_gap = int(k), int(radius), int(max_viol), int(max_rounds), float(rel_gap)
    o.threads, o.block, o.verbose, o.expand = int(threads), int(block), int(bool(verbose)), int(expand)
    o.time_limit = math.nan if time_limit is None else float(time_limit)
    h = C.c_void_p()
    N.check(N.lib.ss_solve_certified(N.ptr(P, N.P_f64), len(P), grid._h, N.ptr(c0, N.P_i32), C.byref(o), C.byref(h)))
    try:
        n, nr, cert = C.c_size_t(), C.c_size_t(), N.i32()
        vals = np.zeros(5)
        cell = N.copy_i32(N.lib.ss_exact_result(h, C.byref(n), N.ptr(vals, N.P_f64), C.byref(cert), C.byref(nr)), n.value)
        rounds = []
        for i in range(nr.value):
            s = N.RoundStats()
            N.check(N.lib.ss_exact_result_round(h, i, C.byref(s)))
            rounds.append(N.round_dict(s))
    finally:
        N.lib.ss_exact_result_free(h)
    return dict(cell=cell, cost=float(vals[0]), lower_bound=float(vals[1]), gap=float(vals[2]),
                certified=bool(cert.value), tolerance=float(vals[3]), rounds=rounds, time_s=float(vals[4]))


def solve_dense(P, grid, method: str = "hungarian") -> np.ndarray:
    """Exact assignment through a dense N x M cost matrix (small problems only).  ``method``
    "hungarian" (the library's solver) or "scipy" (``scipy.optimize.linear_sum_assignment``)."""
    P = N.f64s(P)
    if method == "scipy":
        from scipy.optimize import linear_sum_assignment

        D = ((P[:, None, :] - grid.centers[None, :, :]) ** 2).sum(-1)
        r, c = linear_sum_assignment(D)
        cell = np.empty(len(P), dtype=np.int32)
        cell[r] = c
        return cell
    if method != "hungarian":
        raise ValueError("method must be 'hungarian' or 'scipy'")
    h = C.c_void_p()
    N.check(N.lib.ss_solve_dense(N.ptr(P, N.P_f64), len(P), grid._h, C.byref(h)))
    return N.take_i32(h)
