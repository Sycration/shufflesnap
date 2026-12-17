"""Quality of an assignment."""
from __future__ import annotations

import numpy as np

from . import _native as N

__all__ = ["validate_assignment", "assignment_cost", "displacement_stats"]


def validate_assignment(cell, n_points: int, grid) -> None:
    """Raise ``ValueError`` unless ``cell`` gives every point its own usable cell."""
    cell = np.asarray(cell)
    if cell.shape != (n_points,):
        raise ValueError(f"expected {n_points} cell ids, got shape {cell.shape}")
    if n_points and not np.issubdtype(cell.dtype, np.integer):
        raise ValueError("cell ids must be integers")
    if n_points and (cell.min() < 0 or cell.max() >= grid.n_cells):
        raise ValueError("cell id out of range")
    c = N.i32s(cell)
    N.check(N.lib.ss_validate_assignment(N.ptr(c, N.P_i32), n_points, grid._h))


def assignment_cost(points_normalized, grid, cell) -> float:
    """Total squared displacement between normalized points and their cell centers."""
    P, c = N.f64s(points_normalized), N.i32s(cell)
    validate_assignment(c, len(c), grid)
    return float(N.lib.ss_grid_assignment_cost(N.ptr(P, N.P_f64), len(c), grid._h, N.ptr(c, N.P_i32)))


def displacement_stats(points_normalized, grid, cell) -> dict:
    """Displacement distances in grid units: mean_sq, rms, mean, median, p95, p99, max."""
    P, c = N.f64s(points_normalized), N.i32s(cell)
    out = np.zeros(7)
    N.check(N.lib.ss_displacement_stats(N.ptr(P, N.P_f64), len(c), grid._h, N.ptr(c, N.P_i32), N.ptr(out, N.P_f64)))
    return dict(zip(("mean_sq", "rms", "mean", "median", "p95", "p99", "max"), map(float, out)))
