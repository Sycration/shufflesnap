"""Mapping input coordinates into the grid frame."""
from __future__ import annotations

import ctypes as C

import numpy as np

from . import _native as N

__all__ = ["normalize_points", "MODES"]

MODES = ("bbox", "fit", "none")


def normalize_points(points, grid, mode: str = "bbox") -> np.ndarray:
    """Map ``points`` (N, 2) into the grid frame.

    ``"bbox"`` maps the points' bounding box onto that of the usable cell centers (per axis),
    ``"fit"`` scales uniformly to fit inside it and centers, ``"none"`` keeps the coordinates.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    P = N.f64s(points)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    h = C.c_void_p()
    N.check(N.lib.ss_normalize_points(N.ptr(P, N.P_f64), len(P), grid._h, MODES.index(mode), C.byref(h)))
    return N.take_f64(h).reshape(-1, 2)
