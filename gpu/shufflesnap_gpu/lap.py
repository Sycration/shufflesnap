"""Batches of small exact assignments on squared Euclidean cost, without ShuffleSnap."""
import ctypes as C

import numpy as np

from . import _native
from .api import WINDOWS, _device_array, _device_out


def _points(a, name):
    dev = _device_array(a)
    if dev is None:
        a = np.ascontiguousarray(a, dtype=np.float32)
        return a, a.ctypes.data, a.shape, False
    ptr, shape, dt = dev
    if dt != np.float32:
        raise ValueError(f"{name} on the device must be float32")
    return a, ptr, shape, True


def solve_lap(points, targets=None, *, window=None, ordered=False, out=None, timing=False):
    """Match each batch of points to targets with the least total squared distance.

    points : (batch, n, 2) float32, a NumPy or CUDA array (other host types are converted)
    targets : (batch, n, 2), or (n, 2) to share one set; n <= 256
    window : instead of targets, match to the cells (x, y), 0 <= x, y < window, numbered
        y * window + x (the kernel ShuffleSnap uses, faster; n = window ** 2, window 5, 8, 12 or 16)
    ordered : with ``window``: point i is already near cell i, which gives a better start
    Returns (batch, n) int32: the target of every point (``out`` if given, an int32 CUDA array).
    With ``timing`` also the seconds spent on the GPU, without transfers.
    """
    P, pp, shape, pdev = _points(points, "points")
    if len(shape) != 3 or shape[2] != 2 or min(shape) < 1:
        raise ValueError("points must have shape (batch, n, 2)")
    batch, n = shape[:2]
    if (targets is None) == (window is None):
        raise ValueError("give either targets or window")
    Q, qp, qdev, one = None, None, False, False
    if window is not None:
        if window not in WINDOWS or n != window ** 2:
            raise ValueError(f"window must be one of {WINDOWS} and n its square")
    else:
        Q, qp, qs, qdev = _points(targets, "targets")
        one = len(qs) == 2
        if tuple(qs) != ((n, 2) if one else (batch, n, 2)):
            raise ValueError("targets must have shape (batch, n, 2) or (n, 2)")
        if n > 256:
            raise ValueError("at most 256 points per problem")
    for a, dev in ((P, pdev), (Q, qdev)):
        if a is not None and not dev and not np.isfinite(a).all():
            raise ValueError("coordinates must be finite")
    if out is None:
        res = np.empty((batch, n), np.int32)
        op, odev = res.ctypes.data, False
    else:
        op, oshape, odt = _device_out(out)
        if tuple(oshape) != (batch, n) or odt != np.int32:
            raise ValueError("out must be an int32 device array of shape (batch, n)")
        res, odev = out, True
    sec = _native.lap(pp, qp, batch, n, window or 0, ordered, one, pdev, qdev, op, odev)
    return (res, sec) if timing else res
