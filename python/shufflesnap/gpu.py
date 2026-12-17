"""The GPU (wgpu: Vulkan, Metal, DirectX 12) as ``assign(device=...)`` uses it, and batches of small
exact assignments on it."""
from __future__ import annotations

import ctypes as C

import numpy as np

from . import _native as N

__all__ = ["available", "device_info", "release", "solve_lap", "WINDOWS"]

WINDOWS = (5, 8, 12, 16)


def device_info() -> dict:
    """The GPU in use: name, backend, driver, subgroups, memory (largest buffer in bytes).  Raises
    RuntimeError if there is none, saying why."""
    name, backend, driver = (C.create_string_buffer(256) for _ in range(3))
    sub, mem = N.i32(), N.u64()
    N.check(N.lib.ss_device_info(name, backend, driver, 256, C.byref(sub), C.byref(mem)))
    return dict(name=name.value.decode(), backend=backend.value.decode(), driver=driver.value.decode(),
                subgroups=bool(sub.value), memory=int(mem.value))


def available() -> bool:
    """Whether there is a GPU that can be used."""
    return bool(N.lib.ss_gpu_available())


def release() -> None:
    """Free the GPU buffers kept between calls."""
    N.lib.ss_release()


def solve_lap(points, targets=None, *, window=None, ordered=False) -> np.ndarray:
    """Match each batch of points to targets with the least total squared distance, on the GPU.

    points : (batch, n, 2) float32
    targets : (batch, n, 2), or (n, 2) to share one set; n <= 256
    window : instead of targets, the cells (x, y), 0 <= x, y < window, numbered y * window + x
        (n = window ** 2, window 5, 8, 12 or 16)
    ordered : with ``window``: point i is already near cell i
    Returns (batch, n) int32: the target of every point.
    """
    P = np.ascontiguousarray(points, dtype=np.float32)
    if P.ndim != 3 or P.shape[2] != 2 or min(P.shape) < 1:
        raise ValueError("points must have shape (batch, n, 2)")
    batch, n = P.shape[:2]
    if (targets is None) == (window is None):
        raise ValueError("give either targets or window")
    Q, sets = None, 0
    if targets is not None:
        Q = np.ascontiguousarray(targets, dtype=np.float32)
        sets = 1 if Q.ndim == 2 else batch
        if Q.shape != ((n, 2) if Q.ndim == 2 else (batch, n, 2)):
            raise ValueError("targets must have shape (batch, n, 2) or (n, 2)")
    out = np.empty((batch, n), np.int32)
    N.check(N.lib.ss_solve_lap_batch(N.ptr(P, N.P_f32), None if Q is None else N.ptr(Q, N.P_f32), sets, batch, n,
                                     0 if window is None else int(window), int(bool(ordered)), N.ptr(out, N.P_i32)))
    return out
