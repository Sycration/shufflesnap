"""The GPU path of ``assign``: hands the whole solve to the optional ``shufflesnap-gpu`` package."""

from __future__ import annotations

import numpy as np

INSTALL = 'pip install "shufflesnap[gpu]" (an NVIDIA GPU on Linux x86-64 or WSL2, or a Mac with Apple silicon)'


def load():
    """The ``shufflesnap_gpu`` module, or ImportError / RuntimeError saying what is missing."""
    try:
        import shufflesnap_gpu
    except ImportError as e:
        raise ImportError(f"device='gpu' needs the GPU package: {INSTALL}") from e
    shufflesnap_gpu.device_info()  # raises GPUUnavailable (a RuntimeError) without a usable GPU
    return shufflesnap_gpu


def unsupported(n, window, time_budget, snapshots, solver, tol_rel, stages):
    """Why these options need the CPU, or None."""
    if n == 0:
        return "no points"
    if window not in (5, 8, 12, 16):
        return f"window={window} (the GPU has 5, 8, 12 and 16)"
    if time_budget is not None:
        return "time_budget"
    if snapshots:
        return "snapshots"
    if solver != "geometric":
        return f"solver={solver!r}"
    if tol_rel != 1e-12:
        return "tol_rel"
    if len(stages) == 0 or (stages[:, :2] < 1).any() or ((stages[:, 2] < 0) & (stages[:, 3] == 0)).any():
        return "this schedule"
    return None


def solve(gpu, P, grid, normalize, start, seed, window, stages, offsets, skip_clean):
    """``P`` is in its own coordinates: the engine normalizes it.  ``start`` is an array of cells, or None
    for a random start drawn on the GPU (a different permutation than the CPU's for the same seed)."""
    stages = stages.copy()
    stages[:, 3] = stages[:, 3] != 0  # the engine keeps more flags in this column
    r = gpu.assign(P, gpu.Grid(grid.width, grid.height, grid.mask, grid.pitch), normalize=normalize,
                   init="random" if start is None else start, seed=seed, window=window,
                   schedule=stages, offsets=offsets, skip_clean=skip_clean)
    return np.asarray(r.cell), r.cost, bool(r.stats["finished"]), dict(
        name=gpu.device_info()["name"], phases=r.stats["phases"], windows_solved=r.stats["windows_solved"])
