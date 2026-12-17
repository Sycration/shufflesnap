"""Public ShuffleSnap interface."""
from __future__ import annotations

import ctypes as C
import math
from dataclasses import dataclass, field

import numpy as np

from . import _native as N
from .grid import Grid
from .normalize import MODES

__all__ = ["assign", "Result", "build_schedule", "default_offsets", "initial_assignment", "run_schedule",
           "TRACE_COLUMNS", "PRESETS"]

PRESETS = {
    "fast": dict(window=5, schedule="geometric", ratio=2 ** 0.5),
    # default: 8x8 windows (64-cell exact solves)
    "balanced": dict(window=8, schedule="geometric", ratio=2 ** 0.5),
    "quality": dict(window=12, schedule="geometric", ratio=2 ** 0.5),
}

TRACE_COLUMNS = (
    "elapsed_s",  # seconds since assign() was called (includes normalization and start)
    "cost",  # total squared displacement after the phase
    "stage",  # stage index in the schedule (-1 for the starting assignment)
    "round",  # round index within the stage
    "phase",  # offset index within the round
    "sx",
    "sy",
    "windows",  # windows in the phase
    "solved",  # windows actually solved (others skipped as unchanged)
    "improved",  # windows whose occupants were reassigned
    "moved",  # points that changed cell
)

SOLVERS = {"hungarian": 0, "jv": 1, "hungarian_greedy": 2, "auction": 3, "geometric": 4}
_SCHEDULES = {"geometric": 0, "halving": 1, "flat": 2}
_INITS = {"random": 0, "bisect": 1, "rowsort": 2}
_DEVICES = {"auto": 0, "gpu": 1, "cpu": 2}


def default_offsets(window: int = 6) -> np.ndarray:
    """The four tilings of one round: shifts (0,0), (0,h), (h,0), (h,h), h = window // 2."""
    h = C.c_void_p()
    N.check(N.lib.ss_default_offsets(int(window), C.byref(h)))
    return N.take_i32(h).reshape(-1, 2)


def _schedule(schedule):
    """(code, rows) of a schedule name or stage list."""
    if isinstance(schedule, str):
        if schedule not in _SCHEDULES:
            raise ValueError("schedule must be 'halving', 'geometric', 'flat' or an explicit stage list")
        return _SCHEDULES[schedule], None
    rows = N.i32s(np.asarray(schedule, dtype=np.int32).reshape(-1, 4))
    return 3, rows


def build_schedule(width: int, height: int, window: int = 6, schedule="halving", start_stride=None,
                   rounds_per_stride: int = 1, final_rounds=None, ratio: float = 2.0) -> np.ndarray:
    """The stage table ``(sx, sy, max_rounds, stop_when_no_moves)``.

    ``"halving"``: per axis of length L start at the smallest power of two s with ``window * s >= L``;
    run ``rounds_per_stride`` rounds; halve each stride (never below 1) until both are 1; then run
    stride-1 rounds until a full round makes no move (or ``final_rounds`` rounds, if given).
    ``"geometric"`` divides the strides by ``ratio`` instead of 2.  ``start_stride`` caps the starting
    stride on both axes.  ``"flat"`` skips the coarse levels.  A list of rows is used verbatim.
    """
    code, rows = _schedule(schedule)
    h = C.c_void_p()
    st = rows if rows is not None else np.zeros(0, np.int32)
    N.check(N.lib.ss_build_schedule(int(width), int(height), int(window), code, N.ptr(st, N.P_i32),
                                    0 if rows is None else len(rows), 0 if start_stride is None else int(start_stride),
                                    int(rounds_per_stride), -1 if final_rounds is None else int(final_rounds),
                                    float(ratio), C.byref(h)))
    return N.take_i32(h).reshape(-1, 4)


def initial_assignment(P: np.ndarray, grid: Grid, init="random", seed=0) -> np.ndarray:
    """Starting cell of every point (int32, injective)."""
    P = N.f64s(P)
    n = len(P)
    cells = np.zeros(0, np.int32)
    if isinstance(init, (np.ndarray, list, tuple)):
        pos = np.array(init, dtype=np.int64)
        if pos.shape != (n,):
            raise ValueError("explicit init must have one cell per point")
        _check_cells(pos, grid.n_cells)
        code, cells = 3, N.i32s(pos)
    elif isinstance(init, str) and init in _INITS:
        code = _INITS[init]
    else:
        raise ValueError("init must be 'random', 'bisect', 'rowsort' or an array")
    h = C.c_void_p()
    N.check(N.lib.ss_initial_assignment(N.ptr(P, N.P_f64), n, grid._h, code, N.ptr(cells, N.P_i32), int(seed),
                                        C.byref(h)))
    return N.take_i32(h)


def _check_cells(pos, m):
    if len(pos) and (pos.min() < 0 or pos.max() >= m):
        raise ValueError("cell index out of range")
    if len(np.unique(pos)) != len(pos):
        raise ValueError("two points share a cell")


def _check_budget(time_budget):
    """``None`` (no limit) or a non-negative number of seconds; ``0`` returns the start."""
    if time_budget is None:
        return None
    tb = float(time_budget)
    if math.isnan(tb) or tb < 0:
        raise ValueError("time_budget must be None or a non-negative number of seconds")
    return tb


def run_schedule(P, grid: Grid, pos: np.ndarray, stages, window=6, offsets=None, time_budget=None,
                 threads=0, tol_rel=1e-12, skip_clean=True, solver="geometric"):
    """Low-level: improve ``pos`` (int32, C-contiguous, one distinct cell per point) in place under a
    stage table.  Returns (trace, finished)."""
    P = N.f64s(P)
    n = len(P)
    if not (isinstance(pos, np.ndarray) and pos.dtype == np.int32 and pos.flags.c_contiguous and pos.shape == (n,)):
        raise TypeError("pos must be a C-contiguous int32 array with one entry per point (it is updated in place)")
    _check_cells(pos, grid.n_cells)
    stages = np.ascontiguousarray(stages, dtype=np.int32)
    tb = _check_budget(time_budget)
    if stages.ndim != 2 or stages.shape[1] != 4 or len(stages) == 0:
        raise ValueError("stages must be a non-empty (S, 4) table of (sx, sy, max_rounds, stop_when_no_moves)")
    offs = None if offsets is None else N.i32s(np.asarray(offsets).reshape(-1, 2))
    trace, fin = C.c_void_p(), N.i32()
    N.check(N.lib.ss_grid_run_schedule(
        N.ptr(P, N.P_f64), n, grid._h, N.ptr(pos, N.P_i32), N.ptr(stages, N.P_i32), len(stages), int(window),
        None if offs is None else N.ptr(offs, N.P_i32), 0 if offs is None else len(offs),
        math.nan if tb is None else tb, int(threads), float(tol_rel), int(bool(skip_clean)), SOLVERS[solver],
        C.byref(trace), C.byref(fin)))
    return N.take_f64(trace).reshape(-1, len(TRACE_COLUMNS)), bool(fin.value)


@dataclass
class Result:
    """Outcome of :func:`assign`.

    ``cell[i]`` is the id of the cell given to point ``i``; ``xy`` gives its lattice column/row.
    ``cost`` is the total squared displacement in grid units between the normalized points and their
    cell centers.  With ``assign(..., exact=True)``, ``lower_bound`` is a proven lower bound on the
    optimal cost, ``gap = cost - lower_bound``, and ``certified`` says whether the gap is within the
    solver's tolerance (``cell`` is optimal).  Otherwise all three are None.
    """

    cell: np.ndarray
    grid: Grid
    points: np.ndarray
    cost: float
    finished: bool
    trace: np.ndarray
    timings: dict
    config: dict
    snapshots: list = field(default_factory=list)
    lower_bound: float | None = None
    gap: float | None = None
    certified: bool | None = None

    @property
    def xy(self) -> np.ndarray:
        return self.grid.xy(self.cell)

    @property
    def mean_sq_displacement(self) -> float:
        return self.cost / max(1, len(self.cell))

    def trace_dict(self) -> dict:
        return {c: self.trace[:, i] for i, c in enumerate(TRACE_COLUMNS)}


def assign(points, grid: Grid | None = None, *, preset: str = "balanced", normalize: str = "bbox", init="random",
           seed: int = 0, window: int | None = None, schedule=None, ratio: float | None = None, start_stride=None,
           rounds_per_stride: int = 1, final_rounds=None, offsets=None, time_budget=None, threads: int = 0,
           skip_clean: bool = True, tol_rel: float = 1e-12, snapshots: bool = False, solver: str = "geometric",
           exact: bool = False, exact_time_limit: float | None = None, device: str = "auto") -> Result:
    """Assign every point to its own grid cell, minimizing total squared displacement.

    points : (N, 2) array (for example a UMAP embedding)
    grid : default ``Grid.for_count(N)``; with more cells than points the solver also chooses which
        cells stay empty
    preset : "fast", "balanced" (default) or "quality": window 5, 8 or 12 with stride ratio sqrt 2
    normalize : "bbox", "fit" or "none" (see :func:`normalize_points`)
    init : "random" (default), "bisect", "rowsort" or the starting cell of every point
    window, schedule, ratio, start_stride, rounds_per_stride, final_rounds, offsets : the schedule
    time_budget : seconds for the whole call; the best assignment so far is returned when it expires
    threads : worker threads (0 = all, or $OMP_NUM_THREADS); results do not depend on it
    snapshots : keep the assignment after every stage
    exact : solve exactly afterwards and fill in ``lower_bound``, ``gap``, ``certified``
    device : "auto" (the GPU if there is one and the options allow it), "gpu" or "cpu".  On the GPU
        the random start is another permutation, so the result differs but is equally good.
    """
    if device not in _DEVICES:
        raise ValueError("device must be 'cpu', 'gpu' or 'auto'")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    if normalize not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {sorted(SOLVERS)}")
    time_budget = _check_budget(time_budget)
    exact_time_limit = _check_budget(exact_time_limit)
    if not isinstance(points, np.ndarray) and (hasattr(points, "__cuda_array_interface__") or getattr(points, "is_cuda", False)):
        raise TypeError("points must be in host memory")
    P = N.f64s(points)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    n = len(P)
    if grid is None:
        grid = Grid.for_count(max(n, 1))
    cfg = PRESETS[preset]
    o = N.Options()
    N.lib.ss_options_default(C.byref(o))
    o.preset = ("fast", "balanced", "quality").index(preset)
    o.normalize = MODES.index(normalize)
    keep = [P]
    if isinstance(init, str):
        if init not in _INITS:
            raise ValueError("init must be 'random', 'bisect', 'rowsort' or an array")
        o.init = _INITS[init]
    else:
        cells = np.array(init, dtype=np.int64)
        if cells.shape != (n,):
            raise ValueError("explicit init must have one cell per point")
        _check_cells(cells, grid.n_cells)
        cells = N.i32s(cells)
        keep.append(cells)
        o.init, o.init_cells = 3, N.ptr(cells, N.P_i32)
    o.seed = int(seed)
    o.window = 0 if window is None else int(window)
    sched = cfg["schedule"] if schedule is None else schedule
    code, rows = _schedule(sched)
    o.schedule = code
    if rows is not None:
        keep.append(rows)
        o.stages, o.n_stages = N.ptr(rows, N.P_i32), len(rows)
    o.ratio = math.nan if ratio is None else float(ratio)
    o.start_stride = 0 if start_stride is None else int(start_stride)
    o.rounds_per_stride = int(rounds_per_stride)
    o.final_rounds = -1 if final_rounds is None else int(final_rounds)
    if offsets is not None:
        offs = N.i32s(np.asarray(offsets).reshape(-1, 2))
        keep.append(offs)
        o.offsets, o.n_offsets = N.ptr(offs, N.P_i32), len(offs)
    o.time_budget = math.nan if time_budget is None else time_budget
    o.threads = int(threads)
    o.skip_clean = int(bool(skip_clean))
    o.tol_rel = float(tol_rel)
    o.snapshots = int(bool(snapshots))
    o.solver = SOLVERS[solver]
    o.exact = int(bool(exact))
    o.exact_time_limit = math.nan if exact_time_limit is None else exact_time_limit
    o.device = _DEVICES[device]
    h = C.c_void_p()
    N.check(N.lib.ss_assign(N.ptr(P, N.P_f64), n, grid._h, C.byref(o), C.byref(h)))
    try:
        k = C.c_size_t()
        cell = N.copy_i32(N.lib.ss_result_cell(h, C.byref(k)), k.value)
        pts = N.copy_f64(N.lib.ss_result_points(h, C.byref(k)), 2 * k.value).reshape(-1, 2)
        cost, fin, win, dev = N.f64(), N.i32(), C.c_size_t(), N.i32()
        N.check(N.lib.ss_result_summary(h, C.byref(cost), C.byref(fin), C.byref(win), C.byref(dev)))
        tm = np.zeros(5)
        N.check(N.lib.ss_result_timings(h, N.ptr(tm, N.P_f64)))
        trace = N.copy_f64(N.lib.ss_result_trace(h, C.byref(k)), 11 * k.value).reshape(-1, 11)
        stages = N.copy_i32(N.lib.ss_result_stages(h, C.byref(k)), 4 * k.value).reshape(-1, 4)
        snaps = []
        for i in range(N.lib.ss_result_n_snapshots(h)):
            name = C.c_char_p()
            cells_i = N.lib.ss_result_snapshot(h, i, C.byref(name), C.byref(k))
            snaps.append((name.value.decode(), N.copy_i32(cells_i, k.value)))
        lb, gap, cert = N.f64(), N.f64(), N.i32()
        bound = N.lib.ss_result_bound(h, C.byref(lb), C.byref(gap), C.byref(cert)) == 0
        phases, solved = N.i64(), N.i64()
        gname = N.lib.ss_result_gpu(h, C.byref(phases), C.byref(solved)).decode()
        fallback = N.lib.ss_result_fallback(h).decode()
        sc, tol, nr = N.f64(), N.f64(), C.c_size_t()
        exact_info = None
        if N.lib.ss_result_exact_info(h, C.byref(sc), C.byref(tol), C.byref(nr)) == 0:
            rounds = []
            for i in range(nr.value):
                s = N.RoundStats()
                N.check(N.lib.ss_result_exact_round(h, i, C.byref(s)))
                rounds.append(N.round_dict(s))
            exact_info = dict(shufflesnap_cost=float(sc.value), rounds=rounds, tolerance=float(tol.value))
    finally:
        N.lib.ss_result_free(h)
    config = dict(preset=preset, normalize=normalize, init=init if isinstance(init, str) else "explicit", seed=seed,
                  window=int(win.value), schedule=sched if isinstance(sched, str) else "custom",
                  ratio=cfg["ratio"] if ratio is None else float(ratio), start_stride=start_stride,
                  rounds_per_stride=rounds_per_stride, final_rounds=final_rounds, time_budget=time_budget,
                  threads=threads, skip_clean=skip_clean, tol_rel=tol_rel, solver=solver, stages=stages.tolist(),
                  exact=exact, exact_time_limit=exact_time_limit, device="gpu" if dev.value == 1 else "cpu")
    if gname:
        config["gpu"] = dict(name=gname, phases=int(phases.value), windows_solved=int(solved.value))
    if fallback:
        config["fallback"] = fallback
    if exact_info is not None:
        config["exact_info"] = exact_info
    timings = dict(zip(("normalize_s", "init_s", "solve_s", "exact_s", "total_s"), map(float, tm)))
    return Result(cell=cell, grid=grid, points=pts, cost=float(cost.value), finished=bool(fin.value), trace=trace,
                  timings=timings, config=config, snapshots=snaps, lower_bound=float(lb.value) if bound else None,
                  gap=float(gap.value) if bound else None, certified=bool(cert.value) if bound else None)
