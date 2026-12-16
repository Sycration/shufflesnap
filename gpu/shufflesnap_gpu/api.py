"""Public interface; mirrors the CPU package's ``shufflesnap.assign`` where it overlaps."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import _native

PRESETS = {
    "fast": dict(window=5, ratio=2 ** 0.5),
    "balanced": dict(window=8, ratio=2 ** 0.5),
    "quality": dict(window=12, ratio=2 ** 0.5),
    "best": dict(window=16, ratio=2 ** 0.5),
}
WINDOWS = (5, 8, 12, 16)


class Grid:
    """Usable cells of a ``width x height`` lattice; ``mask`` is None when all are usable.

    Cell ids enumerate the usable cells in row-major order, as in the CPU package (whose
    ``Grid`` objects are accepted by :func:`assign` too).
    """

    def __init__(self, width, height, mask=None, pitch=(1.0, 1.0)):
        self.width, self.height = int(width), int(height)
        self.pitch = (float(pitch[0]), float(pitch[1]))
        if self.width < 1 or self.height < 1 or min(self.pitch) <= 0:
            raise ValueError("width, height and pitch must be positive")
        if mask is not None:
            mask = np.ascontiguousarray(mask, dtype=bool)
            if mask.shape != (self.height, self.width):
                raise ValueError("mask must have shape (height, width)")
            if mask.all():
                mask = None
            elif not mask.any():
                raise ValueError("mask has no usable cells")
        self.mask = mask
        self.n_cells = self.width * self.height if mask is None else int(np.count_nonzero(mask))

    @classmethod
    def rectangle(cls, width, height, pitch=(1.0, 1.0)):
        return cls(width, height, None, pitch)

    @classmethod
    def for_count(cls, n, aspect=1.0, partial="center", pitch=(1.0, 1.0)):
        """Smallest lattice with ``width/height ~ aspect`` holding ``n`` cells; ``partial`` is
        "center"/"start" (exactly n cells, short last row) or "free" (solver picks the empties)."""
        n = int(n)
        if n < 1:
            raise ValueError("n must be positive")
        if partial not in ("center", "start", "free"):
            raise ValueError("partial must be 'center', 'start' or 'free'")
        width = max(1, math.ceil(math.sqrt(n * float(aspect))))
        height = math.ceil(n / width)
        extra = width * height - n
        mask = None
        if extra and partial != "free":
            mask = np.ones((height, width), dtype=bool)
            r = width - extra
            a = (width - r) // 2 if partial == "center" else 0
            mask[-1] = False
            mask[-1, a:a + r] = True
        return cls(width, height, mask, pitch)

    @classmethod
    def from_mask(cls, mask, pitch=(1.0, 1.0)):
        mask = np.asarray(mask).astype(bool)
        return cls(mask.shape[1], mask.shape[0], mask, pitch)

    @cached_property
    def rank(self):
        """Cell id of every lattice position, -1 where masked; None when all are usable."""
        if self.mask is None:
            return None
        if self.mask[:-1].all():  # only the last row is short, as in for_count()
            r = np.arange(self.mask.size, dtype=np.int32).reshape(self.mask.shape)
            last = self.mask[-1]
            r[-1] = np.where(last, r[-1, 0] + np.cumsum(last) - 1, -1)
            return r
        m = self.mask.ravel()
        return np.where(m, np.cumsum(m, dtype=np.int32) - 1, -1).astype(np.int32)

    @cached_property
    def cells(self):
        """Row-major lattice index of every cell id; None when the two coincide."""
        return None if self.mask is None else np.flatnonzero(self.mask)

    def xy(self, cell):
        q = np.asarray(cell) if self.mask is None else self.cells[cell]
        return np.stack([q % self.width, q // self.width], axis=-1).astype(np.int32)

    @cached_property
    def box(self):
        if self.mask is None:
            return (0, 0, self.width - 1, self.height - 1)
        c, r = np.flatnonzero(self.mask.any(0)), np.flatnonzero(self.mask.any(1))
        return (c[0], r[0], c[-1], r[-1])

    def __repr__(self):
        return f"Grid(width={self.width}, height={self.height}, n_cells={self.n_cells}, pitch={self.pitch})"


def default_offsets(window):
    h = window // 2
    return np.array([[0, 0], [0, h], [h, 0], [h, h]], dtype=np.int32)


def _strides(length, window, ratio):
    s = 1
    while window * s < length:
        s *= 2
    out, x = [], float(s)
    while x > 1 + 1e-9:
        out.append(max(1, int(round(x))))
        x /= ratio
    return out


def build_schedule(width, height, window, ratio=2 ** 0.5, final_rounds=None):
    """Stage table (sx, sy, rounds, stop when nothing moves); the CPU package's schedule."""
    if not ratio > 1:
        raise ValueError("ratio must be > 1")
    sx, sy = _strides(width, window, ratio), _strides(height, window, ratio)
    n = max(len(sx), len(sy))
    sx += [1] * (n - len(sx))
    sy += [1] * (n - len(sy))
    out = []
    for a, b in zip(sx, sy):
        if (a, b) != (1, 1) and (not out or out[-1][:2] != (a, b)):
            out.append((a, b, 1, 0))
    out.append((1, 1, -1 if final_rounds is None else int(final_rounds), 1))
    return np.array(out, dtype=np.int32)


@dataclass
class Result:
    """``cell[i]`` is the cell of point i (host array, or the device array passed as ``out``);
    ``cost`` the total squared displacement in grid units."""
    cell: object
    grid: Grid
    cost: float
    timings: dict
    stats: dict
    map: tuple  # normalized = (ax * x + bx, ay * y + by)
    trace: np.ndarray | None = None

    @property
    def xy(self):
        return self.grid.xy(self.cell)


def _device_out(out):
    """The same for an output array, which must be one."""
    dev = _device_array(out)
    if dev is None:
        raise ValueError("out must be a CUDA array")
    return dev


def _device_array(a):
    """(pointer, shape, dtype) of a CUDA array (CuPy, PyTorch, ...), or None for host data."""
    if isinstance(a, np.ndarray):
        return None
    itf = getattr(a, "__cuda_array_interface__", None)
    if itf is None:
        if getattr(a, "is_cuda", False) and hasattr(a, "data_ptr"):  # a PyTorch tensor
            shape, dt = tuple(a.shape), np.dtype(str(a.dtype).rpartition(".")[2])
            if not a.is_contiguous():
                raise ValueError("device arrays must be C-contiguous")
            return a.data_ptr(), shape, dt
        return None
    dt, shape = np.dtype(itf["typestr"]), tuple(itf["shape"])
    st = itf.get("strides")
    if st is not None and tuple(st) != tuple(int(np.prod(shape[i + 1:])) * dt.itemsize for i in range(len(shape))):
        raise ValueError("device arrays must be C-contiguous")
    return itf["data"][0], shape, dt


def assign(points, grid=None, *, preset="balanced", normalize="bbox", init="random", seed=0, window=None, ratio=None,
           schedule=None, offsets=None, final_rounds=None, skip_clean=True, out=None, trace=False, _start=2, _barriers=0):
    """Assign every point to its own grid cell, minimizing total squared displacement.

    points : (N, 2) float32/float64, a NumPy array or any CUDA array (used without a copy)
    grid : ``Grid`` of this package or of the CPU package; default ``Grid.for_count(N)``
    preset, window, ratio, schedule, offsets : as in the CPU package; windows 5, 8, 12, 16
    init : "random" (seeded, generated on the device) or the starting cell of every point
    out : optional int32 CUDA array of N entries that receives the cells on the device
    trace : record per-phase counts and times (serializes the phases, so it is slower)
    """
    cfg = PRESETS[preset]
    window = int(cfg["window"] if window is None else window)
    ratio = cfg["ratio"] if ratio is None else float(ratio)
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}")
    dev = _device_array(points)
    keep = []
    if dev is None:
        P = np.asarray(points)
        P = np.ascontiguousarray(P, dtype=np.float32 if P.dtype == np.float32 else np.float64)
        ptr, shape, dt = P.ctypes.data, P.shape, P.dtype
        keep.append(P)
    else:
        ptr, shape, dt = dev
        if dt not in (np.float32, np.float64):
            raise ValueError("device points must be float32 or float64")
    if len(shape) != 2 or shape[1] != 2 or shape[0] < 1:
        raise ValueError("points must have shape (n, 2)")
    N = shape[0]
    if grid is None:
        grid = Grid.for_count(N)
    elif not isinstance(grid, Grid):
        grid = Grid(grid.width, grid.height, grid.mask, grid.pitch)
    if N > grid.n_cells:
        raise ValueError(f"{N} points do not fit into {grid.n_cells} cells")
    stages = build_schedule(grid.width, grid.height, window, ratio, final_rounds) if schedule is None else schedule
    stages = np.ascontiguousarray(stages, dtype=np.int32).reshape(-1, 4)
    if len(stages) == 0 or (stages[:, :2] < 1).any() or ((stages[:, 2] < 0) & (stages[:, 3] == 0)).any():
        raise ValueError("stages need strides >= 1, and unlimited rounds need stop=1")
    default = default_offsets(window)
    offs = default if offsets is None else np.ascontiguousarray(offsets, dtype=np.int32).reshape(-1, 2)
    p = _native.Problem()
    p.points, p.is_float32, p.points_on_device = ptr, dt == np.float32, dev is not None
    p.n, p.cells, p.width, p.height = N, grid.n_cells, grid.width, grid.height
    if grid.mask is not None:
        p.mask = grid.rank.ctypes.data
    p.pitch[:], p.cell_box[:] = grid.pitch, [float(v) for v in grid.box]
    p.normalize = {"none": 0, "bbox": 1, "fit": 2}[normalize]
    if not isinstance(init, str):
        pos = np.ascontiguousarray(init, dtype=np.int32)
        if pos.shape != (N,) or pos.min() < 0 or pos.max() >= grid.n_cells or np.bincount(pos).max() > 1:
            raise ValueError("init must give every point its own cell")
        p.init = pos.ctypes.data
        keep.append(pos)
    elif init != "random":
        raise ValueError("init must be 'random' or an array of cells")
    p.seed, p.window = seed, window
    p.n_stages, p.stages, p.n_offsets, p.offsets = len(stages), stages.ctypes.data, len(offs), offs.ctypes.data
    p.default_offsets = np.array_equal(offs, default)
    p.skip_clean = bool(skip_clean) and bool(p.default_offsets)
    p.start_kind, p.barriers = _start, int(_barriers)
    if out is None:
        cell = np.empty(N, dtype=np.int32)
        p.out_cell = cell.ctypes.data
    else:
        optr, oshape, odt = _device_out(out)
        if oshape != (N,) or odt != np.int32:
            raise ValueError("out must be an int32 device array of shape (n,)")
        cell, p.out_cell, p.out_on_device = out, optr, 1
    tr = None
    if trace:
        tr, tm, stp = np.zeros((4096, 8), np.int32), np.zeros(4096), np.zeros(4096, np.int64)
        p.max_trace, p.trace = 4096, tr.ctypes.data
        if trace != "counts":
            p.phase_times = tm.ctypes.data
        if trace == "steps":
            p.count_steps, p.steps = 1, stp.ctypes.data
    r = _native.solve(p)
    if trace:
        k = min(r.phases, 4096)
        tr = np.rec.fromarrays([*tr[:k].T, tm[:k], stp[:k]], names="stage,round,offset,sx,sy,solved,improved,moved,seconds,steps")
    return Result(cell, grid, r.cost, dict(setup_s=r.setup_s, solve_s=r.solve_s, total_s=r.total_s),
                  dict(phases=r.phases, windows_solved=r.solved, moved=r.moved, finished=bool(r.finished), window=window,
                       stages=stages.tolist()), tuple(r.map), tr)
