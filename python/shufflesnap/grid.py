"""Target cell sets: rectangles, partial rectangles, and arbitrary masks.

A :class:`Grid` is a boolean mask on a ``width x height`` lattice.  ``True`` marks a usable cell.
Lattice position ``(x, y)`` means column ``x`` and row ``y``; cell ids enumerate the usable
positions in row-major order.  Cell centers default to the integer lattice coordinates, so one
grid unit equals one cell pitch.  A different ``pitch`` gives anisotropic cells (for example 4:3
thumbnails) without changing the lattice topology used by the solver.
"""
from __future__ import annotations

import ctypes as C
from functools import cached_property

import numpy as np

from . import _native as N

__all__ = ["Grid"]


class Grid:
    """Usable cells of a lattice; ``mask`` is ``(height, width)``, ``pitch`` the cell size."""

    def __init__(self, mask, pitch=(1.0, 1.0)):
        m = np.array(mask, dtype=bool, order="C")  # a copy
        if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
            raise ValueError("mask must be a non-empty 2D array (height, width)")
        px, py = float(pitch[0]), float(pitch[1])
        if not (px > 0 and py > 0):
            raise ValueError("pitch must be positive")
        h = C.c_void_p()
        u8 = np.ascontiguousarray(m, dtype=np.uint8)
        N.check(N.lib.ss_grid_new(N.ptr(u8, N.P_u8), m.shape[1], m.shape[0], px, py, C.byref(h)))
        m.setflags(write=False)
        self._h = h
        self.mask = m
        self.pitch = (px, py)

    @classmethod
    def _of(cls, h: C.c_void_p) -> "Grid":
        """A grid from a handle made by the library (which this grid then owns)."""
        w, hh, n = C.c_size_t(), C.c_size_t(), C.c_size_t()
        pitch = np.zeros(2)
        N.check(N.lib.ss_grid_shape(h, C.byref(w), C.byref(hh), C.byref(n), N.ptr(pitch, N.P_f64)))
        m = np.zeros((hh.value, w.value), dtype=np.uint8)
        N.check(N.lib.ss_grid_mask(h, N.ptr(m, N.P_u8)))
        g = cls.__new__(cls)
        mask = m.astype(bool)
        mask.setflags(write=False)
        g._h, g.mask, g.pitch = h, mask, (float(pitch[0]), float(pitch[1]))
        return g

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            N.lib.ss_grid_free(h)
            self._h = None

    def __setattr__(self, name, value):
        if name in ("mask", "pitch") and name in self.__dict__:
            raise AttributeError(f"cannot assign to field '{name}'")
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------ builders
    @classmethod
    def rectangle(cls, width: int, height: int, pitch=(1.0, 1.0)) -> "Grid":
        """Full ``width x height`` rectangle."""
        return cls(np.ones((int(height), int(width)), dtype=bool), pitch)

    @classmethod
    def for_count(cls, n: int, aspect: float = 1.0, partial: str = "center", pitch=(1.0, 1.0)) -> "Grid":
        """Smallest ``width x height`` lattice with ``width/height ~ aspect`` holding ``n`` cells;
        ``partial``: "center" or "start" (exactly ``n`` cells, short last row) or "free" (the full
        rectangle; the solver chooses which cells stay empty)."""
        if partial not in ("center", "start", "free"):
            raise ValueError("partial must be 'center', 'start' or 'free'")
        h = C.c_void_p()
        N.check(N.lib.ss_grid_for_count(int(n), float(aspect), ("center", "start", "free").index(partial),
                                        float(pitch[0]), float(pitch[1]), C.byref(h)))
        return cls._of(h)

    @classmethod
    def from_mask(cls, mask, pitch=(1.0, 1.0)) -> "Grid":
        """Arbitrary mask; ``True`` (or nonzero) marks usable cells."""
        return cls(np.asarray(mask).astype(bool), pitch)

    @classmethod
    def disk(cls, n: int, pitch=(1.0, 1.0)) -> "Grid":
        """Disk-shaped mask with exactly ``n`` cells (outermost cells trimmed by angle)."""
        h = C.c_void_p()
        N.check(N.lib.ss_grid_disk(int(n), float(pitch[0]), float(pitch[1]), C.byref(h)))
        return cls._of(h)

    @classmethod
    def from_image(cls, image, n: int, threshold: float = 0.5, invert: bool = False, pitch=(1.0, 1.0)) -> "Grid":
        """Mask shaped like a grayscale image (dark = inside) with exactly ``n`` cells."""
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 2:
            img = img[:, :, None]
        if img.ndim != 3:
            raise ValueError("image must be (height, width) or (height, width, channels)")
        img = np.ascontiguousarray(img)
        h = C.c_void_p()
        N.check(N.lib.ss_grid_from_image(N.ptr(img, N.P_f64), img.shape[0], img.shape[1], img.shape[2], int(n),
                                         float(threshold), int(bool(invert)), float(pitch[0]), float(pitch[1]),
                                         C.byref(h)))
        return cls._of(h)

    # --------------------------------------------------------------- properties
    @property
    def width(self) -> int:
        return int(self.mask.shape[1])

    @property
    def height(self) -> int:
        return int(self.mask.shape[0])

    @cached_property
    def n_cells(self) -> int:
        return int(np.count_nonzero(self.mask))

    @cached_property
    def index(self) -> np.ndarray:
        """Cell id of every lattice position, ``(height, width)`` int32, -1 where unusable."""
        return N.copy_i32(N.lib.ss_grid_index(self._h), self.width * self.height).reshape(self.height, self.width)

    @cached_property
    def lattice(self) -> np.ndarray:
        """Column and row of every cell, ``(n_cells, 2)`` int32."""
        return N.copy_i32(N.lib.ss_grid_lattice(self._h), 2 * self.n_cells).reshape(-1, 2)

    @cached_property
    def centers(self) -> np.ndarray:
        """Coordinates of every cell, ``(n_cells, 2)`` float64."""
        return N.copy_f64(N.lib.ss_grid_centers(self._h), 2 * self.n_cells).reshape(-1, 2)

    def xy(self, cell) -> np.ndarray:
        """Column and row of the given cells (any shape)."""
        c = np.asarray(cell)
        flat = N.i32s(c.ravel())
        out = np.empty((flat.size, 2), dtype=np.int32)
        N.check(N.lib.ss_grid_xy(self._h, N.ptr(flat, N.P_i32), flat.size, N.ptr(out, N.P_i32)))
        return out.reshape(c.shape + (2,))

    def __repr__(self) -> str:
        return f"Grid(width={self.width}, height={self.height}, n_cells={self.n_cells}, pitch={self.pitch})"
