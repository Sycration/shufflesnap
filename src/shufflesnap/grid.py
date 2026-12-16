"""Target cell sets: rectangles, partial rectangles, and arbitrary masks.

A :class:`Grid` is a boolean mask on a ``width x height`` lattice.  ``True`` marks a
usable cell.  Lattice position ``(x, y)`` means column ``x`` and row ``y``; cell ids
enumerate the usable positions in row-major order.  Cell centers default to the
integer lattice coordinates, so one grid unit equals one cell pitch.  A different
``pitch`` gives anisotropic cells (for example 4:3 thumbnails) without changing the
lattice topology used by the solver.  The per-cell arrays (``index``, ``lattice``,
``centers``) are made when they are first read; the GPU engine does not need them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

__all__ = ["Grid"]


@dataclass(frozen=True, eq=False)
class Grid:
    mask: np.ndarray
    pitch: tuple = (1.0, 1.0)

    def __post_init__(self):
        mask = np.array(self.mask, dtype=bool, order="C")  # a copy: the arrays below are made from it later
        if mask.ndim != 2 or mask.shape[0] < 1 or mask.shape[1] < 1:
            raise ValueError("mask must be a non-empty 2D array (height, width)")
        if not mask.any():
            raise ValueError("mask has no usable cells")
        px, py = float(self.pitch[0]), float(self.pitch[1])
        if not (px > 0 and py > 0):
            raise ValueError("pitch must be positive")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "pitch", (px, py))

    @cached_property
    def index(self) -> np.ndarray:
        """Cell id of every lattice position, ``(height, width)`` int32, -1 where unusable."""
        index = np.full(self.mask.shape, -1, dtype=np.int32)
        index[self.mask] = np.arange(self.n_cells, dtype=np.int32)  # row-major order
        return index

    @cached_property
    def lattice(self) -> np.ndarray:
        """Column and row of every cell, ``(n_cells, 2)`` int32."""
        ys, xs = np.nonzero(self.mask)
        return np.stack([xs, ys], axis=1).astype(np.int32)

    @cached_property
    def centers(self) -> np.ndarray:
        """Coordinates of every cell, ``(n_cells, 2)`` float64."""
        return np.ascontiguousarray(self.lattice * np.array(self.pitch), dtype=np.float64)

    @cached_property
    def n_cells(self) -> int:
        return int(np.count_nonzero(self.mask))

    # ------------------------------------------------------------------ builders
    @classmethod
    def rectangle(cls, width: int, height: int, pitch=(1.0, 1.0)) -> "Grid":
        """Full ``width x height`` rectangle."""
        return cls(np.ones((int(height), int(width)), dtype=bool), pitch)

    @classmethod
    def for_count(cls, n: int, aspect: float = 1.0, partial: str = "center", pitch=(1.0, 1.0)) -> "Grid":
        """Smallest ``width x height`` lattice with ``width/height ~ aspect`` holding ``n`` cells.

        ``partial`` controls the cells beyond ``n`` in the last row:

        * ``"center"``: the last row keeps ``r`` cells centered horizontally, so the grid
          has exactly ``n`` cells (a bijection).
        * ``"start"``: the last row keeps its first ``r`` cells (left-aligned).
        * ``"free"``: the full rectangle is kept; the solver chooses which cells stay empty.
        """
        n = int(n)
        if n < 1:
            raise ValueError("n must be positive")
        if partial not in ("center", "start", "free"):
            raise ValueError("partial must be 'center', 'start' or 'free'")
        width = max(1, int(math.ceil(math.sqrt(n * float(aspect)))))
        height = int(math.ceil(n / width))
        mask = np.ones((height, width), dtype=bool)
        extra = width * height - n
        if extra and partial != "free":
            r = width - extra
            mask[-1, :] = False
            start = (width - r) // 2 if partial == "center" else 0
            mask[-1, start:start + r] = True
        return cls(mask, pitch)

    @classmethod
    def from_mask(cls, mask, pitch=(1.0, 1.0)) -> "Grid":
        """Arbitrary mask; ``True`` (or nonzero) marks usable cells."""
        return cls(np.asarray(mask).astype(bool), pitch)

    @classmethod
    def disk(cls, n: int, pitch=(1.0, 1.0)) -> "Grid":
        """Disk-shaped mask with exactly ``n`` cells (outermost cells trimmed by angle)."""
        n = int(n)
        r = math.sqrt(n / math.pi) + 2
        size = int(2 * math.ceil(r) + 1)
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size]
        d2 = (xx - c) ** 2 + (yy - c) ** 2
        ang = np.arctan2(yy - c, xx - c)
        order = np.lexsort((ang.ravel(), d2.ravel()))
        mask = np.zeros(size * size, dtype=bool)
        mask[order[:n]] = True
        mask = mask.reshape(size, size)
        rows = np.nonzero(mask.any(1))[0]
        cols = np.nonzero(mask.any(0))[0]
        return cls(mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], pitch)

    @classmethod
    def from_image(cls, image, n: int, threshold: float = 0.5, invert: bool = False, pitch=(1.0, 1.0)) -> "Grid":
        """Mask shaped like a grayscale image (dark = inside) with exactly ``n`` cells.

        The image is resampled so that about ``n`` lattice cells fall inside the shape;
        the cells nearest the shape boundary are then added or removed (by distance to
        the thresholded shape, ties broken by position) to reach exactly ``n``.
        """
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        if img.max() > 1.0:
            img = img / 255.0
        inside = img < threshold
        if invert:
            inside = ~inside
        frac = inside.mean()
        if frac <= 0:
            raise ValueError("image has no inside pixels")
        h0, w0 = inside.shape
        scale = math.sqrt(n / (frac * h0 * w0))
        best = None
        for _ in range(40):
            H = max(1, int(round(h0 * scale)))
            W = max(1, int(round(w0 * scale)))
            yi = np.minimum(((np.arange(H) + 0.5) / H * h0).astype(int), h0 - 1)
            xi = np.minimum(((np.arange(W) + 0.5) / W * w0).astype(int), w0 - 1)
            sub = img[np.ix_(yi, xi)]
            m = (sub < threshold) if not invert else (sub >= threshold)
            cnt = int(m.sum())
            best = (sub, m, H, W)
            if cnt >= n:
                break
            scale *= 1.02
        sub, m, H, W = best
        # signed "depth" score: gray value relative to threshold, used to trim/extend.
        score = (threshold - sub) if not invert else (sub - threshold)
        order = np.lexsort((np.arange(H * W), -score.ravel()))
        mask = np.zeros(H * W, dtype=bool)
        mask[order[:n]] = True
        mask = mask.reshape(H, W)
        rows = np.nonzero(mask.any(1))[0]
        cols = np.nonzero(mask.any(0))[0]
        return cls(mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], pitch)

    # --------------------------------------------------------------- properties
    @property
    def width(self) -> int:
        return int(self.mask.shape[1])

    @property
    def height(self) -> int:
        return int(self.mask.shape[0])

    def xy(self, cell) -> np.ndarray:
        """Column and row of the given cells: ``lattice[cell]``, without making ``lattice`` if possible."""
        if "lattice" in self.__dict__ or not self.mask[:-1].all():
            return self.lattice[cell]
        cell = np.asarray(cell)  # full rows, except maybe the last
        out = np.empty(cell.shape + (2,), dtype=np.int32)
        np.floor_divide(cell, self.width, out=out[..., 1], casting="same_kind")
        np.subtract(cell, out[..., 1] * self.width, out=out[..., 0], casting="same_kind")
        last = out[..., 1] == self.height - 1
        out[last, 0] = np.flatnonzero(self.mask[-1])[out[last, 0]]
        return out

    def __repr__(self) -> str:
        return f"Grid(width={self.width}, height={self.height}, n_cells={self.n_cells}, pitch={self.pitch})"
