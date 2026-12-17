"""ShuffleSnap: point-to-grid assignment by strided windowed exact reassignment.

Assigns 2D points (for example a UMAP or t-SNE layout) one-to-one to the cells of a grid,
minimizing the total squared distance the points move.  This package calls the compiled Rust
library (C interface) bundled with it; the GPU engine runs on Vulkan, Metal or DirectX 12.
"""
from . import exact, gpu, kernels, reference
from .api import (PRESETS, TRACE_COLUMNS, Result, assign, build_schedule, default_offsets, initial_assignment,
                  run_schedule)
from .grid import Grid
from .metrics import assignment_cost, displacement_stats, validate_assignment
from .normalize import normalize_points

__version__ = "0.6.0"

__all__ = ["assign", "Result", "Grid", "normalize_points", "build_schedule", "default_offsets",
           "initial_assignment", "run_schedule", "validate_assignment", "assignment_cost", "displacement_stats",
           "TRACE_COLUMNS", "PRESETS", "exact", "gpu", "kernels", "reference", "__version__"]
