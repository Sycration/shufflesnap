"""ShuffleSnap on the GPU: assign 2D points one-to-one to grid cells."""
from ._native import GPUUnavailable
from ._native import info as device_info
from ._native import release
from .api import PRESETS, WINDOWS, Grid, Result, assign, build_schedule, default_offsets
from .lap import solve_lap

__version__ = "0.6.0"


def available() -> bool:
    """Whether this machine has a GPU the package can use."""
    try:
        device_info()
    except GPUUnavailable:
        return False
    return True


__all__ = ["assign", "solve_lap", "available", "device_info", "release", "Grid", "Result", "PRESETS", "WINDOWS",
           "build_schedule", "default_offsets", "GPUUnavailable", "__version__"]
