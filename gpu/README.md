# shufflesnap-gpu

The NVIDIA GPU engine of [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap): one-to-one assignment
of 2D points to grid cells with the least total squared displacement. Most people want it through the main package:

```bash
pip install "shufflesnap[gpu]"
```

```python
import shufflesnap as ss
res = ss.assign(xy, device="gpu")
```

Used directly, it skips the host-side bookkeeping of the main package and works on device arrays:

```python
import shufflesnap_gpu as sg
r = sg.assign(points)          # NumPy, CuPy or PyTorch (CUDA) points; presets fast, balanced, quality, best
r.cell, r.cost
sg.assign(points, out=cells)   # write the cells to an int32 device array instead

sg.solve_lap(P, Q)             # many small exact matchings: (batch, n, 2) x (batch, n, 2), n <= 256
sg.solve_lap(P, window=8)      # 64 points to the cells of an 8 x 8 grid, faster

sg.available(), sg.device_info()
sg.release()                   # free the buffers kept between calls
```

## Requirements

- Linux x86-64 (or WSL2) with an NVIDIA driver, version 525 or newer. No CUDA toolkit and no compiler.
- A Pascal GPU (GTX 10 series, 2016) or newer. The wheel has machine code for compute capability 6.0, 7.x,
  8.x, 9.0, 10.x and 12.x, and PTX that the driver compiles for later ones.
- About 28 bytes of GPU memory per grid cell: 28 MB for a million, 28 GB for a billion. A problem that does not fit raises `MemoryError`.

The computation is plain 32-bit integer and float arithmetic; no low-precision formats are needed. Two things
depend on the GPU's generation, and neither changes the result: warp reductions are one instruction from
Ampere on and five shuffles before, and the single-launch mode for small and medium grids needs Volta or newer (Pascal
runs one launch per tiling).

It uses the first visible GPU (`CUDA_VISIBLE_DEVICES` picks another), one call at a time per process. Tuned on an RTX 5090.
**The code for older GPUs was tested by having the driver compile it for an RTX 5090, not on the older GPUs themselves.**

## Building

```bash
NVCC=/usr/local/cuda-12.8/bin/nvcc python build_lib.py          # all architectures, about 1.5 minutes
NVCC=/usr/local/cuda-12.8/bin/nvcc python build_lib.py native   # this machine's GPU only
pytest tests                                                    # needs a GPU
```

The full list needs CUDA 12.8 or 12.9 and a g++ it accepts (up to 14; set `CXX`); CUDA 13 no longer compiles for GPUs before Turing.
`python build_lib.py ptx60 old.so` and `SHUFFLESNAP_GPU_LIB=old.so pytest tests` run the tests with the Pascal code.

| | |
|---|---|
| `src/lap_core.cuh`, `src/lap_points.cuh` | the exact solvers for grid windows and for arbitrary targets |
| `src/engine.cu`, `src/lap_batch.cu`, `src/engine.h` | ShuffleSnap, batched assignment, C interface |
| `shufflesnap_gpu/` | the Python package (ctypes) |

MIT license. The wheel contains NVIDIA's CUDA runtime, linked statically.
