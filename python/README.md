# ShuffleSnap for Python

Assigns 2D points (for example a UMAP or t-SNE layout) one-to-one to the cells of a grid,
minimizing the total squared distance the points move.  The package calls the compiled Rust
library bundled in the wheel; it has the API of the original `shufflesnap` package.

```python
import numpy as np
import shufflesnap as ss

xy = np.random.default_rng(0).normal(size=(100_000, 2))  # your embedding
res = ss.assign(xy)                  # near-square grid with exactly N cells
res.xy                               # (N, 2) integer column/row of every point
res.cost / len(xy)                   # mean squared displacement, in cell units
res.config["device"]                 # "gpu" or "cpu"
```

`assign(..., device="auto")` (the default) runs on the GPU when there is one (Vulkan, Metal or
DirectX 12) and the options allow it; `device="cpu"` gives the same result on every machine.
`exact=True` adds the certified exact solver.  `shufflesnap.gpu.solve_lap` solves batches of small
assignment problems on the GPU, and `shufflesnap.kernels` has the lower-level kernels.

One wheel per platform serves every Python 3 version from 3.9: Linux (x86-64, aarch64; glibc 2.17
or newer), macOS (x86-64, Apple silicon), Windows (x86-64, ARM64) and Android (x86-64, arm64).
