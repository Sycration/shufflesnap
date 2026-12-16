# Changelog

## 0.6.0 (2026-12-15)

- `assign` solves on an NVIDIA or Apple silicon GPU if the GPU extra is installed: a million points take 8 ms on an
  RTX 5090 and 35 ms on an M4 Max. The engine is the new package `shufflesnap-gpu` (`gpu/` in the repository), installed by `pip install "shufflesnap[gpu]"`
  on Linux x86-64 (Pascal and newer GPUs, no CUDA toolkit needed) and on Macs with Apple silicon (macOS 13 and
  newer). `device="gpu"` raises an error if there is no GPU to use, and `device="cpu"` gives the same results as before,
  as does an installation without the extra.
- The macOS wheels run on all cores (they used one): 1.5 s instead of 18 s for a million points on an M4 Max. The results
  are the same. They use Grand Central Dispatch, so no OpenMP library is loaded next to PyTorch's or scikit-learn's.
- The arrays of `Grid` (`index`, `lattice`, `centers`) are made when they are first read, and `Grid.xy(cell)` is new.
- `Result.config` has a new key, `device`.

## 0.5.0 (2026-12-13)

- `shufflesnap.exact` has a new solver and no longer needs OR-Tools or SciPy; it works with
  the base install (the `exact` extra is kept, empty). `solve_certified` keeps its arguments
  and result keys, and `assign(exact=True)` is unchanged. It is 18 to 92 times faster on the
  30 benchmark instances with 100k points (median 63 times: 1.9 s instead of 166 s; uniform
  0.6 s instead of 23 s), and at 1M uniform points it takes 18 s and 0.3 GB instead of 11 min
  and 4.2 GiB. On one core with the ShuffleSnap start included, the median at 100k points
  is 6.7 s instead of 117 s. 10M uniform points are certified in 344 s with 3.4 GB. All 276 optima stored
  for the paper are reproduced to within 3e-10 of their cost. What changed:
  - starting cell potentials come from one Poisson solve on the ShuffleSnap displacement
    field (`exact.displacement_potential`);
  - the candidate arcs are solved by a compiled epsilon-scaling auction in real arithmetic
    instead of OR-Tools' integer min-cost flow; surplus cells are handled inside the auction;
  - after a pricing pass, points that gain a better arc are re-placed by shortest augmenting
    paths instead of re-solving everything, and later pricing passes visit only the points
    that were touched;
  - the pricing pass is a branch and bound over a quadtree with a plane bound per node
    instead of a scan over 16 x 16 blocks. It finds the same exact minimum; the pricing
    passes of a solve with 1M clustered points take 0.7 s instead of 25 s. `block` is now
    the leaf size and defaults to 8;
  - the certificate is the same global Lagrangian bound. `tolerance` is now
    `rel_gap * cost` (or the rounding error of the bound when that is larger) instead of
    `max(rel_gap * cost, 4 N / S)` with the integer scale `S`;
  - per-round statistics changed: `step`, `bids`, `paths`, `pops`, `priced` and `t_solve`
    replace `scale`, `t_mcf` and `t_spfa`. `exact.candidate_edges` and the `_core.spfa`
    kernel are gone; `_core.Auction` and `_core.dual_prices` are new. `max_rounds` defaults
    to 200 (rounds are cheap now), and `exact_time_limit` is checked inside the solve, not
    only between rounds.
- `shufflesnap.reference` rewritten to read more easily (about 55 lines of code instead of 70):
  a window is now the group of cells that share a residue class and a tile, and the window
  solve is its own function, `solve_window`. `coarse_stages` is now `schedule`, and `windows`
  takes cell coordinates instead of the mask. Results are unchanged: it still reproduces the
  kernel's assignments exactly (tested).

## 0.4.0 (2026-10-06)

Complete rewrite with a new API; not compatible with 0.3.0. `snap_to_grid`,
`window_cleanup`, `default_stride_schedule` and `linear_sum_assignment` are gone; use
`shufflesnap.assign(xy, ...)`, which returns a `Result`. Releases up to 0.3.0 remain on PyPI
and their source is in the Git history (tag `v0.3.0`).

- Strided windowed exact reassignment (C++/OpenMP kernel, nanobind bindings).
- Presets `fast` (5x5 windows), `balanced` (8x8, default) and `quality` (12x12), all with
  stride ratio sqrt 2, chosen on development instances with the geometric window solver so that
  `fast` and `balanced` take about as long as BSP-OT with 16 and 64 plans. The
  former `baseline` preset (6x6 windows, halving strides) was removed; it remains available as
  `window=6, schedule="halving"`. Windows up to 32x32 can be set explicitly.
- Grids: rectangles, exact-fit partial rows, surplus cells, disks, arbitrary masks, image masks,
  anisotropic pitch.
- Optional certified exact solver (`shufflesnap.exact`, requires OR-Tools and SciPy).
- `assign(..., exact=True)` runs the certified exact solver seeded by the ShuffleSnap result
  and reports `lower_bound`, `gap` and `certified` on `Result` (`exact_time_limit` caps it).
- Window solvers (`solver=`): `geometric` (default; exact shortest augmenting paths started
  from closed-form per-axis optimal-transport duals, 2-6x faster than `hungarian_greedy`,
  which made full runs 6-8x faster at 100k points with the same results up to ties),
  `auction` (eps-scaled auction warm start, exact finish), `hungarian`, `hungarian_greedy`,
  `jv`.
- Serial NumPy/SciPy reference implementation (`shufflesnap.reference`), tested to reproduce
  the compiled kernel's assignments exactly.
- Fix: `time_budget=0` (or a budget used up by normalization and the start) ran the whole
  schedule; it now returns the start. Negative and NaN budgets are rejected.
- Test documenting that masks can disconnect exchanges between usable cells.
- `run_schedule` rejects empty stage tables, strides below 1, and stages with unlimited rounds
  and no stop rule unless a time budget bounds them (such a stage never returned).
