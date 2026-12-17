"""The GPU engine through the package, if there is a GPU (on CI: Mesa's lavapipe)."""
import numpy as np
import pytest

import shufflesnap as ss

needs_gpu = pytest.mark.skipif(not ss.gpu.available(), reason="no GPU")


@needs_gpu
@pytest.mark.parametrize("preset", ["fast", "balanced", "quality"])
def test_assign_on_the_gpu(preset):
    P = np.random.default_rng(0).normal(size=(3000, 2))
    for grid in (None, ss.Grid.for_count(3000, partial="free"), ss.Grid.disk(3100)):
        r = ss.assign(P, grid, preset=preset, device="gpu")
        assert r.config["device"] == "gpu"
        ss.validate_assignment(r.cell, len(P), r.grid)
        assert r.cost == pytest.approx(ss.assignment_cost(r.points, r.grid, r.cell), rel=1e-9)
        c = ss.assign(P, grid, preset=preset, device="cpu")
        assert r.cost == pytest.approx(c.cost, rel=0.02)


@needs_gpu
def test_solve_lap_on_the_gpu():
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(1)
    P = (rng.random((50, 64, 2)) * 8).astype(np.float32)
    A = ss.gpu.solve_lap(P, window=8)
    Q = np.stack([np.arange(64) % 8, np.arange(64) // 8], -1)
    for i in range(len(P)):
        c = ((P[i].astype(float)[:, None] - Q[None]) ** 2).sum(-1)
        r, k = linear_sum_assignment(c)
        assert c[np.arange(64), A[i]].sum() <= c[r, k].sum() + 1e-3
