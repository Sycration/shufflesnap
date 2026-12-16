import numpy as np, pytest
from scipy.optimize import linear_sum_assignment
import shufflesnap_gpu as sg
import cuda


def excess(P, Q, A):
    """Worst relative excess over the optimum; fails on anything but a permutation."""
    worst = 0
    for i in range(len(P)):
        q = (Q if Q.ndim == 2 else Q[i]).astype(float)
        n = len(q)
        assert (np.sort(A[i]) == np.arange(n)).all()
        c = ((P[i].astype(float)[:, None] - q[None]) ** 2).sum(-1)
        r, k = linear_sum_assignment(c)
        best, got = c[r, k].sum(), c[np.arange(n), A[i]].sum()
        worst = max(worst, (got - best) / max(c.max() * n, 1e-30))
    return worst


def clouds(rng, kind, shape):
    if kind == "uniform": return rng.random(shape)
    if kind == "heavy": return rng.standard_cauchy(shape)
    if kind == "line": return rng.random(shape) * [1, 0] + 3
    if kind == "integer": return rng.integers(0, 3, shape)
    if kind == "clusters": return rng.integers(0, 2, shape) * 100 + rng.normal(size=shape)
    if kind == "same": return np.ones(shape)
    if kind == "far": return rng.random(shape) + 1000


KINDS = ["uniform", "heavy", "line", "integer", "clusters", "same", "far"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 64, 65, 128, 256])
def test_points(n, kind):
    rng = np.random.default_rng(n)
    P = clouds(rng, kind, (40, n, 2)).astype(np.float32)
    for other in ("uniform", kind):
        Q = clouds(rng, other, (40, n, 2)).astype(np.float32)
        assert excess(P, Q, sg.solve_lap(P, Q)) < 1e-6
    assert excess(P, Q[0], sg.solve_lap(P, Q[0])) < 1e-6


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("w", [5, 8, 12, 16])
def test_grid(w, ordered, kind):
    rng = np.random.default_rng(w)
    Q = np.stack([np.arange(w * w) % w, np.arange(w * w) // w], -1)
    P = (clouds(rng, kind, (60, w * w, 2)) * w).astype(np.float32)
    P[30:] = Q + rng.normal(size=(30, w * w, 2)) * rng.random((30, 1, 1)) * 2  # nearly solved
    assert excess(P, Q, sg.solve_lap(P, window=w, ordered=ordered)) < 1e-6


def test_many_problems_repeatable():
    P = np.random.default_rng(0).random((100_000, 64, 2)).astype(np.float32)
    a = sg.solve_lap(P, window=8)
    assert (np.sort(a, 1) == np.arange(64)).all()
    assert (a == sg.solve_lap(P, window=8)).all()


@cuda.needed
def test_device_arrays():
    rng = np.random.default_rng(1)
    P, Q = (rng.random((500, 64, 2)).astype(np.float32) for _ in range(2))
    out = cuda.Array((500, 64), np.int32)
    sg.solve_lap(cuda.Array.of(P), cuda.Array.of(Q), out=out)
    assert (out.get() == sg.solve_lap(P, Q)).all()


def test_errors():
    P = np.zeros((2, 64, 2), np.float32)
    for args, kw in [((P,), {}), ((P[0], P[0]), {}), ((P, P[:, :5]), {}), ((P,), dict(window=7)), ((P,), dict(window=5)),
                     ((np.full_like(P, np.nan), P), {}), ((np.zeros((1, 257, 2)),) * 2, {})]:
        with pytest.raises(ValueError):
            sg.solve_lap(*args, **kw)
