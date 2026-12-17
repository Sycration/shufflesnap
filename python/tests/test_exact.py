import numpy as np
import pytest

import shufflesnap as ss
from shufflesnap import _core, exact

pytest.importorskip("scipy")  # only for the dense reference, exact.solve_dense


def _optimum(P, g):
    return ss.assignment_cost(P, g, exact.solve_dense(P, g))


def _clusters(rng, n, k=10, spread=0.7):
    means = rng.uniform(-10, 10, size=(k, 2))
    return means[rng.integers(0, k, n)] + rng.normal(size=(n, 2)) * spread


@pytest.mark.parametrize("dist", ["uniform", "normal", "clusters"])
@pytest.mark.parametrize("partial", ["center", "free"])
def test_certified_matches_dense(dist, partial):
    rng = np.random.default_rng(11)
    n = 700
    if dist == "uniform":
        P = rng.random((n, 2))
    elif dist == "normal":
        P = rng.normal(size=(n, 2))
    else:
        P = np.concatenate([rng.normal(size=(n // 2, 2)) * 0.1, rng.normal(size=(n - n // 2, 2)) * 0.1 + 2])
    g = ss.Grid.for_count(n, partial=partial, aspect=1.3)
    res = ss.assign(P, g, seed=0)
    ex = exact.solve_certified(res.points, g, res.cell)
    ss.validate_assignment(ex["cell"], n, g)
    opt = _optimum(res.points, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], opt, rtol=1e-9)
    assert ex["cost"] == pytest.approx(ss.assignment_cost(res.points, g, ex["cell"]))
    assert ex["lower_bound"] <= opt * (1 + 1e-12) + 1e-9
    assert ex["gap"] <= ex["tolerance"] == pytest.approx(1e-9 * ex["cost"])
    assert res.cost >= opt * (1 - 1e-12)


def test_lower_bound_valid_for_any_potentials():
    rng = np.random.default_rng(5)
    n = 400
    P = rng.random((n, 2))
    g = ss.Grid.for_count(n, partial="free")
    res = ss.assign(P, g, seed=0)
    opt = _optimum(res.points, g)
    for _ in range(5):
        v = rng.normal(size=g.n_cells) * 3
        lb = exact.lower_bound(res.points, g, v, res.cell)[0]
        assert lb <= opt + 1e-9


def _pricing_case(rng, kind):
    """(P, grid, v, cell) for a pricing problem; v is not a good potential on purpose."""
    n = int(rng.integers(40, 700))
    if kind == "mask":
        H, W = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        mask = rng.random((H, W)) < rng.uniform(0.3, 0.9)
        mask[rng.integers(H), rng.integers(W)] = True
        g = ss.Grid.from_mask(mask, pitch=(float(rng.uniform(0.2, 3)), float(rng.uniform(0.2, 3))))
        n = min(n, g.n_cells)
    else:
        g = ss.Grid.for_count(n + int(rng.integers(0, 60)), partial="free")
    C, M = g.centers, g.n_cells
    lo, hi = C.min(0), C.max(0)
    P = rng.uniform(lo - 1, hi + 1, size=(n, 2)) + rng.choice([0.0, 1e3, -1e5]) * (kind == "far")
    x, y = C[:, 0], C[:, 1]
    shape = rng.integers(4)
    if shape == 0:      # a smooth, steep potential: what the solver produces
        v = rng.normal() * x * x + rng.normal() * x * y + rng.normal() * y * y + 30 * rng.normal(size=2) @ C.T
    elif shape == 1:    # rough
        v = rng.normal(size=M) * 10.0 ** rng.integers(-3, 7)
    elif shape == 2:    # constant
        v = np.full(M, rng.normal())
    else:               # smooth plus spikes
        v = -0.5 * (x * x + y * y) + (rng.random(M) < 0.05) * rng.normal(size=M) * 100
    return P, g, np.ascontiguousarray(v), rng.permutation(M)[:n].astype(np.int32)


@pytest.mark.parametrize("kind", ["rect", "mask", "far"])
@pytest.mark.parametrize("block", [1, 2, 8, 64])
def test_pricing_matches_brute_force(kind, block):
    # the quadtree search must return exactly the dense minimum and every violating arc
    rng = np.random.default_rng(100 + block)
    for _ in range(25):
        P, g, v, cell = _pricing_case(rng, kind)
        n = len(P)
        R = ((P[:, None, :] - g.centers[None, :, :]) ** 2).sum(-1) - v[None, :]
        eps = float(rng.choice([0.0, 1e-3, 1.0]))
        k = int(rng.integers(1, 6))
        lb, u, arg, vi, vj = exact.lower_bound(P, g, v, cell, eps=eps, max_viol=k, block=block, threads=2)
        scale = np.abs(R).max() + 1.0
        assert np.abs(u - R.min(1)).max() <= 1e-12 * scale
        assert np.abs(R[np.arange(n), arg] - R.min(1)).max() <= 1e-12 * scale
        thresh = R[np.arange(n), cell] - eps
        want = np.minimum((R < thresh[:, None]).sum(1), k)
        clear = np.abs(R - thresh[:, None]).min(1) > 1e-9 * scale   # no arc sits on the threshold
        got = np.bincount(vi, minlength=n)
        assert (got[clear] == want[clear]).all()
        assert (R[vi, vj] < thresh[vi] + 1e-9 * scale).all()
        # the reported arcs are the most violated ones
        kth = np.sort(R, axis=1)[np.arange(n), np.maximum(got, 1) - 1]
        assert (R[vi, vj] <= kth[vi] + 1e-9 * scale).all()
        assert np.isclose(lb, u.sum() + v.sum() - (g.n_cells - n) * v.max(), rtol=1e-12, atol=1e-9 * scale)


@pytest.mark.parametrize("grid", ["free", "free30", "wide", "disk", "mask", "pitch"])
def test_certified_on_masks_and_free_cells(grid):
    # clustered data on masked / surplus-cell grids needs several pricing rounds
    rng = np.random.default_rng(3)
    n = 1500
    P = _clusters(rng, n)
    if grid == "free":
        g = ss.Grid.for_count(int(n * 1.1), partial="free")
    elif grid == "free30":
        g = ss.Grid.rectangle(50, 39)  # 30% more cells than points
    elif grid == "wide":
        g = ss.Grid.for_count(n, aspect=4.0)
    elif grid == "disk":
        g = ss.Grid.disk(n)
    elif grid == "pitch":
        g = ss.Grid.for_count(n, pitch=(4.0, 3.0))
    else:
        m = np.ones((50, 50), dtype=bool)
        m[10:40, 20:30] = False
        g = ss.Grid.from_mask(m)
        n = min(n, g.n_cells)
        P = P[:n]
    res = ss.assign(P, g, seed=0)
    ex = exact.solve_certified(res.points, g, res.cell)
    ss.validate_assignment(ex["cell"], n, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], _optimum(res.points, g), rtol=1e-9)


@pytest.mark.parametrize("k,radius", [(0, 0), (1, 0), (0, 1), (12, 2)])
@pytest.mark.parametrize("surplus", [False, True])
def test_few_candidates_are_repaired_by_pricing(k, radius, surplus):
    # with k = radius = 0 every point starts with a single candidate, its own cell, so
    # every other arc of the optimum has to come from the pricing pass
    rng = np.random.default_rng(8)
    n = 500
    P = _clusters(rng, n, k=5)
    g = ss.Grid.for_count(n + 60, partial="free") if surplus else ss.Grid.for_count(n)
    res = ss.assign(P, g, seed=0, preset="fast")
    ex = exact.solve_certified(res.points, g, res.cell, k=k, radius=radius)
    ss.validate_assignment(ex["cell"], n, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], _optimum(res.points, g), rtol=1e-9)
    if k == 0 and radius == 0:
        assert len(ex["rounds"]) > 1
        assert ex["rounds"][0]["step"] == "auction"
        assert any(r["step"] == "repair" and r["paths"] > 0 for r in ex["rounds"])


@pytest.mark.parametrize("surplus", [False, True])
def test_certified_from_a_random_start(surplus):
    # the start only has to be feasible; a shuffled one is far from optimal and leaves the
    # candidate arcs and the starting potentials nearly useless
    rng = np.random.default_rng(2)
    n = 300
    P = rng.random((n, 2))
    g = ss.Grid.for_count(n + 40, partial="free") if surplus else ss.Grid.for_count(n)
    Pn = ss.assign(P, g, seed=0).points
    cell0 = rng.permutation(g.n_cells)[:n].astype(np.int32)
    ex = exact.solve_certified(Pn, g, cell0)
    ss.validate_assignment(ex["cell"], n, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], _optimum(Pn, g), rtol=1e-9)


@pytest.mark.parametrize("case", ["duplicates", "line", "lattice"])
def test_certified_with_ties(case):
    rng = np.random.default_rng(4)
    n = 400
    if case == "duplicates":
        P = rng.random((8, 2))[rng.integers(0, 8, n)]  # 8 sites, about 50 copies each
    elif case == "line":
        P = np.stack([np.linspace(0, 1, n), np.full(n, 0.5)], axis=1)
    else:
        P = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0)), axis=-1).reshape(-1, 2) + 0.5
    g = ss.Grid.for_count(n)
    res = ss.assign(P, g, seed=0)
    ex = exact.solve_certified(res.points, g, res.cell)
    ss.validate_assignment(ex["cell"], n, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], _optimum(res.points, g), rtol=1e-9, atol=1e-12)


def test_points_on_cell_centers_cost_nothing():
    g = ss.Grid.rectangle(12, 9)
    P = g.centers.copy()
    ex = exact.solve_certified(P, g, np.arange(g.n_cells, dtype=np.int32))
    assert ex["certified"] and ex["cost"] == 0.0 and ex["rounds"] == []
    assert np.array_equal(ex["cell"], np.arange(g.n_cells))


@pytest.mark.parametrize("n,m", [(1, 1), (1, 5), (2, 2), (3, 7)])
def test_tiny_problems(n, m):
    rng = np.random.default_rng(n * 10 + m)
    g = ss.Grid.rectangle(m, 1)
    P = rng.random((n, 2)) * [m, 1]
    cell0 = rng.permutation(m)[:n].astype(np.int32)
    ex = exact.solve_certified(P, g, cell0)
    ss.validate_assignment(ex["cell"], n, g)
    assert ex["certified"]
    assert np.isclose(ex["cost"], _optimum(P, g), rtol=1e-9)


def test_time_limit_returns_a_valid_assignment_and_bound():
    rng = np.random.default_rng(6)
    n = 3000
    P = _clusters(rng, n)
    g = ss.Grid.for_count(n)
    res = ss.assign(P, g, seed=0, preset="fast")
    opt = exact.solve_certified(res.points, g, res.cell)
    assert opt["certified"]
    # no time at all: the start comes back, with a bound that is still valid
    ex = exact.solve_certified(res.points, g, res.cell, time_limit=0.0)
    assert np.array_equal(ex["cell"], res.cell) and ex["rounds"] == []
    assert ex["cost"] == pytest.approx(res.cost)
    assert ex["lower_bound"] <= opt["cost"] * (1 + 1e-12)
    assert ex["gap"] == pytest.approx(ex["cost"] - ex["lower_bound"])
    assert not ex["certified"]


def test_result_does_not_depend_on_threads():
    rng = np.random.default_rng(9)
    n = 2000
    P = _clusters(rng, n)
    g = ss.Grid.for_count(n + 100, partial="free")
    res = ss.assign(P, g, seed=0)
    a = exact.solve_certified(res.points, g, res.cell, threads=1)
    b = exact.solve_certified(res.points, g, res.cell, threads=4)
    assert np.array_equal(a["cell"], b["cell"])
    assert a["lower_bound"] == b["lower_bound"]
    assert len(a["rounds"]) > 1  # the pricing pass, which is the threaded part, did add arcs


def test_displacement_potential_integrates_a_gradient_field():
    # points at s * (cell centers): the displacement (s - 1) c is the gradient of
    # (s - 1) |c|^2 / 2, which the lattice fit recovers exactly
    g = ss.Grid.rectangle(17, 11, pitch=(1.0, 0.75))
    s = 1.3
    P = g.centers * s
    v = exact.displacement_potential(P, g, np.arange(g.n_cells))
    want = -(s - 1) * (g.centers ** 2).sum(1)
    assert np.allclose(v - v.mean(), want - want.mean(), atol=1e-9)
    # zero-cost one-cell moves: c(i, j) - v_j is the same for a point's own cell and its neighbours
    # up to the |d|^2 term
    i = g.index[5, 8]
    for j, d2 in ((g.index[5, 9], 1.0), (g.index[6, 8], 0.75 ** 2)):
        own = ((P[i] - g.centers[i]) ** 2).sum() - v[i]
        other = ((P[i] - g.centers[j]) ** 2).sum() - v[j]
        assert other - own == pytest.approx(d2 * s)


def test_dual_prices_matches_dual_bound_on_a_subset():
    rng = np.random.default_rng(1)
    n = 600
    P = _clusters(rng, n)
    g = ss.Grid.for_count(n + 50, partial="free")
    res = ss.assign(P, g, seed=0, preset="fast")
    v = rng.normal(size=g.n_cells)
    lb, u, arg, vi, vj = exact.lower_bound(res.points, g, v, res.cell, eps=1e-9, max_viol=4)
    sub = np.sort(rng.permutation(n)[:150]).astype(np.int32)
    us, args, si, sj = _core.dual_prices(res.points, g.index, g.centers, v, res.cell, sub, 1e-9, 4)
    assert np.array_equal(us, u[sub]) and np.array_equal(args, arg[sub])
    keep = np.isin(vi, sub)
    assert sorted(zip(si.tolist(), sj.tolist())) == sorted(zip(vi[keep].tolist(), vj[keep].tolist()))
    assert lb == pytest.approx(u.sum() + v.sum() - 50 * v.max())


@pytest.mark.parametrize("surplus", [0, 1, 150])
def test_auction_kernel_keeps_its_invariants(surplus):
    # after run() and after add_arcs() + repair(): a valid assignment, every point within eps
    # of its best candidate, potentials that only went down, and a bound within M * eps
    rng = np.random.default_rng(13 + surplus)
    n = 900
    g = ss.Grid.for_count(n + surplus, partial="free") if surplus else ss.Grid.for_count(n)
    res = ss.assign(_clusters(rng, n, k=4), g, seed=0, preset="fast")
    P, C, M = res.points, g.centers, g.n_cells
    v0 = exact.displacement_potential(P, g, res.cell)
    a = _core.Auction(P, g.index, C, res.cell, v0, 1.0, 1.0, 2, 1)
    eps = 1e-7
    assert a.run(a.max_slack() / 5, eps)
    for step in range(4):
        cell, v = a.cell(), a.potentials()
        ss.validate_assignment(cell, n, g)
        assert a.max_slack() <= eps * (1 + 1e-6)
        if surplus:  # the cells left empty are within eps of the largest potential
            empty = np.setdiff1d(np.arange(M), cell)
            assert v.max() - v[empty].min() <= eps * (1 + 1e-6)
        if step:
            assert (v <= v_before).all()
        v_before = v
        lb, u, arg, vi, vj = exact.lower_bound(P, g, v, cell, eps=2 * eps, max_viol=3)
        cost = ss.assignment_cost(P, g, cell)
        assert lb <= cost + 1e-9
        if len(vi) == 0:
            assert cost - lb <= 2 * M * eps
            break
        a.add_arcs(vi, vj)
        assert a.repair(eps)
        assert a.paths > 0
    else:
        pytest.fail("pricing did not converge in 4 rounds")
    assert np.isclose(cost, _optimum(P, g), rtol=1e-9)


def test_auction_kernel_rejects_bad_input():
    g = ss.Grid.rectangle(4, 4)
    P = g.centers[:10] + 0.1
    v = np.zeros(16)
    ok = np.arange(10, dtype=np.int32)
    _core.Auction(P, g.index, g.centers, ok, v, 1.0, 1.0)
    dup = ok.copy()
    dup[3] = dup[2]
    with pytest.raises(ValueError):
        _core.Auction(P, g.index, g.centers, dup, v, 1.0, 1.0)
    with pytest.raises(ValueError):
        _core.Auction(P, g.index, g.centers, ok + 10, v, 1.0, 1.0)
    with pytest.raises(ValueError):
        _core.Auction(P, g.index, g.centers, ok, v[:5], 1.0, 1.0)
    a = _core.Auction(P, g.index, g.centers, ok, v, 1.0, 1.0)
    with pytest.raises(ValueError):
        a.run(0.0, 0.0)
    with pytest.raises(ValueError):
        a.repair(0.0)
    with pytest.raises(ValueError):
        a.add_arcs(np.array([0], dtype=np.int32), np.array([16], dtype=np.int32))


def test_assign_exact_matches_dense():
    rng = np.random.default_rng(3)
    n = 600
    P = np.concatenate([rng.normal(size=(n // 2, 2)) * 0.1, rng.normal(size=(n - n // 2, 2)) * 0.1 + 2])
    g = ss.Grid.for_count(n, partial="free", aspect=1.3)
    res = ss.assign(P, g, seed=0, exact=True)
    ss.validate_assignment(res.cell, n, g)
    opt = _optimum(res.points, g)
    assert res.certified
    assert np.isclose(res.cost, opt, rtol=1e-9)
    assert np.isclose(res.cost, ss.assignment_cost(res.points, g, res.cell))
    assert res.lower_bound <= opt * (1 + 1e-12) + 1e-9
    assert res.gap == pytest.approx(res.cost - res.lower_bound)
    assert res.config["exact_info"]["shufflesnap_cost"] >= res.cost
    assert res.timings["exact_s"] > 0


def test_assign_without_exact_leaves_certificate_empty():
    res = ss.assign(np.random.default_rng(0).random((100, 2)))
    assert res.lower_bound is None and res.gap is None and res.certified is None
    assert res.config["exact"] is False


def test_assign_exact_rejects_bad_time_limit():
    with pytest.raises(ValueError):
        ss.assign(np.random.default_rng(0).random((100, 2)), exact=True, exact_time_limit=-1)
