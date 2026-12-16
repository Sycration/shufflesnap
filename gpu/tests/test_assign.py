import numpy as np, pytest
from scipy.optimize import linear_sum_assignment
import shufflesnap_gpu as sg
import cuda

Grid = sg.Grid


def points(n, seed=0, kind="uniform"):
    rng = np.random.default_rng(seed)
    if kind == "uniform": return rng.random((n, 2))
    return rng.normal(size=(n, 2)) * 0.1 + rng.random((7, 2))[rng.integers(0, 7, n)]


def check(P, G, r):
    """Every point has its own usable cell and the reported cost is that of the assignment."""
    c = r.cell
    assert len(c) == len(P) and c.min() >= 0 and c.max() < G.n_cells and len(np.unique(c)) == len(P)
    ax, bx, ay, by = r.map
    N = P.astype(np.float64) * [ax, ay] + [bx, by]
    cost = ((N - G.xy(c) * np.array(G.pitch)) ** 2).sum()
    assert abs(cost - r.cost) <= 1e-5 * cost + 1e-6 * len(P), (cost, r.cost)
    return N, cost


def holes(w, h, seed=3):
    m = np.random.default_rng(seed).random((h, w)) > 0.2
    y, x = np.mgrid[:h, :w]
    m &= (x - w * .4) ** 2 + (y - h * .6) ** 2 > (min(w, h) * .15) ** 2
    m[h // 3: h // 3 + max(1, h // 10)] = False
    m[0, 0] = True
    return m


GRIDS = {
    "full": lambda: Grid.rectangle(70, 50),
    "partial": lambda: Grid.for_count(3333),
    "holes": lambda: Grid.from_mask(holes(73, 61)),
    "pitch": lambda: Grid.rectangle(60, 50, (1.0, 2.5)),
    "holes+pitch": lambda: Grid.from_mask(holes(73, 61), (0.5, 1.7)),
    "wide": lambda: Grid.rectangle(1500, 2),
    "row": lambda: Grid.rectangle(3000, 1),
    "column": lambda: Grid.rectangle(1, 3000),
}


@pytest.mark.parametrize("surplus", [0, 1, 400])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("preset", sg.PRESETS)
def test_valid(preset, grid, surplus):
    G = GRIDS[grid]()
    for kind in ("uniform", "gmm"):
        P = points(G.n_cells - surplus, 1, kind)
        a, b = (sg.assign(P, G, preset=preset, _barriers=m) for m in (1, 2))
        assert (a.cell == b.cell).all() and abs(a.cost / b.cost - 1) < 1e-12
        check(P, G, a)


@pytest.mark.parametrize("surplus", [0, 5])
@pytest.mark.parametrize("window", sg.api.WINDOWS)
def test_single_window_is_optimal(window, surplus):
    """A grid that fits into one window is solved exactly, also with holes and empty cells."""
    for w, h, pitch, masked in [(window, window, (1, 1), 0), (window, window - 1, (1, 2), 0), (window, window, (1, 1), 1), (window - 2, window, (3, 1), 1)]:
        m = holes(w, h) if masked else np.ones((h, w), bool)
        G = Grid.from_mask(m, pitch)
        n = G.n_cells - surplus
        for seed in range(20):
            P = points(n, seed, "gmm" if seed % 2 else "uniform")
            r = sg.assign(P, G, window=window, seed=seed)
            N, cost = check(P, G, r)
            q = G.xy(np.arange(G.n_cells))
            C = ((N[:, None] - (q * np.array(G.pitch))[None]) ** 2).sum(-1)
            i, j = linear_sum_assignment(C)
            assert cost <= C[i, j].sum() * (1 + 1e-4) + 1e-9, (w, h, pitch, masked, seed)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 24, 25, 26, 63, 64, 65, 100, 1000, 12345])
@pytest.mark.parametrize("kind", ["random", "same", "line", "integer", "outlier"])
def test_degenerate(n, kind):
    P = points(n)
    if kind == "same": P[:] = 0.3
    if kind == "line": P[:, 0] = 7
    if kind == "integer": P = np.floor(P * 4)
    if kind == "outlier": P[0] = 1e9
    for preset in sg.PRESETS:
        G = Grid.for_count(n)
        check(P, G, sg.assign(P, G, preset=preset))


@pytest.mark.parametrize("normalize", ["bbox", "fit", "none"])
def test_matches_cpu(normalize):
    """Same schedule and same normalization as the CPU package, so nearly the same cost."""
    cpu = pytest.importorskip("shufflesnap")
    for name in ("full", "partial", "holes", "pitch"):
        G = GRIDS[name]()
        P = points(G.n_cells, 2, "gmm")
        if normalize == "none": P = P * [G.width - 1, G.height - 1]
        init = np.random.default_rng(0).permutation(G.n_cells).astype(np.int32)
        c = cpu.Grid.from_mask(G.mask, G.pitch) if G.mask is not None else cpu.Grid.rectangle(G.width, G.height, G.pitch)
        a, b = cpu.assign(P, c, normalize=normalize, init=init), sg.assign(P, G, normalize=normalize, init=init)
        check(P, G, b)
        assert abs(b.cost / a.cost - 1) < 2e-3, name


@pytest.mark.parametrize("preset", sg.PRESETS)
def test_inputs_agree(preset):
    """float32 / float64, host / device: same result up to rounding, repeatable bit for bit."""
    P = points(40_000, 5, "gmm").astype(np.float32)
    G = Grid.for_count(len(P))
    a = sg.assign(P, G, preset=preset)
    assert (a.cell == sg.assign(P, G, preset=preset).cell).all()
    results = [sg.assign(P.astype(np.float64), G, preset=preset)]
    if cuda.rt:
        out = cuda.Array((len(P),), np.int32)
        d = sg.assign(cuda.Array.of(P), G, preset=preset, out=out)
        assert d.cell is out and (out.get() == a.cell).all()
        results.append(sg.assign(cuda.Array.of(P.astype(np.float64)), G, preset=preset))
    for r in results:
        check(P, G, r)
        assert abs(r.cost / a.cost - 1) < 2e-3


def test_resumes_and_never_worsens():
    P, G = points(20_000, 6, "gmm"), Grid.for_count(20_000)
    r = sg.assign(P, G)
    again = sg.assign(P, G, init=r.cell)
    assert again.cost <= r.cost * (1 + 1e-9)
    better = sg.assign(P, G, init=r.cell, preset="best", schedule=[[1, 1, -1, 1]])
    assert better.cost <= r.cost * (1 + 1e-9)
    # a local optimum has nothing left to improve
    still = sg.assign(P, G, init=better.cell, preset="best", schedule=[[1, 1, -1, 1]])
    assert (still.cell == better.cell).all()


def test_seeds():
    P, G = points(5000), Grid.for_count(5000)
    a, b = sg.assign(P, G, seed=1), sg.assign(P, G, seed=2)
    assert (a.cell != b.cell).any() and abs(a.cost / b.cost - 1) < 0.05


def test_round_limits_and_offsets():
    P, G = points(10_000), Grid.for_count(10_000)
    costs = [sg.assign(P, G, final_rounds=k).cost for k in (0, 1, 2, 5)]
    assert costs == sorted(costs, reverse=True)
    for m in (1, 2):
        r = sg.assign(P, G, offsets=[[0, 0], [3, 5]], _barriers=m)
        check(P, G, r)
    for k in (1, 3):
        a, b = (sg.assign(P, G, final_rounds=k, _barriers=m) for m in (1, 2))
        assert (a.cell == b.cell).all()


def test_thousands_of_rounds():
    """Points on a diagonal in a long grid creep into place; the counters must follow."""
    rng = np.random.default_rng(0)
    G = Grid.rectangle(195, 1330)
    P = np.repeat(rng.random((G.n_cells, 1)), 2, 1)
    a, b = (sg.assign(P, G, window=5, normalize="fit", _barriers=m) for m in (1, 2))
    assert (a.cell == b.cell).all() and a.stats["finished"] and b.stats["finished"]
    assert b.stats["phases"] > 5000  # more than the first readback of the dataflow mode
    assert a.stats["windows_solved"] == b.stats["windows_solved"] and a.stats["moved"] == b.stats["moved"]


def test_sizes_up_and_down():
    """Device buffers are reused between calls of different size."""
    for n in (100, 1_000_000, 37, 250_000, 5):
        P = points(n)
        G = Grid.for_count(n, partial="free")
        check(P, G, sg.assign(P, G))


def test_errors():
    P = points(100)
    bad = P.copy(); bad[3, 1] = np.nan
    cases = [((bad,), {}), ((P, Grid.rectangle(9, 9)), {}), ((P[:, :1],), {}), ((P,), dict(window=7)), ((P,), dict(init=np.zeros(100, int))), ((P,), dict(normalize="none", grid=Grid.rectangle(10, 10)))]
    for args, kw in cases[:-1]:
        with pytest.raises(ValueError):
            sg.assign(*args, **kw)


def test_rank_of_cells():
    for h, w in ((1, 9), (6, 9)):
        for last_row_only in (True, False):
            m = np.random.default_rng(0).random((h, w)) < 0.5
            if last_row_only:
                m[:-1] = True
            f = m.ravel()
            assert (sg.Grid(w, h, m).rank.ravel() == np.where(f, np.cumsum(f) - 1, -1)).all()
