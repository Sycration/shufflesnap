"""assign(device=...), whose default is the GPU if there is one.  The tests that solve on a GPU are skipped without one."""
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import shufflesnap as ss
from shufflesnap import _gpu


def _available():
    try:
        _gpu.load()
        return True
    except (ImportError, RuntimeError):
        return False


needs_gpu = pytest.mark.skipif(not _available(), reason="no GPU or no shufflesnap-gpu")
P = np.random.default_rng(0).normal(size=(5000, 2))


def check(res, P):
    g = res.grid
    ss.validate_assignment(res.cell, len(P), g)
    assert res.cost == pytest.approx(((res.points - g.centers[res.cell]) ** 2).sum(), rel=1e-9, abs=1e-9)  # the GPU has 31-bit coordinates


@pytest.fixture
def no_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "shufflesnap_gpu", None)  # import raises ImportError


@pytest.fixture
def no_device(monkeypatch):
    m = types.ModuleType("shufflesnap_gpu")

    def info():
        raise RuntimeError("no usable NVIDIA GPU: test")

    m.device_info = info
    monkeypatch.setitem(sys.modules, "shufflesnap_gpu", m)


def test_missing_package(no_package):
    with pytest.raises(ImportError, match=r"shufflesnap\[gpu\]"):
        ss.assign(P, device="gpu")


def test_missing_device(no_device):
    with pytest.raises(RuntimeError, match="no usable NVIDIA GPU"):
        ss.assign(P, device="gpu")


@pytest.mark.parametrize("why", ["no_package", "no_device"])
def test_auto_falls_back(why, request):
    request.getfixturevalue(why)
    a, b = ss.assign(P), ss.assign(P, device="cpu")
    assert (a.cell == b.cell).all() and a.config["device"] == b.config["device"] == "cpu"


@pytest.mark.parametrize("error", [MemoryError, RuntimeError])
def test_auto_when_the_gpu_fails(monkeypatch, error):
    def solve(*a, **k):
        raise error("out of GPU memory: test")

    monkeypatch.setattr(_gpu, "load", lambda: types.SimpleNamespace())
    monkeypatch.setattr(_gpu, "solve", solve)
    with pytest.warns(RuntimeWarning, match="using the CPU"):
        r = ss.assign(P)
    assert (r.cell == ss.assign(P, device="cpu").cell).all() and r.config["device"] == "cpu" and len(r.trace)
    with pytest.raises(error):
        ss.assign(P, device="gpu")


@pytest.mark.parametrize("options", [dict(window=7), dict(time_budget=1.0), dict(snapshots=True), dict(solver="jv"), dict(tol_rel=1e-9)])
def test_options_without_gpu_support(options):
    with pytest.raises(ValueError, match="not available on the GPU"):
        ss.assign(P, device="gpu", **options)
    assert ss.assign(P, **options).config["device"] == "cpu"


def test_versions_match():
    """The extra asks for the GPU package of the same version."""
    root = Path(__file__).resolve().parent.parent
    if not (root / "gpu" / "pyproject.toml").exists():
        pytest.skip("not a repository checkout")
    version = re.compile(r'^version = "(.*)"', re.M)
    main, gpu = ((root / p).read_text() for p in ("pyproject.toml", "gpu/pyproject.toml"))
    v = version.search(main)[1]
    assert v == version.search(gpu)[1] == ss.__version__
    assert f"shufflesnap-gpu~={v}" in main
    assert f'__version__ = "{v}"' in (root / "gpu" / "shufflesnap_gpu" / "__init__.py").read_text()


def test_bad_device():
    with pytest.raises(ValueError, match="device"):
        ss.assign(P, device="tpu")


@needs_gpu
@pytest.mark.parametrize("preset", ["fast", "balanced", "quality"])
def test_same_quality(preset):
    for grid in (None, ss.Grid.for_count(len(P), partial="free"), ss.Grid.disk(5600), ss.Grid.rectangle(90, 70, (1.0, 1.5))):
        g, c = ss.assign(P, grid, preset=preset, device="gpu"), ss.assign(P, grid, preset=preset, device="cpu")
        check(g, P)
        assert g.finished and g.config["device"] == "gpu"
        assert g.cost == pytest.approx(c.cost, rel=0.02)


@needs_gpu
def test_starts_and_schedules():
    grid = ss.Grid.for_count(len(P))
    start = np.random.default_rng(1).permutation(len(P))
    for kw in (dict(init="rowsort"), dict(init="bisect"), dict(init=start), dict(schedule="halving"), dict(schedule="flat"),
               dict(schedule=[[4, 4, 2, 1], [1, 1, 3, 5]]), dict(window=16), dict(normalize="fit"), dict(offsets=[[0, 0], [3, 5]]),
               dict(final_rounds=1, rounds_per_stride=2)):
        check(ss.assign(P, grid, device="gpu", **kw), P)
    a, b = ss.assign(P, device="gpu", seed=3), ss.assign(P, seed=3)
    assert (a.cell == b.cell).all() and b.config["device"] == "gpu"


@needs_gpu
def test_exact_after_gpu():
    r, c = ss.assign(P, device="gpu", exact=True), ss.assign(P, device="cpu", exact=True)
    assert r.certified and r.cost == pytest.approx(c.cost, rel=1e-8)


@needs_gpu
@pytest.mark.parametrize("mode", ["bbox", "fit", "none"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_points_are_normalized_later(mode, dtype):
    X = (100 * P).astype(dtype)
    g, c = ss.assign(X, normalize=mode), ss.assign(X, normalize=mode, device="cpu")
    assert g.config["device"] == "gpu" and (g.points == c.points).all() and g.points is g.points
    check(g, X)


@needs_gpu
def test_input_changed_before_points_are_read():
    X = P.copy()
    a, b = ss.assign(X), ss.assign(X)
    a.points
    X += 1
    check(a, P)
    with pytest.raises(RuntimeError, match="changed since assign"):
        b.points


@needs_gpu
def test_nothing_is_computed_on_the_cpu(monkeypatch):
    def no(*a, **k):
        raise AssertionError("ran on the CPU")

    from shufflesnap import api

    for name in ("normalize_points", "initial_assignment", "run_schedule"):
        monkeypatch.setattr(api, name, no)
    r = ss.assign(P)
    assert r.config["device"] == "gpu" and not {"index", "lattice", "centers"} & set(r.grid.__dict__)


@needs_gpu
def test_bad_points_raise_the_same_errors():
    for X in (np.where(np.arange(10000).reshape(5000, 2) == 7, np.nan, P), np.where(np.arange(10000).reshape(5000, 2) == 7, np.inf, P)):
        with pytest.raises(ValueError, match="NaN or infinite"):
            ss.assign(X)
    for X in (np.zeros(4), np.zeros((4, 3))):
        with pytest.raises(ValueError, match="shape"):
            ss.assign(X)
    with pytest.raises(ValueError, match="mode"):
        ss.assign(P, normalize="other")


FORK = """
import multiprocessing as mp, numpy as np, shufflesnap as ss
P = np.random.default_rng(0).normal(size=(5000, 2))
def f(seed):
    r = ss.assign(P, seed=seed)
    return r.config["device"], r.cost
if __name__ == "__main__":
    a = f(0)
    with mp.get_context("fork").Pool(2) as p:
        b = p.map_async(f, [0, 0]).get(timeout=60)
    assert a[0] == "gpu" and b[0] == b[1] and b[0][0] == "cpu" and abs(b[0][1] / a[1] - 1) < 0.02, (a, b)
"""


@needs_gpu
def test_forked_workers_use_the_cpu(tmp_path):
    (tmp_path / "fork.py").write_text(FORK)
    r = subprocess.run([sys.executable, str(tmp_path / "fork.py")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
