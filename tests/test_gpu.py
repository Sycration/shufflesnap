"""assign(device=...).  The tests that solve on a GPU are skipped without one."""
import re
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
    assert res.cost == pytest.approx(((res.points - g.centers[res.cell]) ** 2).sum(), rel=1e-12)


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
    a, b = ss.assign(P, device="auto"), ss.assign(P)
    assert (a.cell == b.cell).all() and a.config["device"] == b.config["device"] == "cpu"


def test_auto_when_memory_runs_out(monkeypatch):
    def solve(*a, **k):
        raise MemoryError("out of GPU memory: test")

    monkeypatch.setattr(_gpu, "load", lambda: types.SimpleNamespace())
    monkeypatch.setattr(_gpu, "solve", solve)
    with pytest.warns(RuntimeWarning, match="using the CPU"):
        r = ss.assign(P, device="auto")
    assert (r.cell == ss.assign(P).cell).all() and r.config["device"] == "cpu" and len(r.trace)
    with pytest.raises(MemoryError):
        ss.assign(P, device="gpu")


@pytest.mark.parametrize("options", [dict(window=7), dict(time_budget=1.0), dict(snapshots=True), dict(solver="jv"), dict(tol_rel=1e-9)])
def test_options_without_gpu_support(options):
    with pytest.raises(ValueError, match="not available on the GPU"):
        ss.assign(P, device="gpu", **options)
    assert ss.assign(P, device="auto", **options).config["device"] == "cpu"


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
        g, c = ss.assign(P, grid, preset=preset, device="gpu"), ss.assign(P, grid, preset=preset)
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
    a, b = ss.assign(P, device="gpu", seed=3), ss.assign(P, device="auto", seed=3)
    assert (a.cell == b.cell).all() and b.config["device"] == "gpu"


@needs_gpu
def test_exact_after_gpu():
    r, c = ss.assign(P, device="gpu", exact=True), ss.assign(P, exact=True)
    assert r.certified and r.cost == pytest.approx(c.cost, rel=1e-8)
