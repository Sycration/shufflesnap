"""Everything but test_gpu.py tests the CPU kernels, also on a machine with a GPU."""
import pytest

from shufflesnap import _gpu


@pytest.fixture(autouse=True)
def cpu_by_default(request, monkeypatch):
    if request.module.__name__.rpartition(".")[2] != "test_gpu":
        def load():
            raise ImportError("the CPU tests run without the GPU package")

        monkeypatch.setattr(_gpu, "load", load)
