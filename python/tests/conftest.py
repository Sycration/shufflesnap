"""The original package's tests (copied here) run against this one: its private
`_core` module is `shufflesnap.kernels` here, and `assign` uses the CPU unless a test says otherwise,
as there."""
import functools
import sys

import pytest

import shufflesnap
from shufflesnap import api, kernels

sys.modules["shufflesnap._core"] = kernels
shufflesnap._core = kernels


@pytest.fixture(autouse=True)
def cpu_by_default(monkeypatch):
    orig = api.assign

    @functools.wraps(orig)
    def assign(*a, **k):
        k.setdefault("device", "cpu")
        return orig(*a, **k)

    monkeypatch.setattr(api, "assign", assign)
    monkeypatch.setattr(shufflesnap, "assign", assign)
