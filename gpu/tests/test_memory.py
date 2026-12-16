"""Running out of device memory, and giving it back."""
import ctypes as C
import numpy as np, pytest
import shufflesnap_gpu as sg
import cuda


def free():
    a, b = C.c_size_t(), C.c_size_t()
    assert cuda.rt.cudaMemGetInfo(C.byref(a), C.byref(b)) == 0
    return a.value


@cuda.needed
def test_release():
    P = np.random.default_rng(0).random((2_000_000, 2))
    sg.release()
    before = free()
    a = sg.assign(P)
    assert free() < before - 40_000_000
    sg.release()
    assert free() > before - 10_000_000
    assert (sg.assign(P).cell == a.cell).all()  # and it still works


def test_out_of_memory():
    if sg.device_info()["memory"] > 40e9:
        pytest.skip("would fit")
    P = np.random.default_rng(0).random((1000, 2))
    a = sg.assign(P)
    with pytest.raises(MemoryError, match="GB"):
        sg.assign(P, sg.Grid.rectangle(46000, 46000))  # 2.1e9 cells
    Q = P[:960].reshape(15, 64, 2).astype(np.float32)
    assert np.array_equal(np.sort(sg.solve_lap(Q, window=8), 1), np.tile(np.arange(64), (15, 1)))
    assert (sg.assign(P).cell == a.cell).all()
