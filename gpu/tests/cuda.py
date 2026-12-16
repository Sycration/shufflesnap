"""A minimal CUDA array, so that the tests need neither CuPy nor PyTorch."""
import ctypes as C
import ctypes.util, glob
import numpy as np, pytest

_path = ctypes.util.find_library("cudart") or next(iter(sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*") + glob.glob("/usr/lib/x86_64-linux-gnu/libcudart.so*"))), None)
rt = C.CDLL(_path) if _path else None
needed = pytest.mark.skipif(rt is None, reason="needs CUDA")


class Array:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
        self.ptr = C.c_void_p()
        assert rt.cudaMalloc(C.byref(self.ptr), C.c_size_t(self.nbytes)) == 0

    @classmethod
    def of(cls, a):
        a = np.ascontiguousarray(a)
        d = cls(a.shape, a.dtype)
        assert rt.cudaMemcpy(d.ptr, C.c_void_p(a.ctypes.data), C.c_size_t(d.nbytes), 1) == 0
        return d

    def get(self):
        a = np.empty(self.shape, self.dtype)
        assert rt.cudaMemcpy(C.c_void_p(a.ctypes.data), self.ptr, C.c_size_t(self.nbytes), 2) == 0
        return a

    def __del__(self):
        if self.ptr:
            rt.cudaFree(self.ptr)

    @property
    def __cuda_array_interface__(self):
        return dict(shape=self.shape, typestr=self.dtype.str, data=(self.ptr.value, False), version=3, strides=None)
