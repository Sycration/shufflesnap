"""Loads the compiled engine (ctypes binding of src/engine.h)."""
import ctypes as C
import os
import sys
import threading

APPLE = sys.platform == "darwin"
_LIB = os.environ.get("SHUFFLESNAP_GPU_LIB") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "libshufflesnap_gpu." + ("dylib" if APPLE else "so"))


class GPUUnavailable(RuntimeError):
    """There is no GPU this package can use; the message says why."""


class Problem(C.Structure):
    _fields_ = [
        ("points", C.c_void_p), ("is_float32", C.c_int32), ("points_on_device", C.c_int32),
        ("n", C.c_int64), ("cells", C.c_int64), ("width", C.c_int32), ("height", C.c_int32),
        ("mask", C.c_void_p), ("pitch", C.c_double * 2), ("cell_box", C.c_double * 4), ("normalize", C.c_int32),
        ("init", C.c_void_p), ("seed", C.c_uint64), ("window", C.c_int32),
        ("n_stages", C.c_int32), ("stages", C.c_void_p), ("n_offsets", C.c_int32), ("offsets", C.c_void_p),
        ("skip_clean", C.c_int32), ("start_kind", C.c_int32), ("count_steps", C.c_int32), ("default_offsets", C.c_int32),
        ("barriers", C.c_int32),
        ("out_cell", C.c_void_p), ("out_on_device", C.c_int32),
        ("max_trace", C.c_int32), ("trace", C.c_void_p), ("phase_times", C.c_void_p), ("steps", C.c_void_p),
    ]


class Outcome(C.Structure):
    _fields_ = [("cost", C.c_double), ("setup_s", C.c_double), ("solve_s", C.c_double), ("total_s", C.c_double),
                ("map", C.c_double * 4), ("solved", C.c_int64), ("moved", C.c_int64), ("phases", C.c_int32),
                ("finished", C.c_int32)]


_lock = threading.RLock()
_lib = _ctx = _why = None


def _load():
    lib = C.CDLL(_LIB)
    lib.ssgpu_create.restype = C.c_void_p
    lib.ssgpu_create.argtypes = [C.c_char_p, C.c_int]
    lib.ssgpu_release.restype = None
    lib.ssgpu_release.argtypes = [C.c_void_p]
    lib.ssgpu_info.restype = None
    lib.ssgpu_info.argtypes = [C.c_void_p, C.c_char_p, C.c_int, *[C.POINTER(C.c_int32)] * 4, C.POINTER(C.c_int64)]
    lib.ssgpu_solve.argtypes = [C.c_void_p, C.POINTER(Problem), C.POINTER(Outcome), C.c_char_p, C.c_int]
    lib.ssgpu_lap.argtypes = [C.c_void_p, C.c_void_p, C.c_int64, *[C.c_int32] * 6, C.c_void_p, C.c_int32,
                              C.POINTER(C.c_double), C.c_char_p, C.c_int]
    return lib


def _after_fork():
    """In a forked child the parent's GPU connection is unusable, and Metal does not work at all."""
    global _lock, _ctx, _why
    _lock = threading.RLock()  # another thread of the parent may have held it
    if _ctx is not None or APPLE:
        _ctx, _why = None, "this process was forked from one that had loaded it; use multiprocessing's \"spawn\" start method"


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def context():
    """The process-wide engine on the first visible GPU; created on first use."""
    global _lib, _ctx, _why
    with _lock:
        if _ctx is None:
            if _why is None:
                try:
                    _lib = _load()
                    err = C.create_string_buffer(512)
                    _ctx = _lib.ssgpu_create(err, 512)
                    if not _ctx:
                        _ctx, _why = None, err.value.decode()
                except OSError as e:
                    _why = f"cannot load {_LIB}: {e}"
            if _ctx is None:
                if "forked" in _why:
                    raise GPUUnavailable(f"no usable GPU: {_why}")
                why = _why.rpartition("): ")[2]
                raise GPUUnavailable(f"no usable Apple GPU: {why}" if APPLE else
                                     f"no usable NVIDIA GPU: {why} (needs a driver for CUDA 12, version 525 or newer)")
        return _ctx


def info() -> dict:
    """The GPU in use.  NVIDIA: name, compute capability, SM count, memory in bytes, and the compute
    capability of the compiled variant the driver chose for it.  Apple: name, Metal GPU family, core
    count, and the memory one process should use at most."""
    with _lock:
        ctx, name, v, mem = context(), C.create_string_buffer(256), [C.c_int32() for _ in range(4)], C.c_int64()
        _lib.ssgpu_info(ctx, name, 256, *map(C.byref, v), C.byref(mem))
        major, minor, arch, sms = (x.value for x in v)
        if APPLE:
            return dict(name=name.value.decode(), backend="metal", family=major, cores=sms, memory=mem.value)
        return dict(name=name.value.decode(), backend="cuda", compute_capability=(major, minor), sms=sms, memory=mem.value,
                    compiled_for=(arch // 10, arch % 10))


def release():
    with _lock:
        if _ctx is not None:
            _lib.ssgpu_release(_ctx)


def _raise(code, msg):
    if "out of memory" in msg or "out of GPU memory" in msg:
        raise MemoryError(msg)
    raise (ValueError if code == 2 else RuntimeError)(msg)


def solve(problem: Problem) -> Outcome:
    with _lock:
        ctx, out, err = context(), Outcome(), C.create_string_buffer(512)
        if code := _lib.ssgpu_solve(ctx, C.byref(problem), C.byref(out), err, 512):
            _raise(code, err.value.decode())
        return out


def lap(points, targets, batch, n, window, ordered, one_q, p_dev, q_dev, out, out_dev) -> float:
    with _lock:
        context()
        err, sec = C.create_string_buffer(512), C.c_double()
        if code := _lib.ssgpu_lap(points, targets, batch, n, window, bool(ordered), one_q, p_dev, q_dev, out, out_dev, C.byref(sec), err, 512):
            _raise(code, err.value.decode())
        return sec.value
