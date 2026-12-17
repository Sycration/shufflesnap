"""The compiled library (C interface of ``include/shufflesnap.h``) through ctypes."""
from __future__ import annotations

import ctypes as C
import os
import sys

import numpy as np

_NAME = {"win32": "shufflesnap.dll", "darwin": "libshufflesnap.dylib"}.get(sys.platform, "libshufflesnap.so")
LIB_PATH = os.environ.get("SHUFFLESNAP_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), _NAME)
lib = C.CDLL(LIB_PATH)

i32, i64, u64, f64, sz = C.c_int32, C.c_int64, C.c_uint64, C.c_double, C.c_size_t
vp, cp = C.c_void_p, C.c_char_p
P_i32, P_f64, P_f32, P_u8 = C.POINTER(i32), C.POINTER(f64), C.POINTER(C.c_float), C.POINTER(C.c_uint8)


class Options(C.Structure):
    _fields_ = [("preset", i32), ("normalize", i32), ("init", i32), ("init_cells", P_i32), ("seed", u64),
                ("window", i32), ("schedule", i32), ("stages", P_i32), ("n_stages", sz), ("ratio", f64),
                ("start_stride", i32), ("rounds_per_stride", i32), ("final_rounds", i32), ("offsets", P_i32),
                ("n_offsets", sz), ("time_budget", f64), ("threads", i32), ("skip_clean", i32), ("tol_rel", f64),
                ("snapshots", i32), ("solver", i32), ("exact", i32), ("exact_time_limit", f64), ("device", i32)]


class ExactOptions(C.Structure):
    _fields_ = [("k", sz), ("radius", i32), ("max_viol", sz), ("max_rounds", sz), ("rel_gap", f64), ("threads", sz),
                ("block", sz), ("verbose", i32), ("time_limit", f64), ("expand", i32)]


class RoundStats(C.Structure):
    _fields_ = [("round", sz), ("step", cp), ("edges", i64), ("cost", f64), ("lower_bound", f64), ("gap", f64),
                ("violations", sz), ("bids", i64), ("paths", i64), ("pops", i64), ("priced", sz), ("eps", f64),
                ("t_solve", f64), ("t_bound", f64), ("t_round", f64)]


_SIGS = {
    "ss_last_error": (cp, []),
    "ss_vec_f64_len": (sz, [vp]), "ss_vec_f64_data": (P_f64, [vp]), "ss_vec_f64_free": (None, [vp]),
    "ss_vec_i32_len": (sz, [vp]), "ss_vec_i32_data": (P_i32, [vp]), "ss_vec_i32_free": (None, [vp]),
    "ss_grid_new": (i32, [P_u8, sz, sz, f64, f64, C.POINTER(vp)]),
    "ss_grid_for_count": (i32, [sz, f64, i32, f64, f64, C.POINTER(vp)]),
    "ss_grid_disk": (i32, [sz, f64, f64, C.POINTER(vp)]),
    "ss_grid_from_image": (i32, [P_f64, sz, sz, sz, sz, f64, i32, f64, f64, C.POINTER(vp)]),
    "ss_grid_free": (None, [vp]),
    "ss_grid_shape": (i32, [vp, C.POINTER(sz), C.POINTER(sz), C.POINTER(sz), P_f64]),
    "ss_grid_mask": (i32, [vp, P_u8]),
    "ss_grid_index": (P_i32, [vp]), "ss_grid_lattice": (P_i32, [vp]), "ss_grid_centers": (P_f64, [vp]),
    "ss_grid_xy": (i32, [vp, P_i32, sz, P_i32]),
    "ss_build_schedule": (i32, [sz, sz, sz, i32, P_i32, sz, i64, i32, i32, f64, C.POINTER(vp)]),
    "ss_default_offsets": (i32, [sz, C.POINTER(vp)]),
    "ss_normalize_points": (i32, [P_f64, sz, vp, i32, C.POINTER(vp)]),
    "ss_initial_assignment": (i32, [P_f64, sz, vp, i32, P_i32, u64, C.POINTER(vp)]),
    "ss_grid_run_schedule": (i32, [P_f64, sz, vp, P_i32, P_i32, sz, sz, P_i32, sz, f64, sz, f64, i32, i32,
                                   C.POINTER(vp), P_i32]),
    "ss_options_default": (None, [C.POINTER(Options)]),
    "ss_assign": (i32, [P_f64, sz, vp, C.POINTER(Options), C.POINTER(vp)]),
    "ss_result_free": (None, [vp]),
    "ss_result_cell": (P_i32, [vp, C.POINTER(sz)]),
    "ss_result_points": (P_f64, [vp, C.POINTER(sz)]),
    "ss_result_summary": (i32, [vp, P_f64, P_i32, C.POINTER(sz), P_i32]),
    "ss_result_timings": (i32, [vp, P_f64]),
    "ss_result_trace": (P_f64, [vp, C.POINTER(sz)]),
    "ss_result_stages": (P_i32, [vp, C.POINTER(sz)]),
    "ss_result_n_snapshots": (sz, [vp]),
    "ss_result_snapshot": (P_i32, [vp, sz, C.POINTER(cp), C.POINTER(sz)]),
    "ss_result_bound": (i32, [vp, P_f64, P_f64, P_i32]),
    "ss_result_gpu": (cp, [vp, C.POINTER(i64), C.POINTER(i64)]),
    "ss_result_fallback": (cp, [vp]),
    "ss_result_exact_info": (i32, [vp, P_f64, P_f64, C.POINTER(sz)]),
    "ss_result_exact_round": (i32, [vp, sz, C.POINTER(RoundStats)]),
    "ss_exact_options_default": (None, [C.POINTER(ExactOptions)]),
    "ss_solve_certified": (i32, [P_f64, sz, vp, P_i32, C.POINTER(ExactOptions), C.POINTER(vp)]),
    "ss_exact_result_free": (None, [vp]),
    "ss_exact_result": (P_i32, [vp, C.POINTER(sz), P_f64, P_i32, C.POINTER(sz)]),
    "ss_exact_result_round": (i32, [vp, sz, C.POINTER(RoundStats)]),
    "ss_lower_bound": (i32, [P_f64, sz, vp, P_f64, P_i32, f64, sz, sz, sz, P_f64, C.POINTER(vp), C.POINTER(vp),
                             C.POINTER(vp), C.POINTER(vp)]),
    "ss_grid_displacement_potential": (i32, [P_f64, sz, vp, P_i32, sz, C.POINTER(vp)]),
    "ss_solve_dense": (i32, [P_f64, sz, vp, C.POINTER(vp)]),
    "ss_validate_assignment": (i32, [P_i32, sz, vp]),
    "ss_grid_assignment_cost": (f64, [P_f64, sz, vp, P_i32]),
    "ss_displacement_stats": (i32, [P_f64, sz, vp, P_i32, P_f64]),
    "ss_reference_snap": (i32, [P_f64, sz, P_u8, sz, sz, sz, f64, P_i32, f64, C.POINTER(vp)]),
    "ss_rng_new": (vp, [u64]), "ss_rng_free": (None, [vp]),
    "ss_rng_permutation": (i32, [vp, sz, C.POINTER(vp)]),
    "ss_device_info": (i32, [cp, cp, cp, sz, P_i32, C.POINTER(u64)]),
    "ss_gpu_available": (i32, []),
    "ss_release": (None, []),
    "ss_solve_lap_batch": (i32, [P_f32, P_f32, sz, sz, sz, sz, i32, P_i32]),
}
for _name, (_res, _args) in _SIGS.items():
    _f = getattr(lib, _name)
    _f.restype, _f.argtypes = _res, _args


def check(code: int) -> None:
    """Raises the error of a failed call: ValueError, RuntimeError or MemoryError."""
    if code == 0:
        return
    msg = lib.ss_last_error().decode("utf-8", "replace")
    if code == -5:
        raise MemoryError(msg)
    raise (ValueError if code in (-1, -3) else RuntimeError)(msg)


def ptr(a: np.ndarray, t):
    return a.ctypes.data_as(t)


def f64s(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def i32s(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int32)


def take_f64(h) -> np.ndarray:
    """A copy of an output vector, which is then freed."""
    try:
        n = lib.ss_vec_f64_len(h)
        return np.ctypeslib.as_array(lib.ss_vec_f64_data(h), (n,)).copy() if n else np.zeros(0)
    finally:
        lib.ss_vec_f64_free(h)


def take_i32(h) -> np.ndarray:
    try:
        n = lib.ss_vec_i32_len(h)
        return np.ctypeslib.as_array(lib.ss_vec_i32_data(h), (n,)).copy() if n else np.zeros(0, np.int32)
    finally:
        lib.ss_vec_i32_free(h)


def copy_i32(p, n: int) -> np.ndarray:
    return np.ctypeslib.as_array(p, (n,)).copy() if n else np.zeros(0, np.int32)


def round_dict(s: RoundStats) -> dict:
    return dict(round=int(s.round), step=s.step.decode(), edges=int(s.edges), cost=s.cost, lower_bound=s.lower_bound,
                gap=s.gap, violations=int(s.violations), bids=int(s.bids), paths=int(s.paths), pops=int(s.pops),
                priced=int(s.priced), eps=s.eps, t_solve=s.t_solve, t_bound=s.t_bound, t_round=s.t_round)


def copy_f64(p, n: int) -> np.ndarray:
    return np.ctypeslib.as_array(p, (n,)).copy() if n else np.zeros(0)
