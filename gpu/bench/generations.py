"""Save results of one build of the engine, or compare with saved ones: every architecture's code must
give the same cells.   SHUFFLESNAP_GPU_LIB=... python bench/generations.py reference.npz"""
import os, sys, time, zlib
import numpy as np
import shufflesnap_gpu as sg

rng = np.random.default_rng(0)
gmm = lambda n: rng.normal(size=(n, 2)) * .03 + rng.random((12, 2))[rng.integers(0, 12, n)]
holes = rng.random((180, 260)) > .3
cases = {f"{k} {n} {p}": (f(n), None, p) for n in (700, 20_000, 300_000) for k, f in (("uniform", lambda n: rng.random((n, 2))), ("gmm", gmm))
         for p in sg.PRESETS}
cases |= {f"holes {p}": (gmm(int(holes.sum()) - 900), sg.Grid.from_mask(holes, (1, 1.5)), p) for p in sg.PRESETS}
cases |= {f"1M {p}": (rng.random((1_000_000, 2)), None, p) for p in ("fast", "balanced", "quality")}
got, ms = {}, {}
for name, (P, G, p) in cases.items():
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); r = sg.assign(P, G, preset=p); t.append(time.perf_counter() - t0)
    got[name], ms[name] = zlib.crc32(r.cell.tobytes()), 1e3 * np.median(t)
for n, w in ((64, 8), (64, None), (144, 12), (200, None), (256, 16)):
    P = rng.random((4000, n, 2)).astype(np.float32); Q = rng.random((4000, n, 2)).astype(np.float32)
    got[f"lap {n} {w}"] = zlib.crc32((sg.solve_lap(P, window=w) if w else sg.solve_lap(P, Q)).tobytes())
i = sg.device_info()
print(i["name"], "compiled for", i.get("compiled_for"), {k: round(v, 2) for k, v in ms.items() if k.startswith("1M") or "300000" in k})
if os.path.exists(sys.argv[1]):
    ref = dict(np.load(sys.argv[1]))
    bad = [k for k in got if got[k] != ref[k]]
    print(f"{len(got) - len(bad)} of {len(got)} results identical to the reference", bad)
    sys.exit(bool(bad))
np.savez(sys.argv[1], **got)
