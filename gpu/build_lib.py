"""Compile the engine: shufflesnap_gpu/libshufflesnap_gpu.so with nvcc, or .dylib on a Mac.

    python build_lib.py [ARCH ...] [OUTPUT.so]

Each ARCH is a GPU architecture to compile for ("80": machine code for compute capability 8.0 and
later minor versions; "90:120": machine code for 12.0 made from compute_90 PTX) or PTX ("ptx80": the
driver compiles it for the GPU when the library is loaded).  The default covers every generation from Pascal on, and PTX for GPUs that do not exist
yet.  "native" compiles for the GPU in this machine only (quick, for development).
SHUFFLESNAP_GPU_ARCHS sets the list too.  The compiler is $NVCC, or nvcc on the PATH; the default
list needs CUDA 12.8 or 12.9 (13 cannot compile for GPUs before Turing).

On a Mac there are no ARCHs, and Xcode or its command line tools are needed.  The kernels are compiled
by Apple's Metal compiler if it is installed (xcodebuild -downloadComponent MetalToolchain); otherwise
the library contains their source, which costs a second at every start.  SHUFFLESNAP_GPU_METALLIB=1
makes a missing Metal compiler an error.
"""
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPLE = sys.platform == "darwin"
MACOS = "13.0"  # oldest supported version
LIB = HERE / "shufflesnap_gpu" / ("libshufflesnap_gpu.dylib" if APPLE else "libshufflesnap_gpu.so")
# CUDA 12.8's compute_100 and compute_120 code for the larger windows runs at half the speed of its
# compute_90 code on an RTX 5090 (13.5's does not), so the newest GPUs get machine code made from the latter.
ARCHS = ["60", "70", "80", "89", "90", "90:100", "90:120", "ptx90"]


def toolchain():
    """(nvcc, directory of libcudart_static.a)"""
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if not nvcc:
        raise RuntimeError("no CUDA compiler: put nvcc on the PATH or set NVCC")
    root = Path(nvcc).resolve().parent.parent
    for d in (root / "lib64", root / "lib"):
        if (d / "libcudart_static.a").exists():
            return nvcc, str(d)
    raise RuntimeError(f"libcudart_static.a not found under {root}")


def build_metal(out=LIB):
    src, tmp = HERE / "src" / "metal", HERE / "build" / "metal"
    tmp.mkdir(parents=True, exist_ok=True)
    kernels, lib = tmp / "kernels.metal", tmp / "kernels.metallib"
    kernels.write_text("".join((src / f).read_text() for f in ("types.h", "lap_core.metal", "lap_points.metal", "engine.metal")))
    must = os.environ.get("SHUFFLESNAP_GPU_METALLIB") == "1"
    cmd = ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.0", "-O2", "-fno-fast-math", f"-mmacosx-version-min={MACOS}", str(kernels), "-o", str(lib)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        if must or "missing Metal Toolchain" not in r.stdout and "unable to find utility" not in r.stdout:
            raise RuntimeError(r.stdout)
        print("no Metal compiler: the library will compile its kernels when it is loaded", flush=True)
        lib = kernels
    cmd = ["xcrun", "clang++", "-std=c++20", "-O3", "-fobjc-arc", "-fvisibility=hidden", "-Wall", "-arch", "arm64", f"-mmacosx-version-min={MACOS}",
           "-dynamiclib", "-install_name", "@rpath/" + Path(out).name, "-o", str(out), str(src / "engine.mm"), f"-Wl,-sectcreate,__DATA,__ssgpu_metal,{lib}",
           *(x for f in ("Metal", "Foundation", "IOKit", "CoreGraphics") for x in ("-framework", f))]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out


def build(archs=None, out=LIB):
    if APPLE:
        return build_metal(out)
    archs = list(archs or os.environ.get("SHUFFLESNAP_GPU_ARCHS", "").replace(",", " ").split() or ARCHS)
    nvcc, libdir = toolchain()
    cxx = os.environ.get("CXX", "g++")
    if archs == ["native"]:
        gen = ["-arch=native"]
    else:
        gen = []
        for a in archs:
            virtual, _, real = a.replace("ptx", "").partition(":")
            gen += ["-gencode", f"arch=compute_{virtual},code={'compute' if a.startswith('ptx') else 'sm'}_{real or virtual}"]
    libc, version = platform.libc_ver()
    if libc == "glibc" and tuple(map(int, version.split("."))) >= (2, 41):
        # its C23 cospi, sinpi and rsqrt clash with the declarations in CUDA 12's headers
        gen += ["-U_GNU_SOURCE", "-D_DEFAULT_SOURCE"]
    obj_dir = HERE / "build" / "-".join(archs).replace(":", "_")
    obj_dir.mkdir(parents=True, exist_ok=True)

    def compile_one(name):
        obj = obj_dir / f"{name}.o"
        cmd = [nvcc, "-std=c++20", "-O3", "-t0", "-ccbin", cxx, *gen, "-Wno-deprecated-gpu-targets",
               "-Xcompiler", "-fPIC,-O3,-fopenmp,-fvisibility=hidden", "-c", str(HERE / "src" / f"{name}.cu"), "-o", str(obj)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        return str(obj)

    with ThreadPoolExecutor(2) as ex:
        objs = list(ex.map(compile_one, ["engine", "lap_batch"]))
    # the CUDA runtime is linked in; at run time only the driver (libcuda.so.1) is needed
    cmd = [cxx, "-shared", "-fopenmp", "-s", "-o", str(out), *objs, f"-L{libdir}", "-lcudart_static", "-ldl", "-lrt", "-lpthread"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    out = Path(args.pop()) if args and args[-1].endswith((".so", ".dylib")) else LIB
    print(build(args, out))
