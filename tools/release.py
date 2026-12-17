#!/usr/bin/env python3
"""Anonymized, reproducible release builds of ShuffleSnap.

    python tools/release.py lib TARGET...     C library archive: dist/shufflesnap-VERSION-TARGET.tar.gz
    python tools/release.py wheel TARGET...   Python wheel: dist/shufflesnap-VERSION-py3-none-PLATFORM.whl
    python tools/release.py wasm              npm package: dist/shufflesnap-VERSION.tgz (web and Node builds)
    python tools/release.py host              everything this machine can build
    python tools/release.py check FILE...     fail if a file (or archive member) names this machine's user or paths

Every build has the local paths remapped (no user name or directory layout ends up in a binary),
symbols stripped and SOURCE_DATE_EPOCH=0; PE timestamps (Windows) are set to 0 afterwards, and every
archive has its timestamps at the Unix epoch, owner 0 and its entries sorted.  Zip files (wheels)
cannot hold dates before 1980, so their entries carry 1980-01-01, the earliest date the format has.
Each artifact is checked for leaks before it is written.

Targets: x86_64/aarch64-unknown-linux-gnu (glibc 2.17, through cargo-zigbuild), x86_64/aarch64-linux-
android (API 24, through cargo-ndk), x86_64/aarch64-pc-windows-msvc, x86_64/aarch64-apple-darwin.
Windows targets are linked with rust-lld against an xwin sysroot ($XWIN_DIR, default ~/.xwin) when
the build machine is not Windows.  Only standard-library Python is used.
"""
from __future__ import annotations

import gzip
import hashlib
import base64
import io
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
VERSION = re.search(r'^version = "(.*)"', (ROOT / "Cargo.toml").read_text(), re.M)[1]
NAME = "shufflesnap"
EPOCH_ZIP = (1980, 1, 1, 0, 0, 0)

TARGETS = {
    "x86_64-unknown-linux-gnu": dict(lib="libshufflesnap.so", wheel="manylinux_2_17_x86_64.manylinux2014_x86_64"),
    "aarch64-unknown-linux-gnu": dict(lib="libshufflesnap.so", wheel="manylinux_2_17_aarch64.manylinux2014_aarch64"),
    "x86_64-linux-android": dict(lib="libshufflesnap.so", wheel="android_24_x86_64", abi="x86_64"),
    "aarch64-linux-android": dict(lib="libshufflesnap.so", wheel="android_24_arm64_v8a", abi="arm64-v8a"),
    "x86_64-pc-windows-msvc": dict(lib="shufflesnap.dll", wheel="win_amd64", implib="shufflesnap.dll.lib"),
    "aarch64-pc-windows-msvc": dict(lib="shufflesnap.dll", wheel="win_arm64", implib="shufflesnap.dll.lib"),
    "x86_64-apple-darwin": dict(lib="libshufflesnap.dylib", wheel="macosx_10_12_x86_64", macos="10.12"),
    "aarch64-apple-darwin": dict(lib="libshufflesnap.dylib", wheel="macosx_11_0_arm64", macos="11.0"),
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def run(cmd, env=None, cwd=ROOT):
    log("+", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), env=env, cwd=cwd, check=True)


# ------------------------------------------------------------------------------- anonymity

def private_strings() -> list[bytes]:
    """What must not appear in a release: the user's name and the local directories."""
    home = Path.home()
    out = {str(home), str(ROOT), str(Path(os.environ.get("CARGO_HOME", home / ".cargo"))),
           str(Path(os.environ.get("RUSTUP_HOME", home / ".rustup")))}
    # the user name on its own too, except the generic accounts of CI machines (whose paths are
    # checked all the same), which are common words
    for name in {home.name, os.environ.get("USER", ""), os.environ.get("USERNAME", "")}:
        if name.lower() not in ("runner", "runneradmin", "root", "user", "admin", "builder", "build"):
            out.add(name)
    if platform.system() == "Windows":
        out |= {s.replace("\\", "/") for s in out}
    host = socket.gethostname().split(".")[0]
    if len(host) >= 4:
        out.add(host)
    return sorted({s.encode() for s in out if len(s) >= 3} | {s.encode("utf-16-le") for s in out if len(s) >= 3})


def check_bytes(data: bytes, what: str) -> None:
    low = data.lower()
    for s in private_strings():
        if s.lower() in low:
            raise SystemExit(f"leak: {what} contains {s!r}")


def check_file(path: Path) -> None:
    data = path.read_bytes()
    name = path.name
    if name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t.getmembers():
                check_bytes(m.name.encode(), f"{name}: member name")
                if m.mtime != 0 or m.uid or m.gid or m.uname or m.gname:
                    raise SystemExit(f"{name}: {m.name} has a timestamp or owner")
                if m.isfile():
                    check_bytes(t.extractfile(m).read(), f"{name}: {m.name}")
        if gzip_mtime(data) != 0:
            raise SystemExit(f"{name}: gzip header has a timestamp")
    elif name.endswith(".whl"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for i in z.infolist():
                check_bytes(i.filename.encode(), f"{name}: member name")
                if i.date_time != EPOCH_ZIP:
                    raise SystemExit(f"{name}: {i.filename} has a timestamp")
                check_bytes(z.read(i), f"{name}: {i.filename}")
    else:
        check_bytes(data, name)
    log(f"ok: {name} has no private strings or timestamps")


def gzip_mtime(data: bytes) -> int:
    return struct.unpack_from("<I", data, 4)[0]


def remap_flags() -> list[str]:
    """--remap-path-prefix for every local directory, general ones first (the last match wins)."""
    home = Path.home()
    cargo = Path(os.environ.get("CARGO_HOME", home / ".cargo"))
    rustup = Path(os.environ.get("RUSTUP_HOME", home / ".rustup"))
    pairs = [(home, "home"), (cargo, "cargo"), (rustup, "rustup"), (ROOT, NAME)]
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        pairs.append((Path(target_dir), "target"))
    flags = []
    for p, to in pairs:
        flags.append(f"--remap-path-prefix={p}={to}")
        resolved = p.resolve()
        if resolved != p:
            flags.append(f"--remap-path-prefix={resolved}={to}")
    return flags


def build_env(extra_flags=()) -> dict:
    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = "0"
    env["ZERO_AR_DATE"] = "1"  # macOS archives
    env["RUSTFLAGS"] = " ".join(remap_flags() + list(extra_flags))
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    return env


# ------------------------------------------------------------------------------ timestamps

def _pe_offset(data: bytes, rva: int, sections) -> int | None:
    for va, vsize, raw, rsize in sections:
        if va <= rva < va + max(vsize, rsize):
            return raw + rva - va
    return None


def zero_pe_timestamps(path: Path) -> None:
    """Sets the build timestamps of a PE file (COFF header, export, resource and debug directories)
    to 0, and recomputes the checksum if there is one."""
    b = bytearray(path.read_bytes())
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        raise SystemExit(f"{path}: not a PE file")
    coff = pe + 4
    nsec, = struct.unpack_from("<H", b, coff + 2)
    struct.pack_into("<I", b, coff + 4, 0)
    opt_size, = struct.unpack_from("<H", b, coff + 16)
    opt = coff + 20
    magic, = struct.unpack_from("<H", b, opt)
    dirs = opt + (112 if magic == 0x20B else 96)
    sec = opt + opt_size
    sections = [struct.unpack_from("<IIII", b, sec + 40 * i + 8) for i in range(nsec)]
    for index in (0, 2):  # export and resource directories: TimeDateStamp at +4
        rva, size = struct.unpack_from("<II", b, dirs + 8 * index)
        off = _pe_offset(b, rva, sections) if size else None
        if off is not None:
            struct.pack_into("<I", b, off + 4, 0)
    rva, size = struct.unpack_from("<II", b, dirs + 8 * 6)  # debug directory: 28-byte entries
    off = _pe_offset(b, rva, sections) if size else None
    if off is not None:
        for e in range(size // 28):
            struct.pack_into("<I", b, off + 28 * e + 4, 0)
    if struct.unpack_from("<I", b, opt + 64)[0]:
        struct.pack_into("<I", b, opt + 64, 0)
        struct.pack_into("<I", b, opt + 64, pe_checksum(b, opt + 64))
    path.write_bytes(bytes(b))


def pe_checksum(b: bytes, at: int) -> int:
    s = 0
    data = bytes(b) + b"\0" * (len(b) % 2)
    for i in range(0, len(data), 2):
        if i == at or i == at + 2:
            continue
        s += struct.unpack_from("<H", data, i)[0]
        s = (s & 0xFFFF) + (s >> 16)
    return (s & 0xFFFF) + len(b)


def zero_ar_timestamps(path: Path) -> None:
    """Archive (import library) members: date, owner and the COFF timestamps inside set to 0."""
    b = bytearray(path.read_bytes())
    if b[:8] != b"!<arch>\n":
        return
    i = 8
    while i + 60 <= len(b):
        b[i + 16:i + 28] = b"0".ljust(12)
        b[i + 28:i + 34] = b"0".ljust(6)
        b[i + 34:i + 40] = b"0".ljust(6)
        size = int(b[i + 48:i + 58].decode().strip())
        body = i + 60
        sig1, sig2 = struct.unpack_from("<HH", b, body) if size >= 8 else (1, 1)
        if sig1 == 0 and sig2 == 0xFFFF and size >= 12:  # short import object
            struct.pack_into("<I", b, body + 8, 0)
        elif size >= 20 and sig1 in (0x8664, 0xAA64, 0x14C):  # COFF object
            struct.pack_into("<I", b, body + 4, 0)
        i = body + size + (size & 1)
    path.write_bytes(bytes(b))


# ---------------------------------------------------------------------------------- builds

def host_windows() -> bool:
    return platform.system() == "Windows"


def build_lib(target: str) -> Path:
    """Builds the library for `target` and returns the directory with the outputs."""
    t = TARGETS[target]
    flags, env_extra = [], {}
    if target.endswith("windows-msvc"):
        # the C runtime linked in (no Visual C++ redistributable needed), the PDB named without a path
        flags += ["-C", "link-arg=/Brepro", "-C", "link-arg=/PDBALTPATH:shufflesnap.pdb", "-C", "target-feature=+crt-static"]
        if not host_windows():  # rust-lld against an xwin sysroot
            xwin = Path(os.environ.get("XWIN_DIR", Path.home() / ".xwin"))
            arch = "x86_64" if target.startswith("x86_64") else "aarch64"
            flags += ["-C", "linker=rust-lld", "-C", "linker-flavor=lld-link"]
            for d in (f"crt/lib/{arch}", f"sdk/lib/um/{arch}", f"sdk/lib/ucrt/{arch}"):
                if not (xwin / d).is_dir():
                    raise SystemExit(f"{target}: no {xwin / d}; build on Windows or splat an xwin sysroot for {arch}")
                flags += ["-L", f"native={xwin / d}"]
    if "apple" in target:
        flags += ["-C", f"link-arg=-Wl,-install_name,@rpath/{t['lib']}"]
        env_extra["MACOSX_DEPLOYMENT_TARGET"] = t["macos"]
    env = build_env(flags)
    env.update(env_extra)
    if "linux-gnu" in target:
        run(["cargo", "zigbuild", "--release", "--lib", "--target", f"{target}.2.17"], env)
    elif "android" in target:
        run(["cargo", "ndk", "--target", t["abi"], "--platform", "24", "build", "--release", "--lib"], env)
    else:
        run(["cargo", "build", "--release", "--lib", "--target", target], env)
    out = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / target / "release"
    lib = out / t["lib"]
    if target.endswith("windows-msvc"):
        zero_pe_timestamps(lib)
        if (out / t["implib"]).exists():
            zero_ar_timestamps(out / t["implib"])
    check_file(lib)
    return out


def write_targz(path: Path, files: dict[str, bytes], executable=()) -> None:
    """A tar.gz with every entry at the Unix epoch, owned by 0, sorted by name."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as t:
        dirs = sorted({str(Path(n).parents[i]) for n in files for i in range(len(Path(n).parents) - 1)})
        for d in dirs:
            info = tarfile.TarInfo(d)
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o755, 0
            t.addfile(info)
        for n in sorted(files):
            info = tarfile.TarInfo(n)
            info.size, info.mtime = len(files[n]), 0
            info.mode = 0o755 if n in executable else 0o644
            t.addfile(info, io.BytesIO(files[n]))
    path.write_bytes(gzip.compress(raw.getvalue(), compresslevel=9, mtime=0))


def lib_archive(target: str, out: Path) -> Path:
    t = TARGETS[target]
    top = f"{NAME}-{VERSION}-{target}"
    files = {f"{top}/lib/{t['lib']}": (out / t["lib"]).read_bytes(),
             f"{top}/include/shufflesnap.h": (ROOT / "include" / "shufflesnap.h").read_bytes(),
             f"{top}/LICENSE": (ROOT / "LICENSE").read_bytes(),
             f"{top}/README.md": (ROOT / "README.md").read_bytes()}
    if "implib" in t and (out / t["implib"]).exists():
        files[f"{top}/lib/{t['implib']}"] = (out / t["implib"]).read_bytes()
    DIST.mkdir(exist_ok=True)
    path = DIST / f"{top}.tar.gz"
    write_targz(path, files, executable={f"{top}/lib/{t['lib']}"})
    check_file(path)
    return path


def wheel(target: str, out: Path) -> Path:
    """A wheel with the Python package and the library: one per platform, for every Python 3."""
    t = TARGETS[target]
    tag = f"py3-none-{t['wheel']}"
    info = f"{NAME}-{VERSION}.dist-info"
    files = {}
    for p in sorted((ROOT / "python" / NAME).glob("*.py")):
        files[f"{NAME}/{p.name}"] = p.read_bytes()
    files[f"{NAME}/{t['lib']}"] = (out / t["lib"]).read_bytes()
    readme = (ROOT / "python" / "README.md").read_text()
    files[f"{info}/METADATA"] = (
        "Metadata-Version: 2.4\n"
        f"Name: {NAME}\nVersion: {VERSION}\n"
        "Summary: Point-to-grid assignment by strided windowed exact reassignment, with a certified exact solver and a GPU engine\n"
        "License-Expression: MIT\nLicense-File: LICENSE\n"
        "Requires-Python: >=3.9\nRequires-Dist: numpy>=1.21\nRequires-Dist: scipy>=1.8\n"
        "Description-Content-Type: text/markdown\n\n" + readme).encode()
    files[f"{info}/WHEEL"] = (f"Wheel-Version: 1.0\nGenerator: {NAME}-release\nRoot-Is-Purelib: false\nTag: {tag}\n").encode()
    files[f"{info}/licenses/LICENSE"] = (ROOT / "LICENSE").read_bytes()
    record = []
    for n in sorted(files):
        digest = base64.urlsafe_b64encode(hashlib.sha256(files[n]).digest()).rstrip(b"=").decode()
        record.append(f"{n},sha256={digest},{len(files[n])}")
    record.append(f"{info}/RECORD,,")
    files[f"{info}/RECORD"] = ("\n".join(record) + "\n").encode()
    DIST.mkdir(exist_ok=True)
    path = DIST / f"{NAME}-{VERSION}-{tag}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(files, key=lambda n: (n.startswith(info), n)):  # dist-info last, as pip expects
            zi = zipfile.ZipInfo(n, EPOCH_ZIP)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if n.endswith(t["lib"]) else 0o644) << 16
            zi.create_system = 3
            z.writestr(zi, files[n])
    check_file(path)
    return path


def wasm() -> Path:
    """The npm package: `node/` (CommonJS, loads itself) and `web/` (ES module, `await init()`)."""
    env = build_env()
    env["CARGO_PROFILE_RELEASE_STRIP"] = "none"  # wasm-bindgen reads the target features; it drops the names
    run(["cargo", "build", "--release", "--lib", "--target", "wasm32-unknown-unknown"], env)
    wasm_file = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "wasm32-unknown-unknown" / "release" / f"{NAME}.wasm"
    stage = ROOT / "target" / "npm"
    shutil.rmtree(stage, ignore_errors=True)
    for kind, target in (("web", "web"), ("node", "nodejs")):
        run(["wasm-bindgen", "--target", target, "--out-dir", stage / kind, "--remove-name-section",
             "--remove-producers-section", wasm_file], env)
    pkg = {
        "name": NAME, "version": VERSION, "license": "MIT",
        "description": "Point-to-grid assignment by strided windowed exact reassignment, with a certified exact solver (WebAssembly)",
        "main": "./node/shufflesnap.js", "module": "./web/shufflesnap.js", "types": "./web/shufflesnap.d.ts",
        "exports": {".": {"types": "./web/shufflesnap.d.ts", "node": "./node/shufflesnap.js",
                          "default": "./web/shufflesnap.js"}},
        "files": ["node/", "web/", "LICENSE", "README.md"],
    }
    files = {"package/package.json": (json.dumps(pkg, indent=2) + "\n").encode(),
             "package/web/package.json": b'{\n  "type": "module"\n}\n',
             "package/LICENSE": (ROOT / "LICENSE").read_bytes(),
             "package/README.md": (ROOT / "js" / "README.md").read_bytes()}
    for p in sorted(stage.rglob("*")):
        if p.is_file() and p.name != ".gitignore":
            files["package/" + p.relative_to(stage).as_posix()] = p.read_bytes()
    DIST.mkdir(exist_ok=True)
    path = DIST / f"{NAME}-{VERSION}.tgz"
    write_targz(path, files)
    check_file(path)
    return path


def host_targets() -> list[str]:
    s = platform.system()
    if s == "Linux":
        t = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"]
        if os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT"):
            t += ["x86_64-linux-android", "aarch64-linux-android"]
        return t
    if s == "Darwin":
        return ["x86_64-apple-darwin", "aarch64-apple-darwin"]
    if s == "Windows":
        return ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"]
    raise SystemExit(f"unknown host {s}")


def main(argv):
    if not argv or argv[0] not in ("lib", "wheel", "both", "wasm", "host", "check"):
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        for f in rest:
            check_file(Path(f))
        return 0
    if cmd == "wasm":
        print(wasm())
        return 0
    targets = host_targets() if cmd == "host" else rest
    for target in targets:
        if target not in TARGETS:
            raise SystemExit(f"unknown target {target}; one of {', '.join(TARGETS)}")
        out = build_lib(target)
        if cmd in ("lib", "both", "host"):
            print(lib_archive(target, out))
        if cmd in ("wheel", "both", "host"):
            print(wheel(target, out))
    if cmd == "host" and platform.system() == "Linux":
        print(wasm())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
