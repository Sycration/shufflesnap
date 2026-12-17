# ShuffleSnap (Rust)

ShuffleSnap assigns 2D points (for example a UMAP or t-SNE layout) one-to-one to the cells of a
grid, minimizing the total squared distance the points move: strided, shifted windows of exact
assignments from coarse to fine, a certified exact solver for the optimum, and a GPU engine.  A
port of the Python/C++/CUDA library of the same name, with the same results on the CPU.

One library, four interfaces:

| | |
|---|---|
| Rust | this crate (`shufflesnap`) |
| C | `libshufflesnap` (`.so`, `.dylib`, `.dll`) with [`include/shufflesnap.h`](include/shufflesnap.h) |
| Python | the `shufflesnap` wheel ([python/](python/README.md)), the original package's API |
| JavaScript | the `shufflesnap` npm package ([js/](js/README.md)), WebAssembly, CPU only |

```rust
use shufflesnap::{Options, assign};
let xy: Vec<f64> = (0..2000).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
let res = assign(&xy, None, &Options::default()).unwrap();
println!("{} points, mean squared displacement {}", res.cell.len(), res.mean_sq_displacement());
```

`Options::device` picks the processor: `Auto` (the default) uses the GPU when there is one that
wgpu can drive (Vulkan, Metal, DirectX 12) and the options allow it, `Cpu` gives the same result on
every machine.  The `gpu` feature (on by default) can be turned off for a build without wgpu.

## Building

```bash
cargo build --release            # target/release/libshufflesnap.{so,dylib,dll} and the rlib
cargo test
cargo run --release --example gpuinfo
```

## Releases

`tools/release.py` builds the release artifacts: a C library archive and a Python wheel per
platform, and the npm package.

| Platform | Built with |
|---|---|
| Linux x86-64, aarch64 (glibc 2.17, manylinux2014) | `cargo zigbuild` |
| Android x86-64, aarch64 (API 24) | `cargo ndk` (`ANDROID_NDK_HOME`) |
| Windows x86-64, aarch64 | MSVC on Windows, or `rust-lld` and an xwin sysroot elsewhere |
| macOS x86-64, aarch64 | Xcode command line tools |
| WebAssembly | `wasm-bindgen` 0.2.130 |

```bash
python tools/release.py host                       # everything this machine can build, into dist/
python tools/release.py both x86_64-pc-windows-msvc
python tools/release.py check dist/*
```

The releases are anonymized: local paths are remapped at compile time, symbols stripped,
`SOURCE_DATE_EPOCH=0`, PE timestamps set to 0, and archives have every timestamp at the Unix
epoch (wheels at 1980-01-01, the earliest date a zip can hold), owner 0 and sorted entries.  Every
artifact is checked for the builder's user name, host name and directories before it is written.
`.github/workflows/release.yml` runs all of it on GitHub's runners and attaches the artifacts to a
release for every `v*` tag.

## License

MIT, see [LICENSE](LICENSE).
