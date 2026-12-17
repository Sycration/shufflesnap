//! Where [`assign`](crate::assign) runs: the GPU engine of [`gpu`](crate::gpu) on the process-wide
//! GPU, or the CPU.
//!
//! The GPU is opened on first use and kept for the life of the process, one call at a time.  If it
//! cannot be opened, the reason is kept and the GPU is not tried again.

use crate::{Error, Result};

/// Which processor [`assign`](crate::assign) uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Device {
    /// The GPU if there is one that can be used and the options allow it, else the CPU.  Its
    /// random start is another permutation than the CPU's, so the result differs but is equally
    /// good: pass [`Device::Cpu`] for the same result on every machine.
    #[default]
    Auto,
    /// The GPU, or an error that says what is missing.
    Gpu,
    /// The CPU.
    Cpu,
}

/// The GPU in use: name, API ("vulkan", "metal", "dx12"), driver, and whether its reductions are
/// subgroup operations.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: String,
    pub driver: String,
    pub subgroups: bool,
    /// Size of the largest buffer allowed on the GPU, in bytes.
    pub max_buffer: u64,
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
mod imp {
    use super::*;
    use crate::gpu::Gpu;
    use std::sync::{Mutex, OnceLock};

    static GPU: OnceLock<Mutex<std::result::Result<Gpu, String>>> = OnceLock::new();

    /// Runs `f` on the process-wide GPU.
    pub fn with_gpu<R>(f: impl FnOnce(&mut Gpu) -> Result<R>) -> Result<R> {
        let cell = GPU.get_or_init(|| Mutex::new(Gpu::new().map_err(|e| e.to_string())));
        let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *g {
            Ok(g) => f(g),
            Err(why) => Err(Error::Unavailable(why.clone())),
        }
    }
}

#[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
mod imp {
    use super::*;

    pub fn with_gpu<R>(_f: impl FnOnce(&mut ()) -> Result<R>) -> Result<R> {
        Err(Error::Unavailable("no usable GPU: this build has no GPU engine".into()))
    }
}

pub(crate) use imp::with_gpu;

/// The process-wide GPU, or why there is none.
pub fn device_info() -> Result<DeviceInfo> {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        with_gpu(|g| {
            let i = g.info();
            Ok(DeviceInfo {
                name: i.name.clone(),
                backend: i.backend.clone(),
                driver: i.driver.clone(),
                subgroups: i.subgroups,
                max_buffer: i.max_buffer,
            })
        })
    }
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    with_gpu(|_| unreachable!())
}

/// Whether there is a GPU that [`assign`](crate::assign) can use.
pub fn gpu_available() -> bool {
    device_info().is_ok()
}

/// Frees the GPU buffers kept between calls.
pub fn release() {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let _ = with_gpu(|g| {
        g.release();
        Ok(())
    });
}

/// Batches of small exact assignments on squared Euclidean cost, on the GPU.  `points`:
/// `(batch, n, 2)`.  With `window > 0` the targets are the cells (x, y), 0 <= x, y < window, numbered
/// y window + x (n = window^2, window 5, 8, 12 or 16), and `ordered` says that point i is already
/// near cell i; otherwise `targets` holds them, `(batch, n, 2)` or `(n, 2)` shared by all, n <= 256.
/// Returns the target of every point, `(batch, n)`.
pub fn solve_lap_batch(
    points: &[f32], targets: Option<&[f32]>, batch: usize, n: usize, window: usize, ordered: bool,
) -> Result<Vec<i32>> {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        with_gpu(|g| g.solve_lap(points, targets, batch, n, window, ordered).map(|r| r.0))
    }
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    {
        let _ = (points, targets, batch, n, window, ordered);
        with_gpu(|_| unreachable!())
    }
}
