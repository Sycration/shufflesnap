//! Monotonic clock: `std::time` on native targets, the browser's (or Node's) `performance.now()` on
//! WebAssembly, where `std::time::Instant` is not available.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::{Duration, Instant};
#[cfg(target_arch = "wasm32")]
pub(crate) use web_time::{Duration, Instant};
