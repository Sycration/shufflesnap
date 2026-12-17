//! ShuffleSnap: point-to-grid assignment by strided windowed exact reassignment.
//!
//! Assigns 2D points (for example a UMAP or t-SNE layout) one-to-one to the cells of a grid,
//! minimizing the total squared distance each point moves, for 50k to 1M points and more.  A port of
//! the Python library of the same name and of its GPU engine.  Everything public is also reachable
//! through the C API (`capi`); the kernels are in [`kernels`], the GPU engine in `gpu`.
//!
//! ```
//! use shufflesnap::{Options, assign};
//! let xy: Vec<f64> = (0..2000).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
//! let res = assign(&xy, None, &Options::default()).unwrap();
//! assert_eq!(res.cell.len(), 1000);
//! ```

// The loops follow the published algorithms index by index, and `!(a > b)` is written where NaN
// must count as "not greater".  Argument lists follow those of the original library.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord, clippy::too_many_arguments)]

pub mod assign;
#[cfg(not(target_arch = "wasm32"))]
pub mod capi;
pub mod device;
mod error;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod gpu;
pub mod kernels;
pub mod exact;
pub mod grid;
pub mod init;
pub mod metrics;
pub mod normalize;
pub mod reference;
pub mod rng;
pub mod schedule;
mod time;
#[cfg(target_arch = "wasm32")]
mod wasm;

pub use assign::{AssignResult, ExactInfo, GpuRun, Options, TRACE_COLUMNS, Timings, TraceRow, assign, run_schedule};
pub use device::{Device, DeviceInfo, device_info, gpu_available, release, solve_lap_batch};
pub use grid::{Grid, Partial};
pub use init::{Init, initial_assignment};
pub use normalize::{Normalize, normalize_points};
pub use schedule::{Preset, Schedule, build_schedule, default_offsets};
pub use error::{Error, Result};
pub use kernels::Solver;
