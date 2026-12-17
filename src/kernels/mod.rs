//! The compute kernels: exact window solvers, the strided-window schedule, quadtree pricing for the
//! dual bound, the sparse auction and the Poisson solve that starts it.

pub mod auction;
pub mod dual;
pub mod lap;
mod mem;
pub mod parallel;
pub mod poisson;
pub mod schedule;
mod simd;

pub use auction::SparseAuction;
pub use dual::{DualBound, Pricing, dual_bound, dual_prices};
pub use lap::Solver;
pub use parallel::resolve_threads;
pub use poisson::{displacement_potential, neumann_poisson};
pub use schedule::{
    PhaseStats, Problem, ScheduleParams, TRACE_COLS, Window, init_bisect, list_windows, make_windows, run_schedule,
    solve_lap, solve_window, total_cost as assignment_cost,
};
