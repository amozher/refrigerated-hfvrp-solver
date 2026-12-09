//! vrp_laitier — heterogeneous limited-fleet VRP solver (V1).
//!
//! Scope V1: one depot, one day, limited fleet, one route per vehicle, unsplit deliveries,
//! heterogeneous capacities, return to depot, service times and maximum route duration.
//!
//! Method: regret-2 insertion, local search (Shift, Swap, 2-opt, 2-opt*, vehicle exchange),
//! iterated with ruin-and-recreate. This is NOT a reproduction of AILS-II.

pub mod adaptive;
pub mod construct;
pub mod ils;
pub mod instance;
pub mod io;
pub mod ls;
pub mod plan;
pub mod rng;
pub mod solution;
pub mod validate;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
