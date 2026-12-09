//! The thread pool and spin barrier of the CPU parser are the shared ones of `concorde_cpu` (utility-class workers that
//! start in a tree and spin briefly after a job).

pub use concorde_cpu::{Barrier, Pool};
