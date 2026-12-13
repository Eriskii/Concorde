//! Megakernel feasibility probes (docs/MEGAKERNEL.md): what CPU/GPU communication this machine (Apple M5 Pro,
//! macOS 26) can do while a kernel runs, measured.
//!
//! - `clock`: the uptime clock Metal's GPU times use, and sample statistics;
//! - `rig`: a guarded context, a raw queue, buffers of every kind compared, watched waits;
//! - `budget`: the time bound of every probe kernel, by construction;
//! - `stage`: the stage interpreter (a stage's rounds as a program the GPU steps through, in leases).

pub mod base;
pub mod budget;
pub mod chain;
pub mod clock;
pub mod hybrid;
pub mod live;
pub mod mtl4;
pub mod resident;
pub mod rig;
pub mod stage;
pub mod vm;
