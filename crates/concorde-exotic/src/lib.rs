//! Real compiler work on the M5 Pro's unusual units (docs/EXOTIC.md), measured against the CPU. Probes only; nothing
//! here is on the compiler's path.
//!
//! - `flow`: a real bitset dataflow problem for every std function (slot liveness from the lowered module), its CPU
//!   solvers (round-robin bit words on 1 and 16 threads; synchronous rounds, the matrix units' twin);
//! - `gpu`: the same on the GPU, as bit words per thread and on the simdgroup matrix units;
//! - `ane`: the same on the Neural Engine, functions packed block-diagonally into fp16 tiles;
//! - `tex`: lossless GPU texture compression under a bandwidth-bound pass.

pub mod ane;
pub mod flow;
pub mod gpu;
pub mod tex;
