//! The GPU-first checker's core operations as bulk passes over a whole build (`docs/GPU-FIRST.md`), measured on real
//! workloads. Nothing here is on the build path, and the existing checker (`exec`, `gpu`) is unchanged: these are the
//! proofs the design rests on.
//!
//! | module | role |
//! | --- | --- |
//! | `file` | the dump container |
//! | `dump` | the workloads of a real build (`CONCORDE_GPU2_DUMP=<dir>`): the check's results as an interning stream |
//! | `probe_src` | the method calls of a build, their traits in scope, the method tables and deref answers |
//! | `intern` | K1, bulk hash-consing by levels: today's interner on the stream (`replay`) and the kernel's twin |
//! | `intern_metal` | K1 on the GPU (`shaders/gpu2_intern.metal`) |
//! | `probe` | K2, method probing as a join: the twin (sorted tables, bounded matcher) and today's structures |
//! | `probe_metal` | K2 on the GPU (`shaders/gpu2_probe.metal`) |
pub mod dump;
pub mod file;
pub mod intern;
pub mod intern_metal;
pub mod probe;
pub mod probe_metal;
pub mod probe_src;
