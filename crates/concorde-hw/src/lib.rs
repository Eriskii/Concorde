//! The chip's compute units, measured (docs/TRANSISTORS.md): what each unit of the Apple M5 Pro can do for a compiler,
//! at what latency, and how the units are shared. Probes only; nothing here is on the compiler's path.
//!
//! - `util`: sysctl, QoS, the current core's clock, statistics, the std sources as test data;
//! - `neon`: byte classification and scans on NEON, with scalar twins;
//! - `sme`: SME2 (streaming mode, the outer products, ZA and streaming-vector bandwidth), inline assembly;
//! - `ane`: the Neural Engine through the private in-memory MIL route (objc2), IOSurfaces, the weight blob format.

pub mod ane;
pub mod neon;
pub mod sme;
pub mod util;
