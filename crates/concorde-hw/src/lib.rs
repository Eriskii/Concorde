//! The chip's compute units, measured (docs/TRANSISTORS.md): what each unit of the Apple M5 Pro can do for a compiler,
//! at what latency, and how the units are shared. Probes only; nothing here is on the compiler's path.
//!
//! - `util`: sysctl, QoS, the current core's clock, statistics, the std sources as test data;
//! - `neon`: byte classification and scans on NEON, with scalar twins;
//! - `sme`: SME2 (streaming mode, the outer products, ZA and streaming-vector bandwidth), inline assembly;
//! - `ane`: the Neural Engine through the private in-memory MIL route (objc2), IOSurfaces, the weight blob format;
//! - `gpumx`: the GPU's arithmetic (fma, simdgroup matrices, Metal 4 tensor ops in fp16 and int8), bounded kernels;
//! - `cfg`: real control flow (the std build's lowered module) and its closures on the CPU, the proof's data;
//! - `bitmat`: boolean matrix products and closures on SME2's one-bit outer products (`bmopa`).

pub mod ane;
pub mod bitmat;
pub mod cfg;
pub mod gpumx;
pub mod neon;
pub mod sme;
pub mod util;
