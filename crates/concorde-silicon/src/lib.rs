//! Probes of the M5 Pro's units that Concorde did not use (docs/SILICON.md): what each really does on this machine,
//! what compiler work it could take, and the numbers behind the verdict.
//!
//! - `hash`: hashing on the CPU's AES and CRC32C instructions, beside today's functions;
//! - `insn`: latency and throughput of the crypto, CRC and SHA-3 instructions;
//! - `cache`: the CPU's latency and bandwidth over working-set size (L1, L2, the SLC, DRAM);
//! - `stddata`: the std graph's real identifiers, symbols and header nodes, from one load;
//! - `quality`: collisions and probe lengths of a hash over a key set;
//! - `gpu`: the GPU's memory hierarchy and texture units, its blit engines and its ray-tracing units;
//! - `media`: the motion estimator and the video encoders and decoders, through VideoToolbox.

pub mod cache;
pub mod gpu;
pub mod hash;
pub mod insn;
pub mod media;
pub mod quality;
pub mod stddata;
