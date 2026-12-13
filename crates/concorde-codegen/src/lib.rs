//! Concorde v2 back end prototype: copy-and-patch ARM64 code generation on the GPU, a Mach-O writer and
//! GPU-computed code signature. See `IR.md` for the IR contract.

pub mod builder;
pub mod builder_ext;
pub mod compile;
pub mod cpu;
pub mod demos;
pub mod demos_call;
pub mod demos_dyn;
pub mod demos_mt;
pub mod far;
pub mod ir;
pub mod macho;
mod macho_fixups;
pub mod opcheck;
pub mod opcodes;
pub mod randir;
pub mod stencil_gen;
pub mod strip;
pub mod unwind;
