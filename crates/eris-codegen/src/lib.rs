//! ErisRustCompiler v2 back end prototype: copy-and-patch ARM64 code generation on the GPU, a Mach-O writer and
//! GPU-computed code signature. See `IR.md` for the IR contract.

pub mod builder;
pub mod compile;
pub mod demos;
pub mod ir;
pub mod macho;
pub mod opcheck;
pub mod opcodes;
pub mod stencil_gen;
