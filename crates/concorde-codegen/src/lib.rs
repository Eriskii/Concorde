//! The back end: copy-and-patch ARM64 code generation from the stack-slot IR (`IR.md`) to a signed Mach-O executable,
//! on the GPU (`compile`, default when Metal is available, with dead-stripping via `compile_stripped`) or on the CPU
//! twin (`cpu`, `CONCORDE_CG=cpu` or fallback; byte-identical both whole and dead-stripped). `demos`, `opcheck` and
//! `randir` make the test programs.

pub mod builder;
pub mod builder_ext;
pub mod compile;
pub mod cpu;
pub mod demos;
pub mod demos_call;
pub mod demos_dyn;
pub mod demos_mt;
pub mod elf;
pub mod elf_link;
pub mod far;
pub mod ir;
pub mod jit;
pub mod libout;
pub mod macho;
mod macho_fixups;
pub mod native;
pub mod opcheck;
pub mod opcodes;
pub mod patch;
pub mod randir;
pub mod stencil_gen;
pub mod strip;
pub mod unwind;
pub mod x86;
