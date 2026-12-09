//! GPU syntax stage: token classes, token trees, the AST arena and the header parser.
//!
//! See `docs/ARCHITECTURE.md` ("Syntax") and `AST.md`. Everything here is a Metal kernel or host orchestration of
//! kernels; shaders live in `shaders/` and are registered by `register`.

pub mod ast;
pub mod bodies;
pub mod classes;
pub mod cpu;
pub mod grammar;
pub mod isa;
pub mod parse;
mod pass;
pub mod program;
pub mod shaderdefs;
pub mod tree;

use concorde_gpu::MetalContext;

/// Registers every concorde-syntax shader library. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    tree::register(ctx)?;
    parse::register(ctx)?;
    concorde_gpu::compact::register(ctx)
}
