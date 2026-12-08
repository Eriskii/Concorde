//! Metal compute runtime and data-parallel primitives shared by every compiler stage.
//!
//! Start with `MetalContext::empty()` and `register_all`, then encode primitives into a `CommandBatch`.
//! Item counts may live on the GPU (`Len`), so many stages can share one command buffer with no CPU round trip.
//! Per-library compile times are available from `MetalContext::report`.

mod buffer;
mod build;
pub mod compact;
mod context;
pub mod len;
pub mod load;
pub mod mapped;
pub mod ops;
pub mod radix;
pub mod reduce;
mod registry;
pub mod scan;
mod scratch;
pub mod segscan;

pub use buffer::GpuBuffer;
pub use build::LibrarySpec;
pub use context::{CommandBatch, MetalContext, PendingBatch, StartupReport};
pub use len::Len;
pub use registry::{LibraryReport, PipelineReport, format_report};
pub use scratch::{Scratch, ScratchStats};

/// Specs of every eris-gpu library (ops, scan, reduce, segscan, radix u32 and u64).
pub fn all_specs() -> Vec<LibrarySpec<'static>> {
    vec![ops::SPEC, scan::SPEC, reduce::SPEC, segscan::SPEC, radix::SPEC_U32, radix::SPEC_U64]
}

/// Registers every eris-gpu library into `ctx`. Cheap and lazy: nothing compiles until a kernel is first used or
/// `MetalContext::prewarm` / `prewarm_all` is called. Idempotent.
pub fn register_all(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&all_specs())
}
